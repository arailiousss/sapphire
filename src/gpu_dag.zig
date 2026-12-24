//! `.sph`-Driven Multi-Kernel GPU DAG Compiler, Epilogue Fuser & Dual-Stream CUDA Graph Scheduler.
//!
//! Compiles any multi-stage Sapphire `.sph` graph in `D` (e.g., full QHN Residual FFN Block or
//! Resolvent Muon Polar Express-5) directly into:
//!   1. Fused Tensor Core `mma.sync` / `SYRK` + Scaled Residual Epilogue (`C = A·B + α·D`) kernels,
//!   2. Coalesced row-collective (`RMSNorm`) & flattened elementwise (`Q-GLU`, lincomb) kernels,
//!   3. Automatic dual-stream (`s0 || s1`) concurrency detection from graph data dependencies,
//!   4. Native CUDA Graph (`CUgraphExec`) capture & replay (zero manual Zig stream wiring!).

const std = @import("std");
const build_options = @import("build_options");
const types = @import("types.zig");
const graph_mod = @import("graph.zig");
const rewrite = @import("rewrite.zig");
const ptx = @import("ptx.zig");
const cuda_run = if (build_options.enable_cuda) @import("cuda_run.zig") else struct {};

const TypePool = types.TypePool;
const Graph = graph_mod.Graph;
const Wire = graph_mod.Wire;

pub const DagStage = struct {
    name: []u8,
    ptx_src: []u8,
    in_wires: []Wire,
    out_wires: []Wire,
    grid_x: u32,
    block_x: u32,
    n_arg: u32,
    stream: u1,
    is_fused_epilogue: bool,
    is_syrk: bool,

    pub fn deinit(self: *DagStage, gpa: std.mem.Allocator) void {
        gpa.free(self.name);
        gpa.free(self.ptx_src);
        gpa.free(self.in_wires);
        gpa.free(self.out_wires);
    }
};

pub const CompiledDag = struct {
    opt_graph: Graph,
    stages: std.ArrayList(DagStage) = .empty,
    wire_alias: []Wire,
    num_fused_epilogues: usize = 0,
    num_syrk: usize = 0,
    has_dual_stream: bool = false,

    pub fn deinit(self: *CompiledDag, gpa: std.mem.Allocator) void {
        for (self.stages.items) |*s| s.deinit(gpa);
        self.stages.deinit(gpa);
        gpa.free(self.wire_alias);
        self.opt_graph.deinit(gpa);
    }
};

/// Recognizes a row-mapped matrix elementwise `add(a, b)` or scaled residual `add(scale * x, y)`
/// consuming `mm_out`, returning `{ res_wire, scale }` for Tensor Core epilogue fusion!
fn matchResidualMap(g: *const Graph, node_idx: usize, mm_out: Wire, wire_alias: []const Wire) ?struct { res_wire: Wire, scale: f64 } {
    const n = g.nodes.items[node_idx];
    if (n.op != .map) return null;
    const ins = g.nodeInputs(n);
    const outs = g.nodeOutputs(n);
    if (ins.len != 2 or outs.len != 1) return null;
    const w0 = wire_alias[ins[0]];
    const w1 = wire_alias[ins[1]];
    if (w0 != mm_out and w1 != mm_out) return null;
    const mm_pos: usize = if (w0 == mm_out) 0 else 1;
    const res_wire = if (mm_pos == 0) w1 else w0;

    // Outer map body operates on rows `R[N]`; check inner `map(elem_fn, row0, row1)`!
    const row_g = &g.sub_graphs.items[n.op.map.body];
    if (row_g.nodes.items.len != 1 or row_g.nodes.items[0].op != .map) return null;
    const elem_g = &row_g.sub_graphs.items[row_g.nodes.items[0].op.map.body];
    if (elem_g.inputs.items.len != 2 or elem_g.outputs.items.len != 1) return null;

    const e_mm = elem_g.inputs.items[mm_pos];
    const e_res = elem_g.inputs.items[1 - mm_pos];
    const e_out = elem_g.outputs.items[0];

    // Pattern 1: pure `e_mm + e_res` (scale = 1.0)
    if (elem_g.nodes.items.len == 1 and elem_g.nodes.items[0].op == .add) {
        const ains = elem_g.nodeInputs(elem_g.nodes.items[0]);
        if ((ains[0] == e_mm and ains[1] == e_res) or (ains[0] == e_res and ains[1] == e_mm)) {
            return .{ .res_wire = res_wire, .scale = 1.0 };
        }
    }
    // Pattern 2: `c * e_res + e_mm` (scale = c)
    if (elem_g.nodes.items.len == 3) {
        var c_wire: ?Wire = null;
        var c_val: f64 = 0.0;
        var mul_wire: ?Wire = null;
        var ok_add = false;
        for (elem_g.nodes.items) |en| {
            const eins = elem_g.nodeInputs(en);
            const eouts = elem_g.nodeOutputs(en);
            switch (en.op) {
                .const_real => |cv| {
                    c_wire = eouts[0];
                    c_val = cv;
                },
                .mul => {
                    if (c_wire != null and ((eins[0] == c_wire.? and eins[1] == e_res) or (eins[1] == c_wire.? and eins[0] == e_res))) {
                        mul_wire = eouts[0];
                    }
                },
                .add => {
                    if (mul_wire != null and eouts[0] == e_out and
                        ((eins[0] == mul_wire.? and eins[1] == e_mm) or (eins[1] == mul_wire.? and eins[0] == e_mm)))
                    {
                        ok_add = true;
                    }
                },
                else => {},
            }
        }
        if (ok_add) return .{ .res_wire = res_wire, .scale = c_val };
    }
    return null;
}

/// Unwraps pure `reshape` wrappers around an inner `map(elem_fn, ...)` inside a row function.
fn unwrapRowMap(row_g: *const Graph) ?struct { body: *const Graph, inner_len: u32 } {
    var inner_map_idx: ?usize = null;
    for (row_g.nodes.items, 0..) |rn, idx| {
        switch (rn.op) {
            .reshape => {},
            .map => {
                if (inner_map_idx != null) return null;
                inner_map_idx = idx;
            },
            else => return null,
        }
    }
    const mi = inner_map_idx orelse return null;
    const m = row_g.nodes.items[mi].op.map;
    return .{ .body = &row_g.sub_graphs.items[m.body], .inner_len = m.len };
}

/// Compiles any multi-stage `.sph` `Graph` into a fused, dual-stream-scheduled GPU DAG!
pub fn compileGpuDag(
    gpa: std.mem.Allocator,
    tp: *const TypePool,
    src: *const Graph,
    target: ptx.PtxTarget,
    prec: ptx.IoPrecision,
) !CompiledDag {
    var opt = try rewrite.optimizeGraph(gpa, tp, src);
    errdefer opt.deinit(gpa);
    const rep = try opt.validate(gpa, tp);
    if (!rep.is_differentiable) return error.NotDifferentiable;

    const nw = opt.wires.items.len;
    const nn = opt.nodes.items.len;
    const uses = try gpa.alloc(u32, nw);
    defer gpa.free(uses);
    @memset(uses, 0);
    for (opt.nodes.items) |n| for (opt.nodeInputs(n)) |iw| {
        uses[iw] += 1;
    };
    for (opt.outputs.items) |ow| uses[ow] += 1;

    const wire_alias = try gpa.alloc(Wire, nw);
    errdefer gpa.free(wire_alias);
    for (0..nw) |w| wire_alias[w] = @intCast(w);

    const fused = try gpa.alloc(bool, nn);
    defer gpa.free(fused);
    @memset(fused, false);

    var dag = CompiledDag{ .opt_graph = opt, .wire_alias = wire_alias };
    errdefer dag.deinit(gpa);

    const prod_stage = try gpa.alloc(?usize, nw);
    defer gpa.free(prod_stage);
    @memset(prod_stage, null);
    var stage_max_dep: std.ArrayList(i32) = .empty;
    defer stage_max_dep.deinit(gpa);

    for (dag.opt_graph.nodes.items, 0..) |n, ni| {
        if (fused[ni]) continue;
        const ins = dag.opt_graph.nodeInputs(n);
        const outs = dag.opt_graph.nodeOutputs(n);

        switch (n.op) {
            .reshape => {
                wire_alias[outs[0]] = wire_alias[ins[0]];
                continue;
            },
            .matmul => |mm| {
                const a_w = wire_alias[ins[0]];
                const b_w = wire_alias[ins[1]];
                const is_syrk = (a_w == b_w and mm.m == mm.n and mm.trans_a != mm.trans_b);
                var out_w = outs[0];
                var res_wire: ?Wire = null;
                var res_scale: ?f64 = null;

                // Automatic Tensor Core Epilogue Fusion: fuse single-use trailing residual `add`/`axpy`!
                if (!is_syrk and uses[out_w] == 1) {
                    for (ni + 1..nn) |cj| {
                        if (fused[cj]) continue;
                        if (matchResidualMap(&dag.opt_graph, cj, out_w, wire_alias)) |fm| {
                            fused[cj] = true;
                            res_wire = fm.res_wire;
                            res_scale = fm.scale;
                            out_w = dag.opt_graph.nodeOutputs(dag.opt_graph.nodes.items[cj])[0];
                            dag.num_fused_epilogues += 1;
                            break;
                        }
                    }
                }
                if (is_syrk) dag.num_syrk += 1;

                const s_idx = dag.stages.items.len;
                const kname = try std.fmt.allocPrint(gpa, "dag_s{d}_mm", .{s_idx});
                errdefer gpa.free(kname);
                const kptx = try ptx.emitMatmulFusedPtx(gpa, mm, is_syrk, res_scale, kname, target, prec);
                errdefer gpa.free(kptx);

                var s_ins: std.ArrayList(Wire) = .empty;
                errdefer s_ins.deinit(gpa);
                try s_ins.append(gpa, a_w);
                if (!is_syrk) try s_ins.append(gpa, b_w);
                if (res_wire) |rw| try s_ins.append(gpa, rw);
                const grid_x: u32 = if (is_syrk) blk: {
                    const t = mm.m / 64;
                    break :blk t * (t + 1) / 2;
                } else ((mm.m + 63) / 64) * (mm.n / 64);

                const in_sl = try s_ins.toOwnedSlice(gpa);
                const out_sl = try gpa.dupe(Wire, &.{out_w});
                const sched = scheduleStage(in_sl, prod_stage, dag.stages.items, stage_max_dep.items);
                if (sched.stream == 1) dag.has_dual_stream = true;
                try stage_max_dep.append(gpa, sched.max_dep);
                prod_stage[out_w] = s_idx;

                try dag.stages.append(gpa, .{
                    .name = kname,
                    .ptx_src = kptx,
                    .in_wires = in_sl,
                    .out_wires = out_sl,
                    .grid_x = grid_x,
                    .block_x = 128,
                    .n_arg = 1,
                    .stream = sched.stream,
                    .is_fused_epilogue = (res_scale != null),
                    .is_syrk = is_syrk,
                });
            },
            .map => |m| {
                const row_g = &dag.opt_graph.sub_graphs.items[m.body];
                const s_idx = dag.stages.items.len;
                const kname = try std.fmt.allocPrint(gpa, "dag_s{d}_map", .{s_idx});
                errdefer gpa.free(kname);

                var kptx: []u8 = undefined;
                var grid_x: u32 = undefined;
                var block_x: u32 = undefined;
                var n_arg: u32 = undefined;

                if (unwrapRowMap(row_g)) |um| {
                    // Flattened nested elementwise map (e.g. `qglu_row1024` -> 262K quats, `lincomb` -> 1M elems)!
                    kptx = try ptx.emitKernelPtx(gpa, tp, um.body, kname, target, prec);
                    n_arg = m.len * um.inner_len;
                    block_x = 256;
                    grid_x = (n_arg + 255) / 256;
                } else if (ptx.collectiveBlockDim(row_g)) |cbs| {
                    // Row-collective kernel (e.g. `rmsnorm1024`)!
                    kptx = try ptx.emitKernelPtx(gpa, tp, row_g, kname, target, prec);
                    n_arg = m.len;
                    grid_x = m.len;
                    block_x = cbs;
                } else return error.UnsupportedOpInPtx;

                const in_sl = try gpa.alloc(Wire, ins.len);
                for (ins, 0..) |iw, i| in_sl[i] = wire_alias[iw];
                const out_sl = try gpa.dupe(Wire, outs);
                const sched = scheduleStage(in_sl, prod_stage, dag.stages.items, stage_max_dep.items);
                if (sched.stream == 1) dag.has_dual_stream = true;
                try stage_max_dep.append(gpa, sched.max_dep);
                for (outs) |ow| prod_stage[ow] = s_idx;

                try dag.stages.append(gpa, .{
                    .name = kname,
                    .ptx_src = kptx,
                    .in_wires = in_sl,
                    .out_wires = out_sl,
                    .grid_x = grid_x,
                    .block_x = block_x,
                    .n_arg = n_arg,
                    .stream = sched.stream,
                    .is_fused_epilogue = false,
                    .is_syrk = false,
                });
            },
            else => return error.UnsupportedOpInPtx,
        }
    }

    return dag;
}

fn scheduleStage(
    in_wires: []const Wire,
    prod_stage: []const ?usize,
    prev_stages: []const DagStage,
    prev_max_deps: []const i32,
) struct { stream: u1, max_dep: i32 } {
    var max_dep: i32 = -1;
    for (in_wires) |w| {
        if (prod_stage[w]) |ps| max_dep = @max(max_dep, @as(i32, @intCast(ps)));
    }
    const n_prev = prev_stages.len;
    if (n_prev > 0 and prev_stages[n_prev - 1].stream == 0 and max_dep < @as(i32, @intCast(n_prev - 1)) and max_dep <= prev_max_deps[n_prev - 1]) {
        return .{ .stream = 1, .max_dep = max_dep };
    }
    return .{ .stream = 0, .max_dep = max_dep };
}

pub const DagRunResult = struct {
    elapsed_ms: f64,
    max_regs: u32,
    num_kernels: usize,
    num_fused_epilogues: usize,
    num_syrk: usize,
    has_dual_stream: bool,
};

/// Assembles every DAG stage (`0` spills on `target`), allocates wire VRAM buffers, captures the
/// automatic multi-stream (`s0 || s1`) CUDA Graph, replays `iters` times, and copies outputs back!
pub fn executeCompiledDag(
    comptime T: type,
    gpa: std.mem.Allocator,
    io: std.Io,
    tp: *const TypePool,
    dag: *const CompiledDag,
    host_ins: []const []const T,
    host_outs: []const []T,
    target: ptx.PtxTarget,
    warmup: u32,
    iters: u32,
) !DagRunResult {
    if (!build_options.enable_cuda) return error.CudaDisabled;
    const g = &dag.opt_graph;
    const nw = g.wires.items.len;
    const ns = dag.stages.items.len;

    // 1. Assemble all stage cubins with `ptxas -O3 -v` and enforce 0 spills!
    const mods = try gpa.alloc(cuda_run.CUmodule, ns);
    defer gpa.free(mods);
    @memset(mods, null);
    const funcs = try gpa.alloc(cuda_run.CUfunction, ns);
    defer gpa.free(funcs);
    var max_regs: u32 = 0;

    cuda_run.ensureCtx();
    defer for (mods) |m| if (m != null) {
        _ = cuda_run.cuModuleUnload(m);
    };

    for (dag.stages.items, 0..) |st, si| {
        const tag = try std.fmt.allocPrint(gpa, "dag{d}", .{si});
        defer gpa.free(tag);
        const as = try cuda_run.assemblePtx(gpa, io, st.ptx_src, target, tag);
        defer gpa.free(as.cubin);
        if (!as.zero_spills) return error.DagPtxSpill;
        max_regs = @max(max_regs, as.regs);
        cuda_run.check(cuda_run.cuModuleLoadData(&mods[si], as.cubin.ptr), "dagMod");
        var zbuf: [64]u8 = @splat(0);
        @memcpy(zbuf[0..st.name.len], st.name);
        cuda_run.check(cuda_run.cuModuleGetFunction(&funcs[si], mods[si], @ptrCast(&zbuf)), "dagFunc");
    }

    // 2. Allocate device VRAM buffers for every referenced wire (skipping zero-cost reshape aliases!).
    const d_wire = try gpa.alloc(cuda_run.CUdeviceptr, nw);
    defer gpa.free(d_wire);
    @memset(d_wire, 0);
    defer for (d_wire) |dp| if (dp != 0) {
        _ = cuda_run.cuMemFree_v2(dp);
    };

    for (g.inputs.items, 0..) |iw, i| {
        const aw = dag.wire_alias[iw];
        const nb = host_ins[i].len * @sizeOf(T);
        cuda_run.check(cuda_run.cuMemAlloc_v2(&d_wire[aw], nb), "dagInAlloc");
        cuda_run.check(cuda_run.cuMemcpyHtoD_v2(d_wire[aw], host_ins[i].ptr, nb), "dagH2D");
    }
    for (dag.stages.items) |st| {
        for (st.out_wires) |ow| {
            const aw = dag.wire_alias[ow];
            if (d_wire[aw] == 0) {
                const nb = tp.flatSlots(g.wires.items[aw]) * @sizeOf(T);
                cuda_run.check(cuda_run.cuMemAlloc_v2(&d_wire[aw], nb), "dagOutAlloc");
            }
        }
    }

    // 3. Prepare stable per-stage parameter pointer arrays + capture automatic dual-stream CUDA Graph!
    const n_args = try gpa.alloc(u32, ns);
    defer gpa.free(n_args);
    const param_lists = try gpa.alloc([]?*anyopaque, ns);
    defer {
        for (param_lists) |pl| gpa.free(pl);
        gpa.free(param_lists);
    }
    for (dag.stages.items, 0..) |st, si| {
        n_args[si] = st.n_arg;
        const pl = try gpa.alloc(?*anyopaque, st.in_wires.len + st.out_wires.len + 1);
        for (st.in_wires, 0..) |w, i| pl[i] = @ptrCast(&d_wire[dag.wire_alias[w]]);
        for (st.out_wires, 0..) |w, j| pl[st.in_wires.len + j] = @ptrCast(&d_wire[dag.wire_alias[w]]);
        pl[st.in_wires.len + st.out_wires.len] = @ptrCast(&n_args[si]);
        param_lists[si] = pl;
    }

    var s0: cuda_run.CUstream = null;
    var s1: cuda_run.CUstream = null;
    var ev_fork: cuda_run.CUevent = null;
    var ev_join: cuda_run.CUevent = null;
    var ev_t0: cuda_run.CUevent = null;
    var ev_t1: cuda_run.CUevent = null;
    cuda_run.check(cuda_run.cuStreamCreate(&s0, 1), "s0");
    defer _ = cuda_run.cuStreamDestroy_v2(s0);
    cuda_run.check(cuda_run.cuStreamCreate(&s1, 1), "s1");
    defer _ = cuda_run.cuStreamDestroy_v2(s1);
    cuda_run.check(cuda_run.cuEventCreate(&ev_fork, 2), "ev_fork");
    defer _ = cuda_run.cuEventDestroy_v2(ev_fork);
    cuda_run.check(cuda_run.cuEventCreate(&ev_join, 2), "ev_join");
    defer _ = cuda_run.cuEventDestroy_v2(ev_join);
    cuda_run.check(cuda_run.cuEventCreate(&ev_t0, 0), "ev_t0");
    defer _ = cuda_run.cuEventDestroy_v2(ev_t0);
    cuda_run.check(cuda_run.cuEventCreate(&ev_t1, 0), "ev_t1");
    defer _ = cuda_run.cuEventDestroy_v2(ev_t1);

    cuda_run.check(cuda_run.cuStreamBeginCapture_v2(s0, 0), "beginCap");
    var s1_active = false;
    for (dag.stages.items, 0..) |st, si| {
        if (st.stream == 1) {
            cuda_run.check(cuda_run.cuStreamWaitEvent(s1, ev_fork, 0), "waitFork");
            cuda_run.check(cuda_run.cuLaunchKernel(funcs[si], st.grid_x, 1, 1, st.block_x, 1, 1, 0, s1, param_lists[si].ptr, null), "launchS1");
            cuda_run.check(cuda_run.cuEventRecord(ev_join, s1), "recJoin");
            s1_active = true;
        } else {
            if (s1_active) {
                cuda_run.check(cuda_run.cuStreamWaitEvent(s0, ev_join, 0), "waitJoin");
                s1_active = false;
            }
            // Record fork event BEFORE launching the s0 branch of a concurrent `(s0 || s1)` pair!
            if (si + 1 < ns and dag.stages.items[si + 1].stream == 1) {
                cuda_run.check(cuda_run.cuEventRecord(ev_fork, s0), "recFork");
            }
            cuda_run.check(cuda_run.cuLaunchKernel(funcs[si], st.grid_x, 1, 1, st.block_x, 1, 1, 0, s0, param_lists[si].ptr, null), "launchS0");
        }
    }
    if (s1_active) cuda_run.check(cuda_run.cuStreamWaitEvent(s0, ev_join, 0), "waitJoinEnd");

    var cu_graph: cuda_run.CUgraph = null;
    cuda_run.check(cuda_run.cuStreamEndCapture(s0, &cu_graph), "endCap");
    defer _ = cuda_run.cuGraphDestroy(cu_graph);
    var gexec: cuda_run.CUgraphExec = null;
    cuda_run.check(cuda_run.cuGraphInstantiateWithFlags(&gexec, cu_graph, 0), "instDag");
    defer _ = cuda_run.cuGraphExecDestroy(gexec);

    for (0..warmup) |_| cuda_run.check(cuda_run.cuGraphLaunch(gexec, s0), "warmDag");
    cuda_run.check(cuda_run.cuStreamSynchronize(s0), "syncWarmDag");

    cuda_run.check(cuda_run.cuEventRecord(ev_t0, s0), "t0");
    for (0..iters) |_| cuda_run.check(cuda_run.cuGraphLaunch(gexec, s0), "runDag");
    cuda_run.check(cuda_run.cuEventRecord(ev_t1, s0), "t1");
    cuda_run.check(cuda_run.cuEventSynchronize(ev_t1), "syncT1");
    var ms: f32 = 0.0;
    cuda_run.check(cuda_run.cuEventElapsedTime(&ms, ev_t0, ev_t1), "elapsedDag");

    for (g.outputs.items, 0..) |ow, j| {
        const aw = dag.wire_alias[ow];
        cuda_run.check(cuda_run.cuMemcpyDtoH_v2(host_outs[j].ptr, d_wire[aw], host_outs[j].len * @sizeOf(T)), "dagD2H");
    }

    return .{
        .elapsed_ms = @as(f64, ms) / @as(f64, @floatFromInt(iters)),
        .max_regs = max_regs,
        .num_kernels = ns,
        .num_fused_epilogues = dag.num_fused_epilogues,
        .num_syrk = dag.num_syrk,
        .has_dual_stream = dag.has_dual_stream,
    };
}
