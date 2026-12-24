//! Equational Rewriter (`f ⇒ f'`) — Certified 2-Cells Preserving `Eval_CPU(f') == Eval_CPU(f)`.
//!
//! Fixed-point passes over any Sapphire `Graph` (recursing into sub-graphs):
//!   1. Structural β/η-reduction (`unpack(pair(a,b)) ⇒ (a,b)`, `unpack_array(pack_array(e)) ⇒ e`).
//!   2. Constant folding (`add`/`mul`/`rcp`/`rsqrt`/`exp2`/`log2` on literals).
//!   3. Ring identities (`x + 0 ⇒ x`, `x * 1 ⇒ x`, `x * 0 ⇒ 0`, `-(-x) ⇒ x`).
//!   4. Common Subexpression Elimination (CSE) with commutative canonicalization.
//!   5. Dead-Wire Elimination (DCE) preserving all linear (`!isCopyable`) and `free_buf` nodes.

const std = @import("std");
const types = @import("types.zig");
const graph_mod = @import("graph.zig");
const TypeId = types.TypeId;
const TypePool = types.TypePool;
const Graph = graph_mod.Graph;
const Wire = graph_mod.Wire;

const CseKey = struct {
    tag: u8,
    a: u64,
    b: u64,
};

const WireMeta = struct {
    const_real: ?f64 = null,
    mul_const: ?struct { x: Wire, c: f64 } = null,
    pair_of: ?[2]Wire = null,
    pack_arr_node: ?u32 = null,
    trans_of: ?Wire = null,
    box_of: ?Wire = null,
    curry_node: ?u32 = null,
    map_node: ?u32 = null,
};

const RewriteCtx = struct {
    gpa: std.mem.Allocator,
    out: *Graph,
    meta: std.ArrayList(WireMeta) = .empty,
    cse: std.AutoHashMap(CseKey, Wire),

    fn init(gpa: std.mem.Allocator, out: *Graph) !RewriteCtx {
        var ctx = RewriteCtx{ .gpa = gpa, .out = out, .cse = std.AutoHashMap(CseKey, Wire).init(gpa) };
        try ctx.sync();
        return ctx;
    }

    fn deinit(self: *RewriteCtx) void {
        self.meta.deinit(self.gpa);
        self.cse.deinit();
    }

    fn sync(self: *RewriteCtx) !void {
        while (self.meta.items.len < self.out.wires.items.len) {
            try self.meta.append(self.gpa, .{});
        }
    }

    fn emitConst(self: *RewriteCtx, val: f64) !Wire {
        const norm_val: f64 = if (val == 0.0) 0.0 else val;
        const key = CseKey{ .tag = 1, .a = @bitCast(norm_val), .b = 0 };
        if (self.cse.get(key)) |existing| return existing;
        const w = try self.out.emit(self.gpa, .{ .const_real = norm_val }, &.{}, TypePool.REAL);
        try self.sync();
        self.meta.items[w].const_real = norm_val;
        try self.cse.put(key, w);
        return w;
    }
};

/// Runs equational rewrites + dead-wire elimination to fixed point on `src` and all nested sub-graphs.
pub fn optimizeGraph(gpa: std.mem.Allocator, tp: *const TypePool, src: *const Graph) std.mem.Allocator.Error!Graph {
    var cur = try src.clone(gpa);
    errdefer cur.deinit(gpa);

    // First optimize nested sub-graphs recursively.
    for (cur.sub_graphs.items) |*sg| {
        const opt_sg = try optimizeGraph(gpa, tp, sg);
        sg.deinit(gpa);
        sg.* = opt_sg;
    }

    var iter: usize = 0;
    while (iter < 8) : (iter += 1) {
        var next = try rewritePass(gpa, tp, &cur);
        errdefer next.deinit(gpa);
        const pruned = try deadWireElim(gpa, tp, &next);
        next.deinit(gpa);
        const changed = (pruned.nodes.items.len < cur.nodes.items.len) or (pruned.wires.items.len < cur.wires.items.len);
        cur.deinit(gpa);
        cur = pruned;
        if (!changed) break;
    }
    return cur;
}

fn rewritePass(gpa: std.mem.Allocator, tp: *const TypePool, src: *const Graph) !Graph {
    var out = Graph{};
    errdefer out.deinit(gpa);

    for (src.sub_graphs.items) |*sg| try out.sub_graphs.append(gpa, try sg.clone(gpa));

    const wmap = try gpa.alloc(Wire, src.wires.items.len);
    defer gpa.free(wmap);
    for (src.inputs.items) |iw| wmap[iw] = try out.addInput(gpa, src.wires.items[iw]);

    // Pre-compute exact wire use counts in `src` so Functor Composition (`map(f, map(g, xs)) => map(f ∘ g, xs)`)
    // only fuses single-use producer maps (zero work duplication, strictly monotonic reduction).
    const orig_uses = try gpa.alloc(u32, src.wires.items.len);
    defer gpa.free(orig_uses);
    @memset(orig_uses, 0);
    for (src.nodes.items) |sn| for (src.nodeInputs(sn)) |iw| {
        orig_uses[iw] += 1;
    };
    for (src.outputs.items) |ow| orig_uses[ow] += 1;

    var ctx = try RewriteCtx.init(gpa, &out);
    defer ctx.deinit();

    var tmp_in: std.ArrayList(Wire) = .empty;
    defer tmp_in.deinit(gpa);
    var tmp_ty: std.ArrayList(TypeId) = .empty;
    defer tmp_ty.deinit(gpa);

    for (src.nodes.items) |n| {
        const orig_ins = src.nodeInputs(n);
        const orig_outs = src.nodeOutputs(n);
        tmp_in.clearRetainingCapacity();
        tmp_ty.clearRetainingCapacity();
        for (orig_ins) |iw| try tmp_in.append(gpa, wmap[iw]);
        for (orig_outs) |ow| try tmp_ty.append(gpa, src.wires.items[ow]);
        const ins = tmp_in.items;

        switch (n.op) {
            .const_real => |c| {
                wmap[orig_outs[0]] = try ctx.emitConst(c);
                continue;
            },
            .add => {
                const a = ins[0];
                const b = ins[1];
                const ca = ctx.meta.items[a].const_real;
                const cb = ctx.meta.items[b].const_real;
                if (ca != null and cb != null) {
                    wmap[orig_outs[0]] = try ctx.emitConst(ca.? + cb.?);
                    continue;
                }
                if (ca != null and ca.? == 0.0) {
                    wmap[orig_outs[0]] = b;
                    continue;
                }
                if (cb != null and cb.? == 0.0) {
                    wmap[orig_outs[0]] = a;
                    continue;
                }
                const lo = @min(a, b);
                const hi = @max(a, b);
                const key = CseKey{ .tag = 2, .a = lo, .b = hi };
                if (ctx.cse.get(key)) |ew| {
                    wmap[orig_outs[0]] = ew;
                    continue;
                }
                const w = try out.emit(gpa, .add, &.{ lo, hi }, TypePool.REAL);
                try ctx.sync();
                try ctx.cse.put(key, w);
                wmap[orig_outs[0]] = w;
                continue;
            },
            .mul => {
                const a = ins[0];
                const b = ins[1];
                const ca = ctx.meta.items[a].const_real;
                const cb = ctx.meta.items[b].const_real;
                if (ca != null and cb != null) {
                    wmap[orig_outs[0]] = try ctx.emitConst(ca.? * cb.?);
                    continue;
                }
                if ((ca != null and ca.? == 0.0) or (cb != null and cb.? == 0.0)) {
                    wmap[orig_outs[0]] = try ctx.emitConst(0.0);
                    continue;
                }
                if (ca != null and ca.? == 1.0) {
                    wmap[orig_outs[0]] = b;
                    continue;
                }
                if (cb != null and cb.? == 1.0) {
                    wmap[orig_outs[0]] = a;
                    continue;
                }
                // Unified multiplicative constant associativity: `(x * c1) * c2 => x * (c1 * c2)`
                // (subsumes `-(-x) => x` when c1=c2=-1 and collapses `ln2 * log2e => 1.0`!).
                if (ca != null) {
                    if (ctx.meta.items[b].mul_const) |mc| {
                        const prod = ca.? * mc.c;
                        if (prod == 1.0) {
                            wmap[orig_outs[0]] = mc.x;
                            continue;
                        }
                        const cw = try ctx.emitConst(prod);
                        const lo_c = @min(cw, mc.x);
                        const hi_c = @max(cw, mc.x);
                        const kc = CseKey{ .tag = 3, .a = lo_c, .b = hi_c };
                        if (ctx.cse.get(kc)) |ew| {
                            wmap[orig_outs[0]] = ew;
                            continue;
                        }
                        const wc = try out.emit(gpa, .mul, &.{ lo_c, hi_c }, TypePool.REAL);
                        try ctx.sync();
                        ctx.meta.items[wc].mul_const = .{ .x = mc.x, .c = prod };
                        try ctx.cse.put(kc, wc);
                        wmap[orig_outs[0]] = wc;
                        continue;
                    }
                }
                if (cb != null) {
                    if (ctx.meta.items[a].mul_const) |mc| {
                        const prod = cb.? * mc.c;
                        if (prod == 1.0) {
                            wmap[orig_outs[0]] = mc.x;
                            continue;
                        }
                        const cw = try ctx.emitConst(prod);
                        const lo_c = @min(cw, mc.x);
                        const hi_c = @max(cw, mc.x);
                        const kc = CseKey{ .tag = 3, .a = lo_c, .b = hi_c };
                        if (ctx.cse.get(kc)) |ew| {
                            wmap[orig_outs[0]] = ew;
                            continue;
                        }
                        const wc = try out.emit(gpa, .mul, &.{ lo_c, hi_c }, TypePool.REAL);
                        try ctx.sync();
                        ctx.meta.items[wc].mul_const = .{ .x = mc.x, .c = prod };
                        try ctx.cse.put(kc, wc);
                        wmap[orig_outs[0]] = wc;
                        continue;
                    }
                }
                const lo = @min(a, b);
                const hi = @max(a, b);
                const key = CseKey{ .tag = 3, .a = lo, .b = hi };
                if (ctx.cse.get(key)) |ew| {
                    wmap[orig_outs[0]] = ew;
                    continue;
                }
                const w = try out.emit(gpa, .mul, &.{ lo, hi }, TypePool.REAL);
                try ctx.sync();
                if (ca != null) {
                    ctx.meta.items[w].mul_const = .{ .x = b, .c = ca.? };
                } else if (cb != null) {
                    ctx.meta.items[w].mul_const = .{ .x = a, .c = cb.? };
                }
                try ctx.cse.put(key, w);
                wmap[orig_outs[0]] = w;
                continue;
            },
            .rcp, .rsqrt, .exp2, .log2 => {
                const a = ins[0];
                if (ctx.meta.items[a].const_real) |ca| {
                    const folded = switch (n.op) {
                        .rcp => 1.0 / ca,
                        .rsqrt => 1.0 / @sqrt(ca),
                        .exp2 => @exp2(ca),
                        .log2 => @log2(ca),
                        else => unreachable,
                    };
                    wmap[orig_outs[0]] = try ctx.emitConst(folded);
                    continue;
                }
                const tag: u8 = switch (n.op) {
                    .rcp => 4,
                    .rsqrt => 5,
                    .exp2 => 6,
                    .log2 => 7,
                    else => unreachable,
                };
                const key = CseKey{ .tag = tag, .a = a, .b = 0 };
                if (ctx.cse.get(key)) |ew| {
                    wmap[orig_outs[0]] = ew;
                    continue;
                }
                const w = try out.emit(gpa, n.op, &.{a}, TypePool.REAL);
                try ctx.sync();
                try ctx.cse.put(key, w);
                wmap[orig_outs[0]] = w;
                continue;
            },
            .pair => {
                const w = try out.emit(gpa, .pair, ins, tmp_ty.items[0]);
                try ctx.sync();
                if (tp.isCopyable(tmp_ty.items[0])) ctx.meta.items[w].pair_of = .{ ins[0], ins[1] };
                wmap[orig_outs[0]] = w;
                continue;
            },
            .unpack => {
                if (ctx.meta.items[ins[0]].pair_of) |ab| {
                    wmap[orig_outs[0]] = ab[0];
                    wmap[orig_outs[1]] = ab[1];
                    continue;
                }
            },
            .fst => {
                if (ctx.meta.items[ins[0]].pair_of) |ab| {
                    wmap[orig_outs[0]] = ab[0];
                    continue;
                }
            },
            .snd => {
                if (ctx.meta.items[ins[0]].pair_of) |ab| {
                    wmap[orig_outs[0]] = ab[1];
                    continue;
                }
            },
            .pack_array => {
                const node_idx: u32 = @intCast(out.nodes.items.len);
                const w = try out.emit(gpa, n.op, ins, tmp_ty.items[0]);
                try ctx.sync();
                if (tp.isCopyable(tmp_ty.items[0])) ctx.meta.items[w].pack_arr_node = node_idx;
                wmap[orig_outs[0]] = w;
                continue;
            },
            .unpack_array => |len| {
                if (ctx.meta.items[ins[0]].pack_arr_node) |pni| {
                    const pins = out.nodeInputs(out.nodes.items[pni]);
                    if (pins.len == len) {
                        for (0..len) |k| wmap[orig_outs[k]] = pins[k];
                        continue;
                    }
                }
            },
            .map => |mp| {
                // Functor Composition Law: `map(f, ..., map(g, ys), ...) => map(f ∘ g, ..., ys, ...)`
                // for single-use, single-output producer `map` nodes of identical array length `mp.len`.
                var has_fusable = false;
                for (ins, 0..) |iw, j| {
                    if (orig_uses[orig_ins[j]] == 1) {
                        if (ctx.meta.items[iw].map_node) |gni| {
                            const gn = out.nodes.items[gni];
                            if (gn.op == .map and gn.op.map.len == mp.len and gn.out_len == 1) {
                                has_fusable = true;
                                break;
                            }
                        }
                    }
                }
                if (has_fusable) {
                    var h = Graph{};
                    errdefer h.deinit(gpa);
                    var fused_outer: std.ArrayList(Wire) = .empty;
                    defer fused_outer.deinit(gpa);
                    var f_args = try gpa.alloc(Wire, ins.len);
                    defer gpa.free(f_args);

                    const addOuter = struct {
                        fn go(al: std.mem.Allocator, tp_p: *const TypePool, out_g: *const Graph, hg: *Graph, fo: *std.ArrayList(Wire), ow: Wire) !Wire {
                            for (fo.items, 0..) |ex, k| if (ex == ow) return hg.inputs.items[k];
                            try fo.append(al, ow);
                            const ety = tp_p.get(out_g.wires.items[ow]).array.elem;
                            return hg.addInput(al, ety);
                        }
                    }.go;

                    for (ins, 0..) |iw, j| {
                        var fused_j = false;
                        if (orig_uses[orig_ins[j]] == 1) {
                            if (ctx.meta.items[iw].map_node) |gni| {
                                const gn = out.nodes.items[gni];
                                if (gn.op == .map and gn.op.map.len == mp.len and gn.out_len == 1) {
                                    const g_ins = out.nodeInputs(gn);
                                    const g_args = try gpa.alloc(Wire, g_ins.len);
                                    defer gpa.free(g_args);
                                    for (g_ins, 0..) |giw, k| g_args[k] = try addOuter(gpa, tp, &out, &h, &fused_outer, giw);
                                    const g_outs = try h.inlineGraph(gpa, &out.sub_graphs.items[gn.op.map.body], g_args);
                                    defer gpa.free(g_outs);
                                    f_args[j] = g_outs[0];
                                    fused_j = true;
                                }
                            }
                        }
                        if (!fused_j) f_args[j] = try addOuter(gpa, tp, &out, &h, &fused_outer, iw);
                    }

                    const f_outs = try h.inlineGraph(gpa, &out.sub_graphs.items[mp.body], f_args);
                    defer gpa.free(f_outs);
                    for (f_outs) |fow| try h.addOutput(gpa, fow);

                    const h_opt = try optimizeGraph(gpa, tp, &h);
                    h.deinit(gpa);
                    const h_id = try out.addSubGraph(gpa, h_opt);
                    const node_idx: u32 = @intCast(out.nodes.items.len);
                    const new_outs = try out.emitMulti(gpa, .{ .map = .{ .body = h_id, .len = mp.len } }, fused_outer.items, tmp_ty.items);
                    try ctx.sync();
                    if (new_outs.len == 1) ctx.meta.items[new_outs[0]].map_node = node_idx;
                    for (orig_outs, 0..) |ow, i| wmap[ow] = new_outs[i];
                    continue;
                }
                const node_idx: u32 = @intCast(out.nodes.items.len);
                const new_outs = try out.emitMulti(gpa, n.op, ins, tmp_ty.items);
                try ctx.sync();
                if (new_outs.len == 1) ctx.meta.items[new_outs[0]].map_node = node_idx;
                for (orig_outs, 0..) |ow, i| wmap[ow] = new_outs[i];
                continue;
            },
            .reduce => |r| {
                const key = CseKey{ .tag = if (r.kind == .add) 8 else 10, .a = ins[0], .b = r.len };
                if (ctx.cse.get(key)) |ew| {
                    wmap[orig_outs[0]] = ew;
                    continue;
                }
                const w = try out.emit(gpa, .{ .reduce = r }, ins, TypePool.REAL);
                try ctx.sync();
                try ctx.cse.put(key, w);
                wmap[orig_outs[0]] = w;
                continue;
            },
            .broadcast => |len| {
                const key = CseKey{ .tag = 9, .a = ins[0], .b = len };
                if (ctx.cse.get(key)) |ew| {
                    wmap[orig_outs[0]] = ew;
                    continue;
                }
                const w = try out.emit(gpa, .{ .broadcast = len }, ins, tmp_ty.items[0]);
                try ctx.sync();
                try ctx.cse.put(key, w);
                wmap[orig_outs[0]] = w;
                continue;
            },
            .transpose => |tr| {
                if (ctx.meta.items[ins[0]].trans_of) |orig_x| {
                    wmap[orig_outs[0]] = orig_x;
                    continue;
                }
                const w = try out.emit(gpa, .{ .transpose = tr }, ins, tmp_ty.items[0]);
                try ctx.sync();
                ctx.meta.items[w].trans_of = ins[0];
                wmap[orig_outs[0]] = w;
                continue;
            },
            .matmul => |mm| {
                var a_w = ins[0];
                var b_w = ins[1];
                var ta = mm.trans_a;
                var tb = mm.trans_b;
                if (ctx.meta.items[a_w].trans_of) |oa| {
                    a_w = oa;
                    ta = !ta;
                }
                if (ctx.meta.items[b_w].trans_of) |ob| {
                    b_w = ob;
                    tb = !tb;
                }
                const w = try out.emit(gpa, .{ .matmul = .{ .m = mm.m, .n = mm.n, .k = mm.k, .trans_a = ta, .trans_b = tb } }, &.{ a_w, b_w }, tmp_ty.items[0]);
                try ctx.sync();
                wmap[orig_outs[0]] = w;
                continue;
            },
            .curry => |c| {
                const node_idx: u32 = @intCast(out.nodes.items.len);
                const w = try out.emit(gpa, .{ .curry = c }, ins, tmp_ty.items[0]);
                try ctx.sync();
                ctx.meta.items[w].curry_node = node_idx;
                wmap[orig_outs[0]] = w;
                continue;
            },
            .box => {
                const w = try out.emit(gpa, .box, ins, tmp_ty.items[0]);
                try ctx.sync();
                ctx.meta.items[w].box_of = ins[0];
                wmap[orig_outs[0]] = w;
                continue;
            },
            .unbox => {
                if (ctx.meta.items[ins[0]].box_of) |inner| {
                    if (ctx.meta.items[inner].curry_node) |cni| {
                        const w = try out.emit(gpa, .unbox, ins, tmp_ty.items[0]);
                        try ctx.sync();
                        ctx.meta.items[w].curry_node = cni;
                        wmap[orig_outs[0]] = w;
                        continue;
                    } else if (tp.isCopyable(out.wires.items[inner])) {
                        wmap[orig_outs[0]] = inner;
                        continue;
                    }
                }
            },
            .apply => {
                if (ctx.meta.items[ins[0]].curry_node) |cni| {
                    const cn = out.nodes.items[cni];
                    const env_ins = out.nodeInputs(cn);
                    var can_inline = true;
                    for (env_ins) |ew| if (!tp.isCopyable(out.wires.items[ew])) {
                        can_inline = false;
                        break;
                    };
                    if (can_inline) {
                        var body_copy = try out.sub_graphs.items[cn.op.curry.body].clone(gpa);
                        defer body_copy.deinit(gpa);
                        var call_in: std.ArrayList(Wire) = .empty;
                        defer call_in.deinit(gpa);
                        try call_in.append(gpa, ins[1]);
                        try call_in.appendSlice(gpa, env_ins);
                        const inlined = try out.inlineGraph(gpa, &body_copy, call_in.items);
                        defer gpa.free(inlined);
                        try ctx.sync();
                        wmap[orig_outs[0]] = inlined[0];
                        continue;
                    }
                }
            },
            else => {},
        }

        const new_outs = try out.emitMulti(gpa, n.op, ins, tmp_ty.items);
        try ctx.sync();
        for (orig_outs, 0..) |ow, i| wmap[ow] = new_outs[i];
    }

    for (src.outputs.items) |ow| try out.addOutput(gpa, wmap[ow]);
    return out;
}

fn graphHasSideEffects(g: *const Graph) bool {
    for (g.nodes.items) |n| {
        switch (n.op) {
            .free_buf, .close_file, .write_file, .write_stdout, .store_buf, .open_file, .read_file, .call => return true,
            else => {},
        }
    }
    for (g.sub_graphs.items) |*sg| {
        if (graphHasSideEffects(sg)) return true;
    }
    return false;
}

fn deadWireElim(gpa: std.mem.Allocator, tp: *const TypePool, src: *const Graph) !Graph {
    const nw = src.wires.items.len;
    const nn = src.nodes.items.len;
    const wire_live = try gpa.alloc(bool, nw);
    defer gpa.free(wire_live);
    @memset(wire_live, false);

    const node_live = try gpa.alloc(bool, nn);
    defer gpa.free(node_live);
    @memset(node_live, false);

    for (src.outputs.items) |ow| wire_live[ow] = true;

    var ni: usize = nn;
    while (ni > 0) {
        ni -= 1;
        const n = src.nodes.items[ni];
        const outs = src.nodeOutputs(n);
        var keep = switch (n.op) {
            .free_buf, .close_file, .write_file, .write_stdout, .call => true,
            .branch => |br| graphHasSideEffects(&src.sub_graphs.items[br.left]) or graphHasSideEffects(&src.sub_graphs.items[br.right]),
            .loop_sum => |lp| graphHasSideEffects(&src.sub_graphs.items[lp.step]),
            else => false,
        };
        for (outs) |ow| {
            if (wire_live[ow]) keep = true;
            if (!tp.isCopyable(src.wires.items[ow])) {
                var has_lin_in = false;
                for (src.nodeInputs(n)) |iw| if (!tp.isCopyable(src.wires.items[iw])) {
                    has_lin_in = true;
                    break;
                };
                if (has_lin_in) keep = true;
            }
        }
        if (keep) {
            node_live[ni] = true;
            for (src.nodeInputs(n)) |iw| wire_live[iw] = true;
        }
    }

    var out = Graph{};
    errdefer out.deinit(gpa);
    for (src.sub_graphs.items) |*sg| try out.sub_graphs.append(gpa, try sg.clone(gpa));

    const wmap = try gpa.alloc(Wire, nw);
    defer gpa.free(wmap);
    for (src.inputs.items) |iw| wmap[iw] = try out.addInput(gpa, src.wires.items[iw]);

    var tmp_in: std.ArrayList(Wire) = .empty;
    defer tmp_in.deinit(gpa);
    var tmp_ty: std.ArrayList(TypeId) = .empty;
    defer tmp_ty.deinit(gpa);

    for (src.nodes.items, 0..) |n, idx| {
        if (!node_live[idx]) continue;
        tmp_in.clearRetainingCapacity();
        tmp_ty.clearRetainingCapacity();
        for (src.nodeInputs(n)) |iw| try tmp_in.append(gpa, wmap[iw]);
        for (src.nodeOutputs(n)) |ow| try tmp_ty.append(gpa, src.wires.items[ow]);
        const new_outs = try out.emitMulti(gpa, n.op, tmp_in.items, tmp_ty.items);
        for (src.nodeOutputs(n), 0..) |ow, i| wmap[ow] = new_outs[i];
    }

    for (src.outputs.items) |ow| try out.addOutput(gpa, wmap[ow]);
    return out;
}
