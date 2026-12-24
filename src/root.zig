//! Sapphire — Irreducible Categorical Programming Language (`D ↪ C ⇄ L`).
//!
//! Milestone 0: Irreducible Type Universe, Linear Circuit Graph IR, Static Memory Planner,
//! Exact CPU Reference Functor (`Eval_CPU`), and QHN Oracle Witnesses (`Q-GLU`, `1D Cayley`, `Tr_⊕`).

const std = @import("std");
pub const build_options = @import("build_options");
pub const types = @import("types.zig");
pub const graph = @import("graph.zig");
pub const eval = @import("eval.zig");
pub const diff = @import("diff.zig");
pub const rewrite = @import("rewrite.zig");
pub const ptx = @import("ptx.zig");
pub const parser = @import("parser.zig");
pub const cuda_run = if (build_options.enable_cuda) @import("cuda_run.zig") else struct {};
const qhn_core_sph = @embedFile("qhn_core_sph");

pub const TypeId = types.TypeId;
pub const TypePool = types.TypePool;
pub const Graph = graph.Graph;
pub const Wire = graph.Wire;
pub const Store = eval.Store;

// =============================================================================
// Derived Pure-Irreducible Algebraic Macros (Built ONLY from const/add/mul/rcp/rsqrt)
// =============================================================================

fn emitNeg(g: *Graph, gpa: std.mem.Allocator, x: Wire) !Wire {
    const m1 = try g.emit(gpa, .{ .const_real = -1.0 }, &.{}, TypePool.REAL);
    return g.emit(gpa, .mul, &.{ m1, x }, TypePool.REAL);
}

fn emitSub(g: *Graph, gpa: std.mem.Allocator, a: Wire, b: Wire) !Wire {
    const nb = try emitNeg(g, gpa, b);
    return g.emit(gpa, .add, &.{ a, nb }, TypePool.REAL);
}

/// Hamilton quaternion product `a *_H b` constructed strictly from `add` & `mul` (zero `qmul` chip).
fn emitQMul(g: *Graph, gpa: std.mem.Allocator, a: [4]Wire, b: [4]Wire) ![4]Wire {
    const ar_br = try g.emit(gpa, .mul, &.{ a[0], b[0] }, TypePool.REAL);
    const ax_bx = try g.emit(gpa, .mul, &.{ a[1], b[1] }, TypePool.REAL);
    const ay_by = try g.emit(gpa, .mul, &.{ a[2], b[2] }, TypePool.REAL);
    const az_bz = try g.emit(gpa, .mul, &.{ a[3], b[3] }, TypePool.REAL);
    const r0 = try emitSub(g, gpa, ar_br, ax_bx);
    const r1 = try emitSub(g, gpa, r0, ay_by);
    const rr = try emitSub(g, gpa, r1, az_bz);

    const ar_bx = try g.emit(gpa, .mul, &.{ a[0], b[1] }, TypePool.REAL);
    const ax_br = try g.emit(gpa, .mul, &.{ a[1], b[0] }, TypePool.REAL);
    const ay_bz = try g.emit(gpa, .mul, &.{ a[2], b[3] }, TypePool.REAL);
    const az_by = try g.emit(gpa, .mul, &.{ a[3], b[2] }, TypePool.REAL);
    const x0 = try g.emit(gpa, .add, &.{ ar_bx, ax_br }, TypePool.REAL);
    const x1 = try g.emit(gpa, .add, &.{ x0, ay_bz }, TypePool.REAL);
    const rx = try emitSub(g, gpa, x1, az_by);

    const ar_by = try g.emit(gpa, .mul, &.{ a[0], b[2] }, TypePool.REAL);
    const ax_bz = try g.emit(gpa, .mul, &.{ a[1], b[3] }, TypePool.REAL);
    const ay_br = try g.emit(gpa, .mul, &.{ a[2], b[0] }, TypePool.REAL);
    const az_bx = try g.emit(gpa, .mul, &.{ a[3], b[1] }, TypePool.REAL);
    const y0 = try emitSub(g, gpa, ar_by, ax_bz);
    const y1 = try g.emit(gpa, .add, &.{ y0, ay_br }, TypePool.REAL);
    const ry = try g.emit(gpa, .add, &.{ y1, az_bx }, TypePool.REAL);

    const ar_bz = try g.emit(gpa, .mul, &.{ a[0], b[3] }, TypePool.REAL);
    const ax_by = try g.emit(gpa, .mul, &.{ a[1], b[2] }, TypePool.REAL);
    const ay_bx = try g.emit(gpa, .mul, &.{ a[2], b[1] }, TypePool.REAL);
    const az_br = try g.emit(gpa, .mul, &.{ a[3], b[0] }, TypePool.REAL);
    const z0 = try g.emit(gpa, .add, &.{ ar_bz, ax_by }, TypePool.REAL);
    const z1 = try emitSub(g, gpa, z0, ay_bx);
    const rz = try g.emit(gpa, .add, &.{ z1, az_br }, TypePool.REAL);

    return .{ rr, rx, ry, rz };
}

/// Builds QHN's canonical `0D` Klein-ball Q-GLU `(u: R^4, z: R^4) -> h: R^4` purely from irreducible chips.
pub fn buildQhnQGlu(gpa: std.mem.Allocator, tp: *TypePool) !Graph {
    const q_ty = try tp.quatType(gpa);
    var g = Graph{};
    errdefer g.deinit(gpa);

    const u_w = try g.addInput(gpa, q_ty);
    const z_w = try g.addInput(gpa, q_ty);
    const u_s = try g.emitMulti(gpa, .{ .unpack_array = 4 }, &.{u_w}, &.{ TypePool.REAL, TypePool.REAL, TypePool.REAL, TypePool.REAL });
    const u = [4]Wire{ u_s[0], u_s[1], u_s[2], u_s[3] };
    const z_s = try g.emitMulti(gpa, .{ .unpack_array = 4 }, &.{z_w}, &.{ TypePool.REAL, TypePool.REAL, TypePool.REAL, TypePool.REAL });
    const z = [4]Wire{ z_s[0], z_s[1], z_s[2], z_s[3] };

    const one = try g.emit(gpa, .{ .const_real = 1.0 }, &.{}, TypePool.REAL);
    const qtr = try g.emit(gpa, .{ .const_real = 0.25 }, &.{}, TypePool.REAL);
    const zr2 = try g.emit(gpa, .mul, &.{ z[0], z[0] }, TypePool.REAL);
    const zx2 = try g.emit(gpa, .mul, &.{ z[1], z[1] }, TypePool.REAL);
    const zy2 = try g.emit(gpa, .mul, &.{ z[2], z[2] }, TypePool.REAL);
    const zz2 = try g.emit(gpa, .mul, &.{ z[3], z[3] }, TypePool.REAL);
    const n0 = try g.emit(gpa, .add, &.{ one, zr2 }, TypePool.REAL);
    const n1 = try g.emit(gpa, .add, &.{ n0, zx2 }, TypePool.REAL);
    const n2 = try g.emit(gpa, .add, &.{ n1, zy2 }, TypePool.REAL);
    const n3 = try g.emit(gpa, .add, &.{ n2, zz2 }, TypePool.REAL);
    const r = try g.emit(gpa, .rsqrt, &.{n3}, TypePool.REAL);
    const zr_r = try g.emit(gpa, .mul, &.{ z[0], r }, TypePool.REAL);
    const op = try g.emit(gpa, .add, &.{ one, zr_r }, TypePool.REAL);
    const s = try g.emit(gpa, .mul, &.{ qtr, op }, TypePool.REAL);

    var psi: [4]Wire = undefined;
    for (0..4) |k| psi[k] = try g.emit(gpa, .mul, &.{ z[k], s }, TypePool.REAL);
    const h = try emitQMul(&g, gpa, u, psi);
    const h_out = try g.emit(gpa, .{ .pack_array = 4 }, &h, q_ty);
    try g.addOutput(gpa, h_out);
    return g;
}

/// Builds QHN's canonical `1D` Quaternion Cayley recurrence over `steps` via `Scan` (`Tr_⊗`).
/// Step input is `R^8 = [u_r, u_x, u_y, u_z, g, w_x, w_y, w_z]`, state is `h: R^4`.
pub fn buildQhnCayley1dScan(gpa: std.mem.Allocator, tp: *TypePool, steps: u32) !Graph {
    const q_ty = try tp.quatType(gpa);
    const x_ty = try tp.array(gpa, TypePool.REAL, 8);
    const xs_ty = try tp.array(gpa, x_ty, steps);
    const ys_ty = try tp.array(gpa, q_ty, steps);

    var step = Graph{};
    errdefer step.deinit(gpa);
    const h_in = try step.addInput(gpa, q_ty);
    const x_in = try step.addInput(gpa, x_ty);
    const hs = try step.emitMulti(gpa, .{ .unpack_array = 4 }, &.{h_in}, &.{ TypePool.REAL, TypePool.REAL, TypePool.REAL, TypePool.REAL });
    const h_q = [4]Wire{ hs[0], hs[1], hs[2], hs[3] };
    const xs = try step.emitMulti(gpa, .{ .unpack_array = 8 }, &.{x_in}, &.{
        TypePool.REAL, TypePool.REAL, TypePool.REAL, TypePool.REAL,
        TypePool.REAL, TypePool.REAL, TypePool.REAL, TypePool.REAL,
    });
    const u_q = [4]Wire{ xs[0], xs[1], xs[2], xs[3] };
    const gv = xs[4];
    const wx = xs[5];
    const wy = xs[6];
    const wz = xs[7];

    const one = try step.emit(gpa, .{ .const_real = 1.0 }, &.{}, TypePool.REAL);
    const two = try step.emit(gpa, .{ .const_real = 2.0 }, &.{}, TypePool.REAL);
    const neg2 = try step.emit(gpa, .{ .const_real = -2.0 }, &.{}, TypePool.REAL);
    const r = try step.emit(gpa, .mul, &.{ gv, gv }, TypePool.REAL);
    const p = try step.emit(gpa, .add, &.{ one, r }, TypePool.REAL);
    const p2 = try step.emit(gpa, .mul, &.{ p, p }, TypePool.REAL);
    const wx2 = try step.emit(gpa, .mul, &.{ wx, wx }, TypePool.REAL);
    const wy2 = try step.emit(gpa, .mul, &.{ wy, wy }, TypePool.REAL);
    const wz2 = try step.emit(gpa, .mul, &.{ wz, wz }, TypePool.REAL);
    const d0 = try step.emit(gpa, .add, &.{ p2, wx2 }, TypePool.REAL);
    const d1 = try step.emit(gpa, .add, &.{ d0, wy2 }, TypePool.REAL);
    const den = try step.emit(gpa, .add, &.{ d1, wz2 }, TypePool.REAL);
    const inv = try step.emit(gpa, .rcp, &.{den}, TypePool.REAL);

    const two_p = try step.emit(gpa, .mul, &.{ two, p }, TypePool.REAL);
    const opm_r = try step.emit(gpa, .mul, &.{ two_p, inv }, TypePool.REAL);
    const mu_r = try emitSub(&step, gpa, opm_r, one);
    const n2i = try step.emit(gpa, .mul, &.{ neg2, inv }, TypePool.REAL);
    const mu_x = try step.emit(gpa, .mul, &.{ wx, n2i }, TypePool.REAL);
    const mu_y = try step.emit(gpa, .mul, &.{ wy, n2i }, TypePool.REAL);
    const mu_z = try step.emit(gpa, .mul, &.{ wz, n2i }, TypePool.REAL);

    const mu_q = [4]Wire{ mu_r, mu_x, mu_y, mu_z };
    const gm_q = [4]Wire{
        try step.emit(gpa, .mul, &.{ r, opm_r }, TypePool.REAL),
        try step.emit(gpa, .mul, &.{ r, mu_x }, TypePool.REAL),
        try step.emit(gpa, .mul, &.{ r, mu_y }, TypePool.REAL),
        try step.emit(gpa, .mul, &.{ r, mu_z }, TypePool.REAL),
    };
    const mh = try emitQMul(&step, gpa, mu_q, h_q);
    const gu = try emitQMul(&step, gpa, gm_q, u_q);
    var hn: [4]Wire = undefined;
    for (0..4) |k| hn[k] = try step.emit(gpa, .add, &.{ mh[k], gu[k] }, TypePool.REAL);
    const h_next = try step.emit(gpa, .{ .pack_array = 4 }, &hn, q_ty);
    try step.addOutput(gpa, h_next);
    try step.addOutput(gpa, h_next);

    var g = Graph{};
    errdefer g.deinit(gpa);
    const sg_id = try g.addSubGraph(gpa, step);
    const h0_w = try g.addInput(gpa, q_ty);
    const xs_w = try g.addInput(gpa, xs_ty);
    const scan_out = try g.emitMulti(gpa, .{ .scan = .{ .step = sg_id, .steps = steps } }, &.{ h0_w, xs_w }, &.{ q_ty, ys_ty });
    try g.addOutput(gpa, scan_out[0]);
    try g.addOutput(gpa, scan_out[1]);
    return g;
}

/// Builds a Turing-complete Elgot `Tr_⊕` (`loop_sum`) general-purpose loop:
/// computes `sum_{i=0}^{N-1} i` strictly from `{const_bits, iadd, lt_bits, pair, unpack, inl, inr, branch, loop_sum}`.
pub fn buildElgotSumLoop(gpa: std.mem.Allocator, tp: *TypePool) !Graph {
    const bool_ty = try tp.boolType(gpa);
    const st_ty = try tp.tensor(gpa, TypePool.BITS, try tp.tensor(gpa, TypePool.BITS, TypePool.BITS)); // (acc, (i, N))
    const step_out_ty = try tp.sum(gpa, TypePool.BITS, st_ty); // Bits ⊕ State

    // Left branch (i < N): continue loop with inr((acc + i, (i + 1, N)))
    var left_g = Graph{};
    errdefer left_g.deinit(gpa);
    _ = try left_g.addInput(gpa, TypePool.UNIT);
    const l_st = try left_g.addInput(gpa, st_ty);
    const l_u1 = try left_g.emitMulti(gpa, .unpack, &.{l_st}, &.{ TypePool.BITS, try tp.tensor(gpa, TypePool.BITS, TypePool.BITS) });
    const l_u2 = try left_g.emitMulti(gpa, .unpack, &.{l_u1[1]}, &.{ TypePool.BITS, TypePool.BITS });
    const one = try left_g.emit(gpa, .{ .const_bits = 1 }, &.{}, TypePool.BITS);
    const acc2 = try left_g.emit(gpa, .iadd, &.{ l_u1[0], l_u2[0] }, TypePool.BITS);
    const idx_next = try left_g.emit(gpa, .iadd, &.{ l_u2[0], one }, TypePool.BITS);
    const p2 = try left_g.emit(gpa, .pair, &.{ idx_next, l_u2[1] }, try tp.tensor(gpa, TypePool.BITS, TypePool.BITS));
    const st2 = try left_g.emit(gpa, .pair, &.{ acc2, p2 }, st_ty);
    const cont = try left_g.emit(gpa, .{ .inr = TypePool.BITS }, &.{st2}, step_out_ty);
    try left_g.addOutput(gpa, cont);

    // Right branch (i >= N): exit loop with inl(acc)
    var right_g = Graph{};
    errdefer right_g.deinit(gpa);
    _ = try right_g.addInput(gpa, TypePool.UNIT);
    const r_st = try right_g.addInput(gpa, st_ty);
    const r_acc = try right_g.emit(gpa, .fst, &.{r_st}, TypePool.BITS);
    const done = try right_g.emit(gpa, .{ .inl = st_ty }, &.{r_acc}, step_out_ty);
    try right_g.addOutput(gpa, done);

    // Step graph: S -> Bits ⊕ S
    var step = Graph{};
    errdefer step.deinit(gpa);
    const l_id = try step.addSubGraph(gpa, left_g);
    const r_id = try step.addSubGraph(gpa, right_g);
    const s_in = try step.addInput(gpa, st_ty);
    const s_u1 = try step.emitMulti(gpa, .unpack, &.{s_in}, &.{ TypePool.BITS, try tp.tensor(gpa, TypePool.BITS, TypePool.BITS) });
    const s_u2 = try step.emitMulti(gpa, .unpack, &.{s_u1[1]}, &.{ TypePool.BITS, TypePool.BITS });
    const cond = try step.emit(gpa, .lt_bits, &.{ s_u2[0], s_u2[1] }, bool_ty);
    const res = try step.emit(gpa, .{ .branch = .{ .left = l_id, .right = r_id } }, &.{ cond, s_in }, step_out_ty);
    try step.addOutput(gpa, res);

    // Outer graph: N: Bits -> sum: Bits
    var g = Graph{};
    errdefer g.deinit(gpa);
    const stp_id = try g.addSubGraph(gpa, step);
    const n_in = try g.addInput(gpa, TypePool.BITS);
    const zero = try g.emit(gpa, .{ .const_bits = 0 }, &.{}, TypePool.BITS);
    const p0 = try g.emit(gpa, .pair, &.{ zero, n_in }, try tp.tensor(gpa, TypePool.BITS, TypePool.BITS));
    const s0 = try g.emit(gpa, .pair, &.{ zero, p0 }, st_ty);
    const out = try g.emit(gpa, .{ .loop_sum = .{ .step = stp_id } }, &.{s0}, TypePool.BITS);
    try g.addOutput(gpa, out);
    return g;
}

// =============================================================================
// Milestone 0 Formal Verification Suite (Theorems 1..5 + QHN Oracles)
// =============================================================================

pub fn runVerify(gpa: std.mem.Allocator, io: std.Io, verbose: bool) !void {
    var tp = try TypePool.init(gpa);
    defer tp.deinit(gpa);

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M0] Irreducible Categorical Kernel (D ↪ C ⇄ L) Verify\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // 1. Theorem 1: Linear No-Cloning & Leak-Freedom on Hardware Capabilities (L)
    {
        const stream_ty = try tp.cap(gpa, .gpu_stream);
        const pair_ss = try tp.tensor(gpa, stream_ty, stream_ty);

        var clone_bad = Graph{};
        defer clone_bad.deinit(gpa);
        const s0 = try clone_bad.addInput(gpa, stream_ty);
        const p = try clone_bad.emit(gpa, .pair, &.{ s0, s0 }, pair_ss);
        try clone_bad.addOutput(gpa, p);
        const clone_res = clone_bad.validate(gpa, &tp);
        if (clone_res != error.LinearUseViolation) return error.Theorem1CloneFailed;

        var leak_bad = Graph{};
        defer leak_bad.deinit(gpa);
        _ = try leak_bad.addInput(gpa, stream_ty);
        const zero = try leak_bad.emit(gpa, .{ .const_bits = 0 }, &.{}, TypePool.BITS);
        try leak_bad.addOutput(gpa, zero);
        const leak_res = leak_bad.validate(gpa, &tp);
        if (leak_res != error.LinearLeakViolation) return error.Theorem1LeakFailed;

        // Dropping a Cap via `fst(Bits ⊗ Cap)` must also fail with LinearLeakViolation!
        var fst_leak = Graph{};
        defer fst_leak.deinit(gpa);
        const pair_bs = try tp.tensor(gpa, TypePool.BITS, stream_ty);
        const b_in = try fst_leak.addInput(gpa, TypePool.BITS);
        const st_in = try fst_leak.addInput(gpa, stream_ty);
        const packed_bs = try fst_leak.emit(gpa, .pair, &.{ b_in, st_in }, pair_bs);
        const only_b = try fst_leak.emit(gpa, .fst, &.{packed_bs}, TypePool.BITS);
        try fst_leak.addOutput(gpa, only_b);
        if (fst_leak.validate(gpa, &tp) != error.LinearLeakViolation) return error.Theorem1FstLeakFailed;

        // Valid strictly linear pass-through via `unpack` must PASS!
        var lin_ok = Graph{};
        defer lin_ok.deinit(gpa);
        const bi2 = try lin_ok.addInput(gpa, TypePool.BITS);
        const si2 = try lin_ok.addInput(gpa, stream_ty);
        const pk2 = try lin_ok.emit(gpa, .pair, &.{ bi2, si2 }, pair_bs);
        const up2 = try lin_ok.emitMulti(gpa, .unpack, &.{pk2}, &.{ TypePool.BITS, stream_ty });
        try lin_ok.addOutput(gpa, up2[0]);
        try lin_ok.addOutput(gpa, up2[1]);
        const rep = try lin_ok.validate(gpa, &tp);
        if (rep.is_pure or rep.is_differentiable or rep.linear_wires < 2) return error.Theorem1ValidFailed;
        if (verbose) std.debug.print("  [PASS] Theorem 1 (No-Cloning & Leak-Freedom in L): clone/leak/fst-drop rejected; linear unpack OK\n", .{});
    }

    // 2. Theorems 2 & 5: Benton LNL Adjunction (`!`) & Closedness (`⊸`, `A => B = !A ⊸ B`)
    {
        const lin_f = try tp.linFn(gpa, TypePool.REAL, TypePool.REAL);
        const bang_f = try tp.bang(gpa, lin_f);
        const ord_f = try tp.fnType(gpa, TypePool.REAL, TypePool.REAL);
        if (tp.isCopyable(lin_f)) return error.Theorem5LinFnCopyable;
        if (!tp.isCopyable(bang_f)) return error.Theorem2BangNotCopyable;
        if (tp.isCopyable(ord_f)) return error.Theorem5OrdFnNeedsBang;
        const reuse_f = try tp.bang(gpa, ord_f);
        if (!tp.isCopyable(reuse_f)) return error.Theorem2ReuseFnFailed;
        if (verbose) std.debug.print("  [PASS] Theorems 2 & 5 (F ⊣ U & ⊗ ⊣ ⊸): A⊸B linear, !(A⊸B) & !(!A⊸B) copyable\n", .{});
    }

    // 3. QHN Oracle 1: `0D` Klein-Ball Q-GLU (built ONLY from const/add/mul/rsqrt) + Static Memory Plan
    {
        var qglu = try buildQhnQGlu(gpa, &tp);
        defer qglu.deinit(gpa);
        const rep = try qglu.validate(gpa, &tp);
        if (!rep.is_differentiable or !rep.is_pure) return error.QGluNotInD;

        var store = Store{};
        defer store.deinit(gpa);
        const u_ref = [4]f64{ 0.7, -0.3, 1.2, -0.5 };
        const z_ref = [4]f64{ -0.4, 0.8, -0.2, 0.6 };
        const u_v = try store.putRealArray(gpa, &u_ref);
        const z_v = try store.putRealArray(gpa, &z_ref);
        const outs = try eval.evalGraph(gpa, &store, &qglu, &.{ u_v, z_v });
        defer gpa.free(outs);
        var got: [4]f64 = undefined;
        try store.readRealArray(outs[0], &got);

        // Exact QHN reference (`src/kernels.zig` qglu_fwd_bf16)
        const nsq = z_ref[0] * z_ref[0] + z_ref[1] * z_ref[1] + z_ref[2] * z_ref[2] + z_ref[3] * z_ref[3];
        const s = 0.25 * (1.0 + z_ref[0] / @sqrt(1.0 + nsq));
        const p = [4]f64{ z_ref[0] * s, z_ref[1] * s, z_ref[2] * s, z_ref[3] * s };
        const exp = [4]f64{
            u_ref[0] * p[0] - u_ref[1] * p[1] - u_ref[2] * p[2] - u_ref[3] * p[3],
            u_ref[0] * p[1] + u_ref[1] * p[0] + u_ref[2] * p[3] - u_ref[3] * p[2],
            u_ref[0] * p[2] - u_ref[1] * p[3] + u_ref[2] * p[0] + u_ref[3] * p[1],
            u_ref[0] * p[3] + u_ref[1] * p[2] - u_ref[2] * p[1] + u_ref[3] * p[0],
        };
        var max_err: f64 = 0.0;
        for (0..4) |k| max_err = @max(max_err, @abs(got[k] - exp[k]));
        if (max_err > 1e-14) return error.QGluOracleMismatch;
        if (verbose) std.debug.print("  [PASS] QHN Q-GLU Oracle (in D): max_err={e:.2} | slots={d}->{d} peak ({d} in-place reuses)\n", .{ max_err, rep.total_slots, rep.peak_slots, rep.inplace_reuses });
    }

    // 4. QHN Oracle 2: `1D` Quaternion Cayley Recurrence (`Scan` / `Tr_⊗`) + Exact SU(2) Unitarity
    {
        const T: u32 = 32;
        var scan_g = try buildQhnCayley1dScan(gpa, &tp, T);
        defer scan_g.deinit(gpa);
        const rep = try scan_g.validate(gpa, &tp);
        if (!rep.is_differentiable or !rep.is_pure) return error.CayleyNotInD;

        var store = Store{};
        defer store.deinit(gpa);
        const h0 = [4]f64{ 0.6, -0.4, 0.5, 0.47958315233127197 }; // |h0| == 1
        const h0_v = try store.putRealArray(gpa, &h0);

        // Case A: General dissipative + driven sequence vs exact QHN recurrence
        const x_ids = try gpa.alloc(eval.ValId, T);
        defer gpa.free(x_ids);
        var ref_h = h0;
        for (0..T) |t| {
            const tf: f64 = @floatFromInt(t + 1);
            const row = [8]f64{
                @sin(tf * 0.31),        @cos(tf * 0.47),       @sin(tf * 0.73),        @cos(tf * 0.19),
                0.35 * @sin(tf * 0.53), 0.7 * @cos(tf * 0.29), -0.6 * @sin(tf * 0.41), 0.5 * @cos(tf * 0.67),
            };
            x_ids[t] = try store.putRealArray(gpa, &row);
            const r = row[4] * row[4];
            const p = 1.0 + r;
            const inv = 1.0 / (p * p + row[5] * row[5] + row[6] * row[6] + row[7] * row[7]);
            const opm = 2.0 * p * inv;
            const mu = [4]f64{ opm - 1.0, -2.0 * inv * row[5], -2.0 * inv * row[6], -2.0 * inv * row[7] };
            const gm = [4]f64{ r * opm, r * mu[1], r * mu[2], r * mu[3] };
            const mh = [4]f64{
                mu[0] * ref_h[0] - mu[1] * ref_h[1] - mu[2] * ref_h[2] - mu[3] * ref_h[3],
                mu[0] * ref_h[1] + mu[1] * ref_h[0] + mu[2] * ref_h[3] - mu[3] * ref_h[2],
                mu[0] * ref_h[2] - mu[1] * ref_h[3] + mu[2] * ref_h[0] + mu[3] * ref_h[1],
                mu[0] * ref_h[3] + mu[1] * ref_h[2] - mu[2] * ref_h[1] + mu[3] * ref_h[0],
            };
            const gu = [4]f64{
                gm[0] * row[0] - gm[1] * row[1] - gm[2] * row[2] - gm[3] * row[3],
                gm[0] * row[1] + gm[1] * row[0] + gm[2] * row[3] - gm[3] * row[2],
                gm[0] * row[2] - gm[1] * row[3] + gm[2] * row[0] + gm[3] * row[1],
                gm[0] * row[3] + gm[1] * row[2] - gm[2] * row[1] + gm[3] * row[0],
            };
            for (0..4) |k| ref_h[k] = mh[k] + gu[k];
        }
        const xs_v = try store.put(gpa, .{ .array = try gpa.dupe(eval.ValId, x_ids) });
        const outs = try eval.evalGraph(gpa, &store, &scan_g, &.{ h0_v, xs_v });
        defer gpa.free(outs);
        var got_h: [4]f64 = undefined;
        try store.readRealArray(outs[0], &got_h);
        var max_err: f64 = 0.0;
        for (0..4) |k| max_err = @max(max_err, @abs(got_h[k] - ref_h[k]));
        if (max_err > 1e-13) return error.CayleyOracleMismatch;

        // Case B: Exact SU(2) norm preservation at g = 0 over T = 32 non-Abelian rotations
        const x0_ids = try gpa.alloc(eval.ValId, T);
        defer gpa.free(x0_ids);
        for (0..T) |t| {
            const tf: f64 = @floatFromInt(t + 1);
            const row = [8]f64{ 1.0, 2.0, 3.0, 4.0, 0.0, 0.9 * @cos(tf), -0.8 * @sin(tf * 1.3), 0.7 * @cos(tf * 0.7) };
            x0_ids[t] = try store.putRealArray(gpa, &row);
        }
        const x0_v = try store.put(gpa, .{ .array = try gpa.dupe(eval.ValId, x0_ids) });
        const outs0 = try eval.evalGraph(gpa, &store, &scan_g, &.{ h0_v, x0_v });
        defer gpa.free(outs0);
        var got_u: [4]f64 = undefined;
        try store.readRealArray(outs0[0], &got_u);
        const norm_u = @sqrt(got_u[0] * got_u[0] + got_u[1] * got_u[1] + got_u[2] * got_u[2] + got_u[3] * got_u[3]);
        const unit_err = @abs(norm_u - 1.0);
        if (unit_err > 1e-13) return error.CayleyUnitarityFailed;
        if (verbose) std.debug.print("  [PASS] QHN 1D Cayley Scan Oracle (in D, T=32): max_err={e:.2} | SU(2) |h_32|-1={e:.2}\n", .{ max_err, unit_err });
    }

    // 5. Theorems 3 & 4: Turing-Complete Elgot `Tr_⊕` Loop in C (Pure, Non-Differentiable)
    {
        var loop_g = try buildElgotSumLoop(gpa, &tp);
        defer loop_g.deinit(gpa);
        const rep = try loop_g.validate(gpa, &tp);
        if (rep.is_differentiable or !rep.is_pure) return error.ElgotClassificationFailed;

        var store = Store{};
        defer store.deinit(gpa);
        const n_v = try store.put(gpa, .{ .bits = 100 });
        const outs = try eval.evalGraph(gpa, &store, &loop_g, &.{n_v});
        defer gpa.free(outs);
        const got = store.get(outs[0]).bits;
        if (got != 4950) return error.ElgotSumMismatch;
        if (verbose) std.debug.print("  [PASS] Theorems 3 & 4 (Elgot Tr_⊕ in C, pure, non-D): sum(0..100) = {d}\n", .{got});
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M1] Reverse Derivative (R) & Forward Tangent / RTRL (T)\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M1.1. Theorem 3 Scope Enforcement: `diffGraph` rejects non-D graphs (`Tr_⊕` and `Cap`)
    {
        var loop_g = try buildElgotSumLoop(gpa, &tp);
        defer loop_g.deinit(gpa);
        if (diff.diffGraph(gpa, &tp, &loop_g) != error.NotDifferentiable) return error.M1NonDiffLoopAccepted;

        const stream_ty = try tp.cap(gpa, .gpu_stream);
        var cap_g = Graph{};
        defer cap_g.deinit(gpa);
        const s0 = try cap_g.addInput(gpa, stream_ty);
        try cap_g.addOutput(gpa, s0);
        if (diff.diffGraph(gpa, &tp, &cap_g) != error.NotDifferentiable) return error.M1CapAccepted;
        if (verbose) std.debug.print("  [PASS] M1.1 Theorem 3 Scope: diffGraph rejects Tr_⊕ & Cap with NotDifferentiable\n", .{});
    }

    // M1.2. Exact QHN Q-GLU Auto-Backward Oracle (analytical QHN qglu_bwd + central finite-diff)
    {
        var qglu = try buildQhnQGlu(gpa, &tp);
        defer qglu.deinit(gpa);
        var qglu_lens = try diff.diffGraph(gpa, &tp, &qglu);
        defer qglu_lens.deinit(gpa);
        const lrep = try qglu_lens.validate(gpa, &tp);
        if (!lrep.is_differentiable or !lrep.is_pure) return error.M1QGluLensNotInD;

        const u_ref = [4]f64{ 0.7, -0.3, 1.2, -0.5 };
        const z_ref = [4]f64{ -0.4, 0.8, -0.2, 0.6 };
        const dh_ref = [4]f64{ 0.25, -0.9, 0.45, 0.3 };

        var store = Store{};
        defer store.deinit(gpa);
        const u_v = try store.putRealArray(gpa, &u_ref);
        const z_v = try store.putRealArray(gpa, &z_ref);
        const dh_v = try store.putRealArray(gpa, &dh_ref);
        const l_outs = try eval.evalGraph(gpa, &store, &qglu_lens, &.{ u_v, z_v, dh_v });
        defer gpa.free(l_outs);
        var du_got: [4]f64 = undefined;
        var dz_got: [4]f64 = undefined;
        try store.readRealArray(l_outs[1], &du_got);
        try store.readRealArray(l_outs[2], &dz_got);

        // Exact QHN analytical `qglu_bwd_bf16` reference (`quaternion-householder-network/src/kernels.zig`)
        const nsq = z_ref[0] * z_ref[0] + z_ref[1] * z_ref[1] + z_ref[2] * z_ref[2] + z_ref[3] * z_ref[3];
        const r = 1.0 / @sqrt(1.0 + nsq);
        const s = 0.25 * (1.0 + z_ref[0] * r);
        const psi = [4]f64{ z_ref[0] * s, z_ref[1] * s, z_ref[2] * s, z_ref[3] * s };
        const cpsi = [4]f64{ psi[0], -psi[1], -psi[2], -psi[3] };
        const cu = [4]f64{ u_ref[0], -u_ref[1], -u_ref[2], -u_ref[3] };
        const du_exp = [4]f64{
            dh_ref[0] * cpsi[0] - dh_ref[1] * cpsi[1] - dh_ref[2] * cpsi[2] - dh_ref[3] * cpsi[3],
            dh_ref[0] * cpsi[1] + dh_ref[1] * cpsi[0] + dh_ref[2] * cpsi[3] - dh_ref[3] * cpsi[2],
            dh_ref[0] * cpsi[2] - dh_ref[1] * cpsi[3] + dh_ref[2] * cpsi[0] + dh_ref[3] * cpsi[1],
            dh_ref[0] * cpsi[3] + dh_ref[1] * cpsi[2] - dh_ref[2] * cpsi[1] + dh_ref[3] * cpsi[0],
        };
        const dpsi = [4]f64{
            cu[0] * dh_ref[0] - cu[1] * dh_ref[1] - cu[2] * dh_ref[2] - cu[3] * dh_ref[3],
            cu[0] * dh_ref[1] + cu[1] * dh_ref[0] + cu[2] * dh_ref[3] - cu[3] * dh_ref[2],
            cu[0] * dh_ref[2] - cu[1] * dh_ref[3] + cu[2] * dh_ref[0] + cu[3] * dh_ref[1],
            cu[0] * dh_ref[3] + cu[1] * dh_ref[2] - cu[2] * dh_ref[1] + cu[3] * dh_ref[0],
        };
        const alpha = 0.25 * (dpsi[0] * z_ref[0] + dpsi[1] * z_ref[1] + dpsi[2] * z_ref[2] + dpsi[3] * z_ref[3]) * r;
        const beta = -alpha * z_ref[0] * r * r;
        const dz_exp = [4]f64{
            s * dpsi[0] + beta * z_ref[0] + alpha,
            s * dpsi[1] + beta * z_ref[1],
            s * dpsi[2] + beta * z_ref[2],
            s * dpsi[3] + beta * z_ref[3],
        };
        var err_ana: f64 = 0.0;
        for (0..4) |k| {
            err_ana = @max(err_ana, @abs(du_got[k] - du_exp[k]));
            err_ana = @max(err_ana, @abs(dz_got[k] - dz_exp[k]));
        }
        if (err_ana > 1e-14) return error.M1QGluBwdMismatch;

        // Central finite-difference check on all 8 inputs (u, z)
        const eps: f64 = 1e-6;
        var err_fd: f64 = 0.0;
        for (0..8) |idx| {
            var up = u_ref;
            var zp = z_ref;
            var um = u_ref;
            var zm = z_ref;
            if (idx < 4) {
                up[idx] += eps;
                um[idx] -= eps;
            } else {
                zp[idx - 4] += eps;
                zm[idx - 4] -= eps;
            }
            const op = try eval.evalGraph(gpa, &store, &qglu, &.{ try store.putRealArray(gpa, &up), try store.putRealArray(gpa, &zp) });
            defer gpa.free(op);
            const om = try eval.evalGraph(gpa, &store, &qglu, &.{ try store.putRealArray(gpa, &um), try store.putRealArray(gpa, &zm) });
            defer gpa.free(om);
            var hp: [4]f64 = undefined;
            var hm: [4]f64 = undefined;
            try store.readRealArray(op[0], &hp);
            try store.readRealArray(om[0], &hm);
            var lp: f64 = 0.0;
            var lm: f64 = 0.0;
            for (0..4) |k| {
                lp += hp[k] * dh_ref[k];
                lm += hm[k] * dh_ref[k];
            }
            const fd = (lp - lm) / (2.0 * eps);
            const ag = if (idx < 4) du_got[idx] else dz_got[idx - 4];
            err_fd = @max(err_fd, @abs(ag - fd));
        }
        if (err_fd > 1e-9) return error.M1QGluFdMismatch;
        if (verbose) std.debug.print("  [PASS] M1.2 QHN Q-GLU Lens (auto-bwd): err_ana={e:.2} err_fd={e:.2} | slots={d}->{d} peak ({d} in-place)\n", .{ err_ana, err_fd, lrep.total_slots, lrep.peak_slots, lrep.inplace_reuses });
    }

    // M1.3. Functorial Chain Rule `R(g ∘ f) = R(g) ∘ R(f)` + Higher-Order RD.6 Schwarz Symmetry `R(R(qglu))`
    {
        // f(x) = rcp(1 + x*x), g(y) = exp2(log2(1 + y*y) * 0.5)  (exercises rcp, exp2, log2!)
        var f = Graph{};
        defer f.deinit(gpa);
        const fx = try f.addInput(gpa, TypePool.REAL);
        const f1 = try f.emit(gpa, .{ .const_real = 1.0 }, &.{}, TypePool.REAL);
        const fx2 = try f.emit(gpa, .mul, &.{ fx, fx }, TypePool.REAL);
        const fden = try f.emit(gpa, .add, &.{ f1, fx2 }, TypePool.REAL);
        try f.addOutput(gpa, try f.emit(gpa, .rcp, &.{fden}, TypePool.REAL));

        var g = Graph{};
        defer g.deinit(gpa);
        const gy = try g.addInput(gpa, TypePool.REAL);
        const g1 = try g.emit(gpa, .{ .const_real = 1.0 }, &.{}, TypePool.REAL);
        const gh = try g.emit(gpa, .{ .const_real = 0.5 }, &.{}, TypePool.REAL);
        const gy2 = try g.emit(gpa, .mul, &.{ gy, gy }, TypePool.REAL);
        const gp = try g.emit(gpa, .add, &.{ g1, gy2 }, TypePool.REAL);
        const gl = try g.emit(gpa, .log2, &.{gp}, TypePool.REAL);
        const gs = try g.emit(gpa, .mul, &.{ gh, gl }, TypePool.REAL);
        try g.addOutput(gpa, try g.emit(gpa, .exp2, &.{gs}, TypePool.REAL));

        var fg = try Graph.compose(gpa, &f, &g);
        defer fg.deinit(gpa);
        var r_fg = try diff.diffGraph(gpa, &tp, &fg);
        defer r_fg.deinit(gpa);
        var r_f = try diff.diffGraph(gpa, &tp, &f);
        defer r_f.deinit(gpa);
        var r_g = try diff.diffGraph(gpa, &tp, &g);
        defer r_g.deinit(gpa);

        var store = Store{};
        defer store.deinit(gpa);
        const xv = try store.put(gpa, .{ .real = 0.73 });
        const dzv = try store.put(gpa, .{ .real = -1.4 });
        const o_comp = try eval.evalGraph(gpa, &store, &r_fg, &.{ xv, dzv });
        defer gpa.free(o_comp);
        const o_f0 = try eval.evalGraph(gpa, &store, &f, &.{xv});
        defer gpa.free(o_f0);
        const o_rg = try eval.evalGraph(gpa, &store, &r_g, &.{ o_f0[0], dzv });
        defer gpa.free(o_rg);
        const o_rf = try eval.evalGraph(gpa, &store, &r_f, &.{ xv, o_rg[1] });
        defer gpa.free(o_rf);
        const chain_err = @abs(store.get(o_comp[1]).real - store.get(o_rf[1]).real);
        if (chain_err > 1e-15) return error.M1ChainRuleFailed;

        // Higher-order R(R(qglu)): check exact Schwarz symmetry ∂²L/(∂u_0 ∂z_1) == ∂²L/(∂z_1 ∂u_0)!
        var qglu = try buildQhnQGlu(gpa, &tp);
        defer qglu.deinit(gpa);
        var q_r1 = try diff.diffGraph(gpa, &tp, &qglu);
        defer q_r1.deinit(gpa);
        var q_r2 = try diff.diffGraph(gpa, &tp, &q_r1);
        defer q_r2.deinit(gpa);
        _ = try q_r2.validate(gpa, &tp);

        const u_v = try store.putRealArray(gpa, &.{ 0.7, -0.3, 1.2, -0.5 });
        const z_v = try store.putRealArray(gpa, &.{ -0.4, 0.8, -0.2, 0.6 });
        const dh_v = try store.putRealArray(gpa, &.{ 0.25, -0.9, 0.45, 0.3 });
        const z4 = try store.putRealArray(gpa, &.{ 0.0, 0.0, 0.0, 0.0 });
        const e0 = try store.putRealArray(gpa, &.{ 1.0, 0.0, 0.0, 0.0 });
        const e1 = try store.putRealArray(gpa, &.{ 0.0, 1.0, 0.0, 0.0 });

        // Pass 1: seed d(du) = e0 -> read d_z[1] = ∂(du_0)/∂z_1
        const h1 = try eval.evalGraph(gpa, &store, &q_r2, &.{ u_v, z_v, dh_v, z4, e0, z4 });
        defer gpa.free(h1);
        var h1_dz: [4]f64 = undefined;
        try store.readRealArray(h1[4], &h1_dz);

        // Pass 2: seed d(dz) = e1 -> read d_u[0] = ∂(dz_1)/∂u_0
        const h2 = try eval.evalGraph(gpa, &store, &q_r2, &.{ u_v, z_v, dh_v, z4, z4, e1 });
        defer gpa.free(h2);
        var h2_du: [4]f64 = undefined;
        try store.readRealArray(h2[3], &h2_du);

        const schwarz_err = @abs(h1_dz[1] - h2_du[0]);
        if (schwarz_err > 1e-14) return error.M1SchwarzFailed;
        if (verbose) std.debug.print("  [PASS] M1.3 Functorial Chain & RD.6 Schwarz (R∘R(Q-GLU)): chain_err={e:.2} schwarz_err={e:.2}\n", .{ chain_err, schwarz_err });
    }

    // M1.4. Exact QHN 1D Cayley Scan Auto-BPTT Oracle (T = 16, 132 gradient params vs finite diff!)
    {
        const T: u32 = 16;
        var scan_g = try buildQhnCayley1dScan(gpa, &tp, T);
        defer scan_g.deinit(gpa);
        var scan_lens = try diff.diffGraph(gpa, &tp, &scan_g);
        defer scan_lens.deinit(gpa);
        _ = try scan_lens.validate(gpa, &tp);

        const h0 = [4]f64{ 0.5, -0.3, 0.4, 0.2 };
        var xs_raw: [T][8]f64 = undefined;
        var dys_raw: [T][4]f64 = undefined;
        const dhT_raw = [4]f64{ 0.3, -0.7, 0.2, 0.5 };
        for (0..T) |t| {
            const tf: f64 = @floatFromInt(t + 1);
            xs_raw[t] = .{
                @sin(tf * 0.31),        @cos(tf * 0.47),       @sin(tf * 0.73),        @cos(tf * 0.19),
                0.35 * @sin(tf * 0.53), 0.7 * @cos(tf * 0.29), -0.6 * @sin(tf * 0.41), 0.5 * @cos(tf * 0.67),
            };
            dys_raw[t] = .{ 0.1 * @cos(tf * 0.2), -0.2 * @sin(tf * 0.3), 0.15 * @cos(tf * 0.5), -0.1 * @sin(tf * 0.7) };
        }

        var store = Store{};
        defer store.deinit(gpa);
        const h0_v = try store.putRealArray(gpa, &h0);
        const dhT_v = try store.putRealArray(gpa, &dhT_raw);
        var x_ids: [T]eval.ValId = undefined;
        var dy_ids: [T]eval.ValId = undefined;
        for (0..T) |t| {
            x_ids[t] = try store.putRealArray(gpa, &xs_raw[t]);
            dy_ids[t] = try store.putRealArray(gpa, &dys_raw[t]);
        }
        const xs_v = try store.put(gpa, .{ .array = try gpa.dupe(eval.ValId, &x_ids) });
        const dys_v = try store.put(gpa, .{ .array = try gpa.dupe(eval.ValId, &dy_ids) });

        const lo = try eval.evalGraph(gpa, &store, &scan_lens, &.{ h0_v, xs_v, dhT_v, dys_v });
        defer gpa.free(lo);
        var dh0_got: [4]f64 = undefined;
        try store.readRealArray(lo[2], &dh0_got);
        const dxs_arr = store.get(lo[3]).array;

        const eps: f64 = 1e-6;
        var max_err: f64 = 0.0;
        var dot_ag_fd: f64 = 0.0;
        var n_ag: f64 = 0.0;
        var n_fd: f64 = 0.0;

        // Check dh0 (4) + every step's dx (16 * 8 = 128) = 132 exact BPTT gradients!
        const evalLoss = struct {
            fn go(al: std.mem.Allocator, st: *Store, sg: *const Graph, h_init: [4]f64, xs_in: *const [T][8]f64, dh_end: [4]f64, dys_in: *const [T][4]f64) !f64 {
                const hv = try st.putRealArray(al, &h_init);
                var xi: [T]eval.ValId = undefined;
                for (0..T) |t| xi[t] = try st.putRealArray(al, &xs_in[t]);
                const xv = try st.put(al, .{ .array = try al.dupe(eval.ValId, &xi) });
                const oo = try eval.evalGraph(al, st, sg, &.{ hv, xv });
                defer al.free(oo);
                var hf: [4]f64 = undefined;
                try st.readRealArray(oo[0], &hf);
                var loss: f64 = 0.0;
                for (0..4) |k| loss += hf[k] * dh_end[k];
                const ys_ids = st.get(oo[1]).array;
                for (0..T) |t| {
                    var yt: [4]f64 = undefined;
                    try st.readRealArray(ys_ids[t], &yt);
                    for (0..4) |k| loss += yt[k] * dys_in[t][k];
                }
                return loss;
            }
        }.go;

        for (0..4) |k| {
            var hp = h0;
            var hm = h0;
            hp[k] += eps;
            hm[k] -= eps;
            const fd = (try evalLoss(gpa, &store, &scan_g, hp, &xs_raw, dhT_raw, &dys_raw) - try evalLoss(gpa, &store, &scan_g, hm, &xs_raw, dhT_raw, &dys_raw)) / (2.0 * eps);
            const ag = dh0_got[k];
            max_err = @max(max_err, @abs(ag - fd));
            dot_ag_fd += ag * fd;
            n_ag += ag * ag;
            n_fd += fd * fd;
        }
        for (0..T) |t| {
            var dxt_got: [8]f64 = undefined;
            try store.readRealArray(dxs_arr[t], &dxt_got);
            for (0..8) |c| {
                xs_raw[t][c] += eps;
                const lp = try evalLoss(gpa, &store, &scan_g, h0, &xs_raw, dhT_raw, &dys_raw);
                xs_raw[t][c] -= 2.0 * eps;
                const lm = try evalLoss(gpa, &store, &scan_g, h0, &xs_raw, dhT_raw, &dys_raw);
                xs_raw[t][c] += eps;
                const fd = (lp - lm) / (2.0 * eps);
                const ag = dxt_got[c];
                max_err = @max(max_err, @abs(ag - fd));
                dot_ag_fd += ag * fd;
                n_ag += ag * ag;
                n_fd += fd * fd;
            }
        }
        const cos = dot_ag_fd / (@sqrt(n_ag) * @sqrt(n_fd));
        if (max_err > 1e-8 or cos < 0.9999999999) return error.M1CayleyBpttFailed;
        if (verbose) std.debug.print("  [PASS] M1.4 QHN 1D Cayley Auto-BPTT (T=16, 132 grads): cos={d:.12} max_err={e:.2}\n", .{ cos, max_err });
    }

    // M1.5. Exact Zero-Noise Cross-Tile 1D RTRL (`T(Tile 1) + R(Tile 2) == R(Full 2C)` to 1e-14!)
    {
        const C: u32 = 8;
        var tile_g = try buildQhnCayley1dScan(gpa, &tp, C);
        defer tile_g.deinit(gpa);
        var full_g = try buildQhnCayley1dScan(gpa, &tp, 2 * C);
        defer full_g.deinit(gpa);

        var tile_jvp = try diff.jvpGraph(gpa, &tp, &tile_g);
        defer tile_jvp.deinit(gpa);
        var tile_bwd = try diff.diffGraph(gpa, &tp, &tile_g);
        defer tile_bwd.deinit(gpa);
        var full_bwd = try diff.diffGraph(gpa, &tp, &full_g);
        defer full_bwd.deinit(gpa);

        // Shared write-projection weight θ ∈ R^4 driving `u_t = θ * s_t` across Tile 1 [0..C) and Tile 2 [C..2C).
        const h0 = [4]f64{ 0.4, -0.5, 0.3, 0.6 };
        const theta = [4]f64{ 0.8, -0.4, 0.5, -0.7 };
        const dh_end = [4]f64{ 0.6, 0.2, -0.5, 0.9 };
        var s_seq: [2 * C]f64 = undefined;
        var xs_all: [2 * C][8]f64 = undefined;
        for (0..2 * C) |t| {
            const tf: f64 = @floatFromInt(t + 1);
            s_seq[t] = @sin(tf * 0.43) + 0.3 * @cos(tf * 0.21);
            xs_all[t] = .{
                theta[0] * s_seq[t],    theta[1] * s_seq[t],   theta[2] * s_seq[t],    theta[3] * s_seq[t],
                0.25 * @sin(tf * 0.37), 0.6 * @cos(tf * 0.29), -0.5 * @sin(tf * 0.41), 0.4 * @cos(tf * 0.53),
            };
        }

        var store = Store{};
        defer store.deinit(gpa);
        const h0_v = try store.putRealArray(gpa, &h0);
        const dh_end_v = try store.putRealArray(gpa, &dh_end);
        const z4 = try store.putRealArray(gpa, &.{ 0.0, 0.0, 0.0, 0.0 });

        // Reference: Full 2C-step BPTT (`L = <dh_end, h_{2C}>`, zero intermediate `dy_t`).
        var x_all_ids: [2 * C]eval.ValId = undefined;
        var dy_all_ids: [2 * C]eval.ValId = undefined;
        for (0..2 * C) |t| {
            x_all_ids[t] = try store.putRealArray(gpa, &xs_all[t]);
            dy_all_ids[t] = z4;
        }
        const f_out = try eval.evalGraph(gpa, &store, &full_bwd, &.{
            h0_v,
            try store.put(gpa, .{ .array = try gpa.dupe(eval.ValId, &x_all_ids) }),
            dh_end_v,
            try store.put(gpa, .{ .array = try gpa.dupe(eval.ValId, &dy_all_ids) }),
        });
        defer gpa.free(f_out);
        var dtheta_full = [4]f64{ 0, 0, 0, 0 };
        const full_dxs = store.get(f_out[3]).array;
        for (0..2 * C) |t| {
            var dxt: [8]f64 = undefined;
            try store.readRealArray(full_dxs[t], &dxt);
            for (0..4) |k| dtheta_full[k] += dxt[k] * s_seq[t];
        }

        // Cross-Tile Zero-Noise RTRL:
        // 1. Tile 1 forward tangent pushforward `Z_C[:, k] = ∂h_C / ∂θ_k` via `T(tile_g)` (ZERO Tile-1 activations kept!).
        var x1_ids: [C]eval.ValId = undefined;
        for (0..C) |t| x1_ids[t] = try store.putRealArray(gpa, &xs_all[t]);
        const x1_v = try store.put(gpa, .{ .array = try gpa.dupe(eval.ValId, &x1_ids) });

        var h_mid_v: eval.ValId = undefined;
        var Z_mid: [4][4]f64 = undefined; // Z_mid[k] = ∂h_C / ∂θ_k ∈ R^4
        for (0..4) |k| {
            var tx1_ids: [C]eval.ValId = undefined;
            for (0..C) |t| {
                var tx = [8]f64{ 0, 0, 0, 0, 0, 0, 0, 0 };
                tx[k] = s_seq[t];
                tx1_ids[t] = try store.putRealArray(gpa, &tx);
            }
            const j_out = try eval.evalGraph(gpa, &store, &tile_jvp, &.{
                h0_v,
                x1_v,
                z4,
                try store.put(gpa, .{ .array = try gpa.dupe(eval.ValId, &tx1_ids) }),
            });
            defer gpa.free(j_out);
            h_mid_v = j_out[0];
            try store.readRealArray(j_out[2], &Z_mid[k]);
        }

        // 2. Tile 2 local BPTT via `R(tile_g)` starting from `h_mid` -> `(dh_mid, dx2[0..C])`.
        var x2_ids: [C]eval.ValId = undefined;
        var dy2_ids: [C]eval.ValId = undefined;
        for (0..C) |t| {
            x2_ids[t] = try store.putRealArray(gpa, &xs_all[C + t]);
            dy2_ids[t] = z4;
        }
        const t2_out = try eval.evalGraph(gpa, &store, &tile_bwd, &.{
            h_mid_v,
            try store.put(gpa, .{ .array = try gpa.dupe(eval.ValId, &x2_ids) }),
            dh_end_v,
            try store.put(gpa, .{ .array = try gpa.dupe(eval.ValId, &dy2_ids) }),
        });
        defer gpa.free(t2_out);
        var dh_mid: [4]f64 = undefined;
        try store.readRealArray(t2_out[2], &dh_mid);
        const t2_dxs = store.get(t2_out[3]).array;

        // 3. Combine: dθ_rtrl[k] = <dh_mid, Z_mid[k]> (cross-tile!) + Σ_{t ∈ Tile 2} dxt[k] * s_t
        var dtheta_rtrl = [4]f64{ 0, 0, 0, 0 };
        for (0..4) |k| {
            for (0..4) |j| dtheta_rtrl[k] += dh_mid[j] * Z_mid[k][j];
        }
        for (0..C) |t| {
            var dxt: [8]f64 = undefined;
            try store.readRealArray(t2_dxs[t], &dxt);
            for (0..4) |k| dtheta_rtrl[k] += dxt[k] * s_seq[C + t];
        }

        var rtrl_err: f64 = 0.0;
        var r_dot: f64 = 0.0;
        var r_na: f64 = 0.0;
        var r_nb: f64 = 0.0;
        for (0..4) |k| {
            rtrl_err = @max(rtrl_err, @abs(dtheta_rtrl[k] - dtheta_full[k]));
            r_dot += dtheta_rtrl[k] * dtheta_full[k];
            r_na += dtheta_rtrl[k] * dtheta_rtrl[k];
            r_nb += dtheta_full[k] * dtheta_full[k];
        }
        const rtrl_cos = r_dot / (@sqrt(r_na) * @sqrt(r_nb));
        if (rtrl_err > 1e-13) return error.M1RtrlMismatch;
        if (verbose) std.debug.print("  [PASS] M1.5 Exact Cross-Tile 1D RTRL (T(Tile1)+R(Tile2)==R(2C)): cos={d:.15} max_err={e:.2}\n", .{ rtrl_cos, rtrl_err });
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M2] Equational Rewrites & Direct Raw PTX Backend\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M2.1. Equational Rewriter (`optimizeGraph`) compresses Q-GLU Lens & 1D Cayley while preserving Eval_CPU to 1e-15!
    var qglu_base = try buildQhnQGlu(gpa, &tp);
    defer qglu_base.deinit(gpa);
    var qglu_lens_raw = try diff.diffGraph(gpa, &tp, &qglu_base);
    defer qglu_lens_raw.deinit(gpa);
    var qglu_lens_opt = try rewrite.optimizeGraph(gpa, &tp, &qglu_lens_raw);
    defer qglu_lens_opt.deinit(gpa);
    const opt_rep = try qglu_lens_opt.validate(gpa, &tp);
    const raw_rep = try qglu_lens_raw.validate(gpa, &tp);
    if (!opt_rep.is_differentiable or qglu_lens_opt.nodes.items.len >= qglu_lens_raw.nodes.items.len) {
        return error.M2RewriteDidNotShrink;
    }

    {
        var store = Store{};
        defer store.deinit(gpa);
        const u_v = try store.putRealArray(gpa, &.{ 0.7, -0.3, 1.2, -0.5 });
        const z_v = try store.putRealArray(gpa, &.{ -0.4, 0.8, -0.2, 0.6 });
        const dh_v = try store.putRealArray(gpa, &.{ 0.25, -0.9, 0.45, 0.3 });
        const o_raw = try eval.evalGraph(gpa, &store, &qglu_lens_raw, &.{ u_v, z_v, dh_v });
        defer gpa.free(o_raw);
        const o_opt = try eval.evalGraph(gpa, &store, &qglu_lens_opt, &.{ u_v, z_v, dh_v });
        defer gpa.free(o_opt);
        var rw_err: f64 = 0.0;
        for (0..3) |p| {
            var vr: [4]f64 = undefined;
            var vo: [4]f64 = undefined;
            try store.readRealArray(o_raw[p], &vr);
            try store.readRealArray(o_opt[p], &vo);
            for (0..4) |k| rw_err = @max(rw_err, @abs(vr[k] - vo[k]));
        }
        if (rw_err > 1e-14) return error.M2RewriteParityFailed;
        if (verbose) std.debug.print("  [PASS] M2.1 Equational Rewriter (Q-GLU Lens): nodes {d}->{d}, peak_slots {d}->{d}, eval_err={e:.2}\n", .{
            qglu_lens_raw.nodes.items.len, qglu_lens_opt.nodes.items.len, raw_rep.peak_slots, opt_rep.peak_slots, rw_err,
        });
    }

    // M2.2. Direct Raw `.ptx` Emission (both `qglu_bwd_lens` and `cayley_1d_scan`) for sm_120a & sm_86
    var cayley_raw = try buildQhnCayley1dScan(gpa, &tp, 32);
    defer cayley_raw.deinit(gpa);
    var cayley_opt = try rewrite.optimizeGraph(gpa, &tp, &cayley_raw);
    defer cayley_opt.deinit(gpa);

    const ptx_qglu_120 = try ptx.emitKernelPtx(gpa, &tp, &qglu_lens_opt, "qglu_bwd_lens", .sm_120a);
    defer gpa.free(ptx_qglu_120);
    const ptx_qglu_86 = try ptx.emitKernelPtx(gpa, &tp, &qglu_lens_opt, "qglu_bwd_lens", .sm_86);
    defer gpa.free(ptx_qglu_86);
    const ptx_cay_120 = try ptx.emitKernelPtx(gpa, &tp, &cayley_opt, "cayley_1d_scan", .sm_120a);
    defer gpa.free(ptx_cay_120);
    const ptx_cay_86 = try ptx.emitKernelPtx(gpa, &tp, &cayley_opt, "cayley_1d_scan", .sm_86);
    defer gpa.free(ptx_cay_86);

    if (std.mem.indexOf(u8, ptx_qglu_120, "ld.global.v4.f32") == null or
        std.mem.indexOf(u8, ptx_qglu_120, "fma.rn.f32") == null or
        std.mem.indexOf(u8, ptx_cay_120, "LOOP_0:") == null)
    {
        return error.M2PtxEmitMalformed;
    }
    if (verbose) std.debug.print("  [PASS] M2.2 Direct Raw PTX Emit (0 LLVM/Zig): qglu_bwd={d}B, cayley_scan={d}B (v4+FMA+loop)\n", .{ ptx_qglu_120.len, ptx_cay_120.len });

    // M2.3 & M2.4. Live `ptxas` 0-spill check (`sm_120a` & `sm_86`) + Live RTX 5090 Execution & Parity!
    if (build_options.enable_cuda) {
        const qa120 = try cuda_run.assemblePtx(gpa, io, ptx_qglu_120, .sm_120a, "qglu");
        defer gpa.free(qa120.cubin);
        const qa86 = try cuda_run.assemblePtx(gpa, io, ptx_qglu_86, .sm_86, "qglu");
        defer gpa.free(qa86.cubin);
        const ca120 = try cuda_run.assemblePtx(gpa, io, ptx_cay_120, .sm_120a, "cay");
        defer gpa.free(ca120.cubin);
        const ca86 = try cuda_run.assemblePtx(gpa, io, ptx_cay_86, .sm_86, "cay");
        defer gpa.free(ca86.cubin);

        if (!qa120.zero_spills or !qa86.zero_spills or !ca120.zero_spills or !ca86.zero_spills) {
            return error.M2PtxSpillDetected;
        }
        if (verbose) std.debug.print("  [PASS] M2.3 ptxas -O3 (0 spills): qglu_bwd sm_120a={d}r/sm_86={d}r | cayley_scan sm_120a={d}r/sm_86={d}r\n", .{
            qa120.regs, qa86.regs, ca120.regs, ca86.regs,
        });

        // Live GPU execution + Eval_CPU parity + bandwidth benchmark on N = 1,048,576 quaternions (96 MiB)!
        const N_Q: u32 = 1024 * 1024;
        const h_u = try gpa.alloc(f32, @as(usize, N_Q) * 4);
        defer gpa.free(h_u);
        const h_z = try gpa.alloc(f32, @as(usize, N_Q) * 4);
        defer gpa.free(h_z);
        const h_dh = try gpa.alloc(f32, @as(usize, N_Q) * 4);
        defer gpa.free(h_dh);
        const h_out_h = try gpa.alloc(f32, @as(usize, N_Q) * 4);
        defer gpa.free(h_out_h);
        const h_out_du = try gpa.alloc(f32, @as(usize, N_Q) * 4);
        defer gpa.free(h_out_du);
        const h_out_dz = try gpa.alloc(f32, @as(usize, N_Q) * 4);
        defer gpa.free(h_out_dz);

        for (0..N_Q) |i| {
            const f: f32 = @floatFromInt((i & 1023) + 1);
            h_u[i * 4 + 0] = @sin(f * 0.13);
            h_u[i * 4 + 1] = @cos(f * 0.29);
            h_u[i * 4 + 2] = @sin(f * 0.41);
            h_u[i * 4 + 3] = @cos(f * 0.53);
            h_z[i * 4 + 0] = @cos(f * 0.17);
            h_z[i * 4 + 1] = @sin(f * 0.31);
            h_z[i * 4 + 2] = -@cos(f * 0.47);
            h_z[i * 4 + 3] = @sin(f * 0.61);
            h_dh[i * 4 + 0] = 0.5 * @sin(f * 0.19);
            h_dh[i * 4 + 1] = -0.7 * @cos(f * 0.23);
            h_dh[i * 4 + 2] = 0.4 * @sin(f * 0.37);
            h_dh[i * 4 + 3] = 0.6 * @cos(f * 0.43);
        }

        const q_bench = try cuda_run.runBatchedKernel(
            gpa,
            qa120.cubin,
            "qglu_bwd_lens",
            &.{ h_u, h_z, h_dh },
            &.{ h_out_h, h_out_du, h_out_dz },
            N_Q,
            5,
            20,
        );

        // Verify first 16 quaternions directly against Sapphire's Eval_CPU oracle!
        var gpu_q_err: f64 = 0.0;
        {
            var store = Store{};
            defer store.deinit(gpa);
            for (0..16) |i| {
                const uv = try store.putRealArray(gpa, &.{ h_u[i * 4], h_u[i * 4 + 1], h_u[i * 4 + 2], h_u[i * 4 + 3] });
                const zv = try store.putRealArray(gpa, &.{ h_z[i * 4], h_z[i * 4 + 1], h_z[i * 4 + 2], h_z[i * 4 + 3] });
                const dv = try store.putRealArray(gpa, &.{ h_dh[i * 4], h_dh[i * 4 + 1], h_dh[i * 4 + 2], h_dh[i * 4 + 3] });
                const co = try eval.evalGraph(gpa, &store, &qglu_lens_opt, &.{ uv, zv, dv });
                defer gpa.free(co);
                var ch: [4]f64 = undefined;
                var cdu: [4]f64 = undefined;
                var cdz: [4]f64 = undefined;
                try store.readRealArray(co[0], &ch);
                try store.readRealArray(co[1], &cdu);
                try store.readRealArray(co[2], &cdz);
                for (0..4) |k| {
                    gpu_q_err = @max(gpu_q_err, @abs(@as(f64, h_out_h[i * 4 + k]) - ch[k]));
                    gpu_q_err = @max(gpu_q_err, @abs(@as(f64, h_out_du[i * 4 + k]) - cdu[k]));
                    gpu_q_err = @max(gpu_q_err, @abs(@as(f64, h_out_dz[i * 4 + k]) - cdz[k]));
                }
            }
        }
        if (gpu_q_err > 1e-6) return error.M2GpuQGluParityFailed;

        // Live GPU execution of 32-step 1D Cayley Scan kernel (`N = 65,536` channels x 32 steps)!
        const N_C: u32 = 65536;
        const T_C: u32 = 32;
        const c_h0 = try gpa.alloc(f32, @as(usize, N_C) * 4);
        defer gpa.free(c_h0);
        const c_xs = try gpa.alloc(f32, @as(usize, N_C) * @as(usize, T_C) * 8);
        defer gpa.free(c_xs);
        const c_hT = try gpa.alloc(f32, @as(usize, N_C) * 4);
        defer gpa.free(c_hT);
        const c_ys = try gpa.alloc(f32, @as(usize, N_C) * @as(usize, T_C) * 4);
        defer gpa.free(c_ys);

        for (0..N_C) |i| {
            const f: f32 = @floatFromInt((i & 255) + 1);
            c_h0[i * 4 + 0] = 0.6;
            c_h0[i * 4 + 1] = -0.4;
            c_h0[i * 4 + 2] = 0.5;
            c_h0[i * 4 + 3] = 0.47958315;
            for (0..T_C) |t| {
                const tf: f32 = @floatFromInt(t + 1);
                const o = (i * T_C + t) * 8;
                c_xs[o + 0] = @sin(tf * 0.31 + f * 0.01);
                c_xs[o + 1] = @cos(tf * 0.47 + f * 0.01);
                c_xs[o + 2] = @sin(tf * 0.73);
                c_xs[o + 3] = @cos(tf * 0.19);
                c_xs[o + 4] = 0.35 * @sin(tf * 0.53);
                c_xs[o + 5] = 0.7 * @cos(tf * 0.29);
                c_xs[o + 6] = -0.6 * @sin(tf * 0.41);
                c_xs[o + 7] = 0.5 * @cos(tf * 0.67);
            }
        }

        const c_bench = try cuda_run.runBatchedKernel(
            gpa,
            ca120.cubin,
            "cayley_1d_scan",
            &.{ c_h0, c_xs },
            &.{ c_hT, c_ys },
            N_C,
            5,
            20,
        );

        var gpu_c_err: f64 = 0.0;
        {
            var store = Store{};
            defer store.deinit(gpa);
            for (0..4) |i| {
                const hv = try store.putRealArray(gpa, &.{ c_h0[i * 4], c_h0[i * 4 + 1], c_h0[i * 4 + 2], c_h0[i * 4 + 3] });
                var xids: [T_C]eval.ValId = undefined;
                for (0..T_C) |t| {
                    const o = (i * T_C + t) * 8;
                    xids[t] = try store.putRealArray(gpa, &.{
                        c_xs[o + 0], c_xs[o + 1], c_xs[o + 2], c_xs[o + 3],
                        c_xs[o + 4], c_xs[o + 5], c_xs[o + 6], c_xs[o + 7],
                    });
                }
                const xv = try store.put(gpa, .{ .array = try gpa.dupe(eval.ValId, &xids) });
                const co = try eval.evalGraph(gpa, &store, &cayley_opt, &.{ hv, xv });
                defer gpa.free(co);
                var chT: [4]f64 = undefined;
                try store.readRealArray(co[0], &chT);
                for (0..4) |k| gpu_c_err = @max(gpu_c_err, @abs(@as(f64, c_hT[i * 4 + k]) - chT[k]));
            }
        }
        if (gpu_c_err > 1e-5) return error.M2GpuCayleyParityFailed;
        if (verbose) {
            std.debug.print("  [PASS] M2.4 Live GPU qglu_bwd_lens (1M quats, 96 MiB): err={e:.2} | {d:.3} ms ({d:.1} GB/s)\n", .{ gpu_q_err, q_bench.elapsed_ms, q_bench.gb_per_s });
            std.debug.print("  [PASS] M2.5 Live GPU cayley_1d_scan (64K x 32 steps):  err={e:.2} | {d:.3} ms ({d:.1} GB/s)\n", .{ gpu_c_err, c_bench.elapsed_ms, c_bench.gb_per_s });
        }
    } else if (verbose) {
        std.debug.print("  [SKIP] M2.3-M2.5 Live CUDA execution skipped (-Dcuda=false pure CPU build)\n", .{});
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M3] Bijective .sph Surface Syntax -> Diff -> Rewrite -> PTX\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M3.1. Parse `examples/qhn_core.sph`, verify automatic D/C/L tier inference, & reject linear violations in .sph!
    var sph_mod = try parser.parseModule(gpa, &tp, qhn_core_sph);
    defer sph_mod.deinit(gpa);
    const sph_qglu = sph_mod.getFn("qglu") orelse return error.M3MissingFn;
    const sph_cay = sph_mod.getFn("cayley_1d") orelse return error.M3MissingFn;
    const sph_sum = sph_mod.getFn("sum_to") orelse return error.M3MissingFn;
    const sph_lin = sph_mod.getFn("stream_pass") orelse return error.M3MissingFn;

    const r_qglu = try sph_qglu.validate(gpa, &tp);
    const r_cay = try sph_cay.validate(gpa, &tp);
    const r_sum = try sph_sum.validate(gpa, &tp);
    const r_lin = try sph_lin.validate(gpa, &tp);
    if (!r_qglu.is_differentiable or !r_qglu.is_pure) return error.M3TierWrong;
    if (!r_cay.is_differentiable or !r_cay.is_pure) return error.M3TierWrong;
    if (r_sum.is_differentiable or !r_sum.is_pure) return error.M3TierWrong;
    if (r_lin.is_differentiable or r_lin.is_pure or r_lin.linear_wires < 2) return error.M3TierWrong;

    // Illegal .sph programs must be rejected by Theorem 1 linearity!
    {
        var bad_clone = try parser.parseModule(gpa, &tp, "fn bad(s: GpuStream) -> GpuStream, GpuStream { s, s }");
        defer bad_clone.deinit(gpa);
        if (bad_clone.getFn("bad").?.validate(gpa, &tp) != error.LinearUseViolation) return error.M3CloneNotRejected;

        var bad_leak = try parser.parseModule(gpa, &tp, "fn leak(s: GpuStream) -> Bits { 0 }");
        defer bad_leak.deinit(gpa);
        if (bad_leak.getFn("leak").?.validate(gpa, &tp) != error.LinearLeakViolation) return error.M3LeakNotRejected;
    }
    if (verbose) std.debug.print("  [PASS] M3.1 .sph Parse & D/C/L Inference (7 fns): qglu/cayley=D, sum_to=C, stream_pass=L; clone/leak rejected\n", .{});

    // M3.2. Exact CPU Oracle Parity between `.sph` source and Milestone 0/1 hand-built IR!
    {
        var store = Store{};
        defer store.deinit(gpa);
        const u_v = try store.putRealArray(gpa, &.{ 0.7, -0.3, 1.2, -0.5 });
        const z_v = try store.putRealArray(gpa, &.{ -0.4, 0.8, -0.2, 0.6 });
        const o_ref = try eval.evalGraph(gpa, &store, &qglu_base, &.{ u_v, z_v });
        defer gpa.free(o_ref);
        const o_sph = try eval.evalGraph(gpa, &store, sph_qglu, &.{ u_v, z_v });
        defer gpa.free(o_sph);
        var vr: [4]f64 = undefined;
        var vs: [4]f64 = undefined;
        try store.readRealArray(o_ref[0], &vr);
        try store.readRealArray(o_sph[0], &vs);
        var err_q: f64 = 0.0;
        for (0..4) |k| err_q = @max(err_q, @abs(vr[k] - vs[k]));
        if (err_q > 1e-14) return error.M3QGluParityFailed;

        // 1D Cayley Scan (T=32) parity
        const h0_v = try store.putRealArray(gpa, &.{ 0.6, -0.4, 0.5, 0.47958315233127197 });
        var xids: [32]eval.ValId = undefined;
        for (0..32) |t| {
            const tf: f64 = @floatFromInt(t + 1);
            xids[t] = try store.putRealArray(gpa, &.{
                @sin(tf * 0.31),        @cos(tf * 0.47),       @sin(tf * 0.73),        @cos(tf * 0.19),
                0.35 * @sin(tf * 0.53), 0.7 * @cos(tf * 0.29), -0.6 * @sin(tf * 0.41), 0.5 * @cos(tf * 0.67),
            });
        }
        const xs_v = try store.put(gpa, .{ .array = try gpa.dupe(eval.ValId, &xids) });
        const c_ref = try eval.evalGraph(gpa, &store, &cayley_raw, &.{ h0_v, xs_v });
        defer gpa.free(c_ref);
        const c_sph = try eval.evalGraph(gpa, &store, sph_cay, &.{ h0_v, xs_v });
        defer gpa.free(c_sph);
        try store.readRealArray(c_ref[0], &vr);
        try store.readRealArray(c_sph[0], &vs);
        var err_c: f64 = 0.0;
        for (0..4) |k| err_c = @max(err_c, @abs(vr[k] - vs[k]));
        if (err_c > 1e-14) return error.M3CayleyParityFailed;

        // Elgot Tr_⊕ sum_to(100) == 4950
        const n100 = try store.put(gpa, .{ .bits = 100 });
        const s_out = try eval.evalGraph(gpa, &store, sph_sum, &.{n100});
        defer gpa.free(s_out);
        if (store.get(s_out[0]).bits != 4950) return error.M3ElgotSumFailed;
        if (verbose) std.debug.print("  [PASS] M3.2 .sph Eval_CPU Parity: qglu_err={e:.2} cayley_err={e:.2} sum_to(100)=4950\n", .{ err_q, err_c });
    }

    // M3.3. End-to-End `.sph -> R (diffGraph) -> Rewrite -> Raw PTX -> 0-spill sm_120a/sm_86 -> Live RTX 5090`!
    {
        var sph_lens_raw = try diff.diffGraph(gpa, &tp, sph_qglu);
        defer sph_lens_raw.deinit(gpa);
        var sph_lens_opt = try rewrite.optimizeGraph(gpa, &tp, &sph_lens_raw);
        defer sph_lens_opt.deinit(gpa);
        var sph_cay_opt = try rewrite.optimizeGraph(gpa, &tp, sph_cay);
        defer sph_cay_opt.deinit(gpa);

        const sp_q120 = try ptx.emitKernelPtx(gpa, &tp, &sph_lens_opt, "sph_qglu_bwd", .sm_120a);
        defer gpa.free(sp_q120);
        const sp_q86 = try ptx.emitKernelPtx(gpa, &tp, &sph_lens_opt, "sph_qglu_bwd", .sm_86);
        defer gpa.free(sp_q86);
        const sp_c120 = try ptx.emitKernelPtx(gpa, &tp, &sph_cay_opt, "sph_cayley_1d", .sm_120a);
        defer gpa.free(sp_c120);
        const sp_c86 = try ptx.emitKernelPtx(gpa, &tp, &sph_cay_opt, "sph_cayley_1d", .sm_86);
        defer gpa.free(sp_c86);

        if (build_options.enable_cuda) {
            const qa120 = try cuda_run.assemblePtx(gpa, io, sp_q120, .sm_120a, "sph_q");
            defer gpa.free(qa120.cubin);
            const qa86 = try cuda_run.assemblePtx(gpa, io, sp_q86, .sm_86, "sph_q");
            defer gpa.free(qa86.cubin);
            const ca120 = try cuda_run.assemblePtx(gpa, io, sp_c120, .sm_120a, "sph_c");
            defer gpa.free(ca120.cubin);
            const ca86 = try cuda_run.assemblePtx(gpa, io, sp_c86, .sm_86, "sph_c");
            defer gpa.free(ca86.cubin);
            if (!qa120.zero_spills or !qa86.zero_spills or !ca120.zero_spills or !ca86.zero_spills) {
                return error.M3PtxSpillDetected;
            }

            // Live RTX 5090 execution directly from `.sph` source (`N = 4096` quaternions) vs `Eval_CPU`!
            const N: u32 = 4096;
            const hu = try gpa.alloc(f32, @as(usize, N) * 4);
            defer gpa.free(hu);
            const hz = try gpa.alloc(f32, @as(usize, N) * 4);
            defer gpa.free(hz);
            const hdh = try gpa.alloc(f32, @as(usize, N) * 4);
            defer gpa.free(hdh);
            const oh = try gpa.alloc(f32, @as(usize, N) * 4);
            defer gpa.free(oh);
            const odu = try gpa.alloc(f32, @as(usize, N) * 4);
            defer gpa.free(odu);
            const odz = try gpa.alloc(f32, @as(usize, N) * 4);
            defer gpa.free(odz);
            for (0..N) |i| {
                const f: f32 = @floatFromInt((i & 255) + 1);
                hu[i * 4 ..][0..4].* = .{ @sin(f * 0.13), @cos(f * 0.29), @sin(f * 0.41), @cos(f * 0.53) };
                hz[i * 4 ..][0..4].* = .{ @cos(f * 0.17), @sin(f * 0.31), -@cos(f * 0.47), @sin(f * 0.61) };
                hdh[i * 4 ..][0..4].* = .{ 0.5 * @sin(f * 0.19), -0.7 * @cos(f * 0.23), 0.4 * @sin(f * 0.37), 0.6 * @cos(f * 0.43) };
            }
            _ = try cuda_run.runBatchedKernel(gpa, qa120.cubin, "sph_qglu_bwd", &.{ hu, hz, hdh }, &.{ oh, odu, odz }, N, 1, 1);

            var gpu_err: f64 = 0.0;
            var store = Store{};
            defer store.deinit(gpa);
            for (0..8) |i| {
                const uv = try store.putRealArray(gpa, &.{ hu[i * 4], hu[i * 4 + 1], hu[i * 4 + 2], hu[i * 4 + 3] });
                const zv = try store.putRealArray(gpa, &.{ hz[i * 4], hz[i * 4 + 1], hz[i * 4 + 2], hz[i * 4 + 3] });
                const dv = try store.putRealArray(gpa, &.{ hdh[i * 4], hdh[i * 4 + 1], hdh[i * 4 + 2], hdh[i * 4 + 3] });
                const co = try eval.evalGraph(gpa, &store, &sph_lens_opt, &.{ uv, zv, dv });
                defer gpa.free(co);
                var ch: [4]f64 = undefined;
                var cdu: [4]f64 = undefined;
                var cdz: [4]f64 = undefined;
                try store.readRealArray(co[0], &ch);
                try store.readRealArray(co[1], &cdu);
                try store.readRealArray(co[2], &cdz);
                for (0..4) |k| {
                    gpu_err = @max(gpu_err, @abs(@as(f64, oh[i * 4 + k]) - ch[k]));
                    gpu_err = @max(gpu_err, @abs(@as(f64, odu[i * 4 + k]) - cdu[k]));
                    gpu_err = @max(gpu_err, @abs(@as(f64, odz[i * 4 + k]) - cdz[k]));
                }
            }
            if (gpu_err > 1e-6) return error.M3GpuParityFailed;
            if (verbose) std.debug.print("  [PASS] M3.3 End-to-End .sph -> PTX -> Live RTX 5090 (0 spills): qglu_bwd {d}r/{d}r, cayley {d}r/{d}r, err={e:.2}\n", .{
                qa120.regs, qa86.regs, ca120.regs, ca86.regs, gpu_err,
            });
        } else if (verbose) {
            std.debug.print("  [PASS] M3.3 End-to-End .sph -> Diff -> Rewrite -> PTX Emit: qglu_bwd={d}B, cayley={d}B (-Dcuda=false)\n", .{ sp_q120.len, sp_c120.len });
        }
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M0+M1+M2+M3 COMPLETE] All categorical, autodiff, PTX & .sph gates pass!\n", .{});
        std.debug.print("=================================================================\n", .{});
    }
}

test "milestone 0+1+2+3 categorical proofs, autodiff, rewrites, PTX, and .sph" {
    try runVerify(std.testing.allocator, std.testing.io, false);
}
