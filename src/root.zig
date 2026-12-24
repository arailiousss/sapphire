//! Sapphire — Irreducible Categorical Programming Language (`D ↪ C ⇄ L`).
//!
//! Milestone 0: Irreducible Type Universe, Linear Circuit Graph IR, Static Memory Planner,
//! Exact CPU Reference Functor (`Eval_CPU`), and QHN Oracle Witnesses (`Q-GLU`, `1D Cayley`, `Tr_⊕`).

const std = @import("std");
pub const types = @import("types.zig");
pub const graph = @import("graph.zig");
pub const eval = @import("eval.zig");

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

pub fn runVerify(gpa: std.mem.Allocator, verbose: bool) !void {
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
        std.debug.print("[SAPPHIRE M0 COMPLETE] All 5 categorical & QHN oracle gates pass!\n", .{});
        std.debug.print("=================================================================\n", .{});
    }
}

test "milestone 0 categorical proofs and QHN oracles" {
    try runVerify(std.testing.allocator, false);
}
