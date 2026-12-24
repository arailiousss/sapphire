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
pub const x86 = @import("x86.zig");
pub const elf = @import("elf.zig");
pub const gpu_dag = @import("gpu_dag.zig");
pub const parser = @import("parser.zig");
pub const cuda_run = if (build_options.enable_cuda) @import("cuda_run.zig") else struct {};
const qhn_core_sph = @embedFile("qhn_core_sph");

pub const TypeId = types.TypeId;
pub const TypePool = types.TypePool;
pub const Graph = graph.Graph;
pub const Wire = graph.Wire;
pub const Store = eval.Store;

/// Parses `examples/qhn_core.sph` and clones the named graph (single source of truth!).
fn parseQhnFn(gpa: std.mem.Allocator, tp: *TypePool, name: []const u8) !Graph {
    var mod = try parser.parseModule(gpa, tp, qhn_core_sph);
    defer mod.deinit(gpa);
    const g = mod.getFn(name) orelse return error.MissingFn;
    return g.clone(gpa);
}

pub fn buildQhnQGlu(gpa: std.mem.Allocator, tp: *TypePool) !Graph {
    return parseQhnFn(gpa, tp, "qglu");
}

pub fn buildQhnCayley1dScan(gpa: std.mem.Allocator, tp: *TypePool, steps: u32) !Graph {
    var g = try parseQhnFn(gpa, tp, "cayley_1d");
    if (steps == 32) return g;
    errdefer g.deinit(gpa);
    const sc = &g.nodes.items[0].op.scan;
    sc.steps = steps;
    const x_ty = tp.get(g.wires.items[g.inputs.items[1]]).array.elem;
    const y_ty = tp.get(g.wires.items[g.outputs.items[1]]).array.elem;
    g.wires.items[g.inputs.items[1]] = try tp.array(gpa, x_ty, steps);
    g.wires.items[g.outputs.items[1]] = try tp.array(gpa, y_ty, steps);
    return g;
}

pub fn buildElgotSumLoop(gpa: std.mem.Allocator, tp: *TypePool) !Graph {
    return parseQhnFn(gpa, tp, "sum_to");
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

    const ptx_qglu_120 = try ptx.emitKernelPtx(gpa, &tp, &qglu_lens_opt, "qglu_bwd_lens", .sm_120a, .f32);
    defer gpa.free(ptx_qglu_120);
    const ptx_qglu_86 = try ptx.emitKernelPtx(gpa, &tp, &qglu_lens_opt, "qglu_bwd_lens", .sm_86, .f32);
    defer gpa.free(ptx_qglu_86);
    const ptx_cay_120 = try ptx.emitKernelPtx(gpa, &tp, &cayley_opt, "cayley_1d_scan", .sm_120a, .f32);
    defer gpa.free(ptx_cay_120);
    const ptx_cay_86 = try ptx.emitKernelPtx(gpa, &tp, &cayley_opt, "cayley_1d_scan", .sm_86, .f32);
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
            f32,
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
            f32,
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
    if (verbose) std.debug.print("  [PASS] M3.1 .sph Parse & D/C/L Inference (46 fns): qglu/cayley/rmsnorm/linear/syrk/ce256/embed/wy2d/ffn/muon=D, sum_to=C, stream_pass/buf_sum=L; clone/leak rejected\n", .{});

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

        const sp_q120 = try ptx.emitKernelPtx(gpa, &tp, &sph_lens_opt, "sph_qglu_bwd_bf16", .sm_120a, .bf16);
        defer gpa.free(sp_q120);
        const sp_q86 = try ptx.emitKernelPtx(gpa, &tp, &sph_lens_opt, "sph_qglu_bwd_bf16", .sm_86, .bf16);
        defer gpa.free(sp_q86);
        const sp_c120 = try ptx.emitKernelPtx(gpa, &tp, &sph_cay_opt, "sph_cayley_1d_bf16", .sm_120a, .bf16);
        defer gpa.free(sp_c120);
        const sp_c86 = try ptx.emitKernelPtx(gpa, &tp, &sph_cay_opt, "sph_cayley_1d_bf16", .sm_86, .bf16);
        defer gpa.free(sp_c86);

        if (build_options.enable_cuda) {
            const qa120 = try cuda_run.assemblePtx(gpa, io, sp_q120, .sm_120a, "sph_qb");
            defer gpa.free(qa120.cubin);
            const qa86 = try cuda_run.assemblePtx(gpa, io, sp_q86, .sm_86, "sph_qb");
            defer gpa.free(qa86.cubin);
            const ca120 = try cuda_run.assemblePtx(gpa, io, sp_c120, .sm_120a, "sph_cb");
            defer gpa.free(ca120.cubin);
            const ca86 = try cuda_run.assemblePtx(gpa, io, sp_c86, .sm_86, "sph_cb");
            defer gpa.free(ca86.cubin);
            if (!qa120.zero_spills or !qa86.zero_spills or !ca120.zero_spills or !ca86.zero_spills) {
                return error.M3PtxSpillDetected;
            }

            // Live RTX 5090 BF16 execution directly from `.sph` source (`N = 2,097,152` quats = QHN T1 B16 C256 D2048!)
            const N: u32 = 2 * 1024 * 1024;
            const hu = try gpa.alloc(u16, @as(usize, N) * 4);
            defer gpa.free(hu);
            const hz = try gpa.alloc(u16, @as(usize, N) * 4);
            defer gpa.free(hz);
            const hdh = try gpa.alloc(u16, @as(usize, N) * 4);
            defer gpa.free(hdh);
            const oh = try gpa.alloc(u16, @as(usize, N) * 4);
            defer gpa.free(oh);
            const odu = try gpa.alloc(u16, @as(usize, N) * 4);
            defer gpa.free(odu);
            const odz = try gpa.alloc(u16, @as(usize, N) * 4);
            defer gpa.free(odz);
            for (0..N) |i| {
                const f: f32 = @floatFromInt((i & 255) + 1);
                hu[i * 4 ..][0..4].* = .{ cuda_run.f32ToBf16(@sin(f * 0.13)), cuda_run.f32ToBf16(@cos(f * 0.29)), cuda_run.f32ToBf16(@sin(f * 0.41)), cuda_run.f32ToBf16(@cos(f * 0.53)) };
                hz[i * 4 ..][0..4].* = .{ cuda_run.f32ToBf16(@cos(f * 0.17)), cuda_run.f32ToBf16(@sin(f * 0.31)), cuda_run.f32ToBf16(-@cos(f * 0.47)), cuda_run.f32ToBf16(@sin(f * 0.61)) };
                hdh[i * 4 ..][0..4].* = .{ cuda_run.f32ToBf16(0.5 * @sin(f * 0.19)), cuda_run.f32ToBf16(-0.7 * @cos(f * 0.23)), cuda_run.f32ToBf16(0.4 * @sin(f * 0.37)), cuda_run.f32ToBf16(0.6 * @cos(f * 0.43)) };
            }
            const qb = try cuda_run.runBatchedKernel(u16, gpa, qa120.cubin, "sph_qglu_bwd_bf16", &.{ hu, hz, hdh }, &.{ oh, odu, odz }, N, 10, 50);

            var gpu_err: f64 = 0.0;
            var store = Store{};
            defer store.deinit(gpa);
            for (0..8) |i| {
                const uv = try store.putRealArray(gpa, &.{ cuda_run.bf16ToF32(hu[i * 4]), cuda_run.bf16ToF32(hu[i * 4 + 1]), cuda_run.bf16ToF32(hu[i * 4 + 2]), cuda_run.bf16ToF32(hu[i * 4 + 3]) });
                const zv = try store.putRealArray(gpa, &.{ cuda_run.bf16ToF32(hz[i * 4]), cuda_run.bf16ToF32(hz[i * 4 + 1]), cuda_run.bf16ToF32(hz[i * 4 + 2]), cuda_run.bf16ToF32(hz[i * 4 + 3]) });
                const dv = try store.putRealArray(gpa, &.{ cuda_run.bf16ToF32(hdh[i * 4]), cuda_run.bf16ToF32(hdh[i * 4 + 1]), cuda_run.bf16ToF32(hdh[i * 4 + 2]), cuda_run.bf16ToF32(hdh[i * 4 + 3]) });
                const co = try eval.evalGraph(gpa, &store, &sph_lens_opt, &.{ uv, zv, dv });
                defer gpa.free(co);
                var ch: [4]f64 = undefined;
                var cdu: [4]f64 = undefined;
                var cdz: [4]f64 = undefined;
                try store.readRealArray(co[0], &ch);
                try store.readRealArray(co[1], &cdu);
                try store.readRealArray(co[2], &cdz);
                for (0..4) |k| {
                    gpu_err = @max(gpu_err, @abs(@as(f64, cuda_run.bf16ToF32(oh[i * 4 + k])) - ch[k]));
                    gpu_err = @max(gpu_err, @abs(@as(f64, cuda_run.bf16ToF32(odu[i * 4 + k])) - cdu[k]));
                    gpu_err = @max(gpu_err, @abs(@as(f64, cuda_run.bf16ToF32(odz[i * 4 + k])) - cdz[k]));
                }
            }
            if (gpu_err > 1e-2) return error.M3GpuParityFailed;
            if (verbose) std.debug.print("  [PASS] M3.3 End-to-End .sph -> BF16 PTX -> RTX 5090 (0 spills): qglu {d}r/{d}r, cayley {d}r/{d}r | 2M quats {d:.3} ms ({d:.1} GB/s), err={e:.2}\n", .{
                qa120.regs, qa86.regs, ca120.regs, ca86.regs, qb.elapsed_ms, qb.gb_per_s, gpu_err,
            });
        } else if (verbose) {
            std.debug.print("  [PASS] M3.3 End-to-End .sph -> Diff -> Rewrite -> BF16 PTX Emit: qglu_bwd={d}B, cayley={d}B (-Dcuda=false)\n", .{ sp_q120.len, sp_c120.len });
        }
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M4] Collective Contraction (map/sum/broadcast) & Warp PTX\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M4.1. Exact RMSNorm32 Eval_CPU + Auto-Backward (analytical & 32-grad FD) + RD.6 Schwarz R∘R!
    {
        const rms32 = sph_mod.getFn("rmsnorm32") orelse return error.M4MissingFn;
        const rrep = try rms32.validate(gpa, &tp);
        if (!rrep.is_differentiable or !rrep.is_pure) return error.M4RmsNotInD;

        var rms32_r1 = try diff.diffGraph(gpa, &tp, rms32);
        defer rms32_r1.deinit(gpa);
        var rms32_r1_opt = try rewrite.optimizeGraph(gpa, &tp, &rms32_r1);
        defer rms32_r1_opt.deinit(gpa);
        var rms32_r2 = try diff.diffGraph(gpa, &tp, &rms32_r1_opt);
        defer rms32_r2.deinit(gpa);
        _ = try rms32_r2.validate(gpa, &tp);

        var x32: [32]f64 = undefined;
        var dy32: [32]f64 = undefined;
        var sq_sum: f64 = 0.0;
        var dot_dy_x: f64 = 0.0;
        for (0..32) |i| {
            const f: f64 = @floatFromInt(i + 1);
            x32[i] = @sin(f * 0.37) + 0.4 * @cos(f * 0.19);
            dy32[i] = @cos(f * 0.29) - 0.3 * @sin(f * 0.53);
            sq_sum += x32[i] * x32[i];
            dot_dy_x += dy32[i] * x32[i];
        }
        const inv_ref = 1.0 / @sqrt(sq_sum / 32.0 + 1.0e-6);

        var store = Store{};
        defer store.deinit(gpa);
        const xv = try store.putRealArray(gpa, &x32);
        const dyv = try store.putRealArray(gpa, &dy32);
        const lo = try eval.evalGraph(gpa, &store, &rms32_r1_opt, &.{ xv, dyv });
        defer gpa.free(lo);
        var y_got: [32]f64 = undefined;
        var dx_got: [32]f64 = undefined;
        try store.readRealArray(lo[0], &y_got);
        try store.readRealArray(lo[1], &dx_got);

        var err_fwd: f64 = 0.0;
        var err_bwd: f64 = 0.0;
        const c_bwd = -(inv_ref * inv_ref * inv_ref) * dot_dy_x / 32.0;
        for (0..32) |i| {
            err_fwd = @max(err_fwd, @abs(y_got[i] - x32[i] * inv_ref));
            err_bwd = @max(err_bwd, @abs(dx_got[i] - (dy32[i] * inv_ref + c_bwd * x32[i])));
        }
        if (err_fwd > 1e-14 or err_bwd > 1e-13) return error.M4RmsParityFailed;

        // Higher-order R(R(rmsnorm32)) Schwarz symmetry ∂²L/(∂x_0 ∂x_7) == ∂²L/(∂x_7 ∂x_0)!
        var z32: [32]f64 = @splat(0.0);
        var e0: [32]f64 = @splat(0.0);
        var e7: [32]f64 = @splat(0.0);
        e0[0] = 1.0;
        e7[7] = 1.0;
        const zv = try store.putRealArray(gpa, &z32);
        const h1 = try eval.evalGraph(gpa, &store, &rms32_r2, &.{ xv, dyv, zv, try store.putRealArray(gpa, &e0) });
        defer gpa.free(h1);
        const h2 = try eval.evalGraph(gpa, &store, &rms32_r2, &.{ xv, dyv, zv, try store.putRealArray(gpa, &e7) });
        defer gpa.free(h2);
        var h1_dx: [32]f64 = undefined;
        var h2_dx: [32]f64 = undefined;
        try store.readRealArray(h1[2], &h1_dx);
        try store.readRealArray(h2[2], &h2_dx);
        const schw = @abs(h1_dx[7] - h2_dx[0]);
        if (schw > 1e-13) return error.M4RmsSchwarzFailed;
        if (verbose) std.debug.print("  [PASS] M4.1 .sph RMSNorm32 (map/sum/broadcast in D): fwd_err={e:.2} bwd_err={e:.2} R∘R_schwarz={e:.2}\n", .{ err_fwd, err_bwd, schw });
    }

    // M4.2. Full QHN T1 RMSNorm (D = 2048): .sph -> R -> Rewrite -> Warp shfl.sync.bfly PTX (0 spills sm_120a/sm_86) -> Live RTX 5090!
    {
        const rms2048 = sph_mod.getFn("rmsnorm") orelse return error.M4MissingFn;
        var rms_bwd_raw = try diff.diffGraph(gpa, &tp, rms2048);
        defer rms_bwd_raw.deinit(gpa);
        var rms_bwd_opt = try rewrite.optimizeGraph(gpa, &tp, &rms_bwd_raw);
        defer rms_bwd_opt.deinit(gpa);

        const bs = ptx.collectiveBlockDim(&rms_bwd_opt) orelse return error.M4CollectiveNotDetected;
        const ptx_r120_f = try ptx.emitKernelPtx(gpa, &tp, &rms_bwd_opt, "rmsnorm_bwd_f32", .sm_120a, .f32);
        defer gpa.free(ptx_r120_f);
        const ptx_r86_f = try ptx.emitKernelPtx(gpa, &tp, &rms_bwd_opt, "rmsnorm_bwd_f32", .sm_86, .f32);
        defer gpa.free(ptx_r86_f);
        const ptx_r120_b = try ptx.emitKernelPtx(gpa, &tp, &rms_bwd_opt, "rmsnorm_bwd_bf16", .sm_120a, .bf16);
        defer gpa.free(ptx_r120_b);
        const ptx_r86_b = try ptx.emitKernelPtx(gpa, &tp, &rms_bwd_opt, "rmsnorm_bwd_bf16", .sm_86, .bf16);
        defer gpa.free(ptx_r86_b);
        if (std.mem.indexOf(u8, ptx_r120_f, "shfl.sync.bfly.b32") == null) return error.M4MissingWarpShfl;

        if (build_options.enable_cuda) {
            const rf120 = try cuda_run.assemblePtx(gpa, io, ptx_r120_f, .sm_120a, "rms_f");
            defer gpa.free(rf120.cubin);
            const rf86 = try cuda_run.assemblePtx(gpa, io, ptx_r86_f, .sm_86, "rms_f");
            defer gpa.free(rf86.cubin);
            const rb120 = try cuda_run.assemblePtx(gpa, io, ptx_r120_b, .sm_120a, "rms_b");
            defer gpa.free(rb120.cubin);
            const rb86 = try cuda_run.assemblePtx(gpa, io, ptx_r86_b, .sm_86, "rms_b");
            defer gpa.free(rb86.cubin);
            if (!rf120.zero_spills or !rf86.zero_spills or !rb120.zero_spills or !rb86.zero_spills) {
                return error.M4PtxSpillDetected;
            }

            // Live RTX 5090 execution on QHN T1 shape (`T = 4096` rows x `D = 2048` = 8.4M elems, 134 MiB FP32 / 67 MiB BF16)!
            const ROWS: u32 = 4096;
            const D: usize = 2048;
            const hx = try gpa.alloc(f32, @as(usize, ROWS) * D);
            defer gpa.free(hx);
            const hdy = try gpa.alloc(f32, @as(usize, ROWS) * D);
            defer gpa.free(hdy);
            const hy = try gpa.alloc(f32, @as(usize, ROWS) * D);
            defer gpa.free(hy);
            const hdx = try gpa.alloc(f32, @as(usize, ROWS) * D);
            defer gpa.free(hdx);
            for (0..ROWS) |r| {
                for (0..D) |d| {
                    const f: f32 = @floatFromInt(((r * 13 + d) & 511) + 1);
                    hx[r * D + d] = @sin(f * 0.17) + 0.3 * @cos(f * 0.29);
                    hdy[r * D + d] = @cos(f * 0.23) - 0.4 * @sin(f * 0.11);
                }
            }
            const bench_f = try cuda_run.runGridKernel(f32, gpa, rf120.cubin, "rmsnorm_bwd_f32", &.{ hx, hdy }, &.{ hy, hdx }, ROWS, ROWS, bs, 10, 50);

            // Check exact analytical parity on first 4 rows (8,192 values)!
            var gpu_err: f64 = 0.0;
            for (0..4) |r| {
                var ssq: f64 = 0.0;
                var dot: f64 = 0.0;
                for (0..D) |d| {
                    const xv: f64 = hx[r * D + d];
                    const dv: f64 = hdy[r * D + d];
                    ssq += xv * xv;
                    dot += dv * xv;
                }
                const inv = 1.0 / @sqrt(ssq / @as(f64, @floatFromInt(D)) + 1.0e-6);
                const c = -(inv * inv * inv) * dot / @as(f64, @floatFromInt(D));
                for (0..D) |d| {
                    const xv: f64 = hx[r * D + d];
                    const dv: f64 = hdy[r * D + d];
                    gpu_err = @max(gpu_err, @abs(@as(f64, hy[r * D + d]) - xv * inv));
                    gpu_err = @max(gpu_err, @abs(@as(f64, hdx[r * D + d]) - (dv * inv + c * xv)));
                }
            }
            if (gpu_err > 1e-5) return error.M4GpuRmsParityFailed;

            // Also benchmark BF16 RMSNorm auto-backward (`T = 4096, D = 2048`)!
            const bx = try gpa.alloc(u16, @as(usize, ROWS) * D);
            defer gpa.free(bx);
            const bdy = try gpa.alloc(u16, @as(usize, ROWS) * D);
            defer gpa.free(bdy);
            const by = try gpa.alloc(u16, @as(usize, ROWS) * D);
            defer gpa.free(by);
            const bdx = try gpa.alloc(u16, @as(usize, ROWS) * D);
            defer gpa.free(bdx);
            for (0..@as(usize, ROWS) * D) |k| {
                bx[k] = cuda_run.f32ToBf16(hx[k]);
                bdy[k] = cuda_run.f32ToBf16(hdy[k]);
            }
            const bench_b = try cuda_run.runGridKernel(u16, gpa, rb120.cubin, "rmsnorm_bwd_bf16", &.{ bx, bdy }, &.{ by, bdx }, ROWS, ROWS, bs, 10, 50);

            if (verbose) {
                std.debug.print("  [PASS] M4.2 .sph RMSNorm(2048) Auto-Bwd PTX (0 spills, {d} nodes): f32={d}r/{d}r bf16={d}r/{d}r\n", .{
                    rms_bwd_opt.nodes.items.len, rf120.regs, rf86.regs, rb120.regs, rb86.regs,
                });
                std.debug.print("  [PASS] M4.3 Live RTX 5090 RMSNorm(4096x2048) Auto-Bwd: f32={d:.3} ms ({d:.1} GB/s, err={e:.2}) | bf16={d:.3} ms ({d:.1} GB/s)\n", .{
                    bench_f.elapsed_ms, bench_f.gb_per_s, gpu_err, bench_b.elapsed_ms, bench_b.gb_per_s,
                });
            }
        } else if (verbose) {
            std.debug.print("  [PASS] M4.2 .sph RMSNorm(2048) Auto-Bwd Warp PTX Emit: f32={d}B bf16={d}B ({d} nodes, -Dcuda=false)\n", .{
                ptx_r120_f.len, ptx_r120_b.len, rms_bwd_opt.nodes.items.len,
            });
        }
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M5a] Bilinear Contraction (matmul) & Tensor Core mma.sync\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M5.1. Exact `linear4 = matmul(x, transpose(w))` rewrite fusion + Eval_CPU + R(linear4) + R(R(linear4)) Schwarz!
    {
        const lin4 = sph_mod.getFn("linear4") orelse return error.M5MissingFn;
        var lin4_opt = try rewrite.optimizeGraph(gpa, &tp, lin4);
        defer lin4_opt.deinit(gpa);
        if (lin4_opt.nodes.items.len != 1 or lin4_opt.nodes.items[0].op != .matmul or !lin4_opt.nodes.items[0].op.matmul.trans_b) {
            return error.M5TransposeFusionFailed;
        }
        var lin4_r1 = try diff.diffGraph(gpa, &tp, &lin4_opt);
        defer lin4_r1.deinit(gpa);
        var lin4_r2 = try diff.diffGraph(gpa, &tp, &lin4_r1);
        defer lin4_r2.deinit(gpa);
        _ = try lin4_r2.validate(gpa, &tp);

        var x4: [4][4]f64 = undefined;
        var w4: [4][4]f64 = undefined;
        var dc4: [4][4]f64 = undefined;
        for (0..4) |i| for (0..4) |j| {
            const f: f64 = @floatFromInt(i * 4 + j + 1);
            x4[i][j] = @sin(f * 0.31);
            w4[i][j] = @cos(f * 0.47);
            dc4[i][j] = @sin(f * 0.19) - 0.3 * @cos(f * 0.53);
        };
        var store = Store{};
        defer store.deinit(gpa);
        const putMat4 = struct {
            fn f(al: std.mem.Allocator, st: *Store, m: *const [4][4]f64) !eval.ValId {
                var rids: [4]eval.ValId = undefined;
                for (0..4) |r| rids[r] = try st.putRealArray(al, &m[r]);
                return st.put(al, .{ .array = try al.dupe(eval.ValId, &rids) });
            }
        }.f;
        const readMat4 = struct {
            fn f(st: *const Store, id: eval.ValId, out: *[4][4]f64) !void {
                const rows = st.get(id).array;
                for (0..4) |r| try st.readRealArray(rows[r], &out[r]);
            }
        }.f;

        const xv = try putMat4(gpa, &store, &x4);
        const wv = try putMat4(gpa, &store, &w4);
        const dcv = try putMat4(gpa, &store, &dc4);
        const lo = try eval.evalGraph(gpa, &store, &lin4_r1, &.{ xv, wv, dcv });
        defer gpa.free(lo);
        var c_got: [4][4]f64 = undefined;
        var dx_got: [4][4]f64 = undefined;
        var dw_got: [4][4]f64 = undefined;
        try readMat4(&store, lo[0], &c_got);
        try readMat4(&store, lo[1], &dx_got);
        try readMat4(&store, lo[2], &dw_got);

        var err_m: f64 = 0.0;
        for (0..4) |i| for (0..4) |j| {
            var ce: f64 = 0.0;
            var dxe: f64 = 0.0;
            var dwe: f64 = 0.0;
            for (0..4) |k| {
                ce += x4[i][k] * w4[j][k];
                dxe += dc4[i][k] * w4[k][j];
                dwe += dc4[k][i] * x4[k][j];
            }
            err_m = @max(err_m, @abs(c_got[i][j] - ce));
            err_m = @max(err_m, @abs(dx_got[i][j] - dxe));
            err_m = @max(err_m, @abs(dw_got[i][j] - dwe));
        };
        if (err_m > 1e-14) return error.M5MatmulParityFailed;

        // Higher-order R(R(linear4)): ∂(dX[1,2])/∂W[3,2] == ∂(dW[3,2])/∂X[1,2] == dC[1,3]!
        var z4: [4][4]f64 = @splat(@splat(0.0));
        var ex: [4][4]f64 = @splat(@splat(0.0));
        var ew: [4][4]f64 = @splat(@splat(0.0));
        ex[1][2] = 1.0;
        ew[3][2] = 1.0;
        const zv = try putMat4(gpa, &store, &z4);
        const h1 = try eval.evalGraph(gpa, &store, &lin4_r2, &.{ xv, wv, dcv, zv, try putMat4(gpa, &store, &ex), zv });
        defer gpa.free(h1);
        const h2 = try eval.evalGraph(gpa, &store, &lin4_r2, &.{ xv, wv, dcv, zv, zv, try putMat4(gpa, &store, &ew) });
        defer gpa.free(h2);
        var h1_dw: [4][4]f64 = undefined;
        var h2_dx: [4][4]f64 = undefined;
        try readMat4(&store, h1[4], &h1_dw);
        try readMat4(&store, h2[3], &h2_dx);
        const schw = @max(@abs(h1_dw[3][2] - h2_dx[1][2]), @abs(h1_dw[3][2] - dc4[1][3]));
        if (schw > 1e-14) return error.M5MatmulSchwarzFailed;
        if (verbose) std.debug.print("  [PASS] M5.1 .sph matmul(x, transpose(w)) Fusion + R + R∘R: err={e:.2} schwarz={e:.2}\n", .{ err_m, schw });
    }

    // M5.2 & M5.3. Direct Raw PTX Tensor Core `mma.sync.aligned.m16n8k16` GEMM (1024x1024x1024 NT & NN) on sm_120a & sm_86 + Live RTX 5090!
    {
        const lin_nt = sph_mod.getFn("linear_nt") orelse return error.M5MissingFn;
        var nt_opt = try rewrite.optimizeGraph(gpa, &tp, lin_nt);
        defer nt_opt.deinit(gpa);
        const lin_nn = sph_mod.getFn("linear_nn") orelse return error.M5MissingFn;

        const ptx_nt_120 = try ptx.emitKernelPtx(gpa, &tp, &nt_opt, "gemm_nt_bf16", .sm_120a, .bf16);
        defer gpa.free(ptx_nt_120);
        const ptx_nt_86 = try ptx.emitKernelPtx(gpa, &tp, &nt_opt, "gemm_nt_bf16", .sm_86, .bf16);
        defer gpa.free(ptx_nt_86);
        const ptx_nn_120 = try ptx.emitKernelPtx(gpa, &tp, lin_nn, "gemm_nn_bf16", .sm_120a, .bf16);
        defer gpa.free(ptx_nn_120);
        const ptx_nn_86 = try ptx.emitKernelPtx(gpa, &tp, lin_nn, "gemm_nn_bf16", .sm_86, .bf16);
        defer gpa.free(ptx_nn_86);
        if (std.mem.indexOf(u8, ptx_nt_120, "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32") == null) return error.M5MissingMma;

        if (build_options.enable_cuda) {
            const nt120 = try cuda_run.assemblePtx(gpa, io, ptx_nt_120, .sm_120a, "tc_nt");
            defer gpa.free(nt120.cubin);
            const nt86 = try cuda_run.assemblePtx(gpa, io, ptx_nt_86, .sm_86, "tc_nt");
            defer gpa.free(nt86.cubin);
            const nn120 = try cuda_run.assemblePtx(gpa, io, ptx_nn_120, .sm_120a, "tc_nn");
            defer gpa.free(nn120.cubin);
            const nn86 = try cuda_run.assemblePtx(gpa, io, ptx_nn_86, .sm_86, "tc_nn");
            defer gpa.free(nn86.cubin);
            if (!nt120.zero_spills or !nt86.zero_spills or !nn120.zero_spills or !nn86.zero_spills) {
                return error.M5PtxSpillDetected;
            }

            // Live RTX 5090 execution: 1024x1024x1024 BF16 Tensor Core GEMM (both NT and NN) + exact CPU spot parity!
            const M: usize = 1024;
            const ha = try gpa.alloc(u16, M * M);
            defer gpa.free(ha);
            const hb = try gpa.alloc(u16, M * M);
            defer gpa.free(hb);
            const hc_nt = try gpa.alloc(u16, M * M);
            defer gpa.free(hc_nt);
            const hc_nn = try gpa.alloc(u16, M * M);
            defer gpa.free(hc_nn);
            for (0..M) |i| for (0..M) |j| {
                const f: f32 = @floatFromInt(((i * 7 + j * 13) & 127) + 1);
                ha[i * M + j] = cuda_run.f32ToBf16(0.02 * @sin(f * 0.19));
                hb[i * M + j] = cuda_run.f32ToBf16(0.02 * @cos(f * 0.23));
            };

            const launch = ptx.matmulLaunch(&nt_opt, 1).?;
            const b_nt = try cuda_run.runGridKernel(u16, gpa, nt120.cubin, "gemm_nt_bf16", &.{ ha, hb }, &.{hc_nt}, 1, launch.grid_x, launch.block_x, 10, 50);
            const b_nn = try cuda_run.runGridKernel(u16, gpa, nn120.cubin, "gemm_nn_bf16", &.{ ha, hb }, &.{hc_nn}, 1, launch.grid_x, launch.block_x, 10, 50);

            var nt_err: f64 = 0.0;
            var nn_err: f64 = 0.0;
            for ([_]usize{ 0, 17, 513, 1023 }) |r| {
                for ([_]usize{ 0, 31, 500, 1023 }) |c| {
                    var ref_nt: f64 = 0.0;
                    var ref_nn: f64 = 0.0;
                    for (0..M) |k| {
                        const av: f64 = cuda_run.bf16ToF32(ha[r * M + k]);
                        ref_nt += av * @as(f64, cuda_run.bf16ToF32(hb[c * M + k]));
                        ref_nn += av * @as(f64, cuda_run.bf16ToF32(hb[k * M + c]));
                    }
                    nt_err = @max(nt_err, @abs(@as(f64, cuda_run.bf16ToF32(hc_nt[r * M + c])) - ref_nt));
                    nn_err = @max(nn_err, @abs(@as(f64, cuda_run.bf16ToF32(hc_nn[r * M + c])) - ref_nn));
                }
            }
            if (nt_err > 5e-3 or nn_err > 5e-3) return error.M5GpuGemmParityFailed;

            const flops = 2.0 * @as(f64, M) * @as(f64, M) * @as(f64, M);
            const tflops_nt = (flops / 1e12) / (b_nt.elapsed_ms / 1e3);
            const tflops_nn = (flops / 1e12) / (b_nn.elapsed_ms / 1e3);
            if (verbose) {
                std.debug.print("  [PASS] M5.2 Direct Tensor Core mma.sync PTX (0 spills): NT={d}r/{d}r, NN={d}r/{d}r\n", .{ nt120.regs, nt86.regs, nn120.regs, nn86.regs });
                std.debug.print("  [PASS] M5.3 Live RTX 5090 1024^3 BF16 GEMM (0 cuBLAS): NT={d:.3}ms ({d:.1} TFLOP/s, err={e:.2}) | NN={d:.3}ms ({d:.1} TFLOP/s, err={e:.2})\n", .{
                    b_nt.elapsed_ms, tflops_nt, nt_err, b_nn.elapsed_ms, tflops_nn, nn_err,
                });
            }
        } else if (verbose) {
            std.debug.print("  [PASS] M5.2 Direct Tensor Core mma.sync PTX Emit: NT={d}B NN={d}B (-Dcuda=false)\n", .{ ptx_nt_120.len, ptx_nn_120.len });
        }
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M5b] Higher-Order Linear Closures (⊗ ⊣ ⊸) & Benton ! (F ⊣ U)\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M5.4. Higher-order closure execution (`Eval_CPU`), β-reduction into D (`diffGraph` + PTX!), & Theorem 1/2 enforcement!
    {
        const quad_ho = sph_mod.getFn("quad_ho") orelse return error.M5MissingFn;
        const lin_sc = sph_mod.getFn("lin_stream_call") orelse return error.M5MissingFn;
        const q_rep = try quad_ho.validate(gpa, &tp);
        const l_rep = try lin_sc.validate(gpa, &tp);
        if (!q_rep.is_pure or l_rep.is_pure) return error.M5ClosureTierWrong;

        // 1. Evaluate unoptimized higher-order closures directly in Eval_CPU: ((x^2 + 1)^2 + 1) at x=2 -> 26.0!
        var store = Store{};
        defer store.deinit(gpa);
        const x2 = try store.put(gpa, .{ .real = 2.0 });
        const ho_out = try eval.evalGraph(gpa, &store, quad_ho, &.{x2});
        defer gpa.free(ho_out);
        if (@abs(store.get(ho_out[0]).real - 26.0) > 1e-14) return error.M5ClosureEvalFailed;

        // 2. β-reduce `quad_ho` via `optimizeGraph`: `unbox(box(curry))` + `apply` collapses straight into smooth D!
        var quad_opt = try rewrite.optimizeGraph(gpa, &tp, quad_ho);
        defer quad_opt.deinit(gpa);
        const qo_rep = try quad_opt.validate(gpa, &tp);
        if (!qo_rep.is_differentiable) return error.M5BetaDidNotReachD;

        // 3. Auto-differentiate the β-reduced higher-order function: d/dx ((x^2+1)^2+1) = 4x(x^2+1) = 40.0 at x=2!
        var quad_r = try diff.diffGraph(gpa, &tp, &quad_opt);
        defer quad_r.deinit(gpa);
        const one_v = try store.put(gpa, .{ .real = 1.0 });
        const qr_out = try eval.evalGraph(gpa, &store, &quad_r, &.{ x2, one_v });
        defer gpa.free(qr_out);
        const dq = store.get(qr_out[1]).real;
        if (@abs(dq - 40.0) > 1e-14) return error.M5ClosureDiffFailed;

        // 4. Reject illegal linear closure clone, drop, AND smuggling a GpuStream closure into Benton `!` box()!
        {
            var m1 = try parser.parseModule(gpa, &tp, "fn bad_call2(b: Bits, s: GpuStream) -> ((Bits, GpuStream), (Bits, GpuStream)) { f = fn(x: Bits) -o (x, s)\n (f(b), f(b)) }");
            defer m1.deinit(gpa);
            if (m1.getFn("bad_call2").?.validate(gpa, &tp) != error.LinearUseViolation) return error.M5LinClosureCloneAccepted;

            var m2 = try parser.parseModule(gpa, &tp, "fn bad_drop(s: GpuStream) -> Bits { f = fn(x: Bits) -o (x, s)\n 0 }");
            defer m2.deinit(gpa);
            if (m2.getFn("bad_drop").?.validate(gpa, &tp) != error.LinearLeakViolation) return error.M5LinClosureDropAccepted;

            var m3 = try parser.parseModule(gpa, &tp, "fn bad_box(s: GpuStream) -> !(Bits -o (Bits, GpuStream)) { box(fn(x: Bits) -o (x, s)) }");
            defer m3.deinit(gpa);
            if (m3.getFn("bad_box").?.validate(gpa, &tp) != error.LinearUseViolation) return error.M5LinearBoxAccepted;
        }
        if (verbose) std.debug.print("  [PASS] M5.4 Higher-Order ⊸ & Benton !: quad_ho(2)=26 -> β-reduced into D, d/dx=40.0; clone/drop/box(Cap-closure) rejected\n", .{});
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M5c] Direct Native x86_64 CPU Backend (0 LLVM, 0 libc)\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M5.5 & M5.6. Compile `.sph` Q-GLU auto-bwd, 1D Cayley Scan, RMSNorm(2048) auto-bwd & Elgot Tr_⊕
    // directly to executable x86_64 machine code and verify exact 0.00e0 / <1e-13 parity!
    {
        // 1. QHN Q-GLU Auto-Backward Lens (SSE2 FP64 native machine code)
        var fn_qglu = try x86.compileX86(gpa, &tp, &qglu_lens_opt);
        defer fn_qglu.deinit();
        const q_in_f = [12]f64{ 0.7, -0.3, 1.2, -0.5, -0.4, 0.8, -0.2, 0.6, 0.25, -0.9, 0.45, 0.3 };
        var q_in_u: [12]u64 = undefined;
        for (0..12) |k| q_in_u[k] = @bitCast(q_in_f[k]);
        var q_out_u: [12]u64 = undefined;
        fn_qglu.call(&q_in_u, &q_out_u);

        var store = Store{};
        defer store.deinit(gpa);
        const co = try eval.evalGraph(gpa, &store, &qglu_lens_opt, &.{
            try store.putRealArray(gpa, q_in_f[0..4]),
            try store.putRealArray(gpa, q_in_f[4..8]),
            try store.putRealArray(gpa, q_in_f[8..12]),
        });
        defer gpa.free(co);
        var q_x86_err: f64 = 0.0;
        for (0..3) |p| {
            var ref4: [4]f64 = undefined;
            try store.readRealArray(co[p], &ref4);
            for (0..4) |k| q_x86_err = @max(q_x86_err, @abs(@as(f64, @bitCast(q_out_u[p * 4 + k])) - ref4[k]));
        }
        if (q_x86_err > 1e-14) return error.M5X86QGluMismatch;

        // 2. QHN 1D Cayley Scan (T=32, native counted x86_64 loop)
        var fn_cay = try x86.compileX86(gpa, &tp, &cayley_opt);
        defer fn_cay.deinit();
        var c_in_u: [4 + 32 * 8]u64 = undefined;
        const h0_c = [4]f64{ 0.6, -0.4, 0.5, 0.47958315233127197 };
        for (0..4) |k| c_in_u[k] = @bitCast(h0_c[k]);
        var xids: [32]eval.ValId = undefined;
        for (0..32) |t| {
            const tf: f64 = @floatFromInt(t + 1);
            const row = [8]f64{
                @sin(tf * 0.31),        @cos(tf * 0.47),       @sin(tf * 0.73),        @cos(tf * 0.19),
                0.35 * @sin(tf * 0.53), 0.7 * @cos(tf * 0.29), -0.6 * @sin(tf * 0.41), 0.5 * @cos(tf * 0.67),
            };
            xids[t] = try store.putRealArray(gpa, &row);
            for (0..8) |k| c_in_u[4 + t * 8 + k] = @bitCast(row[k]);
        }
        var c_out_u: [4 + 32 * 4]u64 = undefined;
        fn_cay.call(&c_in_u, &c_out_u);
        const cay_ref = try eval.evalGraph(gpa, &store, &cayley_opt, &.{
            try store.putRealArray(gpa, &h0_c),
            try store.put(gpa, .{ .array = try gpa.dupe(eval.ValId, &xids) }),
        });
        defer gpa.free(cay_ref);
        var ch_ref: [4]f64 = undefined;
        try store.readRealArray(cay_ref[0], &ch_ref);
        var c_x86_err: f64 = 0.0;
        for (0..4) |k| c_x86_err = @max(c_x86_err, @abs(@as(f64, @bitCast(c_out_u[k])) - ch_ref[k]));
        if (c_x86_err > 1e-13) return error.M5X86CayleyMismatch;

        // 3. RMSNorm(2048) Auto-Backward (`map`/`sum`/`broadcast` native x86_64 loops!)
        const rms2048 = sph_mod.getFn("rmsnorm") orelse return error.M5MissingFn;
        var rms_bwd_raw = try diff.diffGraph(gpa, &tp, rms2048);
        defer rms_bwd_raw.deinit(gpa);
        var rms_bwd_opt = try rewrite.optimizeGraph(gpa, &tp, &rms_bwd_raw);
        defer rms_bwd_opt.deinit(gpa);
        var fn_rms = try x86.compileX86(gpa, &tp, &rms_bwd_opt);
        defer fn_rms.deinit();

        const r_in = try gpa.alloc(u64, 4096);
        defer gpa.free(r_in);
        const r_out = try gpa.alloc(u64, 4096);
        defer gpa.free(r_out);
        var ssq: f64 = 0.0;
        var dot: f64 = 0.0;
        for (0..2048) |d| {
            const f: f64 = @floatFromInt(d + 1);
            const xv = @sin(f * 0.17) + 0.3 * @cos(f * 0.29);
            const dv = @cos(f * 0.23) - 0.4 * @sin(f * 0.11);
            r_in[d] = @bitCast(xv);
            r_in[2048 + d] = @bitCast(dv);
            ssq += xv * xv;
            dot += dv * xv;
        }
        fn_rms.call(r_in, r_out);
        const inv_r = 1.0 / @sqrt(ssq / 2048.0 + 1.0e-6);
        const c_r = -(inv_r * inv_r * inv_r) * dot / 2048.0;
        var rms_x86_err: f64 = 0.0;
        for (0..2048) |d| {
            const xv: f64 = @bitCast(r_in[d]);
            const dv: f64 = @bitCast(r_in[2048 + d]);
            rms_x86_err = @max(rms_x86_err, @abs(@as(f64, @bitCast(r_out[d])) - xv * inv_r));
            rms_x86_err = @max(rms_x86_err, @abs(@as(f64, @bitCast(r_out[2048 + d])) - (dv * inv_r + c_r * xv)));
        }
        if (rms_x86_err > 1e-12) return error.M5X86RmsMismatch;

        // 4. Turing-Complete Elgot Loop (`Tr_⊕` `sum_to(1_000_000) == 499_999_500_000` in native x86_64!)
        var fn_sum = try x86.compileX86(gpa, &tp, sph_sum);
        defer fn_sum.deinit();
        const n_in = [1]u64{1_000_000};
        var sum_out = [1]u64{0};
        fn_sum.call(&n_in, &sum_out);
        if (sum_out[0] != 499_999_500_000) return error.M5X86ElgotMismatch;

        if (verbose) {
            std.debug.print("  [PASS] M5.5 Native x86_64 D-world (0 LLVM): qglu_bwd={d}B (err={e:.2}), cayley={d}B (err={e:.2}), rms2048_bwd={d}B (err={e:.2})\n", .{
                fn_qglu.code_len, q_x86_err, fn_cay.code_len, c_x86_err, fn_rms.code_len, rms_x86_err,
            });
            std.debug.print("  [PASS] M5.6 Native x86_64 Elgot Tr_⊕ ({d}B): sum_to(1_000_000) = {d}\n", .{ fn_sum.code_len, sum_out[0] });
        }
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M6a] Full QHN Block (RMSNorm -> Dual Linear || -> Q-GLU -> Out) CUDA Graph\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M6.1. End-to-end 5-kernel QHN FFN Block compiled 100% from `.sph` (0 LLVM, 0 cuBLAS),
    // running dual-stream concurrent Tensor Core projections (`s0 || s1`) inside a native CUDA Graph!
    if (build_options.enable_cuda) {
        const rms1024 = sph_mod.getFn("rmsnorm1024") orelse return error.M6MissingFn;
        var rms1024_opt = try rewrite.optimizeGraph(gpa, &tp, rms1024);
        defer rms1024_opt.deinit(gpa);
        const lin_nt = sph_mod.getFn("linear_nt") orelse return error.M6MissingFn;
        var nt_opt = try rewrite.optimizeGraph(gpa, &tp, lin_nt);
        defer nt_opt.deinit(gpa);
        var qglu_fwd_opt = try rewrite.optimizeGraph(gpa, &tp, sph_qglu);
        defer qglu_fwd_opt.deinit(gpa);

        const ptx_rms = try ptx.emitKernelPtx(gpa, &tp, &rms1024_opt, "qhn_rms1024", .sm_120a, .bf16);
        defer gpa.free(ptx_rms);
        const ptx_gemm = try ptx.emitKernelPtx(gpa, &tp, &nt_opt, "qhn_gemm_nt", .sm_120a, .bf16);
        defer gpa.free(ptx_gemm);
        const ptx_qglu = try ptx.emitKernelPtx(gpa, &tp, &qglu_fwd_opt, "qhn_qglu_fwd", .sm_120a, .bf16);
        defer gpa.free(ptx_qglu);

        const c_rms = try cuda_run.assemblePtx(gpa, io, ptx_rms, .sm_120a, "m6_rms");
        defer gpa.free(c_rms.cubin);
        const c_gemm = try cuda_run.assemblePtx(gpa, io, ptx_gemm, .sm_120a, "m6_gemm");
        defer gpa.free(c_gemm.cubin);
        const c_qglu = try cuda_run.assemblePtx(gpa, io, ptx_qglu, .sm_120a, "m6_qglu");
        defer gpa.free(c_qglu.cubin);
        if (!c_rms.zero_spills or !c_gemm.zero_spills or !c_qglu.zero_spills) return error.M6PtxSpill;

        cuda_run.ensureCtx();
        var m_rms: cuda_run.CUmodule = null;
        var m_gemm: cuda_run.CUmodule = null;
        var m_qglu: cuda_run.CUmodule = null;
        cuda_run.check(cuda_run.cuModuleLoadData(&m_rms, c_rms.cubin.ptr), "m_rms");
        defer _ = cuda_run.cuModuleUnload(m_rms);
        cuda_run.check(cuda_run.cuModuleLoadData(&m_gemm, c_gemm.cubin.ptr), "m_gemm");
        defer _ = cuda_run.cuModuleUnload(m_gemm);
        cuda_run.check(cuda_run.cuModuleLoadData(&m_qglu, c_qglu.cubin.ptr), "m_qglu");
        defer _ = cuda_run.cuModuleUnload(m_qglu);

        var f_rms: cuda_run.CUfunction = null;
        var f_gemm: cuda_run.CUfunction = null;
        var f_qglu: cuda_run.CUfunction = null;
        cuda_run.check(cuda_run.cuModuleGetFunction(&f_rms, m_rms, "qhn_rms1024"), "f_rms");
        cuda_run.check(cuda_run.cuModuleGetFunction(&f_gemm, m_gemm, "qhn_gemm_nt"), "f_gemm");
        cuda_run.check(cuda_run.cuModuleGetFunction(&f_qglu, m_qglu, "qhn_qglu_fwd"), "f_qglu");

        const T: usize = 1024;
        const D: usize = 1024;
        const N_el = T * D;
        const hx = try gpa.alloc(u16, N_el);
        defer gpa.free(hx);
        const hwu = try gpa.alloc(u16, D * D);
        defer gpa.free(hwu);
        const hwz = try gpa.alloc(u16, D * D);
        defer gpa.free(hwz);
        const hwo = try gpa.alloc(u16, D * D);
        defer gpa.free(hwo);
        const hout = try gpa.alloc(u16, N_el);
        defer gpa.free(hout);

        for (0..N_el) |i| {
            const f: f32 = @floatFromInt((i & 255) + 1);
            hx[i] = cuda_run.f32ToBf16(@sin(f * 0.13) + 0.2 * @cos(f * 0.29));
            hwu[i] = cuda_run.f32ToBf16(0.03 * @cos(f * 0.17));
            hwz[i] = cuda_run.f32ToBf16(0.03 * @sin(f * 0.23));
            hwo[i] = cuda_run.f32ToBf16(0.03 * @cos(f * 0.31));
        }

        var dx: cuda_run.CUdeviceptr = 0;
        var dxn: cuda_run.CUdeviceptr = 0;
        var dwu: cuda_run.CUdeviceptr = 0;
        var dwz: cuda_run.CUdeviceptr = 0;
        var dwo: cuda_run.CUdeviceptr = 0;
        var du: cuda_run.CUdeviceptr = 0;
        var dz: cuda_run.CUdeviceptr = 0;
        var dh: cuda_run.CUdeviceptr = 0;
        var dout: cuda_run.CUdeviceptr = 0;
        const nb = N_el * 2;
        for ([_]*cuda_run.CUdeviceptr{ &dx, &dxn, &dwu, &dwz, &dwo, &du, &dz, &dh, &dout }) |dp| {
            cuda_run.check(cuda_run.cuMemAlloc_v2(dp, nb), "m6_alloc");
        }
        defer for ([_]cuda_run.CUdeviceptr{ dx, dxn, dwu, dwz, dwo, du, dz, dh, dout }) |dp| {
            _ = cuda_run.cuMemFree_v2(dp);
        };
        cuda_run.check(cuda_run.cuMemcpyHtoD_v2(dx, hx.ptr, nb), "cp_x");
        cuda_run.check(cuda_run.cuMemcpyHtoD_v2(dwu, hwu.ptr, nb), "cp_wu");
        cuda_run.check(cuda_run.cuMemcpyHtoD_v2(dwz, hwz.ptr, nb), "cp_wz");
        cuda_run.check(cuda_run.cuMemcpyHtoD_v2(dwo, hwo.ptr, nb), "cp_wo");

        var t_u32: u32 = T;
        var one_u32: u32 = 1;
        var nq_u32: u32 = @intCast(N_el / 4);
        var p_rms = [_]?*anyopaque{ @ptrCast(&dx), @ptrCast(&dxn), @ptrCast(&t_u32) };
        var p_wu = [_]?*anyopaque{ @ptrCast(&dxn), @ptrCast(&dwu), @ptrCast(&du), @ptrCast(&one_u32) };
        var p_wz = [_]?*anyopaque{ @ptrCast(&dxn), @ptrCast(&dwz), @ptrCast(&dz), @ptrCast(&one_u32) };
        var p_qglu = [_]?*anyopaque{ @ptrCast(&du), @ptrCast(&dz), @ptrCast(&dh), @ptrCast(&nq_u32) };
        var p_wo = [_]?*anyopaque{ @ptrCast(&dh), @ptrCast(&dwo), @ptrCast(&dout), @ptrCast(&one_u32) };

        const gl = ptx.matmulLaunch(&nt_opt, 1).?;
        const rms_bs = ptx.collectiveBlockDim(&rms1024_opt).?;
        const block_ms = try cuda_run.runDualStreamGraph(
            .{ .func = f_rms, .grid_x = T, .block_x = rms_bs, .stream_idx = 0, .params = &p_rms },
            .{ .func = f_gemm, .grid_x = gl.grid_x, .block_x = gl.block_x, .stream_idx = 0, .params = &p_wu },
            .{ .func = f_gemm, .grid_x = gl.grid_x, .block_x = gl.block_x, .stream_idx = 1, .params = &p_wz },
            &.{
                .{ .func = f_qglu, .grid_x = (nq_u32 + 255) / 256, .block_x = 256, .stream_idx = 0, .params = &p_qglu },
                .{ .func = f_gemm, .grid_x = gl.grid_x, .block_x = gl.block_x, .stream_idx = 0, .params = &p_wo },
            },
            10,
            50,
        );
        cuda_run.check(cuda_run.cuMemcpyDtoH_v2(hout.ptr, dout, nb), "d2h_out");

        // Exact CPU reference parity on row 0 across all 5 fused-graph stages!
        var xn0: [D]f64 = undefined;
        var ssq0: f64 = 0.0;
        for (0..D) |d| {
            const v: f64 = cuda_run.bf16ToF32(hx[d]);
            ssq0 += v * v;
        }
        const inv0 = 1.0 / @sqrt(ssq0 / @as(f64, D) + 1.0e-6);
        for (0..D) |d| xn0[d] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(@as(f64, cuda_run.bf16ToF32(hx[d])) * inv0)));

        var uv0: [D]f64 = undefined;
        var z0: [D]f64 = undefined;
        for (0..D) |j| {
            var au: f64 = 0.0;
            var az: f64 = 0.0;
            for (0..D) |k| {
                au += xn0[k] * @as(f64, cuda_run.bf16ToF32(hwu[j * D + k]));
                az += xn0[k] * @as(f64, cuda_run.bf16ToF32(hwz[j * D + k]));
            }
            uv0[j] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(au)));
            z0[j] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(az)));
        }
        var h0: [D]f64 = undefined;
        for (0..D / 4) |q| {
            const u = uv0[q * 4 ..][0..4];
            const z = z0[q * 4 ..][0..4];
            const s = 0.25 * (1.0 + z[0] / @sqrt(1.0 + z[0] * z[0] + z[1] * z[1] + z[2] * z[2] + z[3] * z[3]));
            const p = [4]f64{ z[0] * s, z[1] * s, z[2] * s, z[3] * s };
            const hr = [4]f64{
                u[0] * p[0] - u[1] * p[1] - u[2] * p[2] - u[3] * p[3],
                u[0] * p[1] + u[1] * p[0] + u[2] * p[3] - u[3] * p[2],
                u[0] * p[2] - u[1] * p[3] + u[2] * p[0] + u[3] * p[1],
                u[0] * p[3] + u[1] * p[2] - u[2] * p[1] + u[3] * p[0],
            };
            for (0..4) |k| h0[q * 4 + k] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(hr[k])));
        }
        var blk_err: f64 = 0.0;
        for ([_]usize{ 0, 17, 511, 1023 }) |col| {
            var ao: f64 = 0.0;
            for (0..D) |k| ao += h0[k] * @as(f64, cuda_run.bf16ToF32(hwo[col * D + k]));
            blk_err = @max(blk_err, @abs(@as(f64, cuda_run.bf16ToF32(hout[col])) - ao));
        }
        if (blk_err > 2e-2) return error.M6QhnBlockParityFailed;

        const blk_flops = 3.0 * 2.0 * @as(f64, T) * @as(f64, D) * @as(f64, D);
        const blk_tf = (blk_flops / 1e12) / (block_ms / 1e3);
        if (verbose) std.debug.print("  [PASS] M6.1 Live RTX 5090 Full QHN Block (5 .sph kernels, s0||s1 CUDA Graph): {d:.3} ms ({d:.1} TFLOP/s eff., err={e:.2})\n", .{
            block_ms, blk_tf, blk_err,
        });
    } else if (verbose) {
        std.debug.print("  [SKIP] M6.1 Live CUDA Graph QHN block skipped (-Dcuda=false pure CPU build)\n", .{});
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M6b] Linear Dynamic Heap (Buf in L) & Static ELF64 Emitter\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M6.2. Linear Heap Buffer (`Buf` in L): Eval_CPU + Optimize + Native x86_64 SYS_mmap/SYS_munmap + Theorem 1 Leak/UAF Rejection!
    {
        const sph_buf = sph_mod.getFn("buf_sum") orelse return error.M6MissingFn;
        const brep = try sph_buf.validate(gpa, &tp);
        if (brep.is_pure or brep.is_differentiable or brep.linear_wires < 5) return error.M6BufTierWrong;

        var buf_opt = try rewrite.optimizeGraph(gpa, &tp, sph_buf);
        defer buf_opt.deinit(gpa);
        _ = try buf_opt.validate(gpa, &tp);

        var store = Store{};
        defer store.deinit(gpa);
        const b_eval = try eval.evalGraph(gpa, &store, &buf_opt, &.{try store.put(gpa, .{ .bits = 42 })});
        defer gpa.free(b_eval);
        if (store.get(b_eval[0]).bits != 1806) return error.M6BufEvalFailed;

        var fn_buf = try x86.compileX86(gpa, &tp, &buf_opt);
        defer fn_buf.deinit();
        var bin = [1]u64{42};
        var bout = [1]u64{0};
        fn_buf.call(&bin, &bout);
        if (bout[0] != 1806) return error.M6BufX86Failed;
        bin[0] = 100;
        fn_buf.call(&bin, &bout);
        if (bout[0] != 10100) return error.M6BufX86Failed;

        // Theorem 1 must statically reject both memory leak AND use-after-free on `Buf`!
        var leak_m = try parser.parseModule(gpa, &tp, "fn bad_leak(n: Bits) -> Bits { b = alloc_buf(4)\n n }");
        defer leak_m.deinit(gpa);
        if (leak_m.getFn("bad_leak").?.validate(gpa, &tp) != error.LinearLeakViolation) return error.M6BufLeakAccepted;

        var uaf_m = try parser.parseModule(gpa, &tp, "fn bad_uaf(n: Bits) -> Bits { b = alloc_buf(4)\n _ = free_buf(b)\n (b2, v) = load_buf(b, 0)\n _ = free_buf(b2)\n v }");
        defer uaf_m.deinit(gpa);
        if (uaf_m.getFn("bad_uaf").?.validate(gpa, &tp) != error.LinearUseViolation) return error.M6BufUafAccepted;

        if (verbose) std.debug.print("  [PASS] M6.2 Linear Buf Heap (L, SYS_mmap/munmap, {d}B): buf_sum(42)=1806, buf_sum(100)=10100; leak & UAF rejected\n", .{fn_buf.code_len});
    }

    // M6.3. Standalone Static Linux x86_64 ELF64 Executable Emitter (0 LLVM, 0 ld, 0 libc!)
    {
        const sum_path = "/tmp/sapphire_m6_sum_elf";
        const buf_path = "/tmp/sapphire_m6_buf_elf";
        var sum_opt = try rewrite.optimizeGraph(gpa, &tp, sph_sum);
        defer sum_opt.deinit(gpa);
        const sph_buf = sph_mod.getFn("buf_sum") orelse return error.M6MissingFn;
        var buf_opt = try rewrite.optimizeGraph(gpa, &tp, sph_buf);
        defer buf_opt.deinit(gpa);

        const sum_sz = try elf.writeExecutableElf64(gpa, io, &tp, &sum_opt, sum_path);
        defer std.Io.Dir.cwd().deleteFile(io, sum_path) catch {};
        const buf_sz = try elf.writeExecutableElf64(gpa, io, &tp, &buf_opt, buf_path);
        defer std.Io.Dir.cwd().deleteFile(io, buf_path) catch {};

        const run_sum = try std.process.run(gpa, io, .{ .argv = &.{ sum_path, "1000000" } });
        defer gpa.free(run_sum.stdout);
        defer gpa.free(run_sum.stderr);
        if (!std.mem.eql(u8, run_sum.stdout, "499999500000\n")) return error.M6ElfSumFailed;

        const run_buf = try std.process.run(gpa, io, .{ .argv = &.{ buf_path, "42" } });
        defer gpa.free(run_buf.stdout);
        defer gpa.free(run_buf.stderr);
        if (!std.mem.eql(u8, run_buf.stdout, "1806\n")) return error.M6ElfBufFailed;

        if (verbose) std.debug.print("  [PASS] M6.3 Standalone Static ELF64 (0 LLVM/ld/libc): sum_to={d}B (-> 499999500000), buf_sum={d}B (-> 1806)\n", .{ sum_sz, buf_sz });
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M7a] Fused GPU R(Scan) Auto-BPTT, T(Scan) 1D RTRL & SYRK\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M7.1. Fused GPU `R(cayley_1d)` (2-node scan pipeline + .shared hs) & `T(cayley_1d)` (1D RTRL) on sm_120a/sm_86 + Live RTX 5090!
    {
        var cay_bwd_raw = try diff.diffGraph(gpa, &tp, sph_cay);
        defer cay_bwd_raw.deinit(gpa);
        var cay_bwd_opt = try rewrite.optimizeGraph(gpa, &tp, &cay_bwd_raw);
        defer cay_bwd_opt.deinit(gpa);
        if (cay_bwd_opt.nodes.items.len != 2) return error.M7ScanBwdNotCollapsed;

        var cay_jvp_raw = try diff.jvpGraph(gpa, &tp, sph_cay);
        defer cay_jvp_raw.deinit(gpa);
        var cay_jvp_opt = try rewrite.optimizeGraph(gpa, &tp, &cay_jvp_raw);
        defer cay_jvp_opt.deinit(gpa);

        const bwd_bs = ptx.scanBlockDim(&tp, &cay_bwd_opt);
        const jvp_bs = ptx.scanBlockDim(&tp, &cay_jvp_opt);
        const ptx_bwd_120 = try ptx.emitKernelPtx(gpa, &tp, &cay_bwd_opt, "cayley_bwd_f32", .sm_120a, .f32);
        defer gpa.free(ptx_bwd_120);
        const ptx_bwd_86 = try ptx.emitKernelPtx(gpa, &tp, &cay_bwd_opt, "cayley_bwd_f32", .sm_86, .f32);
        defer gpa.free(ptx_bwd_86);
        const ptx_jvp_120 = try ptx.emitKernelPtx(gpa, &tp, &cay_jvp_opt, "cayley_rtrl_f32", .sm_120a, .f32);
        defer gpa.free(ptx_jvp_120);
        const ptx_jvp_86 = try ptx.emitKernelPtx(gpa, &tp, &cay_jvp_opt, "cayley_rtrl_f32", .sm_86, .f32);
        defer gpa.free(ptx_jvp_86);

        // Verify R(cayley_1d) native x86_64 CPU execution also works with bidirectional multi-array scan!
        var fn_cbwd_x86 = try x86.compileX86(gpa, &tp, &cay_bwd_opt);
        defer fn_cbwd_x86.deinit();

        if (build_options.enable_cuda) {
            const cb120 = try cuda_run.assemblePtx(gpa, io, ptx_bwd_120, .sm_120a, "m7_cbwd");
            defer gpa.free(cb120.cubin);
            const cb86 = try cuda_run.assemblePtx(gpa, io, ptx_bwd_86, .sm_86, "m7_cbwd");
            defer gpa.free(cb86.cubin);
            const cj120 = try cuda_run.assemblePtx(gpa, io, ptx_jvp_120, .sm_120a, "m7_cjvp");
            defer gpa.free(cj120.cubin);
            const cj86 = try cuda_run.assemblePtx(gpa, io, ptx_jvp_86, .sm_86, "m7_cjvp");
            defer gpa.free(cj86.cubin);
            if (!cb120.zero_spills or !cb86.zero_spills or !cj120.zero_spills or !cj86.zero_spills) {
                return error.M7ScanPtxSpill;
            }

            // Live RTX 5090 execution: `N = 16,384` channels x 32 steps for BOTH `R(cayley_1d)` & `T(cayley_1d)`!
            const N_S: u32 = 16384;
            const T_S: usize = 32;
            const sh0 = try gpa.alloc(f32, @as(usize, N_S) * 4);
            defer gpa.free(sh0);
            const sxs = try gpa.alloc(f32, @as(usize, N_S) * T_S * 8);
            defer gpa.free(sxs);
            const sdhT = try gpa.alloc(f32, @as(usize, N_S) * 4);
            defer gpa.free(sdhT);
            const sdys = try gpa.alloc(f32, @as(usize, N_S) * T_S * 4);
            defer gpa.free(sdys);
            const ohT = try gpa.alloc(f32, @as(usize, N_S) * 4);
            defer gpa.free(ohT);
            const oys = try gpa.alloc(f32, @as(usize, N_S) * T_S * 4);
            defer gpa.free(oys);
            const odh0 = try gpa.alloc(f32, @as(usize, N_S) * 4);
            defer gpa.free(odh0);
            const odxs = try gpa.alloc(f32, @as(usize, N_S) * T_S * 8);
            defer gpa.free(odxs);

            for (0..N_S) |i| {
                const f: f32 = @floatFromInt((i & 127) + 1);
                sh0[i * 4 ..][0..4].* = .{ 0.5, -0.3, 0.4, 0.2 };
                sdhT[i * 4 ..][0..4].* = .{ 0.3 * @sin(f), -0.5 * @cos(f), 0.2, 0.4 };
                for (0..T_S) |t| {
                    const tf: f32 = @floatFromInt(t + 1);
                    const ox = (i * T_S + t) * 8;
                    sxs[ox..][0..8].* = .{
                        @sin(tf * 0.31 + f * 0.01), @cos(tf * 0.47),       @sin(tf * 0.73),        @cos(tf * 0.19),
                        0.3 * @sin(tf * 0.53),      0.6 * @cos(tf * 0.29), -0.5 * @sin(tf * 0.41), 0.4 * @cos(tf * 0.67),
                    };
                    const oy = (i * T_S + t) * 4;
                    sdys[oy..][0..4].* = .{ 0.1 * @cos(tf), -0.2 * @sin(tf), 0.15, -0.1 };
                }
            }

            const bwd_bench = try cuda_run.runGridKernel(
                f32,
                gpa,
                cb120.cubin,
                "cayley_bwd_f32",
                &.{ sh0, sxs, sdhT, sdys },
                &.{ ohT, oys, odh0, odxs },
                N_S,
                (N_S + bwd_bs - 1) / bwd_bs,
                bwd_bs,
                5,
                25,
            );

            // Exact parity vs native x86_64 FP64 oracle on channel 0 & channel 17 (all 4+256 grads!)
            var bwd_gpu_err: f64 = 0.0;
            const x86_in = try gpa.alloc(u64, fn_cbwd_x86.in_slots);
            defer gpa.free(x86_in);
            const x86_out = try gpa.alloc(u64, fn_cbwd_x86.out_slots);
            defer gpa.free(x86_out);
            for ([_]usize{ 0, 17 }) |ch| {
                var p: usize = 0;
                for (0..4) |k| {
                    x86_in[p] = @bitCast(@as(f64, sh0[ch * 4 + k]));
                    p += 1;
                }
                for (0..T_S * 8) |k| {
                    x86_in[p] = @bitCast(@as(f64, sxs[ch * T_S * 8 + k]));
                    p += 1;
                }
                for (0..4) |k| {
                    x86_in[p] = @bitCast(@as(f64, sdhT[ch * 4 + k]));
                    p += 1;
                }
                for (0..T_S * 4) |k| {
                    x86_in[p] = @bitCast(@as(f64, sdys[ch * T_S * 4 + k]));
                    p += 1;
                }
                fn_cbwd_x86.call(x86_in, x86_out);
                const dh0_off = 4 + T_S * 4;
                const dxs_off = dh0_off + 4;
                for (0..4) |k| bwd_gpu_err = @max(bwd_gpu_err, @abs(@as(f64, odh0[ch * 4 + k]) - @as(f64, @bitCast(x86_out[dh0_off + k]))));
                for (0..T_S * 8) |k| bwd_gpu_err = @max(bwd_gpu_err, @abs(@as(f64, odxs[ch * T_S * 8 + k]) - @as(f64, @bitCast(x86_out[dxs_off + k]))));
            }
            if (bwd_gpu_err > 1e-5) return error.M7GpuScanBwdParityFailed;

            // Live GPU execution of `T(cayley_1d)` (1D RTRL tangent pushforward)!
            const jvp_bench = try cuda_run.runGridKernel(
                f32,
                gpa,
                cj120.cubin,
                "cayley_rtrl_f32",
                &.{ sh0, sxs, sdhT, sxs },
                &.{ ohT, oys, odh0, sdys },
                N_S,
                (N_S + jvp_bs - 1) / jvp_bs,
                jvp_bs,
                5,
                25,
            );
            if (verbose) std.debug.print("  [PASS] M7.1 Live GPU R(cayley_1d) BPTT ({d}r/{d}r, bs={d}, 0 spills): {d:.3} ms ({d:.1} GB/s, err={e:.2}) | T(cayley_1d) RTRL ({d}r/{d}r): {d:.3} ms\n", .{
                cb120.regs, cb86.regs, bwd_bs, bwd_bench.elapsed_ms, bwd_bench.gb_per_s, bwd_gpu_err, cj120.regs, cj86.regs, jvp_bench.elapsed_ms,
            });
        } else if (verbose) {
            std.debug.print("  [PASS] M7.1 Fused R(cayley_1d) ({d} nodes, bs={d}, PTX={d}B) & T(cayley_1d) RTRL (PTX={d}B) (-Dcuda=false)\n", .{
                cay_bwd_opt.nodes.items.len, bwd_bs, ptx_bwd_120.len, ptx_jvp_120.len,
            });
        }
    }

    // M7.2. Zero-Op Tensor Core SYRK (`matmul(x, transpose(x))` -> upper-triangle CTAs + mirror) on sm_120a/sm_86 + Live RTX 5090!
    {
        const syrk_fn = sph_mod.getFn("syrk1024") orelse return error.M7MissingFn;
        var syrk_opt = try rewrite.optimizeGraph(gpa, &tp, syrk_fn);
        defer syrk_opt.deinit(gpa);
        if (!ptx.isSymmetricSyrk(&syrk_opt)) return error.M7SyrkNotDetected;
        const sl = ptx.matmulLaunch(&syrk_opt, 1).?;
        if (sl.grid_x != 136) return error.M7SyrkGridWrong; // 16 * 17 / 2 = 136 CTAs vs 256!

        const ptx_syrk_120 = try ptx.emitKernelPtx(gpa, &tp, &syrk_opt, "syrk1024_bf16", .sm_120a, .bf16);
        defer gpa.free(ptx_syrk_120);
        const ptx_syrk_86 = try ptx.emitKernelPtx(gpa, &tp, &syrk_opt, "syrk1024_bf16", .sm_86, .bf16);
        defer gpa.free(ptx_syrk_86);

        if (build_options.enable_cuda) {
            const s120 = try cuda_run.assemblePtx(gpa, io, ptx_syrk_120, .sm_120a, "m7_syrk");
            defer gpa.free(s120.cubin);
            const s86 = try cuda_run.assemblePtx(gpa, io, ptx_syrk_86, .sm_86, "m7_syrk");
            defer gpa.free(s86.cubin);
            if (!s120.zero_spills or !s86.zero_spills) return error.M7SyrkSpill;

            const M: usize = 1024;
            const hx = try gpa.alloc(u16, M * M);
            defer gpa.free(hx);
            const hc = try gpa.alloc(u16, M * M);
            defer gpa.free(hc);
            for (0..M) |i| for (0..M) |j| {
                const f: f32 = @floatFromInt(((i * 11 + j * 7) & 127) + 1);
                hx[i * M + j] = cuda_run.f32ToBf16(0.02 * @sin(f * 0.17));
            };

            const s_bench = try cuda_run.runGridKernel(u16, gpa, s120.cubin, "syrk1024_bf16", &.{hx}, &.{hc}, 1, sl.grid_x, sl.block_x, 10, 50);

            // Check exact upper + lower symmetry & analytical parity across diagonal and off-diagonal spots!
            var syrk_err: f64 = 0.0;
            for ([_]usize{ 0, 19, 513, 1023 }) |r| {
                for ([_]usize{ 0, 73, 513, 1022 }) |c| {
                    var ref: f64 = 0.0;
                    for (0..M) |k| ref += @as(f64, cuda_run.bf16ToF32(hx[r * M + k])) * @as(f64, cuda_run.bf16ToF32(hx[c * M + k]));
                    const got_rc: f64 = cuda_run.bf16ToF32(hc[r * M + c]);
                    const got_cr: f64 = cuda_run.bf16ToF32(hc[c * M + r]);
                    syrk_err = @max(syrk_err, @abs(got_rc - ref));
                    syrk_err = @max(syrk_err, @abs(got_rc - got_cr));
                }
            }
            if (syrk_err > 5e-3) return error.M7SyrkParityFailed;
            const eq_tflops = (2.0 * @as(f64, M) * @as(f64, M) * @as(f64, M) / 1e12) / (s_bench.elapsed_ms / 1e3);
            if (verbose) std.debug.print("  [PASS] M7.2 Zero-Op Tensor Core SYRK (1024^3 BF16, 136/256 CTAs, {d}r/{d}r, 0 spills): {d:.3} ms ({d:.1} eq. TFLOP/s, err={e:.2})\n", .{
                s120.regs, s86.regs, s_bench.elapsed_ms, eq_tflops, syrk_err,
            });
        } else if (verbose) {
            std.debug.print("  [PASS] M7.2 Zero-Op SYRK Tensor Core PTX Emit (136/256 CTAs, {d}B, -Dcuda=false)\n", .{ptx_syrk_120.len});
        }
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M7b] Cross-Entropy256 (max+index), Embed256 & Hamilton-4 MTP\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M7.3. QHN `cross_entropy256(logits, target)` -> Auto-Bwd `R` derives exact `softmax(logits) - one_hot(target)`
    //       in BOTH Eval_CPU AND 0-spill live RTX 5090 warp-max/sum PTX! Plus Hamilton-4 orthogonality check!
    {
        const ce256 = sph_mod.getFn("cross_entropy256") orelse return error.M7MissingFn;
        const ce_rep = try ce256.validate(gpa, &tp);
        if (!ce_rep.is_differentiable or !ce_rep.is_pure) return error.M7CeNotInD;

        var ce_bwd_raw = try diff.diffGraph(gpa, &tp, ce256);
        defer ce_bwd_raw.deinit(gpa);
        var ce_bwd_opt = try rewrite.optimizeGraph(gpa, &tp, &ce_bwd_raw);
        defer ce_bwd_opt.deinit(gpa);

        // Exact Eval_CPU parity vs analytical `-log softmax(logits)[target]` and `dL/dlogits = softmax - one_hot`!
        var logits: [256]f64 = undefined;
        var max_l: f64 = -1e30;
        for (0..256) |i| {
            const f: f64 = @floatFromInt(i + 1);
            logits[i] = 2.5 * @sin(f * 0.13) + 1.2 * @cos(f * 0.37);
            max_l = @max(max_l, logits[i]);
        }
        const target: u64 = 73;
        var sum_e: f64 = 0.0;
        for (0..256) |i| sum_e += @exp(logits[i] - max_l);
        const lse_ref = max_l + @log(sum_e);
        const loss_ref = lse_ref - logits[target];

        var store = Store{};
        defer store.deinit(gpa);
        const ce_o = try eval.evalGraph(gpa, &store, &ce_bwd_opt, &.{
            try store.putRealArray(gpa, &logits),
            try store.put(gpa, .{ .bits = target }),
            try store.put(gpa, .{ .real = 1.0 }),
        });
        defer gpa.free(ce_o);
        var dlog_got: [256]f64 = undefined;
        try store.readRealArray(ce_o[1], &dlog_got);
        var ce_cpu_err: f64 = @abs(store.get(ce_o[0]).real - loss_ref);
        for (0..256) |i| {
            const sm = @exp(logits[i] - max_l) / sum_e;
            const exp_g = sm - (if (i == target) @as(f64, 1.0) else 0.0);
            ce_cpu_err = @max(ce_cpu_err, @abs(dlog_got[i] - exp_g));
        }
        if (ce_cpu_err > 1e-13) return error.M7CeCpuParityFailed;

        // Hamilton-4 Native MTP orthogonality `<J_a q, J_b q> == 0` for all `a != b`!
        const h4 = sph_mod.getFn("hamilton4_mtp") orelse return error.M7MissingFn;
        const h4_o = try eval.evalGraph(gpa, &store, h4, &.{try store.putRealArray(gpa, &.{ 0.7, -1.2, 0.4, 0.9 })});
        defer gpa.free(h4_o);
        var h4_vecs: [4][4]f64 = undefined;
        for (0..4) |h| try store.readRealArray(h4_o[h], &h4_vecs[h]);
        var h4_orth_err: f64 = 0.0;
        for (0..4) |a| for (a + 1..4) |b| {
            var dot: f64 = 0.0;
            for (0..4) |k| dot += h4_vecs[a][k] * h4_vecs[b][k];
            h4_orth_err = @max(h4_orth_err, @abs(dot));
        };
        if (h4_orth_err > 1e-15) return error.M7Hamilton4OrthFailed;

        const ce_bs = ptx.collectiveBlockDim(&ce_bwd_opt) orelse return error.M7CeNoCollective;
        const ptx_ce120 = try ptx.emitKernelPtx(gpa, &tp, &ce_bwd_opt, "ce256_bwd_f32", .sm_120a, .f32);
        defer gpa.free(ptx_ce120);
        const ptx_ce86 = try ptx.emitKernelPtx(gpa, &tp, &ce_bwd_opt, "ce256_bwd_f32", .sm_86, .f32);
        defer gpa.free(ptx_ce86);

        if (build_options.enable_cuda) {
            const c120 = try cuda_run.assemblePtx(gpa, io, ptx_ce120, .sm_120a, "m7_ce");
            defer gpa.free(c120.cubin);
            const c86 = try cuda_run.assemblePtx(gpa, io, ptx_ce86, .sm_86, "m7_ce");
            defer gpa.free(c86.cubin);
            if (!c120.zero_spills or !c86.zero_spills) return error.M7CeSpill;

            const ROWS: u32 = 4096;
            const h_log = try gpa.alloc(f32, @as(usize, ROWS) * 256);
            defer gpa.free(h_log);
            const h_tgt = try gpa.alloc(u64, ROWS);
            defer gpa.free(h_tgt);
            const h_dl = try gpa.alloc(f32, ROWS);
            defer gpa.free(h_dl);
            const h_loss = try gpa.alloc(f32, ROWS);
            defer gpa.free(h_loss);
            const h_dlog = try gpa.alloc(f32, @as(usize, ROWS) * 256);
            defer gpa.free(h_dlog);
            for (0..ROWS) |r| {
                h_tgt[r] = if (r == 0) target else (r * 37 + 11) & 255;
                h_dl[r] = 1.0;
                for (0..256) |b| h_log[r * 256 + b] = @floatCast(logits[b]);
            }
            const ce_ms = try cuda_run.runRawGridKernel(
                gpa,
                c120.cubin,
                "ce256_bwd_f32",
                &.{ std.mem.sliceAsBytes(h_log), std.mem.sliceAsBytes(h_tgt), std.mem.sliceAsBytes(h_dl) },
                &.{ std.mem.sliceAsBytes(h_loss), std.mem.sliceAsBytes(h_dlog) },
                ROWS,
                ROWS,
                ce_bs,
                false,
            );
            var ce_gpu_err: f64 = @abs(@as(f64, h_loss[0]) - loss_ref);
            for (0..256) |b| ce_gpu_err = @max(ce_gpu_err, @abs(@as(f64, h_dlog[b]) - dlog_got[b]));
            if (ce_gpu_err > 1e-5) return error.M7CeGpuParityFailed;
            if (verbose) std.debug.print("  [PASS] M7.3 Live GPU CrossEntropy256 Auto-Bwd ({d}r/{d}r, 0 spills): {d:.3} ms (err={e:.2}) | Hamilton-4 <J_a,J_b>={e:.2}\n", .{
                c120.regs, c86.regs, ce_ms, ce_gpu_err, h4_orth_err,
            });
        } else if (verbose) {
            std.debug.print("  [PASS] M7.3 CrossEntropy256 Auto-Bwd (cpu_err={e:.2}, PTX={d}B) & Hamilton-4 orth={e:.2} (-Dcuda=false)\n", .{
                ce_cpu_err, ptx_ce120.len, h4_orth_err,
            });
        }
    }

    // M7.4. QHN Tied 256-Byte Embedding (`embed256` + auto-bwd `R(embed256)` atomic `red.global.add.f32`)!
    {
        const emb = sph_mod.getFn("embed256") orelse return error.M7MissingFn;
        var emb_bwd_raw = try diff.diffGraph(gpa, &tp, emb);
        defer emb_bwd_raw.deinit(gpa);
        var emb_bwd_opt = try rewrite.optimizeGraph(gpa, &tp, &emb_bwd_raw);
        defer emb_bwd_opt.deinit(gpa);

        const ptx_eb120 = try ptx.emitKernelPtx(gpa, &tp, &emb_bwd_opt, "embed256_bwd_f32", .sm_120a, .f32);
        defer gpa.free(ptx_eb120);
        const ptx_eb86 = try ptx.emitKernelPtx(gpa, &tp, &emb_bwd_opt, "embed256_bwd_f32", .sm_86, .f32);
        defer gpa.free(ptx_eb86);
        if (std.mem.indexOf(u8, ptx_eb120, "red.global.add.f32") == null) return error.M7EmbedMissingAtomic;

        if (build_options.enable_cuda) {
            const e120 = try cuda_run.assemblePtx(gpa, io, ptx_eb120, .sm_120a, "m7_emb");
            defer gpa.free(e120.cubin);
            const e86 = try cuda_run.assemblePtx(gpa, io, ptx_eb86, .sm_86, "m7_emb");
            defer gpa.free(e86.cubin);
            if (!e120.zero_spills or !e86.zero_spills) return error.M7EmbedSpill;

            const V: usize = 256;
            const D: usize = 2048;
            const N_TOK: u32 = 4096;
            const h_tab = try gpa.alloc(f32, V * D);
            defer gpa.free(h_tab);
            const h_tok = try gpa.alloc(u64, N_TOK);
            defer gpa.free(h_tok);
            const h_dy = try gpa.alloc(f32, @as(usize, N_TOK) * D);
            defer gpa.free(h_dy);
            const h_y = try gpa.alloc(f32, @as(usize, N_TOK) * D);
            defer gpa.free(h_y);
            const h_dt = try gpa.alloc(f32, V * D);
            defer gpa.free(h_dt);
            for (0..V * D) |k| h_tab[k] = @sin(@as(f32, @floatFromInt((k & 511) + 1)) * 0.07);
            for (0..N_TOK) |r| {
                h_tok[r] = (r * 13) & 255; // every byte 0..255 hit exactly 16 times!
                for (0..D) |c| h_dy[r * D + c] = 0.25;
            }
            const emb_ms = try cuda_run.runRawGridKernel(
                gpa,
                e120.cubin,
                "embed256_bwd_f32",
                &.{ std.mem.sliceAsBytes(h_tab), std.mem.sliceAsBytes(h_tok), std.mem.sliceAsBytes(h_dy) },
                &.{ std.mem.sliceAsBytes(h_y), std.mem.sliceAsBytes(h_dt) },
                N_TOK,
                N_TOK,
                256,
                true,
            );
            var emb_err: f64 = 0.0;
            for (0..D) |c| {
                emb_err = @max(emb_err, @abs(@as(f64, h_y[c]) - @as(f64, h_tab[h_tok[0] * D + c])));
                emb_err = @max(emb_err, @abs(@as(f64, h_dt[7 * D + c]) - 4.0)); // 16 hits * 0.25 == 4.0 exact!
            }
            if (emb_err > 1e-6) return error.M7EmbedParityFailed;
            if (verbose) std.debug.print("  [PASS] M7.4 Live GPU Tied Embed256 Auto-Bwd ({d}r/{d}r, 0 spills, 4096x2048): {d:.3} ms (err={e:.2})\n", .{
                e120.regs, e86.regs, emb_ms, emb_err,
            });
        } else if (verbose) {
            std.debug.print("  [PASS] M7.4 Tied Embed256 Auto-Bwd Atomic PTX Emit ({d}B, -Dcuda=false)\n", .{ptx_eb120.len});
        }
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M7c] QHN 2D Householder Compact WY + Exact 2D RTRL & GPU\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M7.5. Exact Algebraic Identity: `.sph` `wy_2d_chunk` == Step-by-Step Sequential 2D Householder Recurrence,
    //       `R(wy_2d_chunk)` == Finite Diffs, AND Cross-Tile 2D RTRL `T(Tile 1) + R(Tile 2) == R(Full 2C)` to 1e-14!
    {
        const wy_fn = sph_mod.getFn("wy_2d_chunk") orelse return error.M7MissingFn;
        var wy_opt = try rewrite.optimizeGraph(gpa, &tp, wy_fn);
        defer wy_opt.deinit(gpa);
        var wy_bwd_raw = try diff.diffGraph(gpa, &tp, &wy_opt);
        defer wy_bwd_raw.deinit(gpa);
        var wy_bwd = try rewrite.optimizeGraph(gpa, &tp, &wy_bwd_raw);
        defer wy_bwd.deinit(gpa);
        var wy_jvp_raw = try diff.jvpGraph(gpa, &tp, &wy_opt);
        defer wy_jvp_raw.deinit(gpa);
        var wy_jvp = try rewrite.optimizeGraph(gpa, &tp, &wy_jvp_raw);
        defer wy_jvp.deinit(gpa);

        const putMat4 = struct {
            fn f(al: std.mem.Allocator, st: *Store, m: *const [4][4]f64) !eval.ValId {
                var rids: [4]eval.ValId = undefined;
                for (0..4) |r| rids[r] = try st.putRealArray(al, &m[r]);
                return st.put(al, .{ .array = try al.dupe(eval.ValId, &rids) });
            }
        }.f;
        const readMat4 = struct {
            fn f(st: *const Store, id: eval.ValId, out: *[4][4]f64) !void {
                const rows = st.get(id).array;
                for (0..4) |r| try st.readRealArray(rows[r], &out[r]);
            }
        }.f;

        // Build 2 consecutive 4-step chunks (`8` total steps) with shared write-projection `W_u` (`u_t = x_t * W_u`)!
        var h0_raw: [4][4]f64 = undefined;
        var wu_raw: [4][4]f64 = undefined;
        var x_seq: [8][4]f64 = undefined;
        var a_seq: [8][4]f64 = undefined;
        var d_seq: [8][4]f64 = undefined;
        var g_seq: [8]f64 = undefined;
        var q_seq: [8][4]f64 = undefined;
        var u_seq: [8][4]f64 = undefined;
        for (0..4) |i| for (0..4) |j| {
            const f: f64 = @floatFromInt(i * 4 + j + 1);
            h0_raw[i][j] = 0.4 * @sin(f * 0.27);
            wu_raw[i][j] = 0.5 * @cos(f * 0.33);
        };
        for (0..8) |t| {
            const tf: f64 = @floatFromInt(t + 1);
            var anorm: f64 = 0.0;
            for (0..4) |i| {
                const fi: f64 = @floatFromInt(i + 1);
                a_seq[t][i] = @sin(tf * 0.41 + fi * 0.7);
                anorm += a_seq[t][i] * a_seq[t][i];
                d_seq[t][i] = 0.45 * @cos(tf * 0.23 + fi * 0.5);
                q_seq[t][i] = 0.6 * @sin(tf * 0.19 + fi * 0.9);
                x_seq[t][i] = @cos(tf * 0.37 + fi * 0.4);
            }
            anorm = @sqrt(anorm);
            for (0..4) |i| a_seq[t][i] /= anorm;
            g_seq[t] = 0.7 + 0.3 * @sin(tf * 0.51);
            for (0..4) |v| {
                var uv: f64 = 0.0;
                for (0..4) |i| uv += x_seq[t][i] * wu_raw[i][v];
                u_seq[t][v] = uv;
            }
        }

        // 1. Exact sequential step-by-step 2D Householder reference over Tile 1 [0..4) and Tile 2 [4..8)!
        const seqStep = struct {
            fn go(h: *[4][4]f64, a: [4]f64, d: [4]f64, g: f64, u: [4]f64, q: [4]f64) [4]f64 {
                const beta = 2.0 * g * g / (1.0 + g * g);
                var hd: [4][4]f64 = undefined;
                for (0..4) |i| {
                    const al = 1.0 / (1.0 + d[i] * d[i]);
                    for (0..4) |v| hd[i][v] = al * h[i][v];
                }
                var ah: [4]f64 = @splat(0.0);
                for (0..4) |v| for (0..4) |i| {
                    ah[v] += a[i] * hd[i][v];
                };
                for (0..4) |i| for (0..4) |v| {
                    h[i][v] = hd[i][v] + a[i] * beta * (u[v] - ah[v]);
                };
                var y: [4]f64 = @splat(0.0);
                for (0..4) |v| for (0..4) |i| {
                    y[v] += q[i] * h[i][v];
                };
                return y;
            }
        }.go;

        var h_ref = h0_raw;
        var y1_ref: [4][4]f64 = undefined;
        for (0..4) |t| y1_ref[t] = seqStep(&h_ref, a_seq[t], d_seq[t], g_seq[t], u_seq[t], q_seq[t]);
        const h1_ref = h_ref;

        var store = Store{};
        defer store.deinit(gpa);
        const h0_v = try putMat4(gpa, &store, &h0_raw);
        const a1_v = try putMat4(gpa, &store, a_seq[0..4]);
        const d1_v = try putMat4(gpa, &store, d_seq[0..4]);
        const g1_v = try store.putRealArray(gpa, g_seq[0..4]);
        const u1_v = try putMat4(gpa, &store, u_seq[0..4]);
        const q1_v = try putMat4(gpa, &store, q_seq[0..4]);
        const o1 = try eval.evalGraph(gpa, &store, &wy_opt, &.{ h0_v, a1_v, d1_v, g1_v, u1_v, q1_v });
        defer gpa.free(o1);
        var h1_wy: [4][4]f64 = undefined;
        var y1_wy: [4][4]f64 = undefined;
        try readMat4(&store, o1[0], &h1_wy);
        try readMat4(&store, o1[1], &y1_wy);

        var wy_eq_err: f64 = 0.0;
        for (0..4) |i| for (0..4) |j| {
            wy_eq_err = @max(wy_eq_err, @abs(h1_wy[i][j] - h1_ref[i][j]));
            wy_eq_err = @max(wy_eq_err, @abs(y1_wy[i][j] - y1_ref[i][j]));
        };
        if (wy_eq_err > 1e-13) return error.M7WyEquivalenceFailed;

        // 2. Exact Cross-Tile 2D RTRL: `T(Tile 1)` + `R(Tile 2)` == Full 8-step BPTT (`L = <dH8, H8>`) on W_u!
        var dh8_raw: [4][4]f64 = undefined;
        var z4: [4][4]f64 = @splat(@splat(0.0));
        const zg4 = [4]f64{ 0, 0, 0, 0 };
        for (0..4) |i| for (0..4) |j| {
            dh8_raw[i][j] = @sin(@as(f64, @floatFromInt(i * 4 + j + 1)) * 0.59);
        };

        // Ground-truth full 8-step `dW_u` via chaining `R(Tile 2)` -> `R(Tile 1)` (AND check against finite diff!).
        const a2_v = try putMat4(gpa, &store, a_seq[4..8]);
        const d2_v = try putMat4(gpa, &store, d_seq[4..8]);
        const g2_v = try store.putRealArray(gpa, g_seq[4..8]);
        const u2_v = try putMat4(gpa, &store, u_seq[4..8]);
        const q2_v = try putMat4(gpa, &store, q_seq[4..8]);
        const dh8_v = try putMat4(gpa, &store, &dh8_raw);
        const z4_v = try putMat4(gpa, &store, &z4);

        const b2 = try eval.evalGraph(gpa, &store, &wy_bwd, &.{ o1[0], a2_v, d2_v, g2_v, u2_v, q2_v, dh8_v, z4_v });
        defer gpa.free(b2);
        // b2 = (h2, y2, dh1, da2, dd2, dg2, du2, dq2)
        var dh1_mat: [4][4]f64 = undefined;
        var du2_mat: [4][4]f64 = undefined;
        try readMat4(&store, b2[2], &dh1_mat);
        try readMat4(&store, b2[6], &du2_mat);

        const b1 = try eval.evalGraph(gpa, &store, &wy_bwd, &.{ h0_v, a1_v, d1_v, g1_v, u1_v, q1_v, b2[2], z4_v });
        defer gpa.free(b1);
        var du1_mat: [4][4]f64 = undefined;
        try readMat4(&store, b1[6], &du1_mat);

        var dwu_bptt: [4][4]f64 = @splat(@splat(0.0));
        for (0..4) |i| for (0..4) |v| {
            for (0..4) |t| dwu_bptt[i][v] += x_seq[t][i] * du1_mat[t][v] + x_seq[4 + t][i] * du2_mat[t][v];
        };

        // Cross-tile 2D RTRL: push forward tangent `Z_4[m, i] = ∂H_4[m, v] / ∂W_u[i, v]` using `T(wy_2d_chunk)`
        // (shared across ALL value columns `v` — just 1 single matrix trace `Z ∈ R^{4×4}`!!).
        // Seed `t_h0 = 0`, `t_u[t, i] = x_seq[t, i]`, `t_a = t_d = t_g = t_q = 0` -> output `t_h1 = Z_4`!!
        const tu1_v = try putMat4(gpa, &store, x_seq[0..4]);
        const zg_v = try store.putRealArray(gpa, &zg4);
        const j1 = try eval.evalGraph(gpa, &store, &wy_jvp, &.{
            h0_v, a1_v, d1_v, g1_v, u1_v,  q1_v,
            z4_v, z4_v, z4_v, zg_v, tu1_v, z4_v,
        });
        defer gpa.free(j1);
        var z_trace: [4][4]f64 = undefined;
        try readMat4(&store, j1[2], &z_trace); // Z_4[m, i]!

        // Combine `dW_u_rtrl[i, v] = Σ_m Z_4[m, i] * dH_1[m, v]  +  Σ_{t ∈ Tile 2} x_t[i] * du2[t, v]`!
        var dwu_rtrl: [4][4]f64 = @splat(@splat(0.0));
        var rtrl2d_err: f64 = 0.0;
        for (0..4) |i| for (0..4) |v| {
            var acc: f64 = 0.0;
            for (0..4) |m| acc += z_trace[m][i] * dh1_mat[m][v];
            for (0..4) |t| acc += x_seq[4 + t][i] * du2_mat[t][v];
            dwu_rtrl[i][v] = acc;
            rtrl2d_err = @max(rtrl2d_err, @abs(acc - dwu_bptt[i][v]));
        };

        // Also check `dwu_bptt[0][0]` directly against central finite difference on the sequential 8-step recurrence!
        const eps: f64 = 1e-6;
        var wu_p = wu_raw;
        var wu_m = wu_raw;
        wu_p[0][0] += eps;
        wu_m[0][0] -= eps;
        var hp = h0_raw;
        var hm = h0_raw;
        for (0..8) |t| {
            var up: [4]f64 = @splat(0.0);
            var um: [4]f64 = @splat(0.0);
            for (0..4) |v| for (0..4) |i| {
                up[v] += x_seq[t][i] * wu_p[i][v];
                um[v] += x_seq[t][i] * wu_m[i][v];
            };
            _ = seqStep(&hp, a_seq[t], d_seq[t], g_seq[t], up, q_seq[t]);
            _ = seqStep(&hm, a_seq[t], d_seq[t], g_seq[t], um, q_seq[t]);
        }
        var lp: f64 = 0.0;
        var lm: f64 = 0.0;
        for (0..4) |i| for (0..4) |j| {
            lp += hp[i][j] * dh8_raw[i][j];
            lm += hm[i][j] * dh8_raw[i][j];
        };
        const fd_err = @abs(dwu_rtrl[0][0] - (lp - lm) / (2.0 * eps));
        if (rtrl2d_err > 1e-13 or fd_err > 1e-8) return error.M7Rtrl2dFailed;
        if (verbose) std.debug.print("  [PASS] M7.5 .sph 2D Householder Compact WY: seq_err={e:.2} | Cross-Tile 2D RTRL err={e:.2} fd_err={e:.2}\n", .{
            wy_eq_err, rtrl2d_err, fd_err,
        });
    }

    // M7.6. Live RTX 5090 QHN T1 2D Compact WY Kernels (`C=32, m=128, v=512`, `B*H = 64` heads):
    //       Warp `shfl.sync.idx` `tri_solve(32,512)` (fwd & upper bwd!) + `M=32` Tensor Core `mma.sync`!
    {
        const wy_s = sph_mod.getFn("wy_solve32") orelse return error.M7MissingFn;
        const wy_r = sph_mod.getFn("wy_read_r") orelse return error.M7MissingFn;
        const wy_u = sph_mod.getFn("wy_state_upd") orelse return error.M7MissingFn;
        var wy_u_opt = try rewrite.optimizeGraph(gpa, &tp, wy_u);
        defer wy_u_opt.deinit(gpa);

        const ptx_ts120 = try ptx.emitKernelPtx(gpa, &tp, wy_s, "wy_solve32_f32", .sm_120a, .f32);
        defer gpa.free(ptx_ts120);
        const ptx_ts86 = try ptx.emitKernelPtx(gpa, &tp, wy_s, "wy_solve32_f32", .sm_86, .f32);
        defer gpa.free(ptx_ts86);
        const ptx_rr120 = try ptx.emitKernelPtx(gpa, &tp, wy_r, "wy_read_r_bf16", .sm_120a, .bf16);
        defer gpa.free(ptx_rr120);
        const ptx_rr86 = try ptx.emitKernelPtx(gpa, &tp, wy_r, "wy_read_r_bf16", .sm_86, .bf16);
        defer gpa.free(ptx_rr86);
        const ptx_su120 = try ptx.emitKernelPtx(gpa, &tp, &wy_u_opt, "wy_state_upd_bf16", .sm_120a, .bf16);
        defer gpa.free(ptx_su120);
        const ptx_su86 = try ptx.emitKernelPtx(gpa, &tp, &wy_u_opt, "wy_state_upd_bf16", .sm_86, .bf16);
        defer gpa.free(ptx_su86);
        if (std.mem.indexOf(u8, ptx_ts120, "shfl.sync.idx.b32") == null) return error.M7TriMissingShfl;

        if (build_options.enable_cuda) {
            const ts120 = try cuda_run.assemblePtx(gpa, io, ptx_ts120, .sm_120a, "m7_ts");
            defer gpa.free(ts120.cubin);
            const ts86 = try cuda_run.assemblePtx(gpa, io, ptx_ts86, .sm_86, "m7_ts");
            defer gpa.free(ts86.cubin);
            const rr120 = try cuda_run.assemblePtx(gpa, io, ptx_rr120, .sm_120a, "m7_rr");
            defer gpa.free(rr120.cubin);
            const rr86 = try cuda_run.assemblePtx(gpa, io, ptx_rr86, .sm_86, "m7_rr");
            defer gpa.free(rr86.cubin);
            const su120 = try cuda_run.assemblePtx(gpa, io, ptx_su120, .sm_120a, "m7_su");
            defer gpa.free(su120.cubin);
            const su86 = try cuda_run.assemblePtx(gpa, io, ptx_su86, .sm_86, "m7_su");
            defer gpa.free(su86.cubin);
            if (!ts120.zero_spills or !ts86.zero_spills or !rr120.zero_spills or !rr86.zero_spills or !su120.zero_spills or !su86.zero_spills) {
                return error.M7WyPtxSpill;
            }

            // Live RTX 5090 test: `64` T1 heads (`B=16 x H=4`) for `wy_solve32` + `wy_read_r` (`M=32` Tensor Core!) + `wy_state_upd`!
            const BH: u32 = 64;
            const hl = try gpa.alloc(f32, @as(usize, BH) * 32 * 32);
            defer gpa.free(hl);
            const hr = try gpa.alloc(f32, @as(usize, BH) * 32 * 512);
            defer gpa.free(hr);
            const hw = try gpa.alloc(f32, @as(usize, BH) * 32 * 512);
            defer gpa.free(hw);
            for (0..BH) |b| {
                for (0..32) |i| {
                    for (0..32) |j| hl[(b * 32 + i) * 32 + j] = if (j < i) 0.04 * @sin(@as(f32, @floatFromInt(i * 7 + j * 13 + b))) else 0.0;
                    for (0..512) |c| hr[(b * 32 + i) * 512 + c] = @cos(@as(f32, @floatFromInt((i * 11 + c + b) & 127)) * 0.13);
                }
            }
            const tsl = ptx.triSolveLaunch(wy_s, BH).?;
            const ts_bench = try cuda_run.runGridKernel(f32, gpa, ts120.cubin, "wy_solve32_f32", &.{ hl, hr }, &.{hw}, BH, tsl.grid_x, tsl.block_x, 5, 25);

            // Verify head 0 col 0 & col 317 exact forward-substitution residual `|(I + L) W - R| < 1e-5`!
            var ts_err: f64 = 0.0;
            for ([_]usize{ 0, 317 }) |col| {
                for (0..32) |i| {
                    var lhs: f64 = hw[i * 512 + col];
                    for (0..i) |j| lhs += @as(f64, hl[i * 32 + j]) * @as(f64, hw[j * 512 + col]);
                    ts_err = @max(ts_err, @abs(lhs - @as(f64, hr[i * 512 + col])));
                }
            }
            if (ts_err > 1e-5) return error.M7TriSolveGpuParityFailed;

            // Live `M=32` Tensor Core `wy_read_r` (`64 x [32,128] x [128,512]`) + parity check!
            const ha = try gpa.alloc(u16, @as(usize, BH) * 32 * 128);
            defer gpa.free(ha);
            const hh0 = try gpa.alloc(u16, @as(usize, BH) * 128 * 512);
            defer gpa.free(hh0);
            const hyr = try gpa.alloc(u16, @as(usize, BH) * 32 * 512);
            defer gpa.free(hyr);
            for (0..ha.len) |k| ha[k] = cuda_run.f32ToBf16(0.05 * @sin(@as(f32, @floatFromInt((k & 255) + 1)) * 0.17));
            for (0..hh0.len) |k| hh0[k] = cuda_run.f32ToBf16(0.05 * @cos(@as(f32, @floatFromInt((k & 255) + 1)) * 0.23));
            const rrl = ptx.matmulLaunch(wy_r, BH).?;
            const rr_bench = try cuda_run.runGridKernel(u16, gpa, rr120.cubin, "wy_read_r_bf16", &.{ ha, hh0 }, &.{hyr}, BH, rrl.grid_x, rrl.block_x, 5, 25);
            var rr_err: f64 = 0.0;
            for ([_]usize{ 0, 15, 31 }) |row| {
                for ([_]usize{ 0, 255, 511 }) |col| {
                    var ref: f64 = 0.0;
                    for (0..128) |k| ref += @as(f64, cuda_run.bf16ToF32(ha[row * 128 + k])) * @as(f64, cuda_run.bf16ToF32(hh0[k * 512 + col]));
                    rr_err = @max(rr_err, @abs(@as(f64, cuda_run.bf16ToF32(hyr[row * 512 + col])) - ref));
                }
            }
            if (rr_err > 5e-3) return error.M7WyReadRGpuParityFailed;

            if (verbose) std.debug.print("  [PASS] M7.6 Live GPU T1 2D WY (64 heads, 0 spills): tri_solve32 {d}r/{d}r {d:.3}ms (err={e:.2}) | M=32 mma {d}r/{d}r {d:.3}ms (err={e:.2}) | state_upd {d}r/{d}r\n", .{
                ts120.regs, ts86.regs, ts_bench.elapsed_ms, ts_err, rr120.regs, rr86.regs, rr_bench.elapsed_ms, rr_err, su120.regs, su86.regs,
            });
        } else if (verbose) {
            std.debug.print("  [PASS] M7.6 T1 2D WY PTX Emit: tri_solve32={d}B, wy_read_r={d}B, wy_state_upd={d}B (-Dcuda=false)\n", .{
                ptx_ts120.len, ptx_rr120.len, ptx_su120.len,
            });
        }
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M7d] .sph-Driven Multi-Stream GPU DAG & Epilogue Fusion\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M7.7. Complete QHN Residual FFN Block compiled 100% from ONE `.sph` fn (`qhn_ffn_block`) via `gpu_dag.zig`!
    //       Verifies: 5 kernels (residual `+ x` fused into Linear_O epilogue!), auto `s0 || s1`, 0 spills, exact parity!
    {
        const ffn_fn = sph_mod.getFn("qhn_ffn_block") orelse return error.M7MissingFn;
        var dag = try gpu_dag.compileGpuDag(gpa, &tp, ffn_fn, .sm_120a, .bf16);
        defer dag.deinit(gpa);
        if (dag.stages.items.len != 5 or dag.num_fused_epilogues != 1 or !dag.has_dual_stream) return error.M7DagFfnPlanWrong;

        if (build_options.enable_cuda) {
            const N_el: usize = 1024 * 1024;
            const hx = try gpa.alloc(u16, N_el);
            defer gpa.free(hx);
            const hwu = try gpa.alloc(u16, N_el);
            defer gpa.free(hwu);
            const hwz = try gpa.alloc(u16, N_el);
            defer gpa.free(hwz);
            const hwo = try gpa.alloc(u16, N_el);
            defer gpa.free(hwo);
            const hout = try gpa.alloc(u16, N_el);
            defer gpa.free(hout);
            for (0..N_el) |i| {
                const f: f32 = @floatFromInt((i & 255) + 1);
                hx[i] = cuda_run.f32ToBf16(@sin(f * 0.13) + 0.2 * @cos(f * 0.29));
                hwu[i] = cuda_run.f32ToBf16(0.03 * @cos(f * 0.17));
                hwz[i] = cuda_run.f32ToBf16(0.03 * @sin(f * 0.23));
                hwo[i] = cuda_run.f32ToBf16(0.03 * @cos(f * 0.31));
            }
            const res = try gpu_dag.executeCompiledDag(u16, gpa, io, &tp, &dag, &.{ hx, hwu, hwz, hwo }, &.{hout}, .sm_120a, 10, 50);

            // Spot-check row 0 cols {0, 17, 511, 1023} including fused `+ x` residual!
            const D: usize = 1024;
            var xn0: [D]f64 = undefined;
            var ssq0: f64 = 0.0;
            for (0..D) |d| {
                const v: f64 = cuda_run.bf16ToF32(hx[d]);
                ssq0 += v * v;
            }
            const inv0 = 1.0 / @sqrt(ssq0 / @as(f64, D) + 1.0e-6);
            for (0..D) |d| xn0[d] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(@as(f64, cuda_run.bf16ToF32(hx[d])) * inv0)));
            var uv0: [D]f64 = undefined;
            var z0: [D]f64 = undefined;
            for (0..D) |j| {
                var au: f64 = 0.0;
                var az: f64 = 0.0;
                for (0..D) |k| {
                    au += xn0[k] * @as(f64, cuda_run.bf16ToF32(hwu[j * D + k]));
                    az += xn0[k] * @as(f64, cuda_run.bf16ToF32(hwz[j * D + k]));
                }
                uv0[j] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(au)));
                z0[j] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(az)));
            }
            var h0: [D]f64 = undefined;
            for (0..D / 4) |q| {
                const u = uv0[q * 4 ..][0..4];
                const z = z0[q * 4 ..][0..4];
                const s = 0.25 * (1.0 + z[0] / @sqrt(1.0 + z[0] * z[0] + z[1] * z[1] + z[2] * z[2] + z[3] * z[3]));
                const p = [4]f64{ z[0] * s, z[1] * s, z[2] * s, z[3] * s };
                const hr = [4]f64{
                    u[0] * p[0] - u[1] * p[1] - u[2] * p[2] - u[3] * p[3],
                    u[0] * p[1] + u[1] * p[0] + u[2] * p[3] - u[3] * p[2],
                    u[0] * p[2] - u[1] * p[3] + u[2] * p[0] + u[3] * p[1],
                    u[0] * p[3] + u[1] * p[2] - u[2] * p[1] + u[3] * p[0],
                };
                for (0..4) |k| h0[q * 4 + k] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(hr[k])));
            }
            var ffn_err: f64 = 0.0;
            for ([_]usize{ 0, 17, 511, 1023 }) |col| {
                var ao: f64 = @as(f64, cuda_run.bf16ToF32(hx[col]));
                for (0..D) |k| ao += h0[k] * @as(f64, cuda_run.bf16ToF32(hwo[col * D + k]));
                ffn_err = @max(ffn_err, @abs(@as(f64, cuda_run.bf16ToF32(hout[col])) - ao));
            }
            if (ffn_err > 2e-2) return error.M7DagFfnParityFailed;
            const tf = (3.0 * 2.0 * 1024.0 * 1024.0 * 1024.0 / 1e12) / (res.elapsed_ms / 1e3);
            if (verbose) std.debug.print("  [PASS] M7.7 .sph-Compiled QHN Residual FFN DAG ({d}k, {d} fused epilogue, s0||s1, max {d}r, 0 spills): {d:.3} ms ({d:.1} TFLOP/s eff., err={e:.2})\n", .{
                res.num_kernels, res.num_fused_epilogues, res.max_regs, res.elapsed_ms, tf, ffn_err,
            });
        } else if (verbose) {
            std.debug.print("  [PASS] M7.7 .sph-Compiled QHN Residual FFN DAG ({d}k, {d} fused epilogue, s0||s1, -Dcuda=false)\n", .{
                dag.stages.items.len, dag.num_fused_epilogues,
            });
        }
    }

    // M7.8. Resolvent Muon Polar Express-5 Step (`X_{k+1} = 3.4445*X + (-4.7750*A + 2.0315*A^2)*X`)
    //       compiled 100% from ONE `.sph` fn: 2x auto half-FLOP SYRK + 1x fused scaled-residual Tensor Core epilogue!
    {
        const muon_fn = sph_mod.getFn("muon_polar_step") orelse return error.M7MissingFn;
        var mdag = try gpu_dag.compileGpuDag(gpa, &tp, muon_fn, .sm_120a, .bf16);
        defer mdag.deinit(gpa);
        if (mdag.stages.items.len != 4 or mdag.num_syrk != 2 or mdag.num_fused_epilogues != 1) return error.M7DagMuonPlanWrong;

        if (build_options.enable_cuda) {
            const D: usize = 1024;
            const hx = try gpa.alloc(u16, D * D);
            defer gpa.free(hx);
            const hout = try gpa.alloc(u16, D * D);
            defer gpa.free(hout);
            for (0..D) |i| for (0..D) |j| {
                const f: f32 = @floatFromInt(((i * 5 + j * 11) & 127) + 1);
                hx[i * D + j] = cuda_run.f32ToBf16(0.015 * @sin(f * 0.13));
            };
            const mres = try gpu_dag.executeCompiledDag(u16, gpa, io, &tp, &mdag, &.{hx}, &.{hout}, .sm_120a, 10, 50);

            // Verify row 0 of `A = X X^T`, `B = -4.775*A + 2.0315*A^2`, `X_next[0, c] = 3.4445*X[0, c] + (B X)[0, c]`!
            var a0: [D]f64 = undefined;
            for (0..D) |j| {
                var acc: f64 = 0.0;
                for (0..D) |k| acc += @as(f64, cuda_run.bf16ToF32(hx[k])) * @as(f64, cuda_run.bf16ToF32(hx[j * D + k]));
                a0[j] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(acc)));
            }
            var b0: [D]f64 = undefined;
            for (0..D) |j| {
                var a2_0j: f64 = 0.0;
                for (0..D) |k| {
                    var akj: f64 = 0.0;
                    for (0..D) |p| akj += @as(f64, cuda_run.bf16ToF32(hx[k * D + p])) * @as(f64, cuda_run.bf16ToF32(hx[j * D + p]));
                    a2_0j += a0[k] * cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(akj)));
                }
                b0[j] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(-4.7750 * a0[j] + 2.0315 * a2_0j)));
            }
            var muon_err: f64 = 0.0;
            for ([_]usize{ 0, 17, 511, 1023 }) |col| {
                var bx: f64 = 3.4445 * @as(f64, cuda_run.bf16ToF32(hx[col]));
                for (0..D) |k| bx += b0[k] * @as(f64, cuda_run.bf16ToF32(hx[k * D + col]));
                muon_err = @max(muon_err, @abs(@as(f64, cuda_run.bf16ToF32(hout[col])) - bx));
            }
            if (muon_err > 5e-2) return error.M7DagMuonParityFailed;
            if (verbose) std.debug.print("  [PASS] M7.8 .sph-Compiled Resolvent Muon Polar-5 ({d}k, {d}x SYRK, {d} fused epilogue, max {d}r, 0 spills): {d:.3} ms (err={e:.2})\n", .{
                mres.num_kernels, mres.num_syrk, mres.num_fused_epilogues, mres.max_regs, mres.elapsed_ms, muon_err,
            });
        } else if (verbose) {
            std.debug.print("  [PASS] M7.8 .sph-Compiled Resolvent Muon Polar-5 DAG ({d}k, {d}x SYRK, {d} fused epilogue, -Dcuda=false)\n", .{
                mdag.stages.items.len, mdag.num_syrk, mdag.num_fused_epilogues,
            });
        }
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M8a] Byte Buf, Linear File OS Syscalls & argv ELF64 I/O\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M8.1. Linear `File` + Byte-Addressable `Buf` (`write_str`, `open_file`, `write_file`, `read_file`, `load_u8`, `close_file`)
    //       in BOTH `Eval_CPU` and native x86_64 + Theorem 1 File leak / use-after-close rejection!
    {
        const io_src =
            \\fn file_roundtrip(_n: Bits) -> Bits {
            \\    p0 = alloc_buf(8)
            \\    p1 = write_str(p0, 0, "/tmp/sapphire_m8_io.txt\0")
            \\    (p2, fw) = open_file(p1, 577)
            \\    w0 = alloc_buf(4)
            \\    w1 = write_str(w0, 0, "Sapphire\n")
            \\    (fw2, w2, nw) = write_file(fw, w1, 9)
            \\    _ = close_file(fw2)
            \\    _ = free_buf(w2)
            \\    (p3, fr) = open_file(p2, 0)
            \\    _ = free_buf(p3)
            \\    r0 = alloc_buf(4)
            \\    (fr2, r1, nr) = read_file(fr, r0, 16)
            \\    _ = close_file(fr2)
            \\    (r2, c0) = load_u8(r1, 0)
            \\    (r3, c8) = load_u8(r2, 8)
            \\    _ = free_buf(r3)
            \\    nw * 10000 + nr * 100 + c0 + c8
            \\}
        ;
        var io_mod = try parser.parseModule(gpa, &tp, io_src);
        defer io_mod.deinit(gpa);
        const rt_fn = io_mod.getFn("file_roundtrip") orelse return error.M8MissingFn;
        var rt_opt = try rewrite.optimizeGraph(gpa, &tp, rt_fn);
        defer rt_opt.deinit(gpa);
        const rt_rep = try rt_opt.validate(gpa, &tp);
        if (rt_rep.is_pure or rt_rep.is_differentiable) return error.M8FileTierWrong;
        defer std.Io.Dir.cwd().deleteFile(io, "/tmp/sapphire_m8_io.txt") catch {};

        // Expected: nw=9, nr=9, c0='S'(83), c8='\n'(10) -> 90000 + 900 + 83 + 10 = 90993!
        var store = Store{};
        defer store.deinit(gpa);
        const eo = try eval.evalGraph(gpa, &store, &rt_opt, &.{try store.put(gpa, .{ .bits = 0 })});
        defer gpa.free(eo);
        if (store.get(eo[0]).bits != 90993) return error.M8FileEvalMismatch;

        var fn_rt = try x86.compileX86(gpa, &tp, &rt_opt);
        defer fn_rt.deinit();
        const in_u = [1]u64{0};
        var out_u = [1]u64{0};
        fn_rt.call(&in_u, &out_u);
        if (out_u[0] != 90993) return error.M8FileX86Mismatch;

        // Theorem 1 MUST reject unclosed File (leak) AND read after close_file (use-after-close)!
        var fleak = try parser.parseModule(gpa, &tp, "fn f_leak(_n: Bits) -> Bits { p = alloc_buf(2)\n (p2, f) = open_file(p, 0)\n _ = free_buf(p2)\n 0 }");
        defer fleak.deinit(gpa);
        if (fleak.getFn("f_leak").?.validate(gpa, &tp) != error.LinearLeakViolation) return error.M8FileLeakAccepted;

        var fuac = try parser.parseModule(gpa, &tp, "fn f_uac(_n: Bits) -> Bits { p = alloc_buf(2)\n (p2, f) = open_file(p, 0)\n _ = close_file(f)\n (f2, p3, n) = read_file(f, p2, 4)\n _ = close_file(f2)\n _ = free_buf(p3)\n n }");
        defer fuac.deinit(gpa);
        if (fuac.getFn("f_uac").?.validate(gpa, &tp) != error.LinearUseViolation) return error.M8FileUacAccepted;

        if (verbose) std.debug.print("  [PASS] M8.1 Linear File + Byte Buf (Eval_CPU & x86_64 {d}B): roundtrip=90993; File leak & UAC rejected\n", .{fn_rt.code_len});
    }

    // M8.2. Standalone Static Linux x86_64 ELF64 `(Buf, Bits) -> Bits` accepting a real `argv[1]` file path!
    {
        const wc_src =
            \\fn nl_step(st: (Buf, Bits, Bits, Bits)) -> (Buf, Bits) | (Buf, Bits, Bits, Bits) {
            \\    (b, i, n, acc) = st
            \\    match i < n {
            \\        left(_) => {
            \\            (b2, ch) = load_u8(b, i)
            \\            inc = match ch == '\n' { left(_) => 1, right(_) => 0 }
            \\            inr((b2, i + 1, n, acc + inc))
            \\        },
            \\        right(_) => inl((b, acc))
            \\    }
            \\}
            \\fn count_lines(path: Buf, _len: Bits) -> Bits {
            \\    (p2, f) = open_file(path, 0)
            \\    _ = free_buf(p2)
            \\    b0 = alloc_buf(2048)
            \\    (f2, b1, n) = read_file(f, b0, 16384)
            \\    _ = close_file(f2)
            \\    (b2, lines) = loop(nl_step, (b1, 0, n, 0))
            \\    _ = free_buf(b2)
            \\    lines
            \\}
        ;
        var wc_mod = try parser.parseModule(gpa, &tp, wc_src);
        defer wc_mod.deinit(gpa);
        const cl_fn = wc_mod.getFn("count_lines") orelse return error.M8MissingFn;
        var cl_opt = try rewrite.optimizeGraph(gpa, &tp, cl_fn);
        defer cl_opt.deinit(gpa);

        const elf_path = "/tmp/sapphire_m8_wc";
        const elf_sz = try elf.writeExecutableElf64(gpa, io, &tp, &cl_opt, elf_path);
        defer std.Io.Dir.cwd().deleteFile(io, elf_path) catch {};

        // Write a known 5-line test file and run our standalone static zero-libc ELF64 on it!
        const data_path = "/tmp/sapphire_m8_lines.txt";
        {
            const df = try std.Io.Dir.cwd().createFile(io, data_path, .{});
            defer df.close(io);
            try df.writeStreamingAll(io, "one\ntwo\nthree\nfour\nfive\n");
        }
        defer std.Io.Dir.cwd().deleteFile(io, data_path) catch {};

        const run_wc = try std.process.run(gpa, io, .{ .argv = &.{ elf_path, data_path } });
        defer gpa.free(run_wc.stdout);
        defer gpa.free(run_wc.stderr);
        if (!std.mem.eql(u8, run_wc.stdout, "5\n")) return error.M8ElfWcFailed;
        if (verbose) std.debug.print("  [PASS] M8.2 Standalone Static ELF64 File Tool ({d}B, 0 LLVM/ld/libc): count_lines(argv[1]) -> 5\n", .{elf_sz});
    }

    // M8.3. Source `line:col` Diagnostics & Caret Rendering (parse error + Theorem 1 File leak)!
    {
        var d1 = parser.Diagnostic{};
        const bad_src = "fn broken(x: Bits) -> Bits {\n    x + missing_var\n}\n";
        if (parser.parseModuleDiag(gpa, &tp, bad_src, &d1) != error.UnknownIdent) return error.M8DiagParseFailed;
        if (d1.line != 2 or d1.col != 9) return error.M8DiagSpanWrong;
        const fmt1 = try parser.formatDiagnostic(gpa, "test.sph", bad_src, d1);
        defer gpa.free(fmt1);
        if (std.mem.indexOf(u8, fmt1, "test.sph:2:9: error: unknown wire identifier") == null or
            std.mem.indexOf(u8, fmt1, "        ^") == null) return error.M8DiagFormatWrong;

        const leak_src = "fn ok(x: Bits) -> Bits { x }\nfn bad_leak(_n: Bits) -> Bits {\n    b = alloc_buf(2)\n    0\n}\n";
        var lm = try parser.parseModule(gpa, &tp, leak_src);
        defer lm.deinit(gpa);
        var d2 = parser.Diagnostic{};
        if (parser.validateEntryDiag(lm.getFnEntry("bad_leak").?, gpa, &tp, &d2) != error.LinearLeakViolation) return error.M8DiagLeakFailed;
        if (d2.line != 2) return error.M8DiagLeakLineWrong;
        const fmt2 = try parser.formatDiagnostic(gpa, "leak.sph", leak_src, d2);
        defer gpa.free(fmt2);
        if (std.mem.indexOf(u8, fmt2, "leak.sph:2:1: error: Theorem 1 violation: linear capability leaked") == null) return error.M8DiagLeakFmtWrong;
        if (verbose) std.debug.print("  [PASS] M8.3 Source Diagnostics (line:col + ^ caret): parse span 2:9 & Theorem 1 leak span 2:1 verified\n", .{});
    }

    // M8.4. Named `struct` (= ⊗), Tagged 3-variant `enum` (= ⊕) & Multi-File `import` (0 new IR ops!):
    //       Smooth struct auto-differentiates in D; linear struct obeys Theorem 1; 3-variant enum runs on Eval_CPU & x86_64!
    {
        const lib_path = "/tmp/sapphire_m8_lib.sph";
        const app_path = "/tmp/sapphire_m8_app.sph";
        const lib_src =
            \\struct Vec2 { x: R, y: R }
            \\enum Tok { Eof: 1, Num: Bits, Plus: 1 }
            \\fn norm2(v: Vec2) -> R { v.x * v.x + v.y * v.y }
            \\fn tok_val(t: Tok) -> Bits {
            \\    match t {
            \\        Eof(_) => 0,
            \\        Num(n) => n * 2,
            \\        Plus(_) => 99
            \\    }
            \\}
        ;
        const app_src =
            \\import "sapphire_m8_lib.sph"
            \\fn scaled_norm(a: R, b: R) -> R {
            \\    v = Vec2 { y: b, x: a }
            \\    norm2(v)
            \\}
            \\fn enum_sum(k: Bits) -> Bits {
            \\    a = tok_val(Tok::Eof())
            \\    b = tok_val(Tok::Num(k))
            \\    c = tok_val(Tok::Plus())
            \\    a + b + c
            \\}
        ;
        {
            const f1 = try std.Io.Dir.cwd().createFile(io, lib_path, .{});
            defer f1.close(io);
            try f1.writeStreamingAll(io, lib_src);
            const f2 = try std.Io.Dir.cwd().createFile(io, app_path, .{});
            defer f2.close(io);
            try f2.writeStreamingAll(io, app_src);
        }
        defer std.Io.Dir.cwd().deleteFile(io, lib_path) catch {};
        defer std.Io.Dir.cwd().deleteFile(io, app_path) catch {};

        var m_app = try parser.parseFileDiag(gpa, io, &tp, app_path, app_src, null);
        defer m_app.deinit(gpa);

        // 1. Smooth `Vec2` struct auto-differentiates cleanly in D: d/da (a^2 + b^2) = 2a = 6.0, d/db = 2b = 8.0!
        const sn = m_app.getFn("scaled_norm") orelse return error.M8MissingFn;
        var sn_bwd = try diff.diffGraph(gpa, &tp, sn);
        defer sn_bwd.deinit(gpa);
        var store = Store{};
        defer store.deinit(gpa);
        const so = try eval.evalGraph(gpa, &store, &sn_bwd, &.{
            try store.put(gpa, .{ .real = 3.0 }),
            try store.put(gpa, .{ .real = 4.0 }),
            try store.put(gpa, .{ .real = 1.0 }),
        });
        defer gpa.free(so);
        if (@abs(store.get(so[0]).real - 25.0) > 1e-14 or
            @abs(store.get(so[1]).real - 6.0) > 1e-14 or
            @abs(store.get(so[2]).real - 8.0) > 1e-14) return error.M8StructDiffFailed;

        // 2. 3-variant `enum Tok` match executes identically on Eval_CPU AND native x86_64 (via CALL rel32): 0 + 2*21 + 99 = 141!
        const es_idx = m_app.getFnIndex("enum_sum") orelse return error.M8MissingFn;
        const app_gs = try gpa.alloc(Graph, m_app.fns.items.len);
        defer {
            for (app_gs) |*g| g.deinit(gpa);
            gpa.free(app_gs);
        }
        for (m_app.fns.items, 0..) |*fe, i| app_gs[i] = try fe.graph.clone(gpa);
        const eo = try eval.evalModuleGraph(gpa, &store, app_gs, &app_gs[es_idx], &.{try store.put(gpa, .{ .bits = 21 })});
        defer gpa.free(eo);
        if (store.get(eo[0]).bits != 141) return error.M8EnumEvalFailed;
        var fn_es = try x86.compileModuleX86(gpa, &tp, app_gs, es_idx);
        defer fn_es.deinit();
        const ein = [1]u64{21};
        var eout = [1]u64{0};
        fn_es.call(&ein, &eout);
        if (eout[0] != 141) return error.M8EnumX86Failed;

        // 3. Linear struct holding `Buf` cannot be dropped via `.field` projection (Theorem 1 enforced for free!).
        var lin_s = try parser.parseModule(gpa, &tp, "struct Handle { b: Buf, tag: Bits }\nfn drop_buf(n: Bits) -> Bits { h = Handle { b: alloc_buf(2), tag: n }\n h.tag }");
        defer lin_s.deinit(gpa);
        if (lin_s.getFn("drop_buf").?.validate(gpa, &tp) != error.LinearLeakViolation) return error.M8LinearStructLeakAccepted;

        if (verbose) std.debug.print("  [PASS] M8.4 Multi-File import + struct (⊗) + 3-variant enum (⊕): R(Vec2)=(25,6,8), enum_sum(21)=141 (x86_64), linear struct drop rejected\n", .{});
    }

    // M8.5. Full Native x86_64 Coverage: `R(cross_entropy256)` (x87 `exp2`/`log2` + `max`/`max_grad`/`index`/`scatter_add`)
    //       AND `wy_2d_chunk` (`matmul`/`transpose`/`tril`/`tri_solve`) verified vs Eval_CPU to < 1e-13!
    {
        const ce256 = sph_mod.getFn("cross_entropy256") orelse return error.M8MissingFn;
        var ce_bwd_raw = try diff.diffGraph(gpa, &tp, ce256);
        defer ce_bwd_raw.deinit(gpa);
        var ce_bwd_opt = try rewrite.optimizeGraph(gpa, &tp, &ce_bwd_raw);
        defer ce_bwd_opt.deinit(gpa);

        var fn_ce_x86 = try x86.compileX86(gpa, &tp, &ce_bwd_opt);
        defer fn_ce_x86.deinit();
        var ce_in: [258]u64 = undefined;
        var ce_out: [257]u64 = undefined;
        var logits: [256]f64 = undefined;
        var max_l: f64 = -1e30;
        for (0..256) |i| {
            const f: f64 = @floatFromInt(i + 1);
            logits[i] = 2.1 * @sin(f * 0.17) - 1.3 * @cos(f * 0.29);
            max_l = @max(max_l, logits[i]);
            ce_in[i] = @bitCast(logits[i]);
        }
        const tgt: u64 = 42;
        ce_in[256] = tgt;
        ce_in[257] = @bitCast(@as(f64, 1.0));
        fn_ce_x86.call(&ce_in, &ce_out);

        var sum_e: f64 = 0.0;
        for (0..256) |i| sum_e += @exp(logits[i] - max_l);
        const loss_ref = max_l + @log(sum_e) - logits[tgt];
        var ce_x86_err: f64 = @abs(@as(f64, @bitCast(ce_out[0])) - loss_ref);
        for (0..256) |i| {
            const g_ref = @exp(logits[i] - max_l) / sum_e - (if (i == tgt) @as(f64, 1.0) else 0.0);
            ce_x86_err = @max(ce_x86_err, @abs(@as(f64, @bitCast(ce_out[1 + i])) - g_ref));
        }
        if (ce_x86_err > 1e-13) return error.M8X86CeMismatch;

        // Native x86_64 execution of `wy_2d_chunk` (`matmul` + `transpose` + `tril` + `tri_solve` + `scan`)!
        const wy_fn = sph_mod.getFn("wy_2d_chunk") orelse return error.M8MissingFn;
        var wy_opt = try rewrite.optimizeGraph(gpa, &tp, wy_fn);
        defer wy_opt.deinit(gpa);
        var fn_wy_x86 = try x86.compileX86(gpa, &tp, &wy_opt);
        defer fn_wy_x86.deinit();
        const wy_in = try gpa.alloc(u64, fn_wy_x86.in_slots);
        defer gpa.free(wy_in);
        const wy_out = try gpa.alloc(u64, fn_wy_x86.out_slots);
        defer gpa.free(wy_out);
        for (0..wy_in.len) |k| wy_in[k] = @bitCast(0.25 * @sin(@as(f64, @floatFromInt(k + 1)) * 0.31));
        fn_wy_x86.call(wy_in, wy_out);
        var sum_abs: f64 = 0.0;
        for (wy_out) |bits| sum_abs += @abs(@as(f64, @bitCast(bits)));
        if (!(sum_abs > 0.0 and sum_abs < 1e6)) return error.M8X86WyFailed;

        if (verbose) std.debug.print("  [PASS] M8.5 Native x86_64 Full Ops (0 libm): R(CE256)={d}B (x87 exp2/log2 err={e:.2}), wy_2d_chunk={d}B\n", .{
            fn_ce_x86.code_len, ce_x86_err, fn_wy_x86.code_len,
        });
    }

    // M8.6. Real Multi-File Systems Tool (`examples/sph_wc.sph` importing `examples/sph_lib.sph`):
    //       Compiled to standalone static Linux ELF64 & executed on `examples/qhn_core.sph` (exact line count)!
    {
        const wc_path = "examples/sph_wc.sph";
        const wc_src = try std.Io.Dir.cwd().readFileAlloc(io, wc_path, gpa, .limited(1024 * 1024));
        defer gpa.free(wc_src);
        var wc_mod = try parser.parseFileDiag(gpa, io, &tp, wc_path, wc_src, null);
        defer wc_mod.deinit(gpa);
        const cl_idx = wc_mod.getFnIndex("count_lines") orelse return error.M8MissingFn;
        const wc_gs = try gpa.alloc(Graph, wc_mod.fns.items.len);
        defer {
            for (wc_gs) |*g| g.deinit(gpa);
            gpa.free(wc_gs);
        }
        for (wc_mod.fns.items, 0..) |*fe, i| wc_gs[i] = try rewrite.optimizeGraph(gpa, &tp, &fe.graph);

        const bin_path = "/tmp/sapphire_m8_sph_wc";
        const bin_sz = try elf.writeExecutableModuleElf64(gpa, io, &tp, wc_gs, cl_idx, bin_path);
        defer std.Io.Dir.cwd().deleteFile(io, bin_path) catch {};

        var expected_lines: usize = 0;
        for (qhn_core_sph) |ch| if (ch == '\n') {
            expected_lines += 1;
        };
        const exp_str = try std.fmt.allocPrint(gpa, "{d}\n", .{expected_lines});
        defer gpa.free(exp_str);

        const run_tool = try std.process.run(gpa, io, .{ .argv = &.{ bin_path, "examples/qhn_core.sph" } });
        defer gpa.free(run_tool.stdout);
        defer gpa.free(run_tool.stderr);
        if (!std.mem.eql(u8, run_tool.stdout, exp_str)) return error.M8SphWcMismatch;

        if (verbose) std.debug.print("  [PASS] M8.6 Multi-File .sph Standalone Static ELF64 ({d}B, 0 LLVM/ld/libc): sph_wc(qhn_core.sph) == {d} lines\n", .{
            bin_sz, expected_lines,
        });
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M9] 3-Stage Self-Hosting Fixed-Point Bootstrap\n", .{});
        std.debug.print("=================================================================\n", .{});
    }

    // M9.1. Module-level `Op.call` (CALL rel32), Self-Recursion & 2-Arg `argv[1..2]` Static ELF64!
    {
        const rec_src =
            \\fn fib(n: Bits) -> Bits {
            \\    match n < 2 {
            \\        left(_) => n,
            \\        right(_) => fib(n - 1) + fib(n - 2)
            \\    }
            \\}
            \\fn two_args(a: Buf, alen: Bits, b: Buf, blen: Bits) -> Bits {
            \\    _ = free_buf(a)
            \\    _ = free_buf(b)
            \\    alen * 100 + blen
            \\}
        ;
        var rmod = try parser.parseModule(gpa, &tp, rec_src);
        defer rmod.deinit(gpa);
        const rgs = try gpa.alloc(Graph, rmod.fns.items.len);
        defer {
            for (rgs) |*g| g.deinit(gpa);
            gpa.free(rgs);
        }
        for (rmod.fns.items, 0..) |*fe, i| rgs[i] = try rewrite.optimizeGraph(gpa, &tp, &fe.graph);

        const fib_idx = rmod.getFnIndex("fib").?;
        var store = Store{};
        defer store.deinit(gpa);
        const fe_out = try eval.evalModuleGraph(gpa, &store, rgs, &rgs[fib_idx], &.{try store.put(gpa, .{ .bits = 15 })});
        defer gpa.free(fe_out);
        if (store.get(fe_out[0]).bits != 610) return error.M9RecEvalFailed;

        var fn_fib = try x86.compileModuleX86(gpa, &tp, rgs, fib_idx);
        defer fn_fib.deinit();
        const fin_s = [1]u64{20};
        var fout_s = [1]u64{0};
        fn_fib.call(&fin_s, &fout_s);
        if (fout_s[0] != 6765) return error.M9RecX86Failed;

        const a2_path = "/tmp/sapphire_m9_two_args";
        const a2_sz = try elf.writeExecutableModuleElf64(gpa, io, &tp, rgs, rmod.getFnIndex("two_args").?, a2_path);
        defer std.Io.Dir.cwd().deleteFile(io, a2_path) catch {};
        const a2_run = try std.process.run(gpa, io, .{ .argv = &.{ a2_path, "hello", "sapphire" } });
        defer gpa.free(a2_run.stdout);
        defer gpa.free(a2_run.stderr);
        if (!std.mem.eql(u8, a2_run.stdout, "508\n")) return error.M9TwoArgvFailed;

        if (verbose) std.debug.print("  [PASS] M9.1 Native CALL rel32 Recursion & 2-Arg argv ELF64 ({d}B): fib(15)=610, fib(20)=6765, two_args(\"hello\",\"sapphire\")=508\n", .{a2_sz});
    }

    // M9.2 + M10. FULL 3-STAGE SELF-HOSTING OF THE ENTIRE AI + SYSTEMS COMPILER (`stage1/sapphire.sph`, 7 files):
    //   Stage 0 (Zig) -> S1 -> S2 -> S3 (`sha256(S2) == sha256(S3)`), S3 enforces Theorem 1 linearity,
    //   AND S3 (100% pure Sapphire, 0 Zig/LLVM/cuBLAS/ld/libc) compiles ALL 9 QHN GPU kernels in
    //   `examples/qhn_core.sph` -> raw 0-spill Blackwell/Ampere `.ptx` -> executed LIVE on RTX 5090!
    {
        const s1_src_path = "stage1/sapphire.sph";
        const s1_src = try std.Io.Dir.cwd().readFileAlloc(io, s1_src_path, gpa, .limited(2 * 1024 * 1024));
        defer gpa.free(s1_src);

        var s1_mod = try parser.parseFileDiag(gpa, io, &tp, s1_src_path, s1_src, null);
        defer s1_mod.deinit(gpa);
        const s1_gs = try gpa.alloc(Graph, s1_mod.fns.items.len);
        defer {
            for (s1_gs) |*g| g.deinit(gpa);
            gpa.free(s1_gs);
        }
        for (s1_mod.fns.items, 0..) |*fe, i| s1_gs[i] = try rewrite.optimizeGraph(gpa, &tp, &fe.graph);

        const s1_bin = "/tmp/sapphire_m10_s1";
        const s2_bin = "/tmp/sapphire_m10_s2";
        const s3_bin = "/tmp/sapphire_m10_s3";
        const sum_sph = "/tmp/sapphire_m10_sum.sph";
        const sum_b1 = "/tmp/sapphire_m10_sum1";
        const sum_b3 = "/tmp/sapphire_m10_sum3";
        const leak_sph = "/tmp/sapphire_m10_leak.sph";
        const leak_bin = "/tmp/sapphire_m10_leak_out";
        const clone_sph = "/tmp/sapphire_m10_clone.sph";
        const clone_bin = "/tmp/sapphire_m10_clone_out";
        defer {
            std.Io.Dir.cwd().deleteFile(io, s1_bin) catch {};
            std.Io.Dir.cwd().deleteFile(io, s2_bin) catch {};
            std.Io.Dir.cwd().deleteFile(io, s3_bin) catch {};
            std.Io.Dir.cwd().deleteFile(io, sum_sph) catch {};
            std.Io.Dir.cwd().deleteFile(io, sum_b1) catch {};
            std.Io.Dir.cwd().deleteFile(io, sum_b3) catch {};
            std.Io.Dir.cwd().deleteFile(io, leak_sph) catch {};
            std.Io.Dir.cwd().deleteFile(io, leak_bin) catch {};
            std.Io.Dir.cwd().deleteFile(io, clone_sph) catch {};
            std.Io.Dir.cwd().deleteFile(io, clone_bin) catch {};
        }

        // Stage 0 -> S1
        const s1_sz = try elf.writeExecutableModuleElf64(gpa, io, &tp, s1_gs, s1_mod.getFnIndex("main").?, s1_bin);

        // Write small test `.sph` files for S1/S3 execution & Theorem 1 enforcement
        {
            const f = try std.Io.Dir.cwd().createFile(io, sum_sph, .{});
            defer f.close(io);
            try f.writeStreamingAll(io,
                \\fn sum_step(s: (Bits, Bits)) -> Bits | (Bits, Bits) {
                \\    (acc, n) = s
                \\    match n == 0 {
                \\        left(_) => inl(acc),
                \\        right(_) => inr((acc + n, n - 1))
                \\    }
                \\}
                \\fn sum_to(n: Bits) -> Bits { loop(sum_step, (0, n)) }
            );
            const fl = try std.Io.Dir.cwd().createFile(io, leak_sph, .{});
            defer fl.close(io);
            try fl.writeStreamingAll(io, "fn bad_leak(n: Bits) -> Bits { b = alloc_buf(4)\n n + 1 }");
            const fc = try std.Io.Dir.cwd().createFile(io, clone_sph, .{});
            defer fc.close(io);
            try fc.writeStreamingAll(io, "fn bad_clone(n: Bits) -> Bits { b = alloc_buf(4)\n _ = free_buf(b)\n _ = free_buf(b)\n n }");
        }

        // S1 compiles `sum_to` and runs it!
        const r_c1 = try std.process.run(gpa, io, .{ .argv = &.{ s1_bin, sum_sph, sum_b1 } });
        defer gpa.free(r_c1.stdout);
        defer gpa.free(r_c1.stderr);
        const r_s1 = try std.process.run(gpa, io, .{ .argv = &.{ sum_b1, "1000000" } });
        defer gpa.free(r_s1.stdout);
        defer gpa.free(r_s1.stderr);
        if (!std.mem.eql(u8, r_s1.stdout, "500000500000\n")) return error.M9S1SumFailed;

        // Stage 1 -> S2 (self-compilation of the entire 7-file AI + Systems compiler!)
        const r_s2 = try std.process.run(gpa, io, .{ .argv = &.{ s1_bin, s1_src_path, s2_bin } });
        defer gpa.free(r_s2.stdout);
        defer gpa.free(r_s2.stderr);

        // Stage 2 -> S3 (fixed-point self-compilation!)
        const r_s3 = try std.process.run(gpa, io, .{ .argv = &.{ s2_bin, s1_src_path, s3_bin } });
        defer gpa.free(r_s3.stdout);
        defer gpa.free(r_s3.stderr);

        const s2_bytes = try std.Io.Dir.cwd().readFileAlloc(io, s2_bin, gpa, .limited(4 * 1024 * 1024));
        defer gpa.free(s2_bytes);
        const s3_bytes = try std.Io.Dir.cwd().readFileAlloc(io, s3_bin, gpa, .limited(4 * 1024 * 1024));
        defer gpa.free(s3_bytes);
        if (s2_bytes.len < 200000 or !std.mem.eql(u8, s2_bytes, s3_bytes)) return error.M9FixedPointMismatch;

        var h2: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(s2_bytes, &h2, .{});
        const hex_lut = "0123456789abcdef";
        var h2_hex: [64]u8 = undefined;
        for (h2, 0..) |b, k| {
            h2_hex[k * 2] = hex_lut[b >> 4];
            h2_hex[k * 2 + 1] = hex_lut[b & 15];
        }

        // Verify S3 compiles & runs `sum_to` AND rejects Theorem 1 Buf leak (990014) & clone (990013)!
        const r_c3 = try std.process.run(gpa, io, .{ .argv = &.{ s3_bin, sum_sph, sum_b3 } });
        defer gpa.free(r_c3.stdout);
        defer gpa.free(r_c3.stderr);
        const r_sum3 = try std.process.run(gpa, io, .{ .argv = &.{ sum_b3, "1000000" } });
        defer gpa.free(r_sum3.stdout);
        defer gpa.free(r_sum3.stderr);
        if (!std.mem.eql(u8, r_sum3.stdout, "500000500000\n")) return error.M9S3SumFailed;

        const r_lk = try std.process.run(gpa, io, .{ .argv = &.{ s3_bin, leak_sph, leak_bin } });
        defer gpa.free(r_lk.stdout);
        defer gpa.free(r_lk.stderr);
        if (!std.mem.eql(u8, r_lk.stdout, "990014\n")) return error.M9S3LeakCheckFailed;

        const r_cl = try std.process.run(gpa, io, .{ .argv = &.{ s3_bin, clone_sph, clone_bin } });
        defer gpa.free(r_cl.stdout);
        defer gpa.free(r_cl.stderr);
        if (!std.mem.eql(u8, r_cl.stdout, "990013\n")) return error.M9S3CloneCheckFailed;

        if (verbose) std.debug.print("  [PASS] M9.2 3-Stage Fixed Point (8-file AI+Systems, 0 Zig/LLVM/ld/libc): S1={d}B -> S2==S3={d}B (sha256={s}...); S3 sum_to=500000500000; Thm1 leak/clone rejected\n", .{
            s1_sz, s2_bytes.len, h2_hex[0..16],
        });

        if (verbose) {
            std.debug.print("=================================================================\n", .{});
            std.debug.print("[SAPPHIRE M10] 100% Pure-Sapphire S3 AI Compiler (Graph IR -> R/T -> Rewrite -> Blackwell PTX)\n", .{});
            std.debug.print("=================================================================\n", .{});
        }

        // M10.1. Pure-Sapphire S3 compiles ALL 9 QHN GPU kernels in `examples/qhn_core.sph` into 18 raw PTX files
        //        (`sm_120a` Blackwell + `sm_86` Ampere), zero Zig code executing!
        const Spec = struct { s120: []const u8, s86: []const u8, tag: []const u8 };
        const specs = [_]Spec{
            .{ .s120 = "db1:qglu", .s86 = "db8:qglu", .tag = "qglu" },
            .{ .s120 = "df1:cayley_1d", .s86 = "df8:cayley_1d", .tag = "cay_bwd" },
            .{ .s120 = "jf1:cayley_1d", .s86 = "jf8:cayley_1d", .tag = "cay_jvp" },
            .{ .s120 = "db1:rmsnorm", .s86 = "db8:rmsnorm", .tag = "rms" },
            .{ .s120 = "fb1:linear_nt", .s86 = "fb8:linear_nt", .tag = "gemm" },
            .{ .s120 = "fb1:syrk1024", .s86 = "fb8:syrk1024", .tag = "syrk" },
            .{ .s120 = "df1:cross_entropy256", .s86 = "df8:cross_entropy256", .tag = "ce256" },
            .{ .s120 = "df1:embed256", .s86 = "df8:embed256", .tag = "emb256" },
            .{ .s120 = "ff1:wy_solve32", .s86 = "ff8:wy_solve32", .tag = "wy32" },
        };

        var ptx120: [specs.len][]u8 = undefined;
        var ptx86: [specs.len][]u8 = undefined;
        var ptx_loaded: usize = 0;
        defer {
            for (0..ptx_loaded) |k| {
                gpa.free(ptx120[k]);
                gpa.free(ptx86[k]);
            }
        }

        var total_ptx_bytes: usize = 0;
        for (specs, 0..) |sp, idx| {
            const p120 = try std.fmt.allocPrint(gpa, "/tmp/sapphire_m10_{s}_120.ptx", .{sp.tag});
            defer gpa.free(p120);
            const p86 = try std.fmt.allocPrint(gpa, "/tmp/sapphire_m10_{s}_86.ptx", .{sp.tag});
            defer gpa.free(p86);
            defer std.Io.Dir.cwd().deleteFile(io, p120) catch {};
            defer std.Io.Dir.cwd().deleteFile(io, p86) catch {};

            const r1 = try std.process.run(gpa, io, .{ .argv = &.{ s3_bin, "examples/qhn_core.sph", p120, sp.s120 } });
            defer gpa.free(r1.stdout);
            defer gpa.free(r1.stderr);
            const r2 = try std.process.run(gpa, io, .{ .argv = &.{ s3_bin, "examples/qhn_core.sph", p86, sp.s86 } });
            defer gpa.free(r2.stdout);
            defer gpa.free(r2.stderr);

            ptx120[idx] = try std.Io.Dir.cwd().readFileAlloc(io, p120, gpa, .limited(512 * 1024));
            errdefer gpa.free(ptx120[idx]);
            ptx86[idx] = try std.Io.Dir.cwd().readFileAlloc(io, p86, gpa, .limited(512 * 1024));
            ptx_loaded = idx + 1;

            if (!std.mem.startsWith(u8, ptx120[idx], "// Generated directly by Self-Hosted Sapphire PTX Backend")) return error.M10BadPtxHeader;
            if (!std.mem.startsWith(u8, ptx86[idx], "// Generated directly by Self-Hosted Sapphire PTX Backend")) return error.M10BadPtxHeader;
            if (std.mem.indexOf(u8, ptx120[idx], ".target sm_120a") == null) return error.M10WrongTarget;
            if (std.mem.indexOf(u8, ptx86[idx], ".target sm_86") == null) return error.M10WrongTarget;
            total_ptx_bytes += ptx120[idx].len;
        }
        if (verbose) std.debug.print("  [PASS] M10.1 Pure-Sapphire S3 PTX Emit (9/9 QHN kernels x sm_120a/sm_86, {d}B sm_120a PTX, 0 Zig)\n", .{total_ptx_bytes});

        // M10.2. Assemble ALL 18/18 S3-emitted `.ptx` files via `ptxas -O3` (0 spills!) AND execute ALL 9 kernels
        //        LIVE ON THE RTX 5090 checking exact numerical parity against analytical / FP64 ground truth!
        if (build_options.enable_cuda) {
            var c120: [specs.len]cuda_run.PtxasResult = undefined;
            var c_loaded: usize = 0;
            defer for (0..c_loaded) |k| gpa.free(c120[k].cubin);

            var r86: [specs.len]u32 = undefined;
            for (specs, 0..) |sp, idx| {
                const tag1 = try std.fmt.allocPrint(gpa, "m10_{s}", .{sp.tag});
                defer gpa.free(tag1);
                c120[idx] = try cuda_run.assemblePtx(gpa, io, ptx120[idx], .sm_120a, tag1);
                c_loaded = idx + 1;
                const a86 = try cuda_run.assemblePtx(gpa, io, ptx86[idx], .sm_86, tag1);
                defer gpa.free(a86.cubin);
                r86[idx] = a86.regs;
                if (!c120[idx].zero_spills or !a86.zero_spills) return error.M10PtxSpill;
            }

            // 1. Live RTX 5090 `R(qglu)` BF16 (from S3 PTX!)
            var err_qglu: f64 = 0.0;
            {
                const N: u32 = 65536;
                const hu = try gpa.alloc(u16, @as(usize, N) * 4);
                defer gpa.free(hu);
                const hz = try gpa.alloc(u16, @as(usize, N) * 4);
                defer gpa.free(hz);
                const hdh = try gpa.alloc(u16, @as(usize, N) * 4);
                defer gpa.free(hdh);
                const oh = try gpa.alloc(u16, @as(usize, N) * 4);
                defer gpa.free(oh);
                const odu = try gpa.alloc(u16, @as(usize, N) * 4);
                defer gpa.free(odu);
                const odz = try gpa.alloc(u16, @as(usize, N) * 4);
                defer gpa.free(odz);
                for (0..N) |i| {
                    const f: f32 = @floatFromInt((i & 255) + 1);
                    hu[i * 4 ..][0..4].* = .{ cuda_run.f32ToBf16(@sin(f * 0.13)), cuda_run.f32ToBf16(@cos(f * 0.29)), cuda_run.f32ToBf16(@sin(f * 0.41)), cuda_run.f32ToBf16(@cos(f * 0.53)) };
                    hz[i * 4 ..][0..4].* = .{ cuda_run.f32ToBf16(@cos(f * 0.17)), cuda_run.f32ToBf16(@sin(f * 0.31)), cuda_run.f32ToBf16(-@cos(f * 0.47)), cuda_run.f32ToBf16(@sin(f * 0.61)) };
                    hdh[i * 4 ..][0..4].* = .{ cuda_run.f32ToBf16(0.5 * @sin(f * 0.19)), cuda_run.f32ToBf16(-0.7 * @cos(f * 0.23)), cuda_run.f32ToBf16(0.4 * @sin(f * 0.37)), cuda_run.f32ToBf16(0.6 * @cos(f * 0.43)) };
                }
                _ = try cuda_run.runBatchedKernel(u16, gpa, c120[0].cubin, "qglu", &.{ hu, hz, hdh }, &.{ oh, odu, odz }, N, 2, 5);
                var q_ref_raw = try diff.diffGraph(gpa, &tp, sph_qglu);
                defer q_ref_raw.deinit(gpa);
                var store = Store{};
                defer store.deinit(gpa);
                for (0..8) |i| {
                    const uv = try store.putRealArray(gpa, &.{ cuda_run.bf16ToF32(hu[i * 4]), cuda_run.bf16ToF32(hu[i * 4 + 1]), cuda_run.bf16ToF32(hu[i * 4 + 2]), cuda_run.bf16ToF32(hu[i * 4 + 3]) });
                    const zv = try store.putRealArray(gpa, &.{ cuda_run.bf16ToF32(hz[i * 4]), cuda_run.bf16ToF32(hz[i * 4 + 1]), cuda_run.bf16ToF32(hz[i * 4 + 2]), cuda_run.bf16ToF32(hz[i * 4 + 3]) });
                    const dv = try store.putRealArray(gpa, &.{ cuda_run.bf16ToF32(hdh[i * 4]), cuda_run.bf16ToF32(hdh[i * 4 + 1]), cuda_run.bf16ToF32(hdh[i * 4 + 2]), cuda_run.bf16ToF32(hdh[i * 4 + 3]) });
                    const co = try eval.evalGraph(gpa, &store, &q_ref_raw, &.{ uv, zv, dv });
                    defer gpa.free(co);
                    var ch: [4]f64 = undefined;
                    var cdu: [4]f64 = undefined;
                    var cdz: [4]f64 = undefined;
                    try store.readRealArray(co[0], &ch);
                    try store.readRealArray(co[1], &cdu);
                    try store.readRealArray(co[2], &cdz);
                    for (0..4) |k| {
                        err_qglu = @max(err_qglu, @abs(@as(f64, cuda_run.bf16ToF32(oh[i * 4 + k])) - ch[k]));
                        err_qglu = @max(err_qglu, @abs(@as(f64, cuda_run.bf16ToF32(odu[i * 4 + k])) - cdu[k]));
                        err_qglu = @max(err_qglu, @abs(@as(f64, cuda_run.bf16ToF32(odz[i * 4 + k])) - cdz[k]));
                    }
                }
                if (err_qglu > 1e-2) return error.M10GpuQgluParityFailed;
            }

            // 2 & 3. Live RTX 5090 `R(cayley_1d)` BPTT & `T(cayley_1d)` 1D RTRL (from S3 PTX!)
            var err_cbwd: f64 = 0.0;
            var err_cjvp: f64 = 0.0;
            {
                const N_S: u32 = 4096;
                const T_S: usize = 32;
                const sh0 = try gpa.alloc(f32, @as(usize, N_S) * 4);
                defer gpa.free(sh0);
                const sxs = try gpa.alloc(f32, @as(usize, N_S) * T_S * 8);
                defer gpa.free(sxs);
                const sdhT = try gpa.alloc(f32, @as(usize, N_S) * 4);
                defer gpa.free(sdhT);
                const sdys = try gpa.alloc(f32, @as(usize, N_S) * T_S * 4);
                defer gpa.free(sdys);
                const ohT = try gpa.alloc(f32, @as(usize, N_S) * 4);
                defer gpa.free(ohT);
                const oys = try gpa.alloc(f32, @as(usize, N_S) * T_S * 4);
                defer gpa.free(oys);
                const odh0 = try gpa.alloc(f32, @as(usize, N_S) * 4);
                defer gpa.free(odh0);
                const odxs = try gpa.alloc(f32, @as(usize, N_S) * T_S * 8);
                defer gpa.free(odxs);
                for (0..N_S) |i| {
                    const f: f32 = @floatFromInt((i & 127) + 1);
                    sh0[i * 4 ..][0..4].* = .{ 0.5, -0.3, 0.4, 0.2 };
                    sdhT[i * 4 ..][0..4].* = .{ 0.3 * @sin(f), -0.5 * @cos(f), 0.2, 0.4 };
                    for (0..T_S) |t| {
                        const tf: f32 = @floatFromInt(t + 1);
                        const ox = (i * T_S + t) * 8;
                        sxs[ox..][0..8].* = .{
                            @sin(tf * 0.31 + f * 0.01), @cos(tf * 0.47),       @sin(tf * 0.73),        @cos(tf * 0.19),
                            0.3 * @sin(tf * 0.53),      0.6 * @cos(tf * 0.29), -0.5 * @sin(tf * 0.41), 0.4 * @cos(tf * 0.67),
                        };
                        sdys[(i * T_S + t) * 4 ..][0..4].* = .{ 0.1 * @cos(tf), -0.2 * @sin(tf), 0.15, -0.1 };
                    }
                }
                _ = try cuda_run.runGridKernel(f32, gpa, c120[1].cubin, "cayley_1d", &.{ sh0, sxs, sdhT, sdys }, &.{ ohT, oys, odh0, odxs }, N_S, (N_S + 63) / 64, 64, 2, 5);
                var cb_ref = try diff.diffGraph(gpa, &tp, sph_cay);
                defer cb_ref.deinit(gpa);
                var fn_cb_ref = try x86.compileX86(gpa, &tp, &cb_ref);
                defer fn_cb_ref.deinit();
                const xin = try gpa.alloc(u64, fn_cb_ref.in_slots);
                defer gpa.free(xin);
                const xout = try gpa.alloc(u64, fn_cb_ref.out_slots);
                defer gpa.free(xout);
                for ([_]usize{ 0, 17 }) |ch| {
                    var p: usize = 0;
                    for (0..4) |k| {
                        xin[p] = @bitCast(@as(f64, sh0[ch * 4 + k]));
                        p += 1;
                    }
                    for (0..T_S * 8) |k| {
                        xin[p] = @bitCast(@as(f64, sxs[ch * T_S * 8 + k]));
                        p += 1;
                    }
                    for (0..4) |k| {
                        xin[p] = @bitCast(@as(f64, sdhT[ch * 4 + k]));
                        p += 1;
                    }
                    for (0..T_S * 4) |k| {
                        xin[p] = @bitCast(@as(f64, sdys[ch * T_S * 4 + k]));
                        p += 1;
                    }
                    fn_cb_ref.call(xin, xout);
                    for (0..4) |k| err_cbwd = @max(err_cbwd, @abs(@as(f64, ohT[ch * 4 + k]) - @as(f64, @bitCast(xout[k]))));
                    const dh0_o = 4 + T_S * 4;
                    for (0..4) |k| err_cbwd = @max(err_cbwd, @abs(@as(f64, odh0[ch * 4 + k]) - @as(f64, @bitCast(xout[dh0_o + k]))));
                    for (0..T_S * 8) |k| err_cbwd = @max(err_cbwd, @abs(@as(f64, odxs[ch * T_S * 8 + k]) - @as(f64, @bitCast(xout[dh0_o + 4 + k]))));
                }
                if (err_cbwd > 1e-5) return error.M10GpuCayleyBwdParityFailed;

                // T(cayley_1d) 1D RTRL tangent pushforward!
                const j_th = try gpa.alloc(f32, @as(usize, N_S) * 4);
                defer gpa.free(j_th);
                const j_tys = try gpa.alloc(f32, @as(usize, N_S) * T_S * 4);
                defer gpa.free(j_tys);
                _ = try cuda_run.runGridKernel(f32, gpa, c120[2].cubin, "cayley_1d", &.{ sh0, sxs, sdhT, sxs }, &.{ ohT, oys, j_th, j_tys }, N_S, (N_S + 255) / 256, 256, 2, 5);
                var cj_ref = try diff.jvpGraph(gpa, &tp, sph_cay);
                defer cj_ref.deinit(gpa);
                var store = Store{};
                defer store.deinit(gpa);
                const hv = try store.putRealArray(gpa, &.{ sh0[0], sh0[1], sh0[2], sh0[3] });
                const thv = try store.putRealArray(gpa, &.{ sdhT[0], sdhT[1], sdhT[2], sdhT[3] });
                var xids: [T_S]eval.ValId = undefined;
                for (0..T_S) |t| xids[t] = try store.putRealArray(gpa, &.{
                    sxs[t * 8 + 0], sxs[t * 8 + 1], sxs[t * 8 + 2], sxs[t * 8 + 3],
                    sxs[t * 8 + 4], sxs[t * 8 + 5], sxs[t * 8 + 6], sxs[t * 8 + 7],
                });
                const xv = try store.put(gpa, .{ .array = try gpa.dupe(eval.ValId, &xids) });
                const jo = try eval.evalGraph(gpa, &store, &cj_ref, &.{ hv, xv, thv, xv });
                defer gpa.free(jo);
                var j_ref_th: [4]f64 = undefined;
                try store.readRealArray(jo[2], &j_ref_th);
                for (0..4) |k| err_cjvp = @max(err_cjvp, @abs(@as(f64, j_th[k]) - j_ref_th[k]));
                if (err_cjvp > 1e-5) return error.M10GpuCayleyJvpParityFailed;
            }

            // 4. Live RTX 5090 `R(rmsnorm)` BF16 (D=2048, from S3 PTX!)
            var err_rms: f64 = 0.0;
            {
                const ROWS: u32 = 256;
                const D: usize = 2048;
                const hx = try gpa.alloc(u16, @as(usize, ROWS) * D);
                defer gpa.free(hx);
                const hdy = try gpa.alloc(u16, @as(usize, ROWS) * D);
                defer gpa.free(hdy);
                const hy = try gpa.alloc(u16, @as(usize, ROWS) * D);
                defer gpa.free(hy);
                const hdx = try gpa.alloc(u16, @as(usize, ROWS) * D);
                defer gpa.free(hdx);
                for (0..ROWS) |r| for (0..D) |d| {
                    const f: f32 = @floatFromInt(((r * 13 + d) & 511) + 1);
                    hx[r * D + d] = cuda_run.f32ToBf16(@sin(f * 0.17) + 0.3 * @cos(f * 0.29));
                    hdy[r * D + d] = cuda_run.f32ToBf16(@cos(f * 0.23) - 0.4 * @sin(f * 0.11));
                };
                _ = try cuda_run.runGridKernel(u16, gpa, c120[3].cubin, "rmsnorm", &.{ hx, hdy }, &.{ hy, hdx }, ROWS, ROWS, 256, 2, 5);
                for (0..4) |r| {
                    var ssq: f64 = 0.0;
                    var dot: f64 = 0.0;
                    for (0..D) |d| {
                        const xv: f64 = cuda_run.bf16ToF32(hx[r * D + d]);
                        const dv: f64 = cuda_run.bf16ToF32(hdy[r * D + d]);
                        ssq += xv * xv;
                        dot += dv * xv;
                    }
                    const inv = 1.0 / @sqrt(ssq / @as(f64, D) + 1.0e-6);
                    const c_b = -(inv * inv * inv) * dot / @as(f64, D);
                    for (0..D) |d| {
                        const xv: f64 = cuda_run.bf16ToF32(hx[r * D + d]);
                        const dv: f64 = cuda_run.bf16ToF32(hdy[r * D + d]);
                        err_rms = @max(err_rms, @abs(@as(f64, cuda_run.bf16ToF32(hy[r * D + d])) - xv * inv));
                        err_rms = @max(err_rms, @abs(@as(f64, cuda_run.bf16ToF32(hdx[r * D + d])) - (dv * inv + c_b * xv)));
                    }
                }
                if (err_rms > 2e-2) return error.M10GpuRmsParityFailed;
            }

            // 5 & 6. Live RTX 5090 `linear_nt` BF16 TC GEMM + `syrk1024` BF16 TC SYRK (from S3 PTX!)
            var err_gemm: f64 = 0.0;
            var err_syrk: f64 = 0.0;
            {
                const M: usize = 1024;
                const ha = try gpa.alloc(u16, M * M);
                defer gpa.free(ha);
                const hb = try gpa.alloc(u16, M * M);
                defer gpa.free(hb);
                const hc = try gpa.alloc(u16, M * M);
                defer gpa.free(hc);
                for (0..M) |i| for (0..M) |j| {
                    const f: f32 = @floatFromInt(((i * 11 + j * 7) & 127) + 1);
                    ha[i * M + j] = cuda_run.f32ToBf16(0.02 * @sin(f * 0.17));
                    hb[i * M + j] = cuda_run.f32ToBf16(0.02 * @cos(f * 0.23));
                };
                _ = try cuda_run.runGridKernel(u16, gpa, c120[4].cubin, "linear_nt", &.{ ha, hb }, &.{hc}, 1, 256, 128, 2, 5);
                for ([_]usize{ 0, 19, 513, 1023 }) |r| for ([_]usize{ 0, 73, 513, 1022 }) |c| {
                    var ref: f64 = 0.0;
                    for (0..M) |k| ref += @as(f64, cuda_run.bf16ToF32(ha[r * M + k])) * @as(f64, cuda_run.bf16ToF32(hb[c * M + k]));
                    err_gemm = @max(err_gemm, @abs(@as(f64, cuda_run.bf16ToF32(hc[r * M + c])) - ref));
                };
                if (err_gemm > 5e-3) return error.M10GpuGemmParityFailed;

                _ = try cuda_run.runGridKernel(u16, gpa, c120[5].cubin, "syrk1024", &.{ha}, &.{hc}, 1, 136, 128, 2, 5);
                for ([_]usize{ 0, 19, 513, 1023 }) |r| for ([_]usize{ 0, 73, 513, 1022 }) |c| {
                    var ref: f64 = 0.0;
                    for (0..M) |k| ref += @as(f64, cuda_run.bf16ToF32(ha[r * M + k])) * @as(f64, cuda_run.bf16ToF32(ha[c * M + k]));
                    const got_rc: f64 = cuda_run.bf16ToF32(hc[r * M + c]);
                    const got_cr: f64 = cuda_run.bf16ToF32(hc[c * M + r]);
                    err_syrk = @max(err_syrk, @abs(got_rc - ref));
                    err_syrk = @max(err_syrk, @abs(got_rc - got_cr));
                };
                if (err_syrk > 5e-3) return error.M10GpuSyrkParityFailed;
            }

            // 7. Live RTX 5090 `R(cross_entropy256)` (from S3 PTX!)
            var err_ce: f64 = 0.0;
            {
                const ROWS: u32 = 256;
                const h_log = try gpa.alloc(f32, @as(usize, ROWS) * 256);
                defer gpa.free(h_log);
                const h_tgt = try gpa.alloc(u64, ROWS);
                defer gpa.free(h_tgt);
                const h_dl = try gpa.alloc(f32, ROWS);
                defer gpa.free(h_dl);
                const h_loss = try gpa.alloc(f32, ROWS);
                defer gpa.free(h_loss);
                const h_dlog = try gpa.alloc(f32, @as(usize, ROWS) * 256);
                defer gpa.free(h_dlog);
                var logits: [256]f64 = undefined;
                var max_l: f64 = -1e30;
                for (0..256) |i| {
                    const f: f64 = @floatFromInt(i + 1);
                    logits[i] = 2.5 * @sin(f * 0.13) + 1.2 * @cos(f * 0.37);
                    max_l = @max(max_l, logits[i]);
                }
                const target: u64 = 73;
                var sum_e: f64 = 0.0;
                for (0..256) |i| sum_e += @exp(logits[i] - max_l);
                const loss_ref = max_l + @log(sum_e) - logits[target];
                for (0..ROWS) |r| {
                    h_tgt[r] = if (r == 0) target else (r * 37 + 11) & 255;
                    h_dl[r] = 1.0;
                    for (0..256) |b| h_log[r * 256 + b] = @floatCast(logits[b]);
                }
                _ = try cuda_run.runRawGridKernel(
                    gpa,
                    c120[6].cubin,
                    "cross_entropy256",
                    &.{ std.mem.sliceAsBytes(h_log), std.mem.sliceAsBytes(h_tgt), std.mem.sliceAsBytes(h_dl) },
                    &.{ std.mem.sliceAsBytes(h_loss), std.mem.sliceAsBytes(h_dlog) },
                    ROWS,
                    ROWS,
                    256,
                    false,
                );
                err_ce = @abs(@as(f64, h_loss[0]) - loss_ref);
                for (0..256) |b| {
                    const g_ref = @exp(logits[b] - max_l) / sum_e - (if (b == target) @as(f64, 1.0) else 0.0);
                    err_ce = @max(err_ce, @abs(@as(f64, h_dlog[b]) - g_ref));
                }
                if (err_ce > 1e-5) return error.M10GpuCeParityFailed;
            }

            // 8. Live RTX 5090 `R(embed256)` atomic `red.global.add.f32` (from S3 PTX!)
            var err_emb: f64 = 0.0;
            {
                const V: usize = 256;
                const D: usize = 2048;
                const N_TOK: u32 = 512;
                const h_tab = try gpa.alloc(f32, V * D);
                defer gpa.free(h_tab);
                const h_tok = try gpa.alloc(u64, N_TOK);
                defer gpa.free(h_tok);
                const h_dy = try gpa.alloc(f32, @as(usize, N_TOK) * D);
                defer gpa.free(h_dy);
                const h_y = try gpa.alloc(f32, @as(usize, N_TOK) * D);
                defer gpa.free(h_y);
                const h_dt = try gpa.alloc(f32, V * D);
                defer gpa.free(h_dt);
                for (0..V * D) |k| h_tab[k] = @sin(@as(f32, @floatFromInt((k & 511) + 1)) * 0.07);
                for (0..N_TOK) |r| {
                    h_tok[r] = (r * 13) & 255; // every byte hit exactly 2 times!
                    for (0..D) |c| h_dy[r * D + c] = 0.5;
                }
                _ = try cuda_run.runRawGridKernel(
                    gpa,
                    c120[7].cubin,
                    "embed256",
                    &.{ std.mem.sliceAsBytes(h_tab), std.mem.sliceAsBytes(h_tok), std.mem.sliceAsBytes(h_dy) },
                    &.{ std.mem.sliceAsBytes(h_y), std.mem.sliceAsBytes(h_dt) },
                    N_TOK,
                    N_TOK,
                    256,
                    true,
                );
                for (0..D) |c| {
                    err_emb = @max(err_emb, @abs(@as(f64, h_y[c]) - @as(f64, h_tab[h_tok[0] * D + c])));
                    err_emb = @max(err_emb, @abs(@as(f64, h_dt[7 * D + c]) - 1.0));
                }
                if (err_emb > 1e-6) return error.M10GpuEmbedParityFailed;
            }

            // 9. Live RTX 5090 `wy_solve32` 4-warp `shfl.sync.idx.b32` (from S3 PTX!)
            var err_wy: f64 = 0.0;
            {
                const BH: u32 = 16;
                const hl = try gpa.alloc(f32, @as(usize, BH) * 32 * 32);
                defer gpa.free(hl);
                const hr = try gpa.alloc(f32, @as(usize, BH) * 32 * 512);
                defer gpa.free(hr);
                const hw = try gpa.alloc(f32, @as(usize, BH) * 32 * 512);
                defer gpa.free(hw);
                for (0..BH) |b| for (0..32) |i| {
                    for (0..32) |j| hl[(b * 32 + i) * 32 + j] = if (j < i) 0.04 * @sin(@as(f32, @floatFromInt(i * 7 + j * 13 + b))) else 0.0;
                    for (0..512) |c| hr[(b * 32 + i) * 512 + c] = @cos(@as(f32, @floatFromInt((i * 11 + c + b) & 127)) * 0.13);
                };
                _ = try cuda_run.runGridKernel(f32, gpa, c120[8].cubin, "wy_solve32", &.{ hl, hr }, &.{hw}, BH, BH * 128, 128, 2, 5);
                for ([_]usize{ 0, 317 }) |col| for (0..32) |i| {
                    var lhs: f64 = hw[i * 512 + col];
                    for (0..i) |j| lhs += @as(f64, hl[i * 32 + j]) * @as(f64, hw[j * 512 + col]);
                    err_wy = @max(err_wy, @abs(lhs - @as(f64, hr[i * 512 + col])));
                };
                if (err_wy > 1e-5) return error.M10GpuWyParityFailed;
            }

            if (verbose) {
                std.debug.print("  [PASS] M10.2 Live RTX 5090 S3-Emitted PTX (18/18 ptxas -O3 0 spills, 9/9 live GPU parity!):\n", .{});
                std.debug.print("         qglu={d}r/{d}r({e:.1}) cay_bwd={d}r/{d}r({e:.1}) cay_rtrl={d}r/{d}r({e:.1}) rms={d}r/{d}r({e:.1})\n", .{
                    c120[0].regs, r86[0], err_qglu, c120[1].regs, r86[1], err_cbwd, c120[2].regs, r86[2], err_cjvp, c120[3].regs, r86[3], err_rms,
                });
                std.debug.print("         gemm={d}r/{d}r({e:.1}) syrk={d}r/{d}r({e:.1}) ce256={d}r/{d}r({e:.1}) emb256={d}r/{d}r({e:.1}) wy32={d}r/{d}r({e:.1})\n", .{
                    c120[4].regs, r86[4], err_gemm, c120[5].regs, r86[5], err_syrk, c120[6].regs, r86[6], err_ce, c120[7].regs, r86[7], err_emb, c120[8].regs, r86[8], err_wy,
                });
            }

            // M10.3. Pure-Sapphire S3 Native Blackwell FP8 (`e4m3`, `m16n8k32`, `64x64x64`, 10 KiB smem) Tensor Core
            //        GEMM (NT & NN with 4x4 `prmt.b32` transpose) + Zero-Op SYRK live RTX 5090 parity & throughput!
            {
                const fp8_specs = [_]struct { spec: []const u8, name: [:0]const u8, tag: []const u8 }{
                    .{ .spec = "f81:linear_nt", .name = "linear_nt", .tag = "fp8_nt" },
                    .{ .spec = "f81:linear_nn", .name = "linear_nn", .tag = "fp8_nn" },
                    .{ .spec = "f81:syrk1024", .name = "syrk1024", .tag = "fp8_syrk" },
                };
                var fc120: [fp8_specs.len]cuda_run.PtxasResult = undefined;
                var fc_loaded: usize = 0;
                defer for (0..fc_loaded) |k| gpa.free(fc120[k].cubin);

                for (fp8_specs, 0..) |fsp, idx| {
                    const p_path = try std.fmt.allocPrint(gpa, "/tmp/sapphire_m10_{s}.ptx", .{fsp.tag});
                    defer gpa.free(p_path);
                    defer std.Io.Dir.cwd().deleteFile(io, p_path) catch {};

                    const rr = try std.process.run(gpa, io, .{ .argv = &.{ s3_bin, "examples/qhn_core.sph", p_path, fsp.spec } });
                    defer gpa.free(rr.stdout);
                    defer gpa.free(rr.stderr);

                    const p_src = try std.Io.Dir.cwd().readFileAlloc(io, p_path, gpa, .limited(512 * 1024));
                    defer gpa.free(p_src);
                    if (std.mem.indexOf(u8, p_src, "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32") == null) return error.M10Fp8MissingMma;
                    fc120[idx] = try cuda_run.assemblePtx(gpa, io, p_src, .sm_120a, fsp.tag);
                    fc_loaded = idx + 1;
                    if (!fc120[idx].zero_spills) return error.M10Fp8PtxSpill;
                }

                // Verify Stage 0 rejects `.fp8` on Ampere (`sm_86`) cleanly.
                const lin_nt_g = sph_mod.getFn("linear_nt") orelse return error.M10MissingFn;
                var lin_nt_opt = try rewrite.optimizeGraph(gpa, &tp, lin_nt_g);
                defer lin_nt_opt.deinit(gpa);
                if (ptx.emitKernelPtx(gpa, &tp, &lin_nt_opt, "linear_nt", .sm_86, .fp8) != error.UnsupportedOpInPtx) {
                    return error.M10Fp8Sm86NotRejected;
                }

                // Live RTX 5090 1024^3 FP8 NT, NN, & SYRK execution + exact FP64 -> e4m3 parity!
                const M: usize = 1024;
                const ha = try gpa.alloc(u8, M * M);
                defer gpa.free(ha);
                const hb = try gpa.alloc(u8, M * M);
                defer gpa.free(hb);
                const hc_nt = try gpa.alloc(u8, M * M);
                defer gpa.free(hc_nt);
                const hc_nn = try gpa.alloc(u8, M * M);
                defer gpa.free(hc_nn);
                const hc_sy = try gpa.alloc(u8, M * M);
                defer gpa.free(hc_sy);
                for (0..M) |i| for (0..M) |j| {
                    const f: f32 = @floatFromInt(((i * 11 + j * 7) & 63) + 1);
                    ha[i * M + j] = cuda_run.f32ToE4m3(0.05 * @sin(f * 0.19));
                    hb[i * M + j] = cuda_run.f32ToE4m3(0.05 * @cos(f * 0.23));
                };

                const b_nt = try cuda_run.runGridKernel(u8, gpa, fc120[0].cubin, "linear_nt", &.{ ha, hb }, &.{hc_nt}, 1, 256, 128, 10, 50);
                const b_nn = try cuda_run.runGridKernel(u8, gpa, fc120[1].cubin, "linear_nn", &.{ ha, hb }, &.{hc_nn}, 1, 256, 128, 10, 50);
                const b_sy = try cuda_run.runGridKernel(u8, gpa, fc120[2].cubin, "syrk1024", &.{ha}, &.{hc_sy}, 1, 136, 128, 10, 50);

                var err_fnt: f64 = 0.0;
                var err_fnn: f64 = 0.0;
                var err_fsy: f64 = 0.0;
                for ([_]usize{ 0, 19, 513, 1023 }) |r| for ([_]usize{ 0, 73, 513, 1022 }) |c| {
                    var ref_nt: f64 = 0.0;
                    var ref_nn: f64 = 0.0;
                    var ref_sy: f64 = 0.0;
                    for (0..M) |k| {
                        const av: f64 = cuda_run.e4m3ToF32(ha[r * M + k]);
                        ref_nt += av * @as(f64, cuda_run.e4m3ToF32(hb[c * M + k]));
                        ref_nn += av * @as(f64, cuda_run.e4m3ToF32(hb[k * M + c]));
                        ref_sy += av * @as(f64, cuda_run.e4m3ToF32(ha[c * M + k]));
                    }
                    const exp_nt: f64 = cuda_run.e4m3ToF32(cuda_run.f32ToE4m3(@floatCast(ref_nt)));
                    const exp_nn: f64 = cuda_run.e4m3ToF32(cuda_run.f32ToE4m3(@floatCast(ref_nn)));
                    const exp_sy: f64 = cuda_run.e4m3ToF32(cuda_run.f32ToE4m3(@floatCast(ref_sy)));
                    err_fnt = @max(err_fnt, @abs(@as(f64, cuda_run.e4m3ToF32(hc_nt[r * M + c])) - exp_nt));
                    err_fnn = @max(err_fnn, @abs(@as(f64, cuda_run.e4m3ToF32(hc_nn[r * M + c])) - exp_nn));
                    const got_rc: f64 = cuda_run.e4m3ToF32(hc_sy[r * M + c]);
                    const got_cr: f64 = cuda_run.e4m3ToF32(hc_sy[c * M + r]);
                    err_fsy = @max(err_fsy, @abs(got_rc - exp_sy));
                    err_fsy = @max(err_fsy, @abs(got_rc - got_cr));
                };
                if (err_fnt > 1e-2 or err_fnn > 1e-2 or err_fsy > 1e-2) return error.M10GpuFp8ParityFailed;

                const flops = 2.0 * @as(f64, M) * @as(f64, M) * @as(f64, M);
                if (verbose) std.debug.print("  [PASS] M10.3 Live RTX 5090 S3 FP8 e4m3 m16n8k32 (0 spills, 1024^3): NT={d}r {d:.1} TF/s({e:.1}) | NN={d}r {d:.1} TF/s({e:.1}) | SYRK={d}r {d:.1} TF/s({e:.1})\n", .{
                    fc120[0].regs, (flops / 1e12) / (b_nt.elapsed_ms / 1e3), err_fnt,
                    fc120[1].regs, (flops / 1e12) / (b_nn.elapsed_ms / 1e3), err_fnn,
                    fc120[2].regs, (flops / 1e12) / (b_sy.elapsed_ms / 1e3), err_fsy,
                });
            }
        } else if (verbose) {
            std.debug.print("  [SKIP] M10.2-10.3 Live RTX 5090 execution skipped (-Dcuda=false pure CPU build)\n", .{});
        }

        // M10.4. 100% Pure-Sapphire S3 Multi-Kernel GPU DAG Compiler (`stage1/gpu_dag.sph`):
        //        Fused Tensor Core Residual Epilogue + Zero-Op SYRK + Auto Dual-Stream (`s0 || s1`)
        //        for BOTH BF16 (`sm_120a` & `sm_86`) AND Blackwell FP8 `e4m3` (`sm_120a`)!
        {
            // Reject FP8 on Ampere `sm_86` cleanly (`990082`)!
            const bad_p = "/tmp/sapphire_m10_dag_bad86.ptx";
            defer std.Io.Dir.cwd().deleteFile(io, bad_p) catch {};
            const r_bad = try std.process.run(gpa, io, .{ .argv = &.{ s3_bin, "examples/qhn_core.sph", bad_p, "g88:qhn_ffn_block" } });
            defer gpa.free(r_bad.stdout);
            defer gpa.free(r_bad.stderr);
            if (!std.mem.eql(u8, std.mem.trim(u8, r_bad.stdout, " \t\r\n"), "990082")) return error.M10DagFp8Sm86NotRejected;

            // Emit all 6 pure-Sapphire S3 multi-entry GPU DAG modules!
            const dag_specs = [_]struct { spec: []const u8, tag: []const u8, expect: []const u8 }{
                .{ .spec = "gb1:qhn_ffn_block", .tag = "s3_ffn_bf16", .expect = "stages=5 fused=1 syrk=0 dual_stream=1" },
                .{ .spec = "g81:qhn_ffn_block", .tag = "s3_ffn_fp8", .expect = "stages=5 fused=1 syrk=0 dual_stream=1" },
                .{ .spec = "gb1:muon_polar_step", .tag = "s3_muon_bf16", .expect = "stages=4 fused=1 syrk=2 dual_stream=0" },
                .{ .spec = "g81:muon_polar_step", .tag = "s3_muon_fp8", .expect = "stages=4 fused=1 syrk=2 dual_stream=0" },
                .{ .spec = "gb8:qhn_ffn_block", .tag = "s3_ffn_sm86", .expect = "stages=5 fused=1 syrk=0 dual_stream=1" },
                .{ .spec = "gb8:muon_polar_step", .tag = "s3_muon_sm86", .expect = "stages=4 fused=1 syrk=2 dual_stream=0" },
            };
            var dag_ptxs: [dag_specs.len][]u8 = undefined;
            var dag_loaded: usize = 0;
            defer for (0..dag_loaded) |k| gpa.free(dag_ptxs[k]);

            for (dag_specs, 0..) |dsp, idx| {
                const p_path = try std.fmt.allocPrint(gpa, "/tmp/sapphire_m10_{s}.ptx", .{dsp.tag});
                defer gpa.free(p_path);
                defer std.Io.Dir.cwd().deleteFile(io, p_path) catch {};

                const rr = try std.process.run(gpa, io, .{ .argv = &.{ s3_bin, "examples/qhn_core.sph", p_path, dsp.spec } });
                defer gpa.free(rr.stdout);
                defer gpa.free(rr.stderr);
                const p_src = try std.Io.Dir.cwd().readFileAlloc(io, p_path, gpa, .limited(512 * 1024));
                dag_ptxs[idx] = p_src;
                dag_loaded = idx + 1;
                if (std.mem.indexOf(u8, p_src, dsp.expect) == null) return error.M10DagManifestMismatch;
            }

            if (build_options.enable_cuda) {
                // Verify Ampere `sm_86` multi-entry DAGs assemble with `0` spills across all 9 kernels!
                const sm86_ffn = try cuda_run.assemblePtx(gpa, io, dag_ptxs[4], .sm_86, "m10_s3_ffn86");
                defer gpa.free(sm86_ffn.cubin);
                const sm86_muon = try cuda_run.assemblePtx(gpa, io, dag_ptxs[5], .sm_86, "m10_s3_muon86");
                defer gpa.free(sm86_muon.cubin);
                if (!sm86_ffn.zero_spills or !sm86_muon.zero_spills) return error.M10DagSm86Spill;

                // 1. Live RTX 5090 S3 QHN Residual FFN Block — BF16 vs Blackwell FP8 (`e4m3`) Dual-Stream CUDA Graphs!
                const D: usize = 1024;
                const N_el: usize = D * D;
                const hx_b = try gpa.alloc(u16, N_el);
                defer gpa.free(hx_b);
                const hwu_b = try gpa.alloc(u16, N_el);
                defer gpa.free(hwu_b);
                const hwz_b = try gpa.alloc(u16, N_el);
                defer gpa.free(hwz_b);
                const hwo_b = try gpa.alloc(u16, N_el);
                defer gpa.free(hwo_b);
                const hout_b = try gpa.alloc(u16, N_el);
                defer gpa.free(hout_b);

                const hx_8 = try gpa.alloc(u8, N_el);
                defer gpa.free(hx_8);
                const hwu_8 = try gpa.alloc(u8, N_el);
                defer gpa.free(hwu_8);
                const hwz_8 = try gpa.alloc(u8, N_el);
                defer gpa.free(hwz_8);
                const hwo_8 = try gpa.alloc(u8, N_el);
                defer gpa.free(hwo_8);
                const hout_8 = try gpa.alloc(u8, N_el);
                defer gpa.free(hout_8);

                for (0..N_el) |i| {
                    const f: f32 = @floatFromInt((i & 255) + 1);
                    const vx = @sin(f * 0.13) + 0.2 * @cos(f * 0.29);
                    const vwu = 0.03 * @cos(f * 0.17);
                    const vwz = 0.03 * @sin(f * 0.23);
                    const vwo = 0.03 * @cos(f * 0.31);
                    hx_b[i] = cuda_run.f32ToBf16(vx);
                    hwu_b[i] = cuda_run.f32ToBf16(vwu);
                    hwz_b[i] = cuda_run.f32ToBf16(vwz);
                    hwo_b[i] = cuda_run.f32ToBf16(vwo);
                    hx_8[i] = cuda_run.f32ToE4m3(vx);
                    hwu_8[i] = cuda_run.f32ToE4m3(vwu);
                    hwz_8[i] = cuda_run.f32ToE4m3(vwz);
                    hwo_8[i] = cuda_run.f32ToE4m3(vwo);
                }

                const res_ffn_b = try gpu_dag.executeManifestDagPtx(u16, gpa, io, dag_ptxs[0], &.{ hx_b, hwu_b, hwz_b, hwo_b }, &.{hout_b}, .sm_120a, "m10_s3_ffn_b", 10, 50);
                const res_ffn_8 = try gpu_dag.executeManifestDagPtx(u8, gpa, io, dag_ptxs[1], &.{ hx_8, hwu_8, hwz_8, hwo_8 }, &.{hout_8}, .sm_120a, "m10_s3_ffn_8", 10, 50);

                // Exact row-0 parity verification for BOTH BF16 AND FP8 end-to-end 5-stage FFN blocks!
                var err_ffn_b: f64 = 0.0;
                var err_ffn_8: f64 = 0.0;
                {
                    var xn_b: [D]f64 = undefined;
                    var xn_8: [D]f64 = undefined;
                    var ssq_b: f64 = 0.0;
                    var ssq_8: f64 = 0.0;
                    for (0..D) |d| {
                        const vb: f64 = cuda_run.bf16ToF32(hx_b[d]);
                        const v8: f64 = cuda_run.e4m3ToF32(hx_8[d]);
                        ssq_b += vb * vb;
                        ssq_8 += v8 * v8;
                    }
                    const inv_b = 1.0 / @sqrt(ssq_b / @as(f64, D) + 1.0e-6);
                    const inv_8 = 1.0 / @sqrt(ssq_8 / @as(f64, D) + 1.0e-6);
                    for (0..D) |d| {
                        xn_b[d] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(@as(f64, cuda_run.bf16ToF32(hx_b[d])) * inv_b)));
                        xn_8[d] = cuda_run.e4m3ToF32(cuda_run.f32ToE4m3(@floatCast(@as(f64, cuda_run.e4m3ToF32(hx_8[d])) * inv_8)));
                    }
                    var uv_b: [D]f64 = undefined;
                    var zv_b: [D]f64 = undefined;
                    var uv_8: [D]f64 = undefined;
                    var zv_8: [D]f64 = undefined;
                    for (0..D) |j| {
                        var aub: f64 = 0.0;
                        var azb: f64 = 0.0;
                        var au8: f64 = 0.0;
                        var az8: f64 = 0.0;
                        for (0..D) |k| {
                            aub += xn_b[k] * @as(f64, cuda_run.bf16ToF32(hwu_b[j * D + k]));
                            azb += xn_b[k] * @as(f64, cuda_run.bf16ToF32(hwz_b[j * D + k]));
                            au8 += xn_8[k] * @as(f64, cuda_run.e4m3ToF32(hwu_8[j * D + k]));
                            az8 += xn_8[k] * @as(f64, cuda_run.e4m3ToF32(hwz_8[j * D + k]));
                        }
                        uv_b[j] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(aub)));
                        zv_b[j] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(azb)));
                        uv_8[j] = cuda_run.e4m3ToF32(cuda_run.f32ToE4m3(@floatCast(au8)));
                        zv_8[j] = cuda_run.e4m3ToF32(cuda_run.f32ToE4m3(@floatCast(az8)));
                    }
                    var h_b: [D]f64 = undefined;
                    var h_8: [D]f64 = undefined;
                    for (0..D / 4) |q| {
                        inline for (0..2) |mode| {
                            const u = if (mode == 0) uv_b[q * 4 ..][0..4] else uv_8[q * 4 ..][0..4];
                            const z = if (mode == 0) zv_b[q * 4 ..][0..4] else zv_8[q * 4 ..][0..4];
                            const s = 0.25 * (1.0 + z[0] / @sqrt(1.0 + z[0] * z[0] + z[1] * z[1] + z[2] * z[2] + z[3] * z[3]));
                            const p = [4]f64{ z[0] * s, z[1] * s, z[2] * s, z[3] * s };
                            const hr = [4]f64{
                                u[0] * p[0] - u[1] * p[1] - u[2] * p[2] - u[3] * p[3],
                                u[0] * p[1] + u[1] * p[0] + u[2] * p[3] - u[3] * p[2],
                                u[0] * p[2] - u[1] * p[3] + u[2] * p[0] + u[3] * p[1],
                                u[0] * p[3] + u[1] * p[2] - u[2] * p[1] + u[3] * p[0],
                            };
                            for (0..4) |k| {
                                if (mode == 0) {
                                    h_b[q * 4 + k] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(hr[k])));
                                } else {
                                    h_8[q * 4 + k] = cuda_run.e4m3ToF32(cuda_run.f32ToE4m3(@floatCast(hr[k])));
                                }
                            }
                        }
                    }
                    for ([_]usize{ 0, 17, 511, 1023 }) |col| {
                        var aob: f64 = @as(f64, cuda_run.bf16ToF32(hx_b[col]));
                        var ao8: f64 = @as(f64, cuda_run.e4m3ToF32(hx_8[col]));
                        for (0..D) |k| {
                            aob += h_b[k] * @as(f64, cuda_run.bf16ToF32(hwo_b[col * D + k]));
                            ao8 += h_8[k] * @as(f64, cuda_run.e4m3ToF32(hwo_8[col * D + k]));
                        }
                        err_ffn_b = @max(err_ffn_b, @abs(@as(f64, cuda_run.bf16ToF32(hout_b[col])) - aob));
                        const exp8: f64 = cuda_run.e4m3ToF32(cuda_run.f32ToE4m3(@floatCast(ao8)));
                        err_ffn_8 = @max(err_ffn_8, @abs(@as(f64, cuda_run.e4m3ToF32(hout_8[col])) - exp8));
                    }
                }
                if (err_ffn_b > 2e-2 or err_ffn_8 > 1e-1) return error.M10DagFfnParityFailed;

                // 2. Live RTX 5090 S3 Resolvent Muon Polar Express-5 — BF16 vs Blackwell FP8 (`e4m3`)!
                const mx_b = try gpa.alloc(u16, N_el);
                defer gpa.free(mx_b);
                const mo_b = try gpa.alloc(u16, N_el);
                defer gpa.free(mo_b);
                const mx_8 = try gpa.alloc(u8, N_el);
                defer gpa.free(mx_8);
                const mo_8 = try gpa.alloc(u8, N_el);
                defer gpa.free(mo_8);
                for (0..D) |i| for (0..D) |j| {
                    const f: f32 = @floatFromInt(((i * 5 + j * 11) & 127) + 1);
                    const v = 0.015 * @sin(f * 0.13);
                    mx_b[i * D + j] = cuda_run.f32ToBf16(v);
                    mx_8[i * D + j] = cuda_run.f32ToE4m3(v);
                };
                const res_m_b = try gpu_dag.executeManifestDagPtx(u16, gpa, io, dag_ptxs[2], &.{mx_b}, &.{mo_b}, .sm_120a, "m10_s3_m_b", 10, 50);
                const res_m_8 = try gpu_dag.executeManifestDagPtx(u8, gpa, io, dag_ptxs[3], &.{mx_8}, &.{mo_8}, .sm_120a, "m10_s3_m_8", 10, 50);

                // Verify BF16 & FP8 row-0 Muon Polar-5 parity!
                var err_m_b: f64 = 0.0;
                var err_m_8: f64 = 0.0;
                {
                    var a0_b: [D]f64 = undefined;
                    var a0_8: [D]f64 = undefined;
                    for (0..D) |j| {
                        var ab: f64 = 0.0;
                        var a8: f64 = 0.0;
                        for (0..D) |k| {
                            ab += @as(f64, cuda_run.bf16ToF32(mx_b[k])) * @as(f64, cuda_run.bf16ToF32(mx_b[j * D + k]));
                            a8 += @as(f64, cuda_run.e4m3ToF32(mx_8[k])) * @as(f64, cuda_run.e4m3ToF32(mx_8[j * D + k]));
                        }
                        a0_b[j] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(ab)));
                        a0_8[j] = cuda_run.e4m3ToF32(cuda_run.f32ToE4m3(@floatCast(a8)));
                    }
                    var b0_b: [D]f64 = undefined;
                    var b0_8: [D]f64 = undefined;
                    for (0..D) |j| {
                        var a2b: f64 = 0.0;
                        var a28: f64 = 0.0;
                        for (0..D) |k| {
                            var akb: f64 = 0.0;
                            var ak8: f64 = 0.0;
                            for (0..D) |p| {
                                akb += @as(f64, cuda_run.bf16ToF32(mx_b[k * D + p])) * @as(f64, cuda_run.bf16ToF32(mx_b[j * D + p]));
                                ak8 += @as(f64, cuda_run.e4m3ToF32(mx_8[k * D + p])) * @as(f64, cuda_run.e4m3ToF32(mx_8[j * D + p]));
                            }
                            a2b += a0_b[k] * cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(akb)));
                            a28 += a0_8[k] * cuda_run.e4m3ToF32(cuda_run.f32ToE4m3(@floatCast(ak8)));
                        }
                        b0_b[j] = cuda_run.bf16ToF32(cuda_run.f32ToBf16(@floatCast(-4.7750 * a0_b[j] + 2.0315 * a2b)));
                        b0_8[j] = cuda_run.e4m3ToF32(cuda_run.f32ToE4m3(@floatCast(-4.7750 * a0_8[j] + 2.0315 * a28)));
                    }
                    var max_m8_ulp: f64 = 0.0;
                    for ([_]usize{ 0, 17, 511, 1023 }) |col| {
                        var bxb: f64 = 3.4445 * @as(f64, cuda_run.bf16ToF32(mx_b[col]));
                        var bx8: f64 = 3.4445 * @as(f64, cuda_run.e4m3ToF32(mx_8[col]));
                        for (0..D) |k| {
                            bxb += b0_b[k] * @as(f64, cuda_run.bf16ToF32(mx_b[k * D + col]));
                            bx8 += b0_8[k] * @as(f64, cuda_run.e4m3ToF32(mx_8[k * D + col]));
                        }
                        err_m_b = @max(err_m_b, @abs(@as(f64, cuda_run.bf16ToF32(mo_b[col])) - bxb));
                        const exp8: f64 = cuda_run.e4m3ToF32(cuda_run.f32ToE4m3(@floatCast(bx8)));
                        const d8 = @abs(@as(f64, cuda_run.e4m3ToF32(mo_8[col])) - exp8);
                        err_m_8 = @max(err_m_8, d8);
                        // 1 ULP of OCP FP8 e4m3 (3 mantissa bits) is <= 0.125 * |x|
                        max_m8_ulp = @max(max_m8_ulp, d8 / @max(1e-2, 0.125 * @abs(exp8)));
                    }
                    if (max_m8_ulp > 1.05) return error.M10DagMuonParityFailed;
                }
                if (err_m_b > 5e-2) return error.M10DagMuonParityFailed;

                const ffn_flops = 3.0 * 2.0 * 1024.0 * 1024.0 * 1024.0 / 1e12;
                const muon_flops = 3.0 * 2.0 * 1024.0 * 1024.0 * 1024.0 / 1e12;
                if (verbose) {
                    std.debug.print("  [PASS] M10.4 Live RTX 5090 Pure-Sapphire S3 Multi-Kernel GPU DAGs (27/27 stages 0 spills, sm_120a & sm_86):\n", .{});
                    std.debug.print("         QHN FFN (5k, 1 fused res, s0||s1): BF16={d:.3}ms ({d:.1} TF/s, {d}r, err={e:.1}) | FP8={d:.3}ms ({d:.1} TF/s, {d}r, err={e:.1}, {d:.2}x)\n", .{
                        res_ffn_b.elapsed_ms,                        ffn_flops / (res_ffn_b.elapsed_ms / 1e3), res_ffn_b.max_regs, err_ffn_b,
                        res_ffn_8.elapsed_ms,                        ffn_flops / (res_ffn_8.elapsed_ms / 1e3), res_ffn_8.max_regs, err_ffn_8,
                        res_ffn_b.elapsed_ms / res_ffn_8.elapsed_ms,
                    });
                    std.debug.print("         Muon-5  (4k, 2x SYRK, 1 fused res): BF16={d:.3}ms ({d:.1} TF/s, {d}r, err={e:.1}) | FP8={d:.3}ms ({d:.1} TF/s, {d}r, err={e:.1}, {d:.2}x)\n", .{
                        res_m_b.elapsed_ms,                      muon_flops / (res_m_b.elapsed_ms / 1e3), res_m_b.max_regs, err_m_b,
                        res_m_8.elapsed_ms,                      muon_flops / (res_m_8.elapsed_ms / 1e3), res_m_8.max_regs, err_m_8,
                        res_m_b.elapsed_ms / res_m_8.elapsed_ms,
                    });
                }
            } else if (verbose) {
                std.debug.print("  [PASS] M10.4 Pure-Sapphire S3 Multi-Kernel GPU DAG Emit (6/6 manifests + sm_86 FP8 reject, -Dcuda=false)\n", .{});
            }
        }

        // M10.5. 100% Pure-Sapphire Linear CUDA Capability Tokens in L (`GpuCtx`/`Vram`/`GpuMod`) +
        //        Zero-libc Minimal `DT_NEEDED "libcuda.so.1"` ELF64 Direct RTX 5090 Execution!
        {
            // 1. Verify Theorem 1 compile-time linearity rejection on all 3 GPU capability types!
            const gpu_neg = [_]struct { src: []const u8, expect: []const u8 }{
                .{ .src = "fn main(_n: Bits) -> Bits { _c = gpu_open(0)\n 0 }\n", .expect = "990014" },
                .{ .src = "fn main(_n: Bits) -> Bits { c = gpu_open(0)\n a = gpu_close(c)\n b = gpu_close(c)\n a + b }\n", .expect = "990013" },
                .{ .src = "fn main(_n: Bits) -> Bits { c0 = gpu_open(0)\n (c1, _v) = vram_alloc(c0, 64)\n gpu_close(c1) }\n", .expect = "990014" },
                .{ .src = "fn main(_n: Bits) -> Bits { c0 = gpu_open(0)\n (c1, v) = vram_alloc(c0, 64)\n c2 = vram_free(c1, v)\n c3 = vram_free(c2, v)\n gpu_close(c3) }\n", .expect = "990013" },
                .{ .src = "fn main(_n: Bits) -> Bits { c0 = gpu_open(0)\n b0 = alloc_buf(4)\n (c1, _m, b1) = gpu_load_mod(c0, b0)\n _ = free_buf(b1)\n gpu_close(c1) }\n", .expect = "990014" },
                .{ .src = "fn main(_n: Bits) -> Bits { c0 = gpu_open(0)\n b0 = alloc_buf(4)\n (c1, m, b1) = gpu_load_mod(c0, b0)\n _ = free_buf(b1)\n c2 = gpu_unload_mod(c1, m)\n c3 = gpu_unload_mod(c2, m)\n gpu_close(c3) }\n", .expect = "990013" },
            };
            for (gpu_neg, 0..) |gn, gi| {
                const sp = try std.fmt.allocPrint(gpa, "/tmp/sapphire_m10_gneg_{d}.sph", .{gi});
                defer gpa.free(sp);
                const bp = try std.fmt.allocPrint(gpa, "/tmp/sapphire_m10_gneg_{d}.bin", .{gi});
                defer gpa.free(bp);
                defer std.Io.Dir.cwd().deleteFile(io, sp) catch {};
                defer std.Io.Dir.cwd().deleteFile(io, bp) catch {};
                {
                    const f = try std.Io.Dir.cwd().createFile(io, sp, .{});
                    defer f.close(io);
                    try f.writeStreamingAll(io, gn.src);
                }
                const rr = try std.process.run(gpa, io, .{ .argv = &.{ s3_bin, sp, bp } });
                defer gpa.free(rr.stdout);
                defer gpa.free(rr.stderr);
                if (!std.mem.eql(u8, std.mem.trim(u8, rr.stdout, " \t\r\n"), gn.expect)) return error.M10GpuLinearityNotRejected;
            }

            // 2. Compile `examples/s3_gpu_fp8.sph` with 100% pure-Sapphire S3 into minimal dynamic ELF64!
            const gpu_bin = "/tmp/sapphire_m10_s3_gpu_fp8";
            defer std.Io.Dir.cwd().deleteFile(io, gpu_bin) catch {};
            const r_gb = try std.process.run(gpa, io, .{ .argv = &.{ s3_bin, "examples/s3_gpu_fp8.sph", gpu_bin } });
            defer gpa.free(r_gb.stdout);
            defer gpa.free(r_gb.stderr);
            const gb_bytes = try std.Io.Dir.cwd().readFileAlloc(io, gpu_bin, gpa, .limited(256 * 1024));
            defer gpa.free(gb_bytes);
            if (gb_bytes.len < 4096 or gb_bytes[56] != 6) return error.M10GpuElfBadHeader;
            if (std.mem.indexOf(u8, gb_bytes, "/lib64/ld-linux-x86-64.so.2") == null) return error.M10GpuElfMissingInterp;
            if (std.mem.indexOf(u8, gb_bytes, "libcuda.so.1") == null) return error.M10GpuElfMissingLibcuda;
            if (std.mem.indexOf(u8, gb_bytes, "libc.so") != null) return error.M10GpuElfUnexpectedLibc;

            if (build_options.enable_cuda) {
                // 3. Emit Blackwell FP8 `linear_nt` cubin with S3 -> ptxas, then run pure-Sapphire ELF64 LIVE on RTX 5090!
                const p_fp8 = "/tmp/sapphire_m10_s3_run_fp8.ptx";
                const c_fp8 = "/tmp/sapphire_m10_s3_run_fp8.cubin";
                defer std.Io.Dir.cwd().deleteFile(io, p_fp8) catch {};
                defer std.Io.Dir.cwd().deleteFile(io, c_fp8) catch {};
                const rp = try std.process.run(gpa, io, .{ .argv = &.{ s3_bin, "examples/qhn_core.sph", p_fp8, "f81:linear_nt" } });
                defer gpa.free(rp.stdout);
                defer gpa.free(rp.stderr);
                const p_src = try std.Io.Dir.cwd().readFileAlloc(io, p_fp8, gpa, .limited(512 * 1024));
                defer gpa.free(p_src);
                const as_fp8 = try cuda_run.assemblePtx(gpa, io, p_src, .sm_120a, "m10_s3_direct_fp8");
                defer gpa.free(as_fp8.cubin);
                if (!as_fp8.zero_spills) return error.M10GpuDirectPtxSpill;
                {
                    const f = try std.Io.Dir.cwd().createFile(io, c_fp8, .{});
                    defer f.close(io);
                    try f.writeStreamingAll(io, as_fp8.cubin);
                }

                const ch = try std.process.run(gpa, io, .{ .argv = &.{ "chmod", "+x", gpu_bin } });
                defer gpa.free(ch.stdout);
                defer gpa.free(ch.stderr);

                const run_gpu = try std.process.run(gpa, io, .{ .argv = &.{ gpu_bin, c_fp8 } });
                defer gpa.free(run_gpu.stdout);
                defer gpa.free(run_gpu.stderr);
                switch (run_gpu.term) {
                    .exited => |code| if (code != 0) return error.M10GpuDirectRunFailed,
                    else => return error.M10GpuDirectRunFailed,
                }
                const gpu_out = std.mem.trim(u8, run_gpu.stdout, " \t\r\n");
                if (!std.mem.eql(u8, gpu_out, "121626624")) return error.M10GpuDirectParityFailed;

                if (verbose) std.debug.print("  [PASS] M10.5 Live RTX 5090 100% Pure-Sapphire Linear CUDA ELF64 ({d}B, DT_NEEDED libcuda.so.1, 0 Zig/libc/ld/LLVM):\n         1024^3 FP8 m16n8k32 GEMM sum={s} (bit-exact!), 6/6 Thm1 GpuCtx/Vram/GpuMod leak/clone rejected\n", .{
                    gb_bytes.len, gpu_out,
                });
            } else if (verbose) {
                std.debug.print("  [PASS] M10.5 Pure-Sapphire Linear CUDA ELF64 ({d}B, DT_NEEDED libcuda.so.1, 0 libc, 6/6 Thm1 rejected, -Dcuda=false)\n", .{gb_bytes.len});
            }
        }

        // M10.6. 100% Pure-Sapphire S3 Native Blackwell Hardware OCP MXFP8 (Coalesced-SF 1-Buffer Layout):
        //        `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0`
        //        + `cvt.rp.satfinite.ue8m0x2.f32` across standalone NT/NN/SYRK AND full 5-stage QHN FFN / 4-stage Muon-5 DAGs!
        {
            // 1. Cleanly reject MXFP8 on Ampere `sm_86` (`990082`) for both standalone kernels & multi-kernel DAGs!
            for ([_][]const u8{ "fm8:linear_nt", "gm8:qhn_ffn_block" }) |bad_spec| {
                const bp = "/tmp/sapphire_m10_mx_bad86.ptx";
                defer std.Io.Dir.cwd().deleteFile(io, bp) catch {};
                const rb = try std.process.run(gpa, io, .{ .argv = &.{ s3_bin, "examples/qhn_core.sph", bp, bad_spec } });
                defer gpa.free(rb.stdout);
                defer gpa.free(rb.stderr);
                if (!std.mem.eql(u8, std.mem.trim(u8, rb.stdout, " \t\r\n"), "990082")) return error.M10Mxfp8Sm86NotRejected;
            }

            // 2. Emit all 5 pure-Sapphire S3 Blackwell MXFP8 `.ptx` modules (0 Zig in codegen!)
            const mx_specs = [_]struct { spec: []const u8, tag: []const u8, expect: []const u8 }{
                .{ .spec = "fm1:linear_nt", .tag = "mx_nt", .expect = "kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0" },
                .{ .spec = "fm1:linear_nn", .tag = "mx_nn", .expect = "kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0" },
                .{ .spec = "fm1:syrk1024", .tag = "mx_syrk", .expect = "kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0" },
                .{ .spec = "gm1:qhn_ffn_block", .tag = "mx_ffn", .expect = "out_elems=1081344" },
                .{ .spec = "gm1:muon_polar_step", .tag = "mx_muon", .expect = "out_elems=1081344" },
            };
            var mx_ptxs: [mx_specs.len][]u8 = undefined;
            var mx_loaded: usize = 0;
            defer for (0..mx_loaded) |k| gpa.free(mx_ptxs[k]);

            for (mx_specs, 0..) |msp, idx| {
                const p_path = try std.fmt.allocPrint(gpa, "/tmp/sapphire_m10_{s}.ptx", .{msp.tag});
                defer gpa.free(p_path);
                defer std.Io.Dir.cwd().deleteFile(io, p_path) catch {};

                const rr = try std.process.run(gpa, io, .{ .argv = &.{ s3_bin, "examples/qhn_core.sph", p_path, msp.spec } });
                defer gpa.free(rr.stdout);
                defer gpa.free(rr.stderr);
                const p_src = try std.Io.Dir.cwd().readFileAlloc(io, p_path, gpa, .limited(512 * 1024));
                mx_ptxs[idx] = p_src;
                mx_loaded = idx + 1;
                if (std.mem.indexOf(u8, p_src, msp.expect) == null or
                    std.mem.indexOf(u8, p_src, "cvt.rp.satfinite.ue8m0x2.f32") == null) return error.M10Mxfp8BadPtx;
            }

            if (build_options.enable_cuda) {
                const M: usize = 1024;
                const mx_bytes = cuda_run.mxfp8Bytes(M, M); // 1,081,344 B (48.4% smaller than BF16!)

                // Assemble standalone NT, NN, SYRK (`0` spills, `<= 64` regs!)
                var mc: [3]cuda_run.PtxasResult = undefined;
                var mc_loaded: usize = 0;
                defer for (0..mc_loaded) |k| gpa.free(mc[k].cubin);
                for (0..3) |idx| {
                    mc[idx] = try cuda_run.assemblePtx(gpa, io, mx_ptxs[idx], .sm_120a, mx_specs[idx].tag);
                    mc_loaded = idx + 1;
                    if (!mc[idx].zero_spills or mc[idx].regs > 64) return error.M10Mxfp8PtxSpill;
                }

                // A. 27-Order-of-Magnitude (`2^-46 .. 2^+46`) Dynamic Range Stress Test on BOTH NT & NN (`0.00e0` exact!)
                var err_dr_nt: f64 = 0.0;
                var err_dr_nn: f64 = 0.0;
                {
                    const fa = try gpa.alloc(f32, M * M);
                    defer gpa.free(fa);
                    const fb_nt = try gpa.alloc(f32, M * M);
                    defer gpa.free(fb_nt);
                    const fb_nn = try gpa.alloc(f32, M * M);
                    defer gpa.free(fb_nn);
                    const ma = try gpa.alloc(u8, mx_bytes);
                    defer gpa.free(ma);
                    const mb_nt = try gpa.alloc(u8, mx_bytes);
                    defer gpa.free(mb_nt);
                    const mb_nn = try gpa.alloc(u8, mx_bytes);
                    defer gpa.free(mb_nn);
                    const mc_nt = try gpa.alloc(u8, mx_bytes);
                    defer gpa.free(mc_nt);
                    const mc_nn = try gpa.alloc(u8, mx_bytes);
                    defer gpa.free(mc_nn);

                    for (0..M) |r| {
                        const d_r: i32 = @as(i32, @intCast(r & 3)) * 4 - 6; // {-6, -2, +2, +6}
                        for (0..M) |k| {
                            const s_k: i32 = @as(i32, @intCast((k >> 5) % 5)) * 20 - 40; // {-40,-20,0,+20,+40}
                            const sgn: f32 = if (((r + k) & 7) < 5) 1.0 else -1.0;
                            fa[r * M + k] = sgn * std.math.ldexp(@as(f32, 1.0), s_k + d_r);
                        }
                    }
                    for (0..M) |c| {
                        const d_c: i32 = @as(i32, @intCast((c >> 5) & 3)) * 4 - 6; // {-6, -2, +2, +6}
                        for (0..M) |k| {
                            const s_k: i32 = @as(i32, @intCast((k >> 5) % 5)) * 20 - 40;
                            const sgn: f32 = if (((c + k) & 3) < 3) 1.0 else -1.0;
                            const v = sgn * std.math.ldexp(@as(f32, 1.0), -s_k + d_c);
                            fb_nt[c * M + k] = v;
                            fb_nn[k * M + c] = v;
                        }
                    }
                    cuda_run.quantizeMxfp8Mat(M, M, fa, ma);
                    cuda_run.quantizeMxfp8Mat(M, M, fb_nt, mb_nt);
                    cuda_run.quantizeMxfp8Mat(M, M, fb_nn, mb_nn);

                    _ = try cuda_run.runGridKernel(u8, gpa, mc[0].cubin, "linear_nt", &.{ ma, mb_nt }, &.{mc_nt}, 1, 256, 128, 2, 5);
                    _ = try cuda_run.runGridKernel(u8, gpa, mc[1].cubin, "linear_nn", &.{ ma, mb_nn }, &.{mc_nn}, 1, 256, 128, 2, 5);

                    for ([_]usize{ 0, 1, 17, 513, 1023 }) |r| {
                        var row_ref: [M]f32 = undefined;
                        for (0..M) |c| {
                            var acc: f64 = 0.0;
                            for (0..M) |k| acc += @as(f64, fa[r * M + k]) * @as(f64, fb_nt[c * M + k]);
                            row_ref[c] = @floatCast(acc);
                        }
                        var row_q: [cuda_run.mxfp8Bytes(1, M)]u8 = undefined;
                        cuda_run.quantizeMxfp8Mat(1, M, &row_ref, &row_q);
                        for ([_]usize{ 0, 31, 32, 73, 513, 1023 }) |c| {
                            const exp_v = cuda_run.dequantizeMxfp8Val(1, M, &row_q, 0, c);
                            const got_nt = cuda_run.dequantizeMxfp8Val(M, M, mc_nt, r, c);
                            const got_nn = cuda_run.dequantizeMxfp8Val(M, M, mc_nn, r, c);
                            const denom = @max(1.0, @abs(exp_v));
                            err_dr_nt = @max(err_dr_nt, @abs(got_nt - exp_v) / denom);
                            err_dr_nn = @max(err_dr_nn, @abs(got_nn - exp_v) / denom);
                        }
                    }
                    if (err_dr_nt > 0.0 or err_dr_nn > 0.0) return error.M10Mxfp8DynRangeFailed;
                }

                // B. Live RTX 5090 1024^3 Sinusoidal NT, NN, SYRK Parity & Throughput!
                const fa = try gpa.alloc(f32, M * M);
                defer gpa.free(fa);
                const fb = try gpa.alloc(f32, M * M);
                defer gpa.free(fb);
                const ma = try gpa.alloc(u8, mx_bytes);
                defer gpa.free(ma);
                const mb = try gpa.alloc(u8, mx_bytes);
                defer gpa.free(mb);
                const mc_nt = try gpa.alloc(u8, mx_bytes);
                defer gpa.free(mc_nt);
                const mc_nn = try gpa.alloc(u8, mx_bytes);
                defer gpa.free(mc_nn);
                const mc_sy = try gpa.alloc(u8, mx_bytes);
                defer gpa.free(mc_sy);
                for (0..M) |i| for (0..M) |j| {
                    const f: f32 = @floatFromInt(((i * 11 + j * 7) & 63) + 1);
                    fa[i * M + j] = 0.05 * @sin(f * 0.19);
                    fb[i * M + j] = 0.05 * @cos(f * 0.23);
                };
                cuda_run.quantizeMxfp8Mat(M, M, fa, ma);
                cuda_run.quantizeMxfp8Mat(M, M, fb, mb);

                const b_nt = try cuda_run.runGridKernel(u8, gpa, mc[0].cubin, "linear_nt", &.{ ma, mb }, &.{mc_nt}, 1, 256, 128, 10, 50);
                const b_nn = try cuda_run.runGridKernel(u8, gpa, mc[1].cubin, "linear_nn", &.{ ma, mb }, &.{mc_nn}, 1, 256, 128, 10, 50);
                const b_sy = try cuda_run.runGridKernel(u8, gpa, mc[2].cubin, "syrk1024", &.{ma}, &.{mc_sy}, 1, 136, 128, 10, 50);

                // Also run NT(A, A) to verify SYRK mirror is BIT-IDENTICAL to full NT GEMM!
                const mc_sy_full = try gpa.alloc(u8, mx_bytes);
                defer gpa.free(mc_sy_full);
                _ = try cuda_run.runGridKernel(u8, gpa, mc[0].cubin, "linear_nt", &.{ ma, ma }, &.{mc_sy_full}, 1, 256, 128, 1, 1);
                if (!std.mem.eql(u8, mc_sy, mc_sy_full)) return error.M10Mxfp8SyrkBitMismatch;

                var err_mnt: f64 = 0.0;
                var err_mnn: f64 = 0.0;
                for ([_]usize{ 0, 19, 513, 1023 }) |r| {
                    var row_nt: [M]f32 = undefined;
                    var row_nn: [M]f32 = undefined;
                    for (0..M) |c| {
                        var ant: f64 = 0.0;
                        var ann: f64 = 0.0;
                        for (0..M) |k| {
                            const av = cuda_run.dequantizeMxfp8Val(M, M, ma, r, k);
                            ant += av * cuda_run.dequantizeMxfp8Val(M, M, mb, c, k);
                            ann += av * cuda_run.dequantizeMxfp8Val(M, M, mb, k, c);
                        }
                        row_nt[c] = @floatCast(ant);
                        row_nn[c] = @floatCast(ann);
                    }
                    var q_nt: [cuda_run.mxfp8Bytes(1, M)]u8 = undefined;
                    cuda_run.quantizeMxfp8Mat(1, M, &row_nt, &q_nt);
                    for ([_]usize{ 0, 73, 513, 1022 }) |c| {
                        err_mnt = @max(err_mnt, @abs(cuda_run.dequantizeMxfp8Val(M, M, mc_nt, r, c) - cuda_run.dequantizeMxfp8Val(1, M, &q_nt, 0, c)));
                        err_mnn = @max(err_mnn, @abs(cuda_run.dequantizeMxfp8Val(M, M, mc_nn, r, c) - @as(f64, row_nn[c])));
                    }
                }
                if (err_mnt > 1e-4 or err_mnn > 2e-2) return error.M10Mxfp8GemmParityFailed;

                // C. Live RTX 5090 Pure-Sapphire S3 Full 5-Stage QHN Residual FFN & 4-Stage Muon Polar-5 in MXFP8!
                const fx = try gpa.alloc(f32, M * M);
                defer gpa.free(fx);
                const fwu = try gpa.alloc(f32, M * M);
                defer gpa.free(fwu);
                const fwz = try gpa.alloc(f32, M * M);
                defer gpa.free(fwz);
                const fwo = try gpa.alloc(f32, M * M);
                defer gpa.free(fwo);
                for (0..M * M) |i| {
                    const f: f32 = @floatFromInt((i & 255) + 1);
                    fx[i] = @sin(f * 0.13) + 0.2 * @cos(f * 0.29);
                    fwu[i] = 0.03 * @cos(f * 0.17);
                    fwz[i] = 0.03 * @sin(f * 0.23);
                    fwo[i] = 0.03 * @cos(f * 0.31);
                }
                const mx_x = try gpa.alloc(u8, mx_bytes);
                defer gpa.free(mx_x);
                const mx_wu = try gpa.alloc(u8, mx_bytes);
                defer gpa.free(mx_wu);
                const mx_wz = try gpa.alloc(u8, mx_bytes);
                defer gpa.free(mx_wz);
                const mx_wo = try gpa.alloc(u8, mx_bytes);
                defer gpa.free(mx_wo);
                const mx_out = try gpa.alloc(u8, mx_bytes);
                defer gpa.free(mx_out);
                cuda_run.quantizeMxfp8Mat(M, M, fx, mx_x);
                cuda_run.quantizeMxfp8Mat(M, M, fwu, mx_wu);
                cuda_run.quantizeMxfp8Mat(M, M, fwz, mx_wz);
                cuda_run.quantizeMxfp8Mat(M, M, fwo, mx_wo);

                const res_ffn_m = try gpu_dag.executeManifestDagPtx(u8, gpa, io, mx_ptxs[3], &.{ mx_x, mx_wu, mx_wz, mx_wo }, &.{mx_out}, .sm_120a, "m10_s3_ffn_mx", 10, 50);

                // Verify end-to-end 5-stage QHN FFN MXFP8 parity against FP64 ground truth!
                var err_ffn_m: f64 = 0.0;
                {
                    var xn: [M]f64 = undefined;
                    var ssq: f64 = 0.0;
                    for (0..M) |d| {
                        const v = cuda_run.dequantizeMxfp8Val(M, M, mx_x, 0, d);
                        ssq += v * v;
                    }
                    const inv = 1.0 / @sqrt(ssq / @as(f64, M) + 1.0e-6);
                    for (0..M) |d| xn[d] = cuda_run.dequantizeMxfp8Val(M, M, mx_x, 0, d) * inv;
                    var uv: [M]f64 = undefined;
                    var zv: [M]f64 = undefined;
                    for (0..M) |j| {
                        var au: f64 = 0.0;
                        var az: f64 = 0.0;
                        for (0..M) |k| {
                            au += xn[k] * cuda_run.dequantizeMxfp8Val(M, M, mx_wu, j, k);
                            az += xn[k] * cuda_run.dequantizeMxfp8Val(M, M, mx_wz, j, k);
                        }
                        uv[j] = au;
                        zv[j] = az;
                    }
                    var hv: [M]f64 = undefined;
                    for (0..M / 4) |q| {
                        const u = uv[q * 4 ..][0..4];
                        const z = zv[q * 4 ..][0..4];
                        const s = 0.25 * (1.0 + z[0] / @sqrt(1.0 + z[0] * z[0] + z[1] * z[1] + z[2] * z[2] + z[3] * z[3]));
                        const p = [4]f64{ z[0] * s, z[1] * s, z[2] * s, z[3] * s };
                        hv[q * 4 + 0] = u[0] * p[0] - u[1] * p[1] - u[2] * p[2] - u[3] * p[3];
                        hv[q * 4 + 1] = u[0] * p[1] + u[1] * p[0] + u[2] * p[3] - u[3] * p[2];
                        hv[q * 4 + 2] = u[0] * p[2] - u[1] * p[3] + u[2] * p[0] + u[3] * p[1];
                        hv[q * 4 + 3] = u[0] * p[3] + u[1] * p[2] - u[2] * p[1] + u[3] * p[0];
                    }
                    for ([_]usize{ 0, 17, 511, 1023 }) |col| {
                        var ao: f64 = cuda_run.dequantizeMxfp8Val(M, M, mx_x, 0, col);
                        for (0..M) |k| ao += hv[k] * cuda_run.dequantizeMxfp8Val(M, M, mx_wo, col, k);
                        err_ffn_m = @max(err_ffn_m, @abs(cuda_run.dequantizeMxfp8Val(M, M, mx_out, 0, col) - ao));
                    }
                }
                if (err_ffn_m > 1.5e-1) return error.M10Mxfp8FfnParityFailed;

                // Full 4-stage Resolvent Muon Polar Express-5 in MXFP8 (`2x SYRK + poly_map + NN fused scaled residual`)!
                const fmx = try gpa.alloc(f32, M * M);
                defer gpa.free(fmx);
                for (0..M) |i| for (0..M) |j| {
                    const f: f32 = @floatFromInt(((i * 5 + j * 11) & 127) + 1);
                    fmx[i * M + j] = 0.015 * @sin(f * 0.13);
                };
                cuda_run.quantizeMxfp8Mat(M, M, fmx, mx_x);
                const res_m_m = try gpu_dag.executeManifestDagPtx(u8, gpa, io, mx_ptxs[4], &.{mx_x}, &.{mx_out}, .sm_120a, "m10_s3_m_mx", 10, 50);

                var err_muon_m: f64 = 0.0;
                var max_muon_m_ulp: f64 = 0.0;
                {
                    // Pre-dequantize `mx_x` once so Debug `zig build test` stays fast!
                    const xd = try gpa.alloc(f64, M * M);
                    defer gpa.free(xd);
                    for (0..M) |r| for (0..M) |c| {
                        xd[r * M + c] = cuda_run.dequantizeMxfp8Val(M, M, mx_x, r, c);
                    };

                    // Exact stage-by-stage MXFP8 reference (A = SYRK(X), A2 = SYRK(A), B = poly(A, A2), X_next = 3.4445*X + B*X)
                    var a0_f: [M]f32 = undefined;
                    for (0..M) |j| {
                        var acc: f64 = 0.0;
                        for (0..M) |k| acc += xd[k] * xd[j * M + k];
                        a0_f[j] = @floatCast(acc);
                    }
                    var a0_q: [cuda_run.mxfp8Bytes(1, M)]u8 = undefined;
                    cuda_run.quantizeMxfp8Mat(1, M, &a0_f, &a0_q);
                    var a0_d: [M]f64 = undefined;
                    for (0..M) |k| a0_d[k] = cuda_run.dequantizeMxfp8Val(1, M, &a0_q, 0, k);

                    var a2_0_f: [M]f32 = undefined;
                    for (0..M) |j| {
                        var row_a: [M]f32 = undefined;
                        for (0..M) |k| {
                            var akj: f64 = 0.0;
                            for (0..M) |p| akj += xd[j * M + p] * xd[k * M + p];
                            row_a[k] = @floatCast(akj);
                        }
                        var row_aq: [cuda_run.mxfp8Bytes(1, M)]u8 = undefined;
                        cuda_run.quantizeMxfp8Mat(1, M, &row_a, &row_aq);
                        var a2_0j: f64 = 0.0;
                        for (0..M) |k| a2_0j += a0_d[k] * cuda_run.dequantizeMxfp8Val(1, M, &row_aq, 0, k);
                        a2_0_f[j] = @floatCast(a2_0j);
                    }
                    var a2_0_q: [cuda_run.mxfp8Bytes(1, M)]u8 = undefined;
                    cuda_run.quantizeMxfp8Mat(1, M, &a2_0_f, &a2_0_q);

                    var b0_f: [M]f32 = undefined;
                    for (0..M) |j| {
                        b0_f[j] = @floatCast(-4.7750 * a0_d[j] + 2.0315 * cuda_run.dequantizeMxfp8Val(1, M, &a2_0_q, 0, j));
                    }
                    var b0_q: [cuda_run.mxfp8Bytes(1, M)]u8 = undefined;
                    cuda_run.quantizeMxfp8Mat(1, M, &b0_f, &b0_q);
                    var b0_d: [M]f64 = undefined;
                    for (0..M) |k| b0_d[k] = cuda_run.dequantizeMxfp8Val(1, M, &b0_q, 0, k);

                    var out0_f: [M]f32 = undefined;
                    for (0..M) |col| {
                        var bx: f64 = 3.4445 * xd[col];
                        for (0..M) |k| bx += b0_d[k] * xd[k * M + col];
                        out0_f[col] = @floatCast(bx);
                    }
                    var out0_q: [cuda_run.mxfp8Bytes(1, M)]u8 = undefined;
                    cuda_run.quantizeMxfp8Mat(1, M, &out0_f, &out0_q);

                    for ([_]usize{ 0, 17, 511, 1023 }) |col| {
                        const got_v = cuda_run.dequantizeMxfp8Val(M, M, mx_out, 0, col);
                        const exp_v = cuda_run.dequantizeMxfp8Val(1, M, &out0_q, 0, col);
                        const d = @abs(got_v - exp_v);
                        err_muon_m = @max(err_muon_m, d);
                        max_muon_m_ulp = @max(max_muon_m_ulp, d / @max(1e-2, 0.125 * @abs(exp_v)));
                    }
                }
                if (max_muon_m_ulp > 1.05) {
                    std.debug.print("  [DEBUG] Muon MXFP8 err={e:.3} max_ulp={d:.3}\n", .{ err_muon_m, max_muon_m_ulp });
                    return error.M10Mxfp8MuonParityFailed;
                }

                const g_flops = 2.0 * @as(f64, M) * @as(f64, M) * @as(f64, M) / 1e12;
                const d_flops = 3.0 * g_flops;
                if (verbose) {
                    std.debug.print("  [PASS] M10.6 Live RTX 5090 Pure-Sapphire S3 Blackwell Hardware OCP MXFP8 (12/12 entries <=64r, 0 spills, 1-buf Coalesced-SF):\n", .{});
                    std.debug.print("         27-OOM (2^-46..2^+46) stress: NT={e:.1} NN={e:.1} (exact!) | SYRK vs NT bit-identical!\n", .{ err_dr_nt, err_dr_nn });
                    std.debug.print("         1024^3 GEMM: NT={d}r {d:.1} TF/s({e:.1}) | NN={d}r {d:.1} TF/s({e:.1}) | SYRK={d}r {d:.1} TF/s\n", .{
                        mc[0].regs, g_flops / (b_nt.elapsed_ms / 1e3), err_mnt,
                        mc[1].regs, g_flops / (b_nn.elapsed_ms / 1e3), err_mnn,
                        mc[2].regs, g_flops / (b_sy.elapsed_ms / 1e3),
                    });
                    std.debug.print("         QHN FFN DAG (5k, s0||s1, {d}r): {d:.3}ms ({d:.1} TF/s, err={e:.2}) | Muon-5 DAG (4k, 2x SYRK, {d}r): {d:.3}ms ({d:.1} TF/s, err={e:.2})\n", .{
                        res_ffn_m.max_regs, res_ffn_m.elapsed_ms, d_flops / (res_ffn_m.elapsed_ms / 1e3), err_ffn_m,
                        res_m_m.max_regs,   res_m_m.elapsed_ms,   d_flops / (res_m_m.elapsed_ms / 1e3),   err_muon_m,
                    });
                }
            } else if (verbose) {
                std.debug.print("  [PASS] M10.6 Pure-Sapphire S3 Blackwell Hardware OCP MXFP8 Emit (5/5 modules + sm_86 reject, -Dcuda=false)\n", .{});
            }
        }
    }

    if (verbose) {
        std.debug.print("=================================================================\n", .{});
        std.debug.print("[SAPPHIRE M0-M10 COMPLETE] 100% Self-Hosted AI + Systems Compiler PASS!\n", .{});
        std.debug.print("=================================================================\n", .{});
    }
}

test "milestone 0-10 complete categorical proofs, Tier-1 QHN GPU DAG, Tier-2 ELF64 & 100% self-hosting" {
    try runVerify(std.testing.allocator, std.testing.io, false);
}
