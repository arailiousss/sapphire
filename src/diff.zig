//! Exact Tape-Free Reverse Derivative Functor (`R: D -> Lens(D)`) and
//! Forward Tangent Pushforward Functor (`T: D -> D`, yielding O(1)-memory RTRL on `Scan`).
//!
//! Both functors map any validated Sapphire graph in the smooth subcategory `D` to
//! another validated Sapphire graph in `D` — zero runtime tape, higher-order capable
//! (`diffGraph(diffGraph(f))` computes exact Hessians / RD.6 Schwarz symmetry).

const std = @import("std");
const types = @import("types.zig");
const graph_mod = @import("graph.zig");
const TypeId = types.TypeId;
const TypePool = types.TypePool;
const Graph = graph_mod.Graph;
const Wire = graph_mod.Wire;

const LN_2: f64 = 0.693147180559945309417232121458176568;
const LOG2_E: f64 = 1.442695040888963407359924681001892137;

pub const DiffError = error{
    NotDifferentiable,
    UnsupportedOpInD,
    OutOfMemory,
} || graph_mod.ValidateError;

/// Emits the additive identity `0 : ty` for any additive type `ty ∈ D`.
pub fn emitZero(g: *Graph, gpa: std.mem.Allocator, tp: *const TypePool, ty: TypeId) DiffError!Wire {
    return switch (tp.get(ty)) {
        .unit => try g.emit(gpa, .const_unit, &.{}, TypePool.UNIT),
        .real => try g.emit(gpa, .{ .const_real = 0.0 }, &.{}, TypePool.REAL),
        .tensor => |p| blk: {
            const za = try emitZero(g, gpa, tp, p.a);
            const zb = try emitZero(g, gpa, tp, p.b);
            break :blk try g.emit(gpa, .pair, &.{ za, zb }, ty);
        },
        .array => |a| blk: {
            if (a.len > 8) {
                const z = try emitZero(g, gpa, tp, a.elem);
                break :blk try g.emit(gpa, .{ .broadcast = a.len }, &.{z}, ty);
            }
            const elems = try gpa.alloc(Wire, a.len);
            defer gpa.free(elems);
            for (0..a.len) |i| elems[i] = try emitZero(g, gpa, tp, a.elem);
            break :blk try g.emit(gpa, .{ .pack_array = a.len }, elems, ty);
        },
        else => error.NotDifferentiable,
    };
}

/// Emits exact type-directed addition `a + b : ty` (the reverse of wire fanout Δ* in D).
pub fn emitAdd(g: *Graph, gpa: std.mem.Allocator, tp: *const TypePool, ty: TypeId, a: Wire, b: Wire) DiffError!Wire {
    return switch (tp.get(ty)) {
        .unit => a,
        .real => try g.emit(gpa, .add, &.{ a, b }, TypePool.REAL),
        .tensor => |p| blk: {
            const ua = try g.emitMulti(gpa, .unpack, &.{a}, &.{ p.a, p.b });
            const a0 = ua[0];
            const a1 = ua[1];
            const ub = try g.emitMulti(gpa, .unpack, &.{b}, &.{ p.a, p.b });
            const b0 = ub[0];
            const b1 = ub[1];
            const s0 = try emitAdd(g, gpa, tp, p.a, a0, b0);
            const s1 = try emitAdd(g, gpa, tp, p.b, a1, b1);
            break :blk try g.emit(gpa, .pair, &.{ s0, s1 }, ty);
        },
        .array => |arr| blk: {
            if (arr.len > 8) {
                var add_g = Graph{};
                errdefer add_g.deinit(gpa);
                const x0 = try add_g.addInput(gpa, arr.elem);
                const x1 = try add_g.addInput(gpa, arr.elem);
                try add_g.addOutput(gpa, try emitAdd(&add_g, gpa, tp, arr.elem, x0, x1));
                const sg_id = try g.addSubGraph(gpa, add_g);
                break :blk try g.emit(gpa, .{ .map = .{ .body = sg_id, .len = arr.len } }, &.{ a, b }, ty);
            }
            const elem_tys = try gpa.alloc(TypeId, arr.len);
            defer gpa.free(elem_tys);
            @memset(elem_tys, arr.elem);
            const ua_s = try g.emitMulti(gpa, .{ .unpack_array = arr.len }, &.{a}, elem_tys);
            const ua = try gpa.dupe(Wire, ua_s);
            defer gpa.free(ua);
            const ub_s = try g.emitMulti(gpa, .{ .unpack_array = arr.len }, &.{b}, elem_tys);
            const ub = try gpa.dupe(Wire, ub_s);
            defer gpa.free(ub);
            const sums = try gpa.alloc(Wire, arr.len);
            defer gpa.free(sums);
            for (0..arr.len) |i| sums[i] = try emitAdd(g, gpa, tp, arr.elem, ua[i], ub[i]);
            break :blk try g.emit(gpa, .{ .pack_array = arr.len }, sums, ty);
        },
        else => error.NotDifferentiable,
    };
}

fn addGrad(
    out: *Graph,
    gpa: std.mem.Allocator,
    tp: *const TypePool,
    grad: []?Wire,
    fwd_wires: []const TypeId,
    w: Wire,
    dv: Wire,
) DiffError!void {
    if (grad[w]) |cur| {
        grad[w] = try emitAdd(out, gpa, tp, fwd_wires[w], cur, dv);
    } else {
        grad[w] = dv;
    }
}

fn getGradOrZero(
    out: *Graph,
    gpa: std.mem.Allocator,
    tp: *const TypePool,
    grad: []const ?Wire,
    fwd_wires: []const TypeId,
    w: Wire,
) DiffError!Wire {
    return grad[w] orelse try emitZero(out, gpa, tp, fwd_wires[w]);
}

/// Reverse Derivative Functor `R: D -> Lens(D)`.
/// Given `f: (X_0, ..., X_{m-1}) -> (Y_0, ..., Y_{k-1})` in `D`, returns a validated Graph
/// `R(f): (X_0, ..., X_{m-1}, dY_0, ..., dY_{k-1}) -> (Y_0, ..., Y_{k-1}, dX_0, ..., dX_{m-1})`.
pub fn diffGraph(gpa: std.mem.Allocator, tp: *TypePool, fwd: *const Graph) DiffError!Graph {
    const rep = try fwd.validate(gpa, tp);
    if (!rep.is_differentiable) return error.NotDifferentiable;

    var out = Graph{};
    errdefer out.deinit(gpa);

    const nw = fwd.wires.items.len;
    const pmap = try gpa.alloc(Wire, nw);
    defer gpa.free(pmap);

    // 1. Add primal inputs X_0..X_{m-1} and cotangent inputs dY_0..dY_{k-1}.
    for (fwd.inputs.items) |iw| pmap[iw] = try out.addInput(gpa, fwd.wires.items[iw]);
    const dy_ins = try gpa.alloc(Wire, fwd.outputs.items.len);
    defer gpa.free(dy_ins);
    for (fwd.outputs.items, 0..) |ow, i| dy_ins[i] = try out.addInput(gpa, fwd.wires.items[ow]);

    // 2. Forward sweep: clone primal ops; augment `scan` to retain per-step states `hs: S^T`.
    const saved_hs = try gpa.alloc(?Wire, fwd.nodes.items.len);
    defer gpa.free(saved_hs);
    @memset(saved_hs, null);

    var tmp_in: std.ArrayList(Wire) = .empty;
    defer tmp_in.deinit(gpa);
    var tmp_ty: std.ArrayList(TypeId) = .empty;
    defer tmp_ty.deinit(gpa);

    for (fwd.nodes.items, 0..) |n, ni| {
        const ins = fwd.nodeInputs(n);
        const outs = fwd.nodeOutputs(n);
        switch (n.op) {
            .scan => |sc| {
                const sg = &fwd.sub_graphs.items[sc.step];
                const s_ty = fwd.wires.items[ins[0]];
                const x_arr = tp.get(fwd.wires.items[ins[1]]).array;
                const y_arr = tp.get(fwd.wires.items[outs[1]]).array;
                const ys_pair_elem = try tp.tensor(gpa, y_arr.elem, s_ty);
                const ys_pair_arr = try tp.array(gpa, ys_pair_elem, sc.steps);

                // Augmented step: (h_t: S, x_t: X) -> (h_{t+1}: S, pair(y_t, h_t): Y ⊗ S)
                var step_aug = Graph{};
                errdefer step_aug.deinit(gpa);
                const sh = try step_aug.addInput(gpa, s_ty);
                const sx = try step_aug.addInput(gpa, x_arr.elem);
                const s_outs = try step_aug.inlineGraph(gpa, sg, &.{ sh, sx });
                defer gpa.free(s_outs);
                const y_and_h = try step_aug.emit(gpa, .pair, &.{ s_outs[1], sh }, ys_pair_elem);
                try step_aug.addOutput(gpa, s_outs[0]);
                try step_aug.addOutput(gpa, y_and_h);

                const aug_id = try out.addSubGraph(gpa, step_aug);
                const aug_out = try out.emitMulti(gpa, .{ .scan = .{ .step = aug_id, .steps = sc.steps } }, &.{ pmap[ins[0]], pmap[ins[1]] }, &.{ s_ty, ys_pair_arr });
                const h_final = aug_out[0];
                const yh_arr_w = aug_out[1];

                // Unpack `(Y ⊗ S)^T` into `ys: Y^T` and `hs: S^T`.
                const pair_tys = try gpa.alloc(TypeId, sc.steps);
                defer gpa.free(pair_tys);
                @memset(pair_tys, ys_pair_elem);
                const yh_slice = try out.emitMulti(gpa, .{ .unpack_array = sc.steps }, &.{yh_arr_w}, pair_tys);
                const yh_items = try gpa.dupe(Wire, yh_slice);
                defer gpa.free(yh_items);

                const y_elems = try gpa.alloc(Wire, sc.steps);
                defer gpa.free(y_elems);
                const h_elems = try gpa.alloc(Wire, sc.steps);
                defer gpa.free(h_elems);
                for (0..sc.steps) |t| {
                    const up = try out.emitMulti(gpa, .unpack, &.{yh_items[t]}, &.{ y_arr.elem, s_ty });
                    y_elems[t] = up[0];
                    h_elems[t] = up[1];
                }
                const ys_w = try out.emit(gpa, .{ .pack_array = sc.steps }, y_elems, fwd.wires.items[outs[1]]);
                const hs_ty = try tp.array(gpa, s_ty, sc.steps);
                const hs_w = try out.emit(gpa, .{ .pack_array = sc.steps }, h_elems, hs_ty);

                pmap[outs[0]] = h_final;
                pmap[outs[1]] = ys_w;
                saved_hs[ni] = hs_w;
            },
            .map => |m| {
                const body_clone = try fwd.sub_graphs.items[m.body].clone(gpa);
                const new_id = try out.addSubGraph(gpa, body_clone);
                tmp_in.clearRetainingCapacity();
                tmp_ty.clearRetainingCapacity();
                for (ins) |iw| try tmp_in.append(gpa, pmap[iw]);
                for (outs) |ow| try tmp_ty.append(gpa, fwd.wires.items[ow]);
                const new_outs = try out.emitMulti(gpa, .{ .map = .{ .body = new_id, .len = m.len } }, tmp_in.items, tmp_ty.items);
                for (outs, 0..) |ow, i| pmap[ow] = new_outs[i];
            },
            else => {
                tmp_in.clearRetainingCapacity();
                tmp_ty.clearRetainingCapacity();
                for (ins) |iw| try tmp_in.append(gpa, pmap[iw]);
                for (outs) |ow| try tmp_ty.append(gpa, fwd.wires.items[ow]);
                const new_outs = try out.emitMulti(gpa, n.op, tmp_in.items, tmp_ty.items);
                for (outs, 0..) |ow, i| pmap[ow] = new_outs[i];
            },
        }
    }

    // 3. Seed output gradients from cotangent inputs `dY_0..dY_{k-1}`.
    const grad = try gpa.alloc(?Wire, nw);
    defer gpa.free(grad);
    @memset(grad, null);
    for (fwd.outputs.items, 0..) |ow, i| {
        try addGrad(&out, gpa, tp, grad, fwd.wires.items, ow, dy_ins[i]);
    }

    // 4. Reverse sweep: emit exact mirror adjoint chips into the SAME graph!
    var ni: usize = fwd.nodes.items.len;
    while (ni > 0) {
        ni -= 1;
        const n = fwd.nodes.items[ni];
        const ins = fwd.nodeInputs(n);
        const outs = fwd.nodeOutputs(n);

        // Skip dead backward work if none of this node's outputs received a gradient.
        var any_grad = false;
        for (outs) |ow| if (grad[ow] != null) {
            any_grad = true;
            break;
        };
        if (!any_grad) continue;

        switch (n.op) {
            .const_unit, .const_real => {},
            .add => {
                const dz = grad[outs[0]].?;
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], dz);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[1], dz);
            },
            .mul => {
                const dz = grad[outs[0]].?;
                const da = try out.emit(gpa, .mul, &.{ dz, pmap[ins[1]] }, TypePool.REAL);
                const db = try out.emit(gpa, .mul, &.{ dz, pmap[ins[0]] }, TypePool.REAL);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], da);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[1], db);
            },
            .rcp => {
                const dz = grad[outs[0]].?;
                const z = pmap[outs[0]];
                const z2 = try out.emit(gpa, .mul, &.{ z, z }, TypePool.REAL);
                const m1 = try out.emit(gpa, .{ .const_real = -1.0 }, &.{}, TypePool.REAL);
                const nz2 = try out.emit(gpa, .mul, &.{ m1, z2 }, TypePool.REAL);
                const da = try out.emit(gpa, .mul, &.{ dz, nz2 }, TypePool.REAL);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], da);
            },
            .rsqrt => {
                const dz = grad[outs[0]].?;
                const z = pmap[outs[0]];
                const z2 = try out.emit(gpa, .mul, &.{ z, z }, TypePool.REAL);
                const z3 = try out.emit(gpa, .mul, &.{ z, z2 }, TypePool.REAL);
                const mh = try out.emit(gpa, .{ .const_real = -0.5 }, &.{}, TypePool.REAL);
                const coeff = try out.emit(gpa, .mul, &.{ mh, z3 }, TypePool.REAL);
                const da = try out.emit(gpa, .mul, &.{ dz, coeff }, TypePool.REAL);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], da);
            },
            .exp2 => {
                const dz = grad[outs[0]].?;
                const z = pmap[outs[0]];
                const ln2 = try out.emit(gpa, .{ .const_real = LN_2 }, &.{}, TypePool.REAL);
                const dz_da = try out.emit(gpa, .mul, &.{ ln2, z }, TypePool.REAL);
                const da = try out.emit(gpa, .mul, &.{ dz, dz_da }, TypePool.REAL);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], da);
            },
            .log2 => {
                const dz = grad[outs[0]].?;
                const inv_a = try out.emit(gpa, .rcp, &.{pmap[ins[0]]}, TypePool.REAL);
                const l2e = try out.emit(gpa, .{ .const_real = LOG2_E }, &.{}, TypePool.REAL);
                const dz_da = try out.emit(gpa, .mul, &.{ l2e, inv_a }, TypePool.REAL);
                const da = try out.emit(gpa, .mul, &.{ dz, dz_da }, TypePool.REAL);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], da);
            },
            .pair => {
                const dz = grad[outs[0]].?;
                const ta = fwd.wires.items[ins[0]];
                const tb = fwd.wires.items[ins[1]];
                const up = try out.emitMulti(gpa, .unpack, &.{dz}, &.{ ta, tb });
                const da = up[0];
                const db = up[1];
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], da);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[1], db);
            },
            .unpack => {
                const da = try getGradOrZero(&out, gpa, tp, grad, fwd.wires.items, outs[0]);
                const db = try getGradOrZero(&out, gpa, tp, grad, fwd.wires.items, outs[1]);
                const dp = try out.emit(gpa, .pair, &.{ da, db }, fwd.wires.items[ins[0]]);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], dp);
            },
            .fst => {
                const da = grad[outs[0]].?;
                const pt = tp.get(fwd.wires.items[ins[0]]).tensor;
                const zb = try emitZero(&out, gpa, tp, pt.b);
                const dp = try out.emit(gpa, .pair, &.{ da, zb }, fwd.wires.items[ins[0]]);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], dp);
            },
            .snd => {
                const db = grad[outs[0]].?;
                const pt = tp.get(fwd.wires.items[ins[0]]).tensor;
                const za = try emitZero(&out, gpa, tp, pt.a);
                const dp = try out.emit(gpa, .pair, &.{ za, db }, fwd.wires.items[ins[0]]);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], dp);
            },
            .pack_array => |len| {
                const dz = grad[outs[0]].?;
                const elem_ty = tp.get(fwd.wires.items[outs[0]]).array.elem;
                const elem_tys = try gpa.alloc(TypeId, len);
                defer gpa.free(elem_tys);
                @memset(elem_tys, elem_ty);
                const d_slice = try out.emitMulti(gpa, .{ .unpack_array = len }, &.{dz}, elem_tys);
                const d_elems = try gpa.dupe(Wire, d_slice);
                defer gpa.free(d_elems);
                for (0..len) |k| try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[k], d_elems[k]);
            },
            .unpack_array => |len| {
                const d_elems = try gpa.alloc(Wire, len);
                defer gpa.free(d_elems);
                for (0..len) |k| d_elems[k] = try getGradOrZero(&out, gpa, tp, grad, fwd.wires.items, outs[k]);
                const darr = try out.emit(gpa, .{ .pack_array = len }, d_elems, fwd.wires.items[ins[0]]);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], darr);
            },
            .scan => |sc| {
                const sg = &fwd.sub_graphs.items[sc.step];
                const s_ty = fwd.wires.items[ins[0]];
                const x_ty = tp.get(fwd.wires.items[ins[1]]).array.elem;
                const y_ty = tp.get(fwd.wires.items[outs[1]]).array.elem;
                const sx_ty = try tp.tensor(gpa, s_ty, x_ty);
                const rev_elem_ty = try tp.tensor(gpa, sx_ty, y_ty);
                const rev_arr_ty = try tp.array(gpa, rev_elem_ty, sc.steps);

                // Recursively differentiate `step: (S, X) -> (S, Y)` into `Lens(step)`!
                var step_lens = try diffGraph(gpa, tp, sg);
                defer step_lens.deinit(gpa);

                // Build reverse scan step: (dh_next: S, ((h_t, x_t), dy_t)) -> (dh_t: S, dx_t: X)
                var step_bwd = Graph{};
                errdefer step_bwd.deinit(gpa);
                const b_dh_next = try step_bwd.addInput(gpa, s_ty);
                const b_pack = try step_bwd.addInput(gpa, rev_elem_ty);
                const b_u1 = try step_bwd.emitMulti(gpa, .unpack, &.{b_pack}, &.{ sx_ty, y_ty });
                const b_sx = b_u1[0];
                const b_dy = b_u1[1];
                const b_u2 = try step_bwd.emitMulti(gpa, .unpack, &.{b_sx}, &.{ s_ty, x_ty });
                const b_h = b_u2[0];
                const b_x = b_u2[1];
                const lens_outs = try step_bwd.inlineGraph(gpa, &step_lens, &.{ b_h, b_x, b_dh_next, b_dy });
                defer gpa.free(lens_outs);
                // lens_outs = (h_next, y_t, dh_t, dx_t)
                try step_bwd.addOutput(gpa, lens_outs[2]);
                try step_bwd.addOutput(gpa, lens_outs[3]);

                // Unpack saved `hs`, primal `xs`, and incoming `dys` and zip in reverse order `T-1 .. 0`.
                const hs_w = saved_hs[ni].?;
                const dh_final = try getGradOrZero(&out, gpa, tp, grad, fwd.wires.items, outs[0]);
                const dys_w = try getGradOrZero(&out, gpa, tp, grad, fwd.wires.items, outs[1]);

                const s_tys = try gpa.alloc(TypeId, sc.steps);
                defer gpa.free(s_tys);
                @memset(s_tys, s_ty);
                const x_tys = try gpa.alloc(TypeId, sc.steps);
                defer gpa.free(x_tys);
                @memset(x_tys, x_ty);
                const y_tys = try gpa.alloc(TypeId, sc.steps);
                defer gpa.free(y_tys);
                @memset(y_tys, y_ty);

                const h_arr = try gpa.dupe(Wire, try out.emitMulti(gpa, .{ .unpack_array = sc.steps }, &.{hs_w}, s_tys));
                defer gpa.free(h_arr);
                const x_arr = try gpa.dupe(Wire, try out.emitMulti(gpa, .{ .unpack_array = sc.steps }, &.{pmap[ins[1]]}, x_tys));
                defer gpa.free(x_arr);
                const dy_arr = try gpa.dupe(Wire, try out.emitMulti(gpa, .{ .unpack_array = sc.steps }, &.{dys_w}, y_tys));
                defer gpa.free(dy_arr);

                const rev_items = try gpa.alloc(Wire, sc.steps);
                defer gpa.free(rev_items);
                for (0..sc.steps) |k| {
                    const t = sc.steps - 1 - k;
                    const p_hx = try out.emit(gpa, .pair, &.{ h_arr[t], x_arr[t] }, sx_ty);
                    rev_items[k] = try out.emit(gpa, .pair, &.{ p_hx, dy_arr[t] }, rev_elem_ty);
                }
                const rev_in_w = try out.emit(gpa, .{ .pack_array = sc.steps }, rev_items, rev_arr_ty);

                const bwd_id = try out.addSubGraph(gpa, step_bwd);
                const bwd_outs = try out.emitMulti(gpa, .{ .scan = .{ .step = bwd_id, .steps = sc.steps } }, &.{ dh_final, rev_in_w }, &.{ s_ty, fwd.wires.items[ins[1]] });
                const dh0_w = bwd_outs[0];
                const rev_dxs_w = bwd_outs[1];

                // Reverse `rev_dxs` back to forward time order `0 .. T-1`.
                const rev_dx_elems = try gpa.dupe(Wire, try out.emitMulti(gpa, .{ .unpack_array = sc.steps }, &.{rev_dxs_w}, x_tys));
                defer gpa.free(rev_dx_elems);
                const fwd_dx_elems = try gpa.alloc(Wire, sc.steps);
                defer gpa.free(fwd_dx_elems);
                for (0..sc.steps) |t| fwd_dx_elems[t] = rev_dx_elems[sc.steps - 1 - t];
                const dxs_w = try out.emit(gpa, .{ .pack_array = sc.steps }, fwd_dx_elems, fwd.wires.items[ins[1]]);

                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], dh0_w);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[1], dxs_w);
            },
            .reduce_add => |len| {
                const dz = grad[outs[0]].?;
                const dx = try out.emit(gpa, .{ .broadcast = len }, &.{dz}, fwd.wires.items[ins[0]]);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], dx);
            },
            .broadcast => |len| {
                const dz = grad[outs[0]].?;
                if (fwd.wires.items[ins[0]] == TypePool.REAL) {
                    const dx = try out.emit(gpa, .{ .reduce_add = len }, &.{dz}, TypePool.REAL);
                    try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], dx);
                } else {
                    const ety = fwd.wires.items[ins[0]];
                    const etys = try gpa.alloc(TypeId, len);
                    defer gpa.free(etys);
                    @memset(etys, ety);
                    const items = try gpa.dupe(Wire, try out.emitMulti(gpa, .{ .unpack_array = len }, &.{dz}, etys));
                    defer gpa.free(items);
                    for (items) |itw| try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], itw);
                }
            },
            .transpose => |tr| {
                const dz = grad[outs[0]].?;
                const dx = try out.emit(gpa, .{ .transpose = .{ .rows = tr.cols, .cols = tr.rows } }, &.{dz}, fwd.wires.items[ins[0]]);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], dx);
            },
            .matmul => |mm| {
                const dc = grad[outs[0]].?;
                const a_w = pmap[ins[0]];
                const b_w = pmap[ins[1]];
                // Exact closed-form adjoints across all 4 (trans_a, trans_b) cases — zero extra transposes!
                const da = if (!mm.trans_a)
                    try out.emit(gpa, .{ .matmul = .{ .m = mm.m, .n = mm.k, .k = mm.n, .trans_a = false, .trans_b = !mm.trans_b } }, &.{ dc, b_w }, fwd.wires.items[ins[0]])
                else
                    try out.emit(gpa, .{ .matmul = .{ .m = mm.k, .n = mm.m, .k = mm.n, .trans_a = mm.trans_b, .trans_b = true } }, &.{ b_w, dc }, fwd.wires.items[ins[0]]);
                const db = if (!mm.trans_b)
                    try out.emit(gpa, .{ .matmul = .{ .m = mm.k, .n = mm.n, .k = mm.m, .trans_a = !mm.trans_a, .trans_b = false } }, &.{ a_w, dc }, fwd.wires.items[ins[1]])
                else
                    try out.emit(gpa, .{ .matmul = .{ .m = mm.n, .n = mm.k, .k = mm.m, .trans_a = true, .trans_b = mm.trans_a } }, &.{ dc, a_w }, fwd.wires.items[ins[1]]);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], da);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[1], db);
            },
            .map => |m| {
                const bg = &fwd.sub_graphs.items[m.body];
                var body_lens = try diffGraph(gpa, tp, bg);
                defer body_lens.deinit(gpa);
                // Slim backward-only map body: (X..., dY...) -> (dX...)
                var body_bwd = Graph{};
                errdefer body_bwd.deinit(gpa);
                const b_ins = try gpa.alloc(Wire, body_lens.inputs.items.len);
                defer gpa.free(b_ins);
                for (body_lens.inputs.items, 0..) |lw, i| b_ins[i] = try body_bwd.addInput(gpa, body_lens.wires.items[lw]);
                const l_outs = try body_bwd.inlineGraph(gpa, &body_lens, b_ins);
                defer gpa.free(l_outs);
                for (bg.outputs.items.len..l_outs.len) |k| try body_bwd.addOutput(gpa, l_outs[k]);

                const bwd_id = try out.addSubGraph(gpa, body_bwd);
                tmp_in.clearRetainingCapacity();
                tmp_ty.clearRetainingCapacity();
                for (ins) |iw| try tmp_in.append(gpa, pmap[iw]);
                for (outs) |ow| try tmp_in.append(gpa, try getGradOrZero(&out, gpa, tp, grad, fwd.wires.items, ow));
                for (ins) |iw| try tmp_ty.append(gpa, fwd.wires.items[iw]);
                const d_outs = try gpa.dupe(Wire, try out.emitMulti(gpa, .{ .map = .{ .body = bwd_id, .len = m.len } }, tmp_in.items, tmp_ty.items));
                defer gpa.free(d_outs);
                for (ins, 0..) |iw, i| try addGrad(&out, gpa, tp, grad, fwd.wires.items, iw, d_outs[i]);
            },
            else => return error.UnsupportedOpInD,
        }
    }

    // 5. Emit Lens outputs: `(Y_0..Y_{k-1}, dX_0..dX_{m-1})`.
    for (fwd.outputs.items) |ow| try out.addOutput(gpa, pmap[ow]);
    for (fwd.inputs.items) |iw| {
        const dx = try getGradOrZero(&out, gpa, tp, grad, fwd.wires.items, iw);
        try out.addOutput(gpa, dx);
    }
    return out;
}

/// Forward-Mode Tangent Pushforward Functor `T: D -> D`.
/// Given `f: (X_0..X_{m-1}) -> (Y_0..Y_{k-1})` in `D`, returns a validated Graph
/// `T(f): (X_0..X_{m-1}, tX_0..tX_{m-1}) -> (Y_0..Y_{k-1}, tY_0..tY_{k-1})`.
///
/// On `Scan`, `T(Scan(step))` is a SINGLE `O(1)`-memory forward `Scan` carrying `(h_t, th_t)` —
/// i.e. exact zero-noise RTRL eligibility trace propagation across arbitrary tile horizons!
pub fn jvpGraph(gpa: std.mem.Allocator, tp: *TypePool, fwd: *const Graph) DiffError!Graph {
    const rep = try fwd.validate(gpa, tp);
    if (!rep.is_differentiable) return error.NotDifferentiable;

    var out = Graph{};
    errdefer out.deinit(gpa);

    const nw = fwd.wires.items.len;
    const pmap = try gpa.alloc(Wire, nw);
    defer gpa.free(pmap);
    const tmap = try gpa.alloc(Wire, nw);
    defer gpa.free(tmap);

    for (fwd.inputs.items) |iw| pmap[iw] = try out.addInput(gpa, fwd.wires.items[iw]);
    for (fwd.inputs.items) |iw| tmap[iw] = try out.addInput(gpa, fwd.wires.items[iw]);

    for (fwd.nodes.items) |n| {
        const ins = fwd.nodeInputs(n);
        const outs = fwd.nodeOutputs(n);
        switch (n.op) {
            .const_unit => {
                pmap[outs[0]] = try out.emit(gpa, .const_unit, &.{}, TypePool.UNIT);
                tmap[outs[0]] = try out.emit(gpa, .const_unit, &.{}, TypePool.UNIT);
            },
            .const_real => |c| {
                pmap[outs[0]] = try out.emit(gpa, .{ .const_real = c }, &.{}, TypePool.REAL);
                tmap[outs[0]] = try out.emit(gpa, .{ .const_real = 0.0 }, &.{}, TypePool.REAL);
            },
            .add => {
                pmap[outs[0]] = try out.emit(gpa, .add, &.{ pmap[ins[0]], pmap[ins[1]] }, TypePool.REAL);
                tmap[outs[0]] = try out.emit(gpa, .add, &.{ tmap[ins[0]], tmap[ins[1]] }, TypePool.REAL);
            },
            .mul => {
                pmap[outs[0]] = try out.emit(gpa, .mul, &.{ pmap[ins[0]], pmap[ins[1]] }, TypePool.REAL);
                const t0 = try out.emit(gpa, .mul, &.{ tmap[ins[0]], pmap[ins[1]] }, TypePool.REAL);
                const t1 = try out.emit(gpa, .mul, &.{ pmap[ins[0]], tmap[ins[1]] }, TypePool.REAL);
                tmap[outs[0]] = try out.emit(gpa, .add, &.{ t0, t1 }, TypePool.REAL);
            },
            .rcp => {
                const z = try out.emit(gpa, .rcp, &.{pmap[ins[0]]}, TypePool.REAL);
                const z2 = try out.emit(gpa, .mul, &.{ z, z }, TypePool.REAL);
                const m1 = try out.emit(gpa, .{ .const_real = -1.0 }, &.{}, TypePool.REAL);
                const nz2 = try out.emit(gpa, .mul, &.{ m1, z2 }, TypePool.REAL);
                pmap[outs[0]] = z;
                tmap[outs[0]] = try out.emit(gpa, .mul, &.{ nz2, tmap[ins[0]] }, TypePool.REAL);
            },
            .rsqrt => {
                const z = try out.emit(gpa, .rsqrt, &.{pmap[ins[0]]}, TypePool.REAL);
                const z2 = try out.emit(gpa, .mul, &.{ z, z }, TypePool.REAL);
                const z3 = try out.emit(gpa, .mul, &.{ z, z2 }, TypePool.REAL);
                const mh = try out.emit(gpa, .{ .const_real = -0.5 }, &.{}, TypePool.REAL);
                const c = try out.emit(gpa, .mul, &.{ mh, z3 }, TypePool.REAL);
                pmap[outs[0]] = z;
                tmap[outs[0]] = try out.emit(gpa, .mul, &.{ c, tmap[ins[0]] }, TypePool.REAL);
            },
            .exp2 => {
                const z = try out.emit(gpa, .exp2, &.{pmap[ins[0]]}, TypePool.REAL);
                const ln2 = try out.emit(gpa, .{ .const_real = LN_2 }, &.{}, TypePool.REAL);
                const c = try out.emit(gpa, .mul, &.{ ln2, z }, TypePool.REAL);
                pmap[outs[0]] = z;
                tmap[outs[0]] = try out.emit(gpa, .mul, &.{ c, tmap[ins[0]] }, TypePool.REAL);
            },
            .log2 => {
                const z = try out.emit(gpa, .log2, &.{pmap[ins[0]]}, TypePool.REAL);
                const inv_a = try out.emit(gpa, .rcp, &.{pmap[ins[0]]}, TypePool.REAL);
                const l2e = try out.emit(gpa, .{ .const_real = LOG2_E }, &.{}, TypePool.REAL);
                const c = try out.emit(gpa, .mul, &.{ l2e, inv_a }, TypePool.REAL);
                pmap[outs[0]] = z;
                tmap[outs[0]] = try out.emit(gpa, .mul, &.{ c, tmap[ins[0]] }, TypePool.REAL);
            },
            .pair => {
                pmap[outs[0]] = try out.emit(gpa, .pair, &.{ pmap[ins[0]], pmap[ins[1]] }, fwd.wires.items[outs[0]]);
                tmap[outs[0]] = try out.emit(gpa, .pair, &.{ tmap[ins[0]], tmap[ins[1]] }, fwd.wires.items[outs[0]]);
            },
            .unpack => {
                const ta = fwd.wires.items[outs[0]];
                const tb = fwd.wires.items[outs[1]];
                const up = try out.emitMulti(gpa, .unpack, &.{pmap[ins[0]]}, &.{ ta, tb });
                pmap[outs[0]] = up[0];
                pmap[outs[1]] = up[1];
                const ut = try out.emitMulti(gpa, .unpack, &.{tmap[ins[0]]}, &.{ ta, tb });
                tmap[outs[0]] = ut[0];
                tmap[outs[1]] = ut[1];
            },
            .fst => {
                pmap[outs[0]] = try out.emit(gpa, .fst, &.{pmap[ins[0]]}, fwd.wires.items[outs[0]]);
                tmap[outs[0]] = try out.emit(gpa, .fst, &.{tmap[ins[0]]}, fwd.wires.items[outs[0]]);
            },
            .snd => {
                pmap[outs[0]] = try out.emit(gpa, .snd, &.{pmap[ins[0]]}, fwd.wires.items[outs[0]]);
                tmap[outs[0]] = try out.emit(gpa, .snd, &.{tmap[ins[0]]}, fwd.wires.items[outs[0]]);
            },
            .pack_array => |len| {
                const p_ins = try gpa.alloc(Wire, len);
                defer gpa.free(p_ins);
                const t_ins = try gpa.alloc(Wire, len);
                defer gpa.free(t_ins);
                for (0..len) |k| {
                    p_ins[k] = pmap[ins[k]];
                    t_ins[k] = tmap[ins[k]];
                }
                pmap[outs[0]] = try out.emit(gpa, .{ .pack_array = len }, p_ins, fwd.wires.items[outs[0]]);
                tmap[outs[0]] = try out.emit(gpa, .{ .pack_array = len }, t_ins, fwd.wires.items[outs[0]]);
            },
            .unpack_array => |len| {
                const elem_ty = tp.get(fwd.wires.items[ins[0]]).array.elem;
                const elem_tys = try gpa.alloc(TypeId, len);
                defer gpa.free(elem_tys);
                @memset(elem_tys, elem_ty);
                const up = try out.emitMulti(gpa, .{ .unpack_array = len }, &.{pmap[ins[0]]}, elem_tys);
                for (0..len) |k| pmap[outs[k]] = up[k];
                const ut = try out.emitMulti(gpa, .{ .unpack_array = len }, &.{tmap[ins[0]]}, elem_tys);
                for (0..len) |k| tmap[outs[k]] = ut[k];
            },
            .scan => |sc| {
                const sg = &fwd.sub_graphs.items[sc.step];
                const s_ty = fwd.wires.items[ins[0]];
                const x_ty = tp.get(fwd.wires.items[ins[1]]).array.elem;
                const y_ty = tp.get(fwd.wires.items[outs[1]]).array.elem;
                const ss_ty = try tp.tensor(gpa, s_ty, s_ty);
                const xx_ty = try tp.tensor(gpa, x_ty, x_ty);
                const yy_ty = try tp.tensor(gpa, y_ty, y_ty);
                const xx_arr_ty = try tp.array(gpa, xx_ty, sc.steps);
                const yy_arr_ty = try tp.array(gpa, yy_ty, sc.steps);

                var step_jvp = try jvpGraph(gpa, tp, sg);
                defer step_jvp.deinit(gpa);

                // Paired step: (pair(h, th), pair(x, tx)) -> (pair(h', th'), pair(y, ty))
                var step_p = Graph{};
                errdefer step_p.deinit(gpa);
                const st_in = try step_p.addInput(gpa, ss_ty);
                const x_in = try step_p.addInput(gpa, xx_ty);
                const u_st = try step_p.emitMulti(gpa, .unpack, &.{st_in}, &.{ s_ty, s_ty });
                const p_h = u_st[0];
                const t_h = u_st[1];
                const u_x = try step_p.emitMulti(gpa, .unpack, &.{x_in}, &.{ x_ty, x_ty });
                const p_x = u_x[0];
                const t_x = u_x[1];
                const j_outs = try step_p.inlineGraph(gpa, &step_jvp, &.{ p_h, p_x, t_h, t_x });
                defer gpa.free(j_outs);
                // j_outs = (h', y, th', ty)
                const st_next = try step_p.emit(gpa, .pair, &.{ j_outs[0], j_outs[2] }, ss_ty);
                const y_pair = try step_p.emit(gpa, .pair, &.{ j_outs[1], j_outs[3] }, yy_ty);
                try step_p.addOutput(gpa, st_next);
                try step_p.addOutput(gpa, y_pair);

                // Pack `(xs, txs)` into `(X ⊗ X)^steps`.
                const x_tys = try gpa.alloc(TypeId, sc.steps);
                defer gpa.free(x_tys);
                @memset(x_tys, x_ty);
                const p_xs = try gpa.dupe(Wire, try out.emitMulti(gpa, .{ .unpack_array = sc.steps }, &.{pmap[ins[1]]}, x_tys));
                defer gpa.free(p_xs);
                const t_xs = try gpa.dupe(Wire, try out.emitMulti(gpa, .{ .unpack_array = sc.steps }, &.{tmap[ins[1]]}, x_tys));
                defer gpa.free(t_xs);
                const xx_items = try gpa.alloc(Wire, sc.steps);
                defer gpa.free(xx_items);
                for (0..sc.steps) |t| xx_items[t] = try out.emit(gpa, .pair, &.{ p_xs[t], t_xs[t] }, xx_ty);
                const xx_arr_w = try out.emit(gpa, .{ .pack_array = sc.steps }, xx_items, xx_arr_ty);
                const st0_w = try out.emit(gpa, .pair, &.{ pmap[ins[0]], tmap[ins[0]] }, ss_ty);

                const sp_id = try out.addSubGraph(gpa, step_p);
                const sc_outs = try out.emitMulti(gpa, .{ .scan = .{ .step = sp_id, .steps = sc.steps } }, &.{ st0_w, xx_arr_w }, &.{ ss_ty, yy_arr_ty });
                const st_fin = sc_outs[0];
                const yy_arr_w = sc_outs[1];

                const u_fin = try out.emitMulti(gpa, .unpack, &.{st_fin}, &.{ s_ty, s_ty });
                pmap[outs[0]] = u_fin[0];
                tmap[outs[0]] = u_fin[1];

                const yy_tys = try gpa.alloc(TypeId, sc.steps);
                defer gpa.free(yy_tys);
                @memset(yy_tys, yy_ty);
                const yy_elems = try gpa.dupe(Wire, try out.emitMulti(gpa, .{ .unpack_array = sc.steps }, &.{yy_arr_w}, yy_tys));
                defer gpa.free(yy_elems);
                const p_ys = try gpa.alloc(Wire, sc.steps);
                defer gpa.free(p_ys);
                const t_ys = try gpa.alloc(Wire, sc.steps);
                defer gpa.free(t_ys);
                for (0..sc.steps) |t| {
                    const uy = try out.emitMulti(gpa, .unpack, &.{yy_elems[t]}, &.{ y_ty, y_ty });
                    p_ys[t] = uy[0];
                    t_ys[t] = uy[1];
                }
                pmap[outs[1]] = try out.emit(gpa, .{ .pack_array = sc.steps }, p_ys, fwd.wires.items[outs[1]]);
                tmap[outs[1]] = try out.emit(gpa, .{ .pack_array = sc.steps }, t_ys, fwd.wires.items[outs[1]]);
            },
            .reduce_add => |len| {
                pmap[outs[0]] = try out.emit(gpa, .{ .reduce_add = len }, &.{pmap[ins[0]]}, TypePool.REAL);
                tmap[outs[0]] = try out.emit(gpa, .{ .reduce_add = len }, &.{tmap[ins[0]]}, TypePool.REAL);
            },
            .broadcast => |len| {
                pmap[outs[0]] = try out.emit(gpa, .{ .broadcast = len }, &.{pmap[ins[0]]}, fwd.wires.items[outs[0]]);
                tmap[outs[0]] = try out.emit(gpa, .{ .broadcast = len }, &.{tmap[ins[0]]}, fwd.wires.items[outs[0]]);
            },
            .transpose => |tr| {
                pmap[outs[0]] = try out.emit(gpa, .{ .transpose = tr }, &.{pmap[ins[0]]}, fwd.wires.items[outs[0]]);
                tmap[outs[0]] = try out.emit(gpa, .{ .transpose = tr }, &.{tmap[ins[0]]}, fwd.wires.items[outs[0]]);
            },
            .matmul => |mm| {
                const c_ty = fwd.wires.items[outs[0]];
                pmap[outs[0]] = try out.emit(gpa, .{ .matmul = mm }, &.{ pmap[ins[0]], pmap[ins[1]] }, c_ty);
                const t0 = try out.emit(gpa, .{ .matmul = mm }, &.{ tmap[ins[0]], pmap[ins[1]] }, c_ty);
                const t1 = try out.emit(gpa, .{ .matmul = mm }, &.{ pmap[ins[0]], tmap[ins[1]] }, c_ty);
                tmap[outs[0]] = try emitAdd(&out, gpa, tp, c_ty, t0, t1);
            },
            .map => |m| {
                const body_jvp = try jvpGraph(gpa, tp, &fwd.sub_graphs.items[m.body]);
                const jid = try out.addSubGraph(gpa, body_jvp);
                var m_ins: std.ArrayList(Wire) = .empty;
                defer m_ins.deinit(gpa);
                var m_tys: std.ArrayList(TypeId) = .empty;
                defer m_tys.deinit(gpa);
                for (ins) |iw| try m_ins.append(gpa, pmap[iw]);
                for (ins) |iw| try m_ins.append(gpa, tmap[iw]);
                for (outs) |ow| try m_tys.append(gpa, fwd.wires.items[ow]);
                for (outs) |ow| try m_tys.append(gpa, fwd.wires.items[ow]);
                const mo = try out.emitMulti(gpa, .{ .map = .{ .body = jid, .len = m.len } }, m_ins.items, m_tys.items);
                for (outs, 0..) |ow, j| {
                    pmap[ow] = mo[j];
                    tmap[ow] = mo[outs.len + j];
                }
            },
            else => return error.UnsupportedOpInD,
        }
    }

    for (fwd.outputs.items) |ow| try out.addOutput(gpa, pmap[ow]);
    for (fwd.outputs.items) |ow| try out.addOutput(gpa, tmap[ow]);
    return out;
}
