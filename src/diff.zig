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

fn reshapeDims(tp: *const TypePool, ty: TypeId) [2]u32 {
    return switch (tp.get(ty)) {
        .array => |a| switch (tp.get(a.elem)) {
            .array => |b| .{ a.len, b.len },
            else => .{ a.len, 1 },
        },
        else => .{ 1, 1 },
    };
}

/// Emits exact type-directed negation `-a : ty` for any additive type `ty ∈ D`.
pub fn emitNeg(g: *Graph, gpa: std.mem.Allocator, tp: *const TypePool, ty: TypeId, a: Wire) DiffError!Wire {
    return switch (tp.get(ty)) {
        .unit => a,
        .real => blk: {
            const m1 = try g.emit(gpa, .{ .const_real = -1.0 }, &.{}, TypePool.REAL);
            break :blk try g.emit(gpa, .mul, &.{ m1, a }, TypePool.REAL);
        },
        .tensor => |p| blk: {
            const u = try g.emitMulti(gpa, .unpack, &.{a}, &.{ p.a, p.b });
            const n0 = try emitNeg(g, gpa, tp, p.a, u[0]);
            const n1 = try emitNeg(g, gpa, tp, p.b, u[1]);
            break :blk try g.emit(gpa, .pair, &.{ n0, n1 }, ty);
        },
        .array => |arr| blk: {
            var neg_g = Graph{};
            errdefer neg_g.deinit(gpa);
            const x = try neg_g.addInput(gpa, arr.elem);
            try neg_g.addOutput(gpa, try emitNeg(&neg_g, gpa, tp, arr.elem, x));
            const sg_id = try g.addSubGraph(gpa, neg_g);
            break :blk try g.emit(gpa, .{ .map = .{ .body = sg_id, .len = arr.len } }, &.{a}, ty);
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
                const hs_ty = try tp.array(gpa, s_ty, sc.steps);

                // Augmented multi-output step: (h_t, x_0..x_{m-1}) -> (h_next, y_0..y_{k-1}, h_t) — ZERO shuffle nodes!
                var step_aug = Graph{};
                errdefer step_aug.deinit(gpa);
                const s_ins = try gpa.alloc(Wire, sg.inputs.items.len);
                defer gpa.free(s_ins);
                for (sg.inputs.items, 0..) |sw, i| s_ins[i] = try step_aug.addInput(gpa, sg.wires.items[sw]);
                const s_outs = try step_aug.inlineGraph(gpa, sg, s_ins);
                defer gpa.free(s_outs);
                for (s_outs) |ow| try step_aug.addOutput(gpa, ow);
                try step_aug.addOutput(gpa, s_ins[0]); // save entering state h_t directly as extra output array!

                const aug_id = try out.addSubGraph(gpa, step_aug);
                tmp_in.clearRetainingCapacity();
                tmp_ty.clearRetainingCapacity();
                for (ins) |iw| try tmp_in.append(gpa, pmap[iw]);
                for (outs) |ow| try tmp_ty.append(gpa, fwd.wires.items[ow]);
                try tmp_ty.append(gpa, hs_ty);
                const aug_out = try out.emitMulti(gpa, .{ .scan = .{ .step = aug_id, .steps = sc.steps, .reverse = sc.reverse } }, tmp_in.items, tmp_ty.items);
                for (outs, 0..) |ow, j| pmap[ow] = aug_out[j];
                saved_hs[ni] = aug_out[outs.len];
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
            .reshape => {
                const dz = grad[outs[0]].?;
                const in_ty = fwd.wires.items[ins[0]];
                const shape = reshapeDims(tp, in_ty);
                const dx = try out.emit(gpa, .{ .reshape = .{ .outer = shape[0], .inner = shape[1] } }, &.{dz}, in_ty);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], dx);
            },
            .scan => |sc| {
                const sg = &fwd.sub_graphs.items[sc.step];
                const s_ty = fwd.wires.items[ins[0]];

                // Recursively differentiate `step: (S, X...) -> (S, Y...)` into `Lens(step)`!
                var step_lens = try diffGraph(gpa, tp, sg);
                defer step_lens.deinit(gpa);

                // Single reverse-direction multi-array scan: (dh_next, h_t, x_0.., dy_0..) -> (dh_t, dx_0..)!
                var step_bwd = Graph{};
                errdefer step_bwd.deinit(gpa);
                const b_dh_next = try step_bwd.addInput(gpa, s_ty);
                const b_h = try step_bwd.addInput(gpa, s_ty);
                const n_x = ins.len - 1;
                const n_y = outs.len - 1;
                const lens_in = try gpa.alloc(Wire, sg.inputs.items.len + sg.outputs.items.len);
                defer gpa.free(lens_in);
                lens_in[0] = b_h;
                for (0..n_x) |i| lens_in[1 + i] = try step_bwd.addInput(gpa, sg.wires.items[sg.inputs.items[1 + i]]);
                lens_in[sg.inputs.items.len] = b_dh_next;
                for (0..n_y) |j| lens_in[sg.inputs.items.len + 1 + j] = try step_bwd.addInput(gpa, sg.wires.items[sg.outputs.items[1 + j]]);
                const lens_outs = try step_bwd.inlineGraph(gpa, &step_lens, lens_in);
                defer gpa.free(lens_outs);
                // lens_outs = (h_next, y_0.., dh_t, dx_0..)
                for (sg.outputs.items.len..lens_outs.len) |k| try step_bwd.addOutput(gpa, lens_outs[k]);

                const bwd_id = try out.addSubGraph(gpa, step_bwd);
                const dh_final = try getGradOrZero(&out, gpa, tp, grad, fwd.wires.items, outs[0]);
                tmp_in.clearRetainingCapacity();
                tmp_ty.clearRetainingCapacity();
                try tmp_in.append(gpa, dh_final);
                try tmp_in.append(gpa, saved_hs[ni].?);
                for (ins[1..]) |iw| try tmp_in.append(gpa, pmap[iw]);
                for (outs[1..]) |ow| try tmp_in.append(gpa, try getGradOrZero(&out, gpa, tp, grad, fwd.wires.items, ow));
                for (ins) |iw| try tmp_ty.append(gpa, fwd.wires.items[iw]);

                const bwd_outs = try gpa.dupe(Wire, try out.emitMulti(gpa, .{ .scan = .{ .step = bwd_id, .steps = sc.steps, .reverse = !sc.reverse } }, tmp_in.items, tmp_ty.items));
                defer gpa.free(bwd_outs);
                for (ins, 0..) |iw, i| try addGrad(&out, gpa, tp, grad, fwd.wires.items, iw, bwd_outs[i]);
            },
            .index => {
                const dy = grad[outs[0]].?;
                const arr_ty = fwd.wires.items[ins[0]];
                const base = grad[ins[0]] orelse try emitZero(&out, gpa, tp, arr_ty);
                grad[ins[0]] = try out.emit(gpa, .scatter_add, &.{ base, pmap[ins[1]], dy }, arr_ty);
            },
            .scatter_add => {
                const dout = grad[outs[0]].?;
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], dout);
                const d_dv = try out.emit(gpa, .index, &.{ dout, pmap[ins[1]] }, fwd.wires.items[ins[2]]);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[2], d_dv);
            },
            .reduce => |r| {
                const dz = grad[outs[0]].?;
                switch (r.kind) {
                    .add => {
                        const dx = try out.emit(gpa, .{ .broadcast = r.len }, &.{dz}, fwd.wires.items[ins[0]]);
                        try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], dx);
                    },
                    .max => {
                        const dx = try out.emit(gpa, .{ .max_grad = r.len }, &.{ pmap[ins[0]], pmap[outs[0]], dz }, fwd.wires.items[ins[0]]);
                        try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], dx);
                    },
                }
            },
            .max_grad => |len| {
                // Linear in `dz` (ins[2]); piecewise constant a.e. in `x, m`.
                const dout = grad[outs[0]].?;
                const one = try out.emit(gpa, .{ .const_real = 1.0 }, &.{}, TypePool.REAL);
                const mask = try out.emit(gpa, .{ .max_grad = len }, &.{ pmap[ins[0]], pmap[ins[1]], one }, fwd.wires.items[ins[0]]);
                var mul_g = Graph{};
                errdefer mul_g.deinit(gpa);
                const ma = try mul_g.addInput(gpa, TypePool.REAL);
                const mb = try mul_g.addInput(gpa, TypePool.REAL);
                try mul_g.addOutput(gpa, try mul_g.emit(gpa, .mul, &.{ ma, mb }, TypePool.REAL));
                const mg_id = try out.addSubGraph(gpa, mul_g);
                const prod = try out.emit(gpa, .{ .map = .{ .body = mg_id, .len = len } }, &.{ mask, dout }, fwd.wires.items[ins[0]]);
                const d_dz = try out.emit(gpa, .{ .reduce = .{ .kind = .add, .len = len } }, &.{prod}, TypePool.REAL);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[2], d_dz);
            },
            .broadcast => |len| {
                const dz = grad[outs[0]].?;
                if (fwd.wires.items[ins[0]] == TypePool.REAL) {
                    const dx = try out.emit(gpa, .{ .reduce = .{ .kind = .add, .len = len } }, &.{dz}, TypePool.REAL);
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
            .tril => |tl| {
                const dz = grad[outs[0]].?;
                const dx = try out.emit(gpa, .{ .tril = tl }, &.{dz}, fwd.wires.items[ins[0]]);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], dx);
            },
            .tri_solve => |ts| {
                // Exact closed-form adjoint of `(I + tril_1(L)) W = R`:
                //   dR = (I + tril_1(L))^{-T} dW,  dL = -tril_1(dR · W^T) (or -tril_1(W · dR^T) when upper).
                const dw = grad[outs[0]].?;
                const l_w = pmap[ins[0]];
                const w_w = pmap[outs[0]];
                const l_ty = fwd.wires.items[ins[0]];
                const dr = try out.emit(gpa, .{ .tri_solve = .{ .n = ts.n, .cols = ts.cols, .upper = !ts.upper } }, &.{ l_w, dw }, fwd.wires.items[ins[1]]);
                const raw_dl = if (!ts.upper)
                    try out.emit(gpa, .{ .matmul = .{ .m = ts.n, .n = ts.n, .k = ts.cols, .trans_a = false, .trans_b = true } }, &.{ dr, w_w }, l_ty)
                else
                    try out.emit(gpa, .{ .matmul = .{ .m = ts.n, .n = ts.n, .k = ts.cols, .trans_a = false, .trans_b = true } }, &.{ w_w, dr }, l_ty);
                const neg_dl = try emitNeg(&out, gpa, tp, l_ty, raw_dl);
                const dl = try out.emit(gpa, .{ .tril = .{ .n = ts.n, .include_diag = false } }, &.{neg_dl}, l_ty);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[0], dl);
                try addGrad(&out, gpa, tp, grad, fwd.wires.items, ins[1], dr);
            },
            .map => |m| {
                const bg = &fwd.sub_graphs.items[m.body];
                var body_lens = try diffGraph(gpa, tp, bg);
                defer body_lens.deinit(gpa);

                // Shared-Primal R(map): pass already-computed outer primal array `pmap[outs[k]]`
                // whenever backward nodes reference `body_lens.outputs[k]` (eliminates duplicate `exp2`/`rcp`/`rsqrt`!).
                const n_py = bg.outputs.items.len;
                const py_used = try gpa.alloc(bool, n_py);
                defer gpa.free(py_used);
                @memset(py_used, false);
                for (body_lens.nodes.items) |ln| {
                    for (body_lens.nodeInputs(ln)) |liw| {
                        for (0..n_py) |k| if (liw == body_lens.outputs.items[k]) {
                            py_used[k] = true;
                        };
                    }
                }

                var body_bwd = Graph{};
                errdefer body_bwd.deinit(gpa);
                for (body_lens.sub_graphs.items) |*sg| try body_bwd.sub_graphs.append(gpa, try sg.clone(gpa));
                const lwmap = try gpa.alloc(Wire, body_lens.wires.items.len);
                defer gpa.free(lwmap);
                for (body_lens.inputs.items) |lw| lwmap[lw] = try body_bwd.addInput(gpa, body_lens.wires.items[lw]);
                const py_in_w = try gpa.alloc(?Wire, n_py);
                defer gpa.free(py_in_w);
                for (0..n_py) |k| {
                    py_in_w[k] = if (py_used[k]) try body_bwd.addInput(gpa, body_lens.wires.items[body_lens.outputs.items[k]]) else null;
                }

                var lin_tmp: std.ArrayList(Wire) = .empty;
                defer lin_tmp.deinit(gpa);
                var lty_tmp: std.ArrayList(TypeId) = .empty;
                defer lty_tmp.deinit(gpa);
                for (body_lens.nodes.items) |ln| {
                    lin_tmp.clearRetainingCapacity();
                    lty_tmp.clearRetainingCapacity();
                    for (body_lens.nodeInputs(ln)) |liw| {
                        var mapped = lwmap[liw];
                        for (0..n_py) |k| if (py_in_w[k]) |yw| {
                            if (liw == body_lens.outputs.items[k]) {
                                mapped = yw;
                                break;
                            }
                        };
                        try lin_tmp.append(gpa, mapped);
                    }
                    const louts = body_lens.nodeOutputs(ln);
                    for (louts) |low| try lty_tmp.append(gpa, body_lens.wires.items[low]);
                    const new_louts = try body_bwd.emitMulti(gpa, ln.op, lin_tmp.items, lty_tmp.items);
                    for (louts, 0..) |low, i| lwmap[low] = new_louts[i];
                }
                for (n_py..body_lens.outputs.items.len) |k| try body_bwd.addOutput(gpa, lwmap[body_lens.outputs.items[k]]);

                const bwd_id = try out.addSubGraph(gpa, body_bwd);
                tmp_in.clearRetainingCapacity();
                tmp_ty.clearRetainingCapacity();
                for (ins) |iw| try tmp_in.append(gpa, pmap[iw]);
                for (outs) |ow| try tmp_in.append(gpa, try getGradOrZero(&out, gpa, tp, grad, fwd.wires.items, ow));
                for (0..n_py) |k| if (py_used[k]) try tmp_in.append(gpa, pmap[outs[k]]);
                for (ins) |iw| try tmp_ty.append(gpa, fwd.wires.items[iw]);
                const d_outs = try gpa.dupe(Wire, try out.emitMulti(gpa, .{ .map = .{ .body = bwd_id, .len = m.len } }, tmp_in.items, tmp_ty.items));
                defer gpa.free(d_outs);
                for (ins, 0..) |iw, i| try addGrad(&out, gpa, tp, grad, fwd.wires.items, iw, d_outs[i]);
            },
            else => return error.UnsupportedOpInD,
        }
    }

    // 5. Emit Lens outputs: `(Y_0..Y_{k-1}, dX_i for every additive input X_i)`.
    for (fwd.outputs.items) |ow| try out.addOutput(gpa, pmap[ow]);
    for (fwd.inputs.items) |iw| {
        if (!tp.isAdditive(fwd.wires.items[iw])) continue;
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
            .reshape => |rs| {
                pmap[outs[0]] = try out.emit(gpa, .{ .reshape = rs }, &.{pmap[ins[0]]}, fwd.wires.items[outs[0]]);
                tmap[outs[0]] = try out.emit(gpa, .{ .reshape = rs }, &.{tmap[ins[0]]}, fwd.wires.items[outs[0]]);
            },
            .scan => |sc| {
                const sg = &fwd.sub_graphs.items[sc.step];
                const s_ty = fwd.wires.items[ins[0]];
                const ss_ty = try tp.tensor(gpa, s_ty, s_ty);

                var step_jvp = try jvpGraph(gpa, tp, sg);
                defer step_jvp.deinit(gpa);

                // Direct multi-array tangent scan: (pair(h, th), x..., tx...) -> (pair(h', th'), y..., ty...)!
                var step_p = Graph{};
                errdefer step_p.deinit(gpa);
                const st_in = try step_p.addInput(gpa, ss_ty);
                const u_st = try step_p.emitMulti(gpa, .unpack, &.{st_in}, &.{ s_ty, s_ty });
                const p_h = u_st[0];
                const t_h = u_st[1];
                const n_x = ins.len - 1;
                const n_y = outs.len - 1;
                const j_in = try gpa.alloc(Wire, 2 * sg.inputs.items.len);
                defer gpa.free(j_in);
                j_in[0] = p_h;
                for (0..n_x) |i| j_in[1 + i] = try step_p.addInput(gpa, sg.wires.items[sg.inputs.items[1 + i]]);
                j_in[sg.inputs.items.len] = t_h;
                for (0..n_x) |i| j_in[sg.inputs.items.len + 1 + i] = try step_p.addInput(gpa, sg.wires.items[sg.inputs.items[1 + i]]);
                const j_outs = try step_p.inlineGraph(gpa, &step_jvp, j_in);
                defer gpa.free(j_outs);
                // j_outs = (h', y_0.., th', ty_0..)
                const st_next = try step_p.emit(gpa, .pair, &.{ j_outs[0], j_outs[sg.outputs.items.len] }, ss_ty);
                try step_p.addOutput(gpa, st_next);
                for (0..n_y) |j| try step_p.addOutput(gpa, j_outs[1 + j]);
                for (0..n_y) |j| try step_p.addOutput(gpa, j_outs[sg.outputs.items.len + 1 + j]);

                const st0_w = try out.emit(gpa, .pair, &.{ pmap[ins[0]], tmap[ins[0]] }, ss_ty);
                const sp_id = try out.addSubGraph(gpa, step_p);
                var sc_in: std.ArrayList(Wire) = .empty;
                defer sc_in.deinit(gpa);
                var sc_ty: std.ArrayList(TypeId) = .empty;
                defer sc_ty.deinit(gpa);
                try sc_in.append(gpa, st0_w);
                for (ins[1..]) |iw| try sc_in.append(gpa, pmap[iw]);
                for (ins[1..]) |iw| try sc_in.append(gpa, tmap[iw]);
                try sc_ty.append(gpa, ss_ty);
                for (outs[1..]) |ow| try sc_ty.append(gpa, fwd.wires.items[ow]);
                for (outs[1..]) |ow| try sc_ty.append(gpa, fwd.wires.items[ow]);

                const sc_outs = try gpa.dupe(Wire, try out.emitMulti(gpa, .{ .scan = .{ .step = sp_id, .steps = sc.steps, .reverse = sc.reverse } }, sc_in.items, sc_ty.items));
                defer gpa.free(sc_outs);
                const u_fin = try out.emitMulti(gpa, .unpack, &.{sc_outs[0]}, &.{ s_ty, s_ty });
                pmap[outs[0]] = u_fin[0];
                tmap[outs[0]] = u_fin[1];
                for (0..n_y) |j| {
                    pmap[outs[1 + j]] = sc_outs[1 + j];
                    tmap[outs[1 + j]] = sc_outs[1 + n_y + j];
                }
            },
            .index => {
                pmap[outs[0]] = try out.emit(gpa, .index, &.{ pmap[ins[0]], pmap[ins[1]] }, fwd.wires.items[outs[0]]);
                tmap[outs[0]] = try out.emit(gpa, .index, &.{ tmap[ins[0]], pmap[ins[1]] }, fwd.wires.items[outs[0]]);
            },
            .scatter_add => {
                pmap[outs[0]] = try out.emit(gpa, .scatter_add, &.{ pmap[ins[0]], pmap[ins[1]], pmap[ins[2]] }, fwd.wires.items[outs[0]]);
                tmap[outs[0]] = try out.emit(gpa, .scatter_add, &.{ tmap[ins[0]], pmap[ins[1]], tmap[ins[2]] }, fwd.wires.items[outs[0]]);
            },
            .reduce => |r| {
                const m_w = try out.emit(gpa, .{ .reduce = r }, &.{pmap[ins[0]]}, TypePool.REAL);
                pmap[outs[0]] = m_w;
                switch (r.kind) {
                    .add => tmap[outs[0]] = try out.emit(gpa, .{ .reduce = r }, &.{tmap[ins[0]]}, TypePool.REAL),
                    .max => {
                        const one = try out.emit(gpa, .{ .const_real = 1.0 }, &.{}, TypePool.REAL);
                        const mask = try out.emit(gpa, .{ .max_grad = r.len }, &.{ pmap[ins[0]], m_w, one }, fwd.wires.items[ins[0]]);
                        var mul_g = Graph{};
                        errdefer mul_g.deinit(gpa);
                        const ma = try mul_g.addInput(gpa, TypePool.REAL);
                        const mb = try mul_g.addInput(gpa, TypePool.REAL);
                        try mul_g.addOutput(gpa, try mul_g.emit(gpa, .mul, &.{ ma, mb }, TypePool.REAL));
                        const mg_id = try out.addSubGraph(gpa, mul_g);
                        const prod = try out.emit(gpa, .{ .map = .{ .body = mg_id, .len = r.len } }, &.{ mask, tmap[ins[0]] }, fwd.wires.items[ins[0]]);
                        tmap[outs[0]] = try out.emit(gpa, .{ .reduce = .{ .kind = .add, .len = r.len } }, &.{prod}, TypePool.REAL);
                    },
                }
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
            .tril => |tl| {
                pmap[outs[0]] = try out.emit(gpa, .{ .tril = tl }, &.{pmap[ins[0]]}, fwd.wires.items[outs[0]]);
                tmap[outs[0]] = try out.emit(gpa, .{ .tril = tl }, &.{tmap[ins[0]]}, fwd.wires.items[outs[0]]);
            },
            .tri_solve => |ts| {
                const w_ty = fwd.wires.items[outs[0]];
                const l_ty = fwd.wires.items[ins[0]];
                const w_p = try out.emit(gpa, .{ .tri_solve = ts }, &.{ pmap[ins[0]], pmap[ins[1]] }, w_ty);
                pmap[outs[0]] = w_p;
                const tl_m = try out.emit(gpa, .{ .tril = .{ .n = ts.n, .include_diag = false } }, &.{tmap[ins[0]]}, l_ty);
                const prod = try out.emit(gpa, .{ .matmul = .{ .m = ts.n, .n = ts.cols, .k = ts.n, .trans_a = ts.upper, .trans_b = false } }, &.{ tl_m, w_p }, w_ty);
                const nprod = try emitNeg(&out, gpa, tp, w_ty, prod);
                const rhs = try emitAdd(&out, gpa, tp, w_ty, tmap[ins[1]], nprod);
                tmap[outs[0]] = try out.emit(gpa, .{ .tri_solve = ts }, &.{ pmap[ins[0]], rhs }, w_ty);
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
