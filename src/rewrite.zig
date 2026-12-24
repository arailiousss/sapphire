//! Equational Rewriter (`f ⇒ f'`) — Certified 2-Cells Preserving `Eval_CPU(f') == Eval_CPU(f)`.
//!
//! Fixed-point passes over any Sapphire `Graph` (recursing into sub-graphs):
//!   1. Structural β/η-reduction (`unpack(pair(a,b)) ⇒ (a,b)`, `unpack_array(pack_array(e)) ⇒ e`).
//!   2. Constant folding (`add`/`mul`/`rcp`/`rsqrt`/`exp2`/`log2` on literals).
//!   3. Ring identities (`x + 0 ⇒ x`, `x * 1 ⇒ x`, `x * 0 ⇒ 0`, `-(-x) ⇒ x`).
//!   4. Common Subexpression Elimination (CSE) with commutative canonicalization.
//!   5. Dead-Wire Elimination (DCE) preserving all linear (`!isCopyable`) and `extern_op` nodes.

const std = @import("std");
const types = @import("types.zig");
const graph_mod = @import("graph.zig");
const TypeId = types.TypeId;
const TypePool = types.TypePool;
const Graph = graph_mod.Graph;
const Wire = graph_mod.Wire;
const Op = graph_mod.Op;

const CseKey = struct {
    tag: u8,
    a: u64,
    b: u64,
};

/// Runs equational rewrites + dead-wire elimination to fixed point on `src` and all nested sub-graphs.
pub fn optimizeGraph(gpa: std.mem.Allocator, tp: *const TypePool, src: *const Graph) !Graph {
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

    // Metadata indexed by *output* wire id for constant folding, negation tracking, and β-reduction.
    var const_real: std.ArrayList(?f64) = .empty;
    defer const_real.deinit(gpa);
    var neg_of: std.ArrayList(?Wire) = .empty;
    defer neg_of.deinit(gpa);
    var pair_of: std.ArrayList(?[2]Wire) = .empty;
    defer pair_of.deinit(gpa);
    var pack_arr_node: std.ArrayList(?u32) = .empty;
    defer pack_arr_node.deinit(gpa);
    var trans_of: std.ArrayList(?Wire) = .empty;
    defer trans_of.deinit(gpa);
    var box_of: std.ArrayList(?Wire) = .empty;
    defer box_of.deinit(gpa);
    var curry_node: std.ArrayList(?u32) = .empty;
    defer curry_node.deinit(gpa);

    // Reserve metadata slots for graph inputs.
    for (0..out.wires.items.len) |_| {
        try const_real.append(gpa, null);
        try neg_of.append(gpa, null);
        try pair_of.append(gpa, null);
        try pack_arr_node.append(gpa, null);
        try trans_of.append(gpa, null);
        try box_of.append(gpa, null);
        try curry_node.append(gpa, null);
    }

    var cse = std.AutoHashMap(CseKey, Wire).init(gpa);
    defer cse.deinit();

    const syncMeta = struct {
        fn go(
            al: std.mem.Allocator,
            n_wires: usize,
            cr: *std.ArrayList(?f64),
            no: *std.ArrayList(?Wire),
            po: *std.ArrayList(?[2]Wire),
            pa: *std.ArrayList(?u32),
            to: *std.ArrayList(?Wire),
            bo: *std.ArrayList(?Wire),
            cn: *std.ArrayList(?u32),
        ) !void {
            while (cr.items.len < n_wires) {
                try cr.append(al, null);
                try no.append(al, null);
                try po.append(al, null);
                try pa.append(al, null);
                try to.append(al, null);
                try bo.append(al, null);
                try cn.append(al, null);
            }
        }
    }.go;

    const emitConst = struct {
        fn go(
            al: std.mem.Allocator,
            g: *Graph,
            map: *std.AutoHashMap(CseKey, Wire),
            cr: *std.ArrayList(?f64),
            no: *std.ArrayList(?Wire),
            po: *std.ArrayList(?[2]Wire),
            pa: *std.ArrayList(?u32),
            to: *std.ArrayList(?Wire),
            bo: *std.ArrayList(?Wire),
            cn: *std.ArrayList(?u32),
            val: f64,
        ) !Wire {
            const norm_val: f64 = if (val == 0.0) 0.0 else val; // unify -0.0 and +0.0
            const key = CseKey{ .tag = 1, .a = @bitCast(norm_val), .b = 0 };
            if (map.get(key)) |existing| return existing;
            const w = try g.emit(al, .{ .const_real = norm_val }, &.{}, TypePool.REAL);
            try syncMeta(al, g.wires.items.len, cr, no, po, pa, to, bo, cn);
            cr.items[w] = norm_val;
            try map.put(key, w);
            return w;
        }
    }.go;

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
                wmap[orig_outs[0]] = try emitConst(gpa, &out, &cse, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node, c);
                continue;
            },
            .add => {
                const a = ins[0];
                const b = ins[1];
                const ca = const_real.items[a];
                const cb = const_real.items[b];
                if (ca != null and cb != null) {
                    wmap[orig_outs[0]] = try emitConst(gpa, &out, &cse, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node, ca.? + cb.?);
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
                if (cse.get(key)) |ew| {
                    wmap[orig_outs[0]] = ew;
                    continue;
                }
                const w = try out.emit(gpa, .add, &.{ lo, hi }, TypePool.REAL);
                try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                try cse.put(key, w);
                wmap[orig_outs[0]] = w;
                continue;
            },
            .mul => {
                const a = ins[0];
                const b = ins[1];
                const ca = const_real.items[a];
                const cb = const_real.items[b];
                if (ca != null and cb != null) {
                    wmap[orig_outs[0]] = try emitConst(gpa, &out, &cse, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node, ca.? * cb.?);
                    continue;
                }
                if ((ca != null and ca.? == 0.0) or (cb != null and cb.? == 0.0)) {
                    wmap[orig_outs[0]] = try emitConst(gpa, &out, &cse, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node, 0.0);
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
                // Double negation collapse: (-1) * ((-1) * x) ⇒ x
                if (ca != null and ca.? == -1.0) {
                    if (neg_of.items[b]) |x| {
                        wmap[orig_outs[0]] = x;
                        continue;
                    }
                }
                if (cb != null and cb.? == -1.0) {
                    if (neg_of.items[a]) |x| {
                        wmap[orig_outs[0]] = x;
                        continue;
                    }
                }
                const lo = @min(a, b);
                const hi = @max(a, b);
                const key = CseKey{ .tag = 3, .a = lo, .b = hi };
                if (cse.get(key)) |ew| {
                    wmap[orig_outs[0]] = ew;
                    continue;
                }
                const w = try out.emit(gpa, .mul, &.{ lo, hi }, TypePool.REAL);
                try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                if (ca != null and ca.? == -1.0) neg_of.items[w] = b else if (cb != null and cb.? == -1.0) neg_of.items[w] = a;
                try cse.put(key, w);
                wmap[orig_outs[0]] = w;
                continue;
            },
            .rcp => {
                const a = ins[0];
                if (const_real.items[a]) |ca| {
                    wmap[orig_outs[0]] = try emitConst(gpa, &out, &cse, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node, 1.0 / ca);
                    continue;
                }
                const key = CseKey{ .tag = 4, .a = a, .b = 0 };
                if (cse.get(key)) |ew| {
                    wmap[orig_outs[0]] = ew;
                    continue;
                }
                const w = try out.emit(gpa, .rcp, &.{a}, TypePool.REAL);
                try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                try cse.put(key, w);
                wmap[orig_outs[0]] = w;
                continue;
            },
            .rsqrt => {
                const a = ins[0];
                if (const_real.items[a]) |ca| {
                    wmap[orig_outs[0]] = try emitConst(gpa, &out, &cse, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node, 1.0 / @sqrt(ca));
                    continue;
                }
                const key = CseKey{ .tag = 5, .a = a, .b = 0 };
                if (cse.get(key)) |ew| {
                    wmap[orig_outs[0]] = ew;
                    continue;
                }
                const w = try out.emit(gpa, .rsqrt, &.{a}, TypePool.REAL);
                try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                try cse.put(key, w);
                wmap[orig_outs[0]] = w;
                continue;
            },
            .exp2 => {
                const a = ins[0];
                if (const_real.items[a]) |ca| {
                    wmap[orig_outs[0]] = try emitConst(gpa, &out, &cse, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node, @exp2(ca));
                    continue;
                }
                const key = CseKey{ .tag = 6, .a = a, .b = 0 };
                if (cse.get(key)) |ew| {
                    wmap[orig_outs[0]] = ew;
                    continue;
                }
                const w = try out.emit(gpa, .exp2, &.{a}, TypePool.REAL);
                try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                try cse.put(key, w);
                wmap[orig_outs[0]] = w;
                continue;
            },
            .log2 => {
                const a = ins[0];
                if (const_real.items[a]) |ca| {
                    wmap[orig_outs[0]] = try emitConst(gpa, &out, &cse, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node, @log2(ca));
                    continue;
                }
                const key = CseKey{ .tag = 7, .a = a, .b = 0 };
                if (cse.get(key)) |ew| {
                    wmap[orig_outs[0]] = ew;
                    continue;
                }
                const w = try out.emit(gpa, .log2, &.{a}, TypePool.REAL);
                try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                try cse.put(key, w);
                wmap[orig_outs[0]] = w;
                continue;
            },
            .pair => {
                const w = try out.emit(gpa, .pair, ins, tmp_ty.items[0]);
                try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                if (tp.isCopyable(tmp_ty.items[0])) pair_of.items[w] = .{ ins[0], ins[1] };
                wmap[orig_outs[0]] = w;
                continue;
            },
            .unpack => {
                if (pair_of.items[ins[0]]) |ab| {
                    wmap[orig_outs[0]] = ab[0];
                    wmap[orig_outs[1]] = ab[1];
                    continue;
                }
            },
            .fst => {
                if (pair_of.items[ins[0]]) |ab| {
                    wmap[orig_outs[0]] = ab[0];
                    continue;
                }
            },
            .snd => {
                if (pair_of.items[ins[0]]) |ab| {
                    wmap[orig_outs[0]] = ab[1];
                    continue;
                }
            },
            .pack_array => {
                const node_idx: u32 = @intCast(out.nodes.items.len);
                const w = try out.emit(gpa, n.op, ins, tmp_ty.items[0]);
                try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                if (tp.isCopyable(tmp_ty.items[0])) pack_arr_node.items[w] = node_idx;
                wmap[orig_outs[0]] = w;
                continue;
            },
            .unpack_array => |len| {
                if (pack_arr_node.items[ins[0]]) |pni| {
                    const pins = out.nodeInputs(out.nodes.items[pni]);
                    if (pins.len == len) {
                        for (0..len) |k| wmap[orig_outs[k]] = pins[k];
                        continue;
                    }
                }
            },
            .reduce_add => |len| {
                const key = CseKey{ .tag = 8, .a = ins[0], .b = len };
                if (cse.get(key)) |ew| {
                    wmap[orig_outs[0]] = ew;
                    continue;
                }
                const w = try out.emit(gpa, .{ .reduce_add = len }, ins, TypePool.REAL);
                try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                try cse.put(key, w);
                wmap[orig_outs[0]] = w;
                continue;
            },
            .broadcast => |len| {
                const key = CseKey{ .tag = 9, .a = ins[0], .b = len };
                if (cse.get(key)) |ew| {
                    wmap[orig_outs[0]] = ew;
                    continue;
                }
                const w = try out.emit(gpa, .{ .broadcast = len }, ins, tmp_ty.items[0]);
                try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                try cse.put(key, w);
                wmap[orig_outs[0]] = w;
                continue;
            },
            .transpose => |tr| {
                // Involution collapse: transpose(transpose(X)) ⇒ X
                if (trans_of.items[ins[0]]) |orig_x| {
                    wmap[orig_outs[0]] = orig_x;
                    continue;
                }
                const w = try out.emit(gpa, .{ .transpose = tr }, ins, tmp_ty.items[0]);
                try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                trans_of.items[w] = ins[0];
                wmap[orig_outs[0]] = w;
                continue;
            },
            .matmul => |mm| {
                // Fuse transpose(A) / transpose(B) directly into matmul trans_a / trans_b flags!
                var a_w = ins[0];
                var b_w = ins[1];
                var ta = mm.trans_a;
                var tb = mm.trans_b;
                if (trans_of.items[a_w]) |oa| {
                    a_w = oa;
                    ta = !ta;
                }
                if (trans_of.items[b_w]) |ob| {
                    b_w = ob;
                    tb = !tb;
                }
                const w = try out.emit(gpa, .{ .matmul = .{ .m = mm.m, .n = mm.n, .k = mm.k, .trans_a = ta, .trans_b = tb } }, &.{ a_w, b_w }, tmp_ty.items[0]);
                try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                wmap[orig_outs[0]] = w;
                continue;
            },
            .curry => |c| {
                const node_idx: u32 = @intCast(out.nodes.items.len);
                const w = try out.emit(gpa, .{ .curry = c }, ins, tmp_ty.items[0]);
                try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                curry_node.items[w] = node_idx;
                wmap[orig_outs[0]] = w;
                continue;
            },
            .box => {
                const w = try out.emit(gpa, .box, ins, tmp_ty.items[0]);
                try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                box_of.items[w] = ins[0];
                wmap[orig_outs[0]] = w;
                continue;
            },
            .unbox => {
                // Benton `!` β-reduction: unbox(box(x)) ⇒ x (propagate curry metadata for higher-order β!).
                if (box_of.items[ins[0]]) |inner| {
                    if (curry_node.items[inner]) |cni| {
                        const w = try out.emit(gpa, .unbox, ins, tmp_ty.items[0]);
                        try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                        curry_node.items[w] = cni;
                        wmap[orig_outs[0]] = w;
                        continue;
                    } else if (tp.isCopyable(out.wires.items[inner])) {
                        wmap[orig_outs[0]] = inner;
                        continue;
                    }
                }
            },
            .apply => {
                // Closed-monoidal β-reduction: apply(curry(body, env), arg) ⇒ inline(body, [arg, env...])!
                if (curry_node.items[ins[0]]) |cni| {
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
                        try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
                        wmap[orig_outs[0]] = inlined[0];
                        continue;
                    }
                }
            },
            else => {},
        }

        const new_outs = try out.emitMulti(gpa, n.op, ins, tmp_ty.items);
        try syncMeta(gpa, out.wires.items.len, &const_real, &neg_of, &pair_of, &pack_arr_node, &trans_of, &box_of, &curry_node);
        for (orig_outs, 0..) |ow, i| wmap[ow] = new_outs[i];
    }

    for (src.outputs.items) |ow| try out.addOutput(gpa, wmap[ow]);
    return out;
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
        var keep = (n.op == .extern_op or n.op == .free_buf);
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
