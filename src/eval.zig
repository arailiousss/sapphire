//! Exact CPU Reference Functor (`Eval_CPU`) for Sapphire Circuit Graphs.
//!
//! Defines the ground-truth mathematical semantics of every atomic chip,
//! `⊕` branch, `Tr_⊕` Elgot loop, and `Tr_⊗` counted `Scan`.
//! Every future pass (`Diff`, `Rewrite`, `Lower_PTX`) is verified against this oracle.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("types.zig");
const graph_mod = @import("graph.zig");
const CapKind = types.CapKind;
const Graph = graph_mod.Graph;

pub const ValId = u32;

pub const Value = union(enum) {
    unit,
    real: f64,
    bits: u64,
    cap: CapKind,
    pair: [2]ValId,
    sum: struct { is_right: bool, payload: ValId },
    array: []ValId,
    closure: struct { graph: *const Graph, env: []ValId },
    boxed: ValId,
    buf: []u64,
    file: i32,
};

pub const EvalError = error{
    IndexOutOfBounds,
    DivideByZero,
    RuntimeTypeError,
    OutOfMemory,
};

pub const Store = struct {
    vals: std.ArrayList(Value) = .empty,

    pub fn deinit(self: *Store, gpa: std.mem.Allocator) void {
        for (self.vals.items) |v| {
            switch (v) {
                .array => |a| gpa.free(a),
                .closure => |c| gpa.free(c.env),
                .buf => |b| if (b.len > 0) gpa.free(b),
                .file => |fd| if (builtin.os.tag == .linux and fd >= 0) {
                    _ = std.os.linux.close(fd);
                },
                else => {},
            }
        }
        self.vals.deinit(gpa);
    }

    pub fn put(self: *Store, gpa: std.mem.Allocator, v: Value) !ValId {
        const id: ValId = @intCast(self.vals.items.len);
        try self.vals.append(gpa, v);
        return id;
    }

    pub fn get(self: *const Store, id: ValId) Value {
        return self.vals.items[id];
    }

    pub fn putRealArray(self: *Store, gpa: std.mem.Allocator, xs: []const f64) !ValId {
        const elems = try gpa.alloc(ValId, xs.len);
        errdefer gpa.free(elems);
        for (xs, 0..) |x, i| elems[i] = try self.put(gpa, .{ .real = x });
        return self.put(gpa, .{ .array = elems });
    }

    pub fn readRealArray(self: *const Store, id: ValId, out: []f64) EvalError!void {
        const v = self.get(id);
        if (v != .array or v.array.len != out.len) return error.RuntimeTypeError;
        for (v.array, 0..) |eid, i| {
            const ev = self.get(eid);
            if (ev != .real) return error.RuntimeTypeError;
            out[i] = ev.real;
        }
    }
};

pub fn evalGraph(
    gpa: std.mem.Allocator,
    store: *Store,
    g: *const Graph,
    in_vals: []const ValId,
) EvalError![]ValId {
    return evalModuleGraph(gpa, store, null, g, in_vals);
}

pub fn evalModuleGraph(
    gpa: std.mem.Allocator,
    store: *Store,
    fns: ?[]const Graph,
    g: *const Graph,
    in_vals: []const ValId,
) EvalError![]ValId {
    if (in_vals.len != g.inputs.items.len) return error.RuntimeTypeError;

    const wvals = try gpa.alloc(ValId, g.wires.items.len);
    defer gpa.free(wvals);

    for (g.inputs.items, 0..) |w, i| wvals[w] = in_vals[i];

    for (g.nodes.items) |n| {
        const ins = g.nodeInputs(n);
        const outs = g.nodeOutputs(n);
        switch (n.op) {
            .const_unit => wvals[outs[0]] = try store.put(gpa, .unit),
            .const_real => |c| wvals[outs[0]] = try store.put(gpa, .{ .real = c }),
            .const_bits => |c| wvals[outs[0]] = try store.put(gpa, .{ .bits = c }),
            .cast_bits_to_real => wvals[outs[0]] = try store.put(gpa, .{ .real = @floatFromInt(store.get(wvals[ins[0]]).bits) }),
            .cast_real_to_bits => wvals[outs[0]] = try store.put(gpa, .{ .bits = @intFromFloat(store.get(wvals[ins[0]]).real) }),
            .add => wvals[outs[0]] = try store.put(gpa, .{ .real = store.get(wvals[ins[0]]).real + store.get(wvals[ins[1]]).real }),
            .mul => wvals[outs[0]] = try store.put(gpa, .{ .real = store.get(wvals[ins[0]]).real * store.get(wvals[ins[1]]).real }),
            .rcp => wvals[outs[0]] = try store.put(gpa, .{ .real = 1.0 / store.get(wvals[ins[0]]).real }),
            .rsqrt => wvals[outs[0]] = try store.put(gpa, .{ .real = 1.0 / @sqrt(store.get(wvals[ins[0]]).real) }),
            .exp2 => wvals[outs[0]] = try store.put(gpa, .{ .real = @exp2(store.get(wvals[ins[0]]).real) }),
            .log2 => wvals[outs[0]] = try store.put(gpa, .{ .real = @log2(store.get(wvals[ins[0]]).real) }),
            .iadd => wvals[outs[0]] = try store.put(gpa, .{ .bits = store.get(wvals[ins[0]]).bits +% store.get(wvals[ins[1]]).bits }),
            .isub => wvals[outs[0]] = try store.put(gpa, .{ .bits = store.get(wvals[ins[0]]).bits -% store.get(wvals[ins[1]]).bits }),
            .imul => wvals[outs[0]] = try store.put(gpa, .{ .bits = store.get(wvals[ins[0]]).bits *% store.get(wvals[ins[1]]).bits }),
            .idiv => {
                const d = store.get(wvals[ins[1]]).bits;
                if (d == 0) return error.DivideByZero;
                wvals[outs[0]] = try store.put(gpa, .{ .bits = store.get(wvals[ins[0]]).bits / d });
            },
            .nand => wvals[outs[0]] = try store.put(gpa, .{ .bits = ~(store.get(wvals[ins[0]]).bits & store.get(wvals[ins[1]]).bits) }),
            .shl => {
                const sh: u6 = @truncate(store.get(wvals[ins[1]]).bits);
                wvals[outs[0]] = try store.put(gpa, .{ .bits = store.get(wvals[ins[0]]).bits << sh });
            },
            .shr => {
                const sh: u6 = @truncate(store.get(wvals[ins[1]]).bits);
                wvals[outs[0]] = try store.put(gpa, .{ .bits = store.get(wvals[ins[0]]).bits >> sh });
            },
            .lt_real => {
                // Convention: `true` = left (inl unit), `false` = right (inr unit) in Bool = 1 ⊕ 1.
                const is_lt = store.get(wvals[ins[0]]).real < store.get(wvals[ins[1]]).real;
                const u = try store.put(gpa, .unit);
                wvals[outs[0]] = try store.put(gpa, .{ .sum = .{ .is_right = !is_lt, .payload = u } });
            },
            .lt_bits => {
                const is_lt = store.get(wvals[ins[0]]).bits < store.get(wvals[ins[1]]).bits;
                const u = try store.put(gpa, .unit);
                wvals[outs[0]] = try store.put(gpa, .{ .sum = .{ .is_right = !is_lt, .payload = u } });
            },
            .eq_bits => {
                const is_eq = store.get(wvals[ins[0]]).bits == store.get(wvals[ins[1]]).bits;
                const u = try store.put(gpa, .unit);
                wvals[outs[0]] = try store.put(gpa, .{ .sum = .{ .is_right = !is_eq, .payload = u } });
            },
            .pair => wvals[outs[0]] = try store.put(gpa, .{ .pair = .{ wvals[ins[0]], wvals[ins[1]] } }),
            .unpack => {
                const p = store.get(wvals[ins[0]]).pair;
                wvals[outs[0]] = p[0];
                wvals[outs[1]] = p[1];
            },
            .fst => wvals[outs[0]] = store.get(wvals[ins[0]]).pair[0],
            .snd => wvals[outs[0]] = store.get(wvals[ins[0]]).pair[1],
            .inl => wvals[outs[0]] = try store.put(gpa, .{ .sum = .{ .is_right = false, .payload = wvals[ins[0]] } }),
            .inr => wvals[outs[0]] = try store.put(gpa, .{ .sum = .{ .is_right = true, .payload = wvals[ins[0]] } }),
            .pack_array => |len| {
                const elems = try gpa.alloc(ValId, len);
                for (0..len) |i| elems[i] = wvals[ins[i]];
                wvals[outs[0]] = try store.put(gpa, .{ .array = elems });
            },
            .unpack_array => |len| {
                const elems = store.get(wvals[ins[0]]).array;
                if (elems.len != len) return error.RuntimeTypeError;
                for (0..len) |i| wvals[outs[i]] = elems[i];
            },
            .reshape => |rs| {
                var flat: std.ArrayList(ValId) = .empty;
                defer flat.deinit(gpa);
                try flattenVal(gpa, store, wvals[ins[0]], &flat);
                if (rs.inner <= 1) {
                    wvals[outs[0]] = try store.put(gpa, .{ .array = try flat.toOwnedSlice(gpa) });
                } else {
                    const out_rows = try gpa.alloc(ValId, rs.outer);
                    errdefer gpa.free(out_rows);
                    for (0..rs.outer) |r| {
                        const row = try gpa.dupe(ValId, flat.items[r * rs.inner .. (r + 1) * rs.inner]);
                        out_rows[r] = try store.put(gpa, .{ .array = row });
                    }
                    wvals[outs[0]] = try store.put(gpa, .{ .array = out_rows });
                }
            },
            .index => {
                const elems = store.get(wvals[ins[0]]).array;
                const idx = store.get(wvals[ins[1]]).bits;
                if (idx >= elems.len) return error.IndexOutOfBounds;
                wvals[outs[0]] = elems[@intCast(idx)];
            },
            .set => {
                const old = store.get(wvals[ins[0]]).array;
                const idx = store.get(wvals[ins[1]]).bits;
                if (idx >= old.len) return error.IndexOutOfBounds;
                const next = try gpa.dupe(ValId, old);
                next[@intCast(idx)] = wvals[ins[2]];
                wvals[outs[0]] = try store.put(gpa, .{ .array = next });
            },
            .scatter_add => {
                const old = store.get(wvals[ins[0]]).array;
                const idx = store.get(wvals[ins[1]]).bits;
                if (idx >= old.len) return error.IndexOutOfBounds;
                const next = try gpa.dupe(ValId, old);
                next[@intCast(idx)] = try addValues(gpa, store, old[@intCast(idx)], wvals[ins[2]]);
                wvals[outs[0]] = try store.put(gpa, .{ .array = next });
            },
            .branch => |br| {
                const sv = store.get(wvals[ins[0]]).sum;
                const sub_in = try gpa.alloc(ValId, ins.len);
                defer gpa.free(sub_in);
                sub_in[0] = sv.payload;
                for (ins[1..], 1..) |ew, k| sub_in[k] = wvals[ew];
                const sg = if (sv.is_right) &g.sub_graphs.items[br.right] else &g.sub_graphs.items[br.left];
                const sub_out = try evalModuleGraph(gpa, store, fns, sg, sub_in);
                defer gpa.free(sub_out);
                for (outs, 0..) |ow, k| wvals[ow] = sub_out[k];
            },
            .loop_sum => |lp| {
                const sg = &g.sub_graphs.items[lp.step];
                var state_v = wvals[ins[0]];
                while (true) {
                    const step_out = try evalModuleGraph(gpa, store, fns, sg, &.{state_v});
                    defer gpa.free(step_out);
                    const sv = store.get(step_out[0]).sum;
                    if (!sv.is_right) {
                        wvals[outs[0]] = sv.payload;
                        break;
                    }
                    state_v = sv.payload;
                }
            },
            .scan => |sc| {
                const sg = &g.sub_graphs.items[sc.step];
                var state_v = wvals[ins[0]];
                const n_in_arr = ins.len - 1;
                const n_out_arr = outs.len - 1;
                const in_arrs = try gpa.alloc([]const ValId, n_in_arr);
                defer gpa.free(in_arrs);
                for (0..n_in_arr) |i| {
                    in_arrs[i] = store.get(wvals[ins[1 + i]]).array;
                    if (in_arrs[i].len != sc.steps) return error.RuntimeTypeError;
                }
                const out_arrs = try gpa.alloc([]ValId, n_out_arr);
                defer gpa.free(out_arrs);
                for (0..n_out_arr) |j| out_arrs[j] = try gpa.alloc(ValId, sc.steps);
                const step_in = try gpa.alloc(ValId, ins.len);
                defer gpa.free(step_in);
                for (0..sc.steps) |k| {
                    const t = if (sc.reverse) sc.steps - 1 - k else k;
                    step_in[0] = state_v;
                    for (0..n_in_arr) |i| step_in[1 + i] = in_arrs[i][t];
                    const step_out = try evalModuleGraph(gpa, store, fns, sg, step_in);
                    defer gpa.free(step_out);
                    state_v = step_out[0];
                    for (0..n_out_arr) |j| out_arrs[j][t] = step_out[1 + j];
                }
                wvals[outs[0]] = state_v;
                for (0..n_out_arr) |j| wvals[outs[1 + j]] = try store.put(gpa, .{ .array = out_arrs[j] });
            },
            .map => |m| {
                const bg = &g.sub_graphs.items[m.body];
                const out_arrs = try gpa.alloc([]ValId, outs.len);
                defer gpa.free(out_arrs);
                for (0..outs.len) |j| out_arrs[j] = try gpa.alloc(ValId, m.len);
                const step_in = try gpa.alloc(ValId, ins.len);
                defer gpa.free(step_in);
                for (0..m.len) |k| {
                    for (ins, 0..) |iw, i| step_in[i] = store.get(wvals[iw]).array[k];
                    const so = try evalModuleGraph(gpa, store, fns, bg, step_in);
                    defer gpa.free(so);
                    for (0..outs.len) |j| out_arrs[j][k] = so[j];
                }
                for (outs, 0..) |ow, j| wvals[ow] = try store.put(gpa, .{ .array = out_arrs[j] });
            },
            .reduce => |r| {
                const elems = store.get(wvals[ins[0]]).array;
                if (elems.len != r.len) return error.RuntimeTypeError;
                var acc: f64 = switch (r.kind) {
                    .add => 0.0,
                    .max => store.get(elems[0]).real,
                };
                switch (r.kind) {
                    .add => for (elems) |eid| {
                        acc += store.get(eid).real;
                    },
                    .max => for (elems[1..]) |eid| {
                        acc = @max(acc, store.get(eid).real);
                    },
                }
                wvals[outs[0]] = try store.put(gpa, .{ .real = acc });
            },
            .max_grad => |len| {
                const elems = store.get(wvals[ins[0]]).array;
                if (elems.len != len) return error.RuntimeTypeError;
                const m_val = store.get(wvals[ins[1]]).real;
                const dz_val = store.get(wvals[ins[2]]).real;
                const res_arr = try gpa.alloc(ValId, len);
                var matched = false;
                for (elems, 0..) |eid, k| {
                    if (!matched and store.get(eid).real == m_val) {
                        matched = true;
                        res_arr[k] = try store.put(gpa, .{ .real = dz_val });
                    } else {
                        res_arr[k] = try store.put(gpa, .{ .real = 0.0 });
                    }
                }
                wvals[outs[0]] = try store.put(gpa, .{ .array = res_arr });
            },
            .broadcast => |len| {
                const v = wvals[ins[0]];
                const elems = try gpa.alloc(ValId, len);
                @memset(elems, v);
                wvals[outs[0]] = try store.put(gpa, .{ .array = elems });
            },
            .transpose => |tr| {
                const rows = store.get(wvals[ins[0]]).array;
                if (rows.len != tr.rows) return error.RuntimeTypeError;
                const out_rows = try gpa.alloc(ValId, tr.cols);
                errdefer gpa.free(out_rows);
                for (0..tr.cols) |c| {
                    const col_elems = try gpa.alloc(ValId, tr.rows);
                    for (0..tr.rows) |r| col_elems[r] = store.get(rows[r]).array[c];
                    out_rows[c] = try store.put(gpa, .{ .array = col_elems });
                }
                wvals[outs[0]] = try store.put(gpa, .{ .array = out_rows });
            },
            .matmul => |mm| {
                const a_rows = store.get(wvals[ins[0]]).array;
                const b_rows = store.get(wvals[ins[1]]).array;
                const out_rows = try gpa.alloc(ValId, mm.m);
                errdefer gpa.free(out_rows);
                for (0..mm.m) |i| {
                    const row_elems = try gpa.alloc(ValId, mm.n);
                    for (0..mm.n) |j| {
                        var acc: f64 = 0.0;
                        for (0..mm.k) |p| {
                            const av = if (mm.trans_a) store.get(store.get(a_rows[p]).array[i]).real else store.get(store.get(a_rows[i]).array[p]).real;
                            const bv = if (mm.trans_b) store.get(store.get(b_rows[j]).array[p]).real else store.get(store.get(b_rows[p]).array[j]).real;
                            acc += av * bv;
                        }
                        row_elems[j] = try store.put(gpa, .{ .real = acc });
                    }
                    out_rows[i] = try store.put(gpa, .{ .array = row_elems });
                }
                wvals[outs[0]] = try store.put(gpa, .{ .array = out_rows });
            },
            .tril => |tl| {
                const rows = store.get(wvals[ins[0]]).array;
                const out_rows = try gpa.alloc(ValId, tl.n);
                errdefer gpa.free(out_rows);
                for (0..tl.n) |i| {
                    const src_r = store.get(rows[i]).array;
                    const dst_r = try gpa.alloc(ValId, tl.n);
                    for (0..tl.n) |j| {
                        const keep = if (tl.include_diag) j <= i else j < i;
                        dst_r[j] = if (keep) src_r[j] else try store.put(gpa, .{ .real = 0.0 });
                    }
                    out_rows[i] = try store.put(gpa, .{ .array = dst_r });
                }
                wvals[outs[0]] = try store.put(gpa, .{ .array = out_rows });
            },
            .tri_solve => |ts| {
                const l_rows = store.get(wvals[ins[0]]).array;
                const r_rows = store.get(wvals[ins[1]]).array;
                const w_mat = try gpa.alloc(f64, @as(usize, ts.n) * ts.cols);
                defer gpa.free(w_mat);
                for (0..ts.n) |i| {
                    const rr = store.get(r_rows[i]).array;
                    for (0..ts.cols) |c| w_mat[i * ts.cols + c] = store.get(rr[c]).real;
                }
                if (!ts.upper) {
                    for (0..ts.n) |i| {
                        const lr = store.get(l_rows[i]).array;
                        for (0..i) |j| {
                            const lij = store.get(lr[j]).real;
                            for (0..ts.cols) |c| w_mat[i * ts.cols + c] -= lij * w_mat[j * ts.cols + c];
                        }
                    }
                } else {
                    var i: usize = ts.n;
                    while (i > 0) {
                        i -= 1;
                        for (i + 1..ts.n) |j| {
                            const lji = store.get(store.get(l_rows[j]).array[i]).real;
                            for (0..ts.cols) |c| w_mat[i * ts.cols + c] -= lji * w_mat[j * ts.cols + c];
                        }
                    }
                }
                const out_rows = try gpa.alloc(ValId, ts.n);
                errdefer gpa.free(out_rows);
                for (0..ts.n) |i| {
                    const row_elems = try gpa.alloc(ValId, ts.cols);
                    for (0..ts.cols) |c| row_elems[c] = try store.put(gpa, .{ .real = w_mat[i * ts.cols + c] });
                    out_rows[i] = try store.put(gpa, .{ .array = row_elems });
                }
                wvals[outs[0]] = try store.put(gpa, .{ .array = out_rows });
            },
            .curry => |c| {
                const env_vals = try gpa.alloc(ValId, ins.len);
                for (ins, 0..) |iw, i| env_vals[i] = wvals[iw];
                wvals[outs[0]] = try store.put(gpa, .{ .closure = .{ .graph = &g.sub_graphs.items[c.body], .env = env_vals } });
            },
            .apply => {
                const cl = store.get(wvals[ins[0]]).closure;
                const call_in = try gpa.alloc(ValId, cl.env.len + 1);
                defer gpa.free(call_in);
                call_in[0] = wvals[ins[1]];
                @memcpy(call_in[1..], cl.env);
                const co = try evalModuleGraph(gpa, store, fns, cl.graph, call_in);
                defer gpa.free(co);
                wvals[outs[0]] = co[0];
            },
            .box => wvals[outs[0]] = try store.put(gpa, .{ .boxed = wvals[ins[0]] }),
            .unbox => wvals[outs[0]] = store.get(wvals[ins[0]]).boxed,
            .alloc_buf => {
                const len: usize = @intCast(store.get(wvals[ins[0]]).bits);
                const mem = try gpa.alloc(u64, len);
                @memset(mem, 0);
                wvals[outs[0]] = try store.put(gpa, .{ .buf = mem });
            },
            .load_buf => |is_byte| {
                const bid = wvals[ins[0]];
                const b = store.get(bid).buf;
                const idx: usize = @intCast(store.get(wvals[ins[1]]).bits);
                wvals[outs[0]] = bid;
                if (is_byte) {
                    const bytes = std.mem.sliceAsBytes(b);
                    if (idx >= bytes.len) return error.IndexOutOfBounds;
                    wvals[outs[1]] = try store.put(gpa, .{ .bits = bytes[idx] });
                } else {
                    if (idx >= b.len) return error.IndexOutOfBounds;
                    wvals[outs[1]] = try store.put(gpa, .{ .bits = b[idx] });
                }
            },
            .store_buf => |is_byte| {
                const bid = wvals[ins[0]];
                const b = store.get(bid).buf;
                const idx: usize = @intCast(store.get(wvals[ins[1]]).bits);
                const val = store.get(wvals[ins[2]]).bits;
                if (is_byte) {
                    const bytes = std.mem.sliceAsBytes(b);
                    if (idx >= bytes.len) return error.IndexOutOfBounds;
                    bytes[idx] = @truncate(val);
                } else {
                    if (idx >= b.len) return error.IndexOutOfBounds;
                    b[idx] = val;
                }
                wvals[outs[0]] = bid;
            },
            .free_buf => {
                const bid = wvals[ins[0]];
                const b = store.vals.items[bid].buf;
                if (b.len > 0) gpa.free(b);
                store.vals.items[bid].buf = &.{};
                wvals[outs[0]] = try store.put(gpa, .unit);
            },
            .open_file => {
                const bid = wvals[ins[0]];
                const b = store.get(bid).buf;
                const flags: u32 = @truncate(store.get(wvals[ins[1]]).bits);
                const fd: i32 = if (builtin.os.tag == .linux) blk: {
                    const rc = std.os.linux.openat(std.os.linux.AT.FDCWD, @ptrCast(b.ptr), @bitCast(flags), 0o755);
                    break :blk @bitCast(@as(u32, @truncate(rc)));
                } else -1;
                wvals[outs[0]] = bid;
                wvals[outs[1]] = try store.put(gpa, .{ .file = fd });
            },
            .read_file => {
                const fid = wvals[ins[0]];
                const bid = wvals[ins[1]];
                const fd = store.get(fid).file;
                const b = store.get(bid).buf;
                const nbytes: usize = @intCast(store.get(wvals[ins[2]]).bits);
                const bytes = std.mem.sliceAsBytes(b);
                if (nbytes > bytes.len) return error.IndexOutOfBounds;
                const nread: u64 = if (builtin.os.tag == .linux and fd >= 0) blk: {
                    const rc = std.os.linux.read(fd, bytes.ptr, nbytes);
                    break :blk if (rc > std.math.maxInt(usize) - 4096) 0 else rc;
                } else 0;
                wvals[outs[0]] = fid;
                wvals[outs[1]] = bid;
                wvals[outs[2]] = try store.put(gpa, .{ .bits = nread });
            },
            .write_file => {
                const fid = wvals[ins[0]];
                const bid = wvals[ins[1]];
                const fd = store.get(fid).file;
                const b = store.get(bid).buf;
                const nbytes: usize = @intCast(store.get(wvals[ins[2]]).bits);
                const bytes = std.mem.sliceAsBytes(b);
                if (nbytes > bytes.len) return error.IndexOutOfBounds;
                const nw: u64 = if (builtin.os.tag == .linux and fd >= 0) blk: {
                    const rc = std.os.linux.write(fd, bytes.ptr, nbytes);
                    break :blk if (rc > std.math.maxInt(usize) - 4096) 0 else rc;
                } else 0;
                wvals[outs[0]] = fid;
                wvals[outs[1]] = bid;
                wvals[outs[2]] = try store.put(gpa, .{ .bits = nw });
            },
            .write_stdout => {
                const bid = wvals[ins[0]];
                const b = store.get(bid).buf;
                const nbytes: usize = @intCast(store.get(wvals[ins[1]]).bits);
                const bytes = std.mem.sliceAsBytes(b);
                if (nbytes > bytes.len) return error.IndexOutOfBounds;
                const nw: u64 = if (builtin.os.tag == .linux) blk: {
                    const rc = std.os.linux.write(1, bytes.ptr, nbytes);
                    break :blk if (rc > std.math.maxInt(usize) - 4096) 0 else rc;
                } else 0;
                wvals[outs[0]] = bid;
                wvals[outs[1]] = try store.put(gpa, .{ .bits = nw });
            },
            .close_file => {
                const fid = wvals[ins[0]];
                const fd = store.vals.items[fid].file;
                if (builtin.os.tag == .linux and fd >= 0) _ = std.os.linux.close(fd);
                store.vals.items[fid].file = -1;
                wvals[outs[0]] = try store.put(gpa, .unit);
            },
            .call => |fn_idx| {
                const mod_fns = fns orelse return error.RuntimeTypeError;
                if (fn_idx >= mod_fns.len) return error.RuntimeTypeError;
                const call_in = try gpa.alloc(ValId, ins.len);
                defer gpa.free(call_in);
                for (ins, 0..) |iw, i| call_in[i] = wvals[iw];
                const co = try evalModuleGraph(gpa, store, mod_fns, &mod_fns[fn_idx], call_in);
                defer gpa.free(co);
                for (outs, 0..) |ow, j| wvals[ow] = co[j];
            },
        }
    }

    const res = try gpa.alloc(ValId, g.outputs.items.len);
    for (g.outputs.items, 0..) |ow, i| res[i] = wvals[ow];
    return res;
}

fn flattenVal(gpa: std.mem.Allocator, store: *const Store, v: ValId, out: *std.ArrayList(ValId)) EvalError!void {
    switch (store.get(v)) {
        .array => |arr| for (arr) |eid| try flattenVal(gpa, store, eid, out),
        else => try out.append(gpa, v),
    }
}

fn addValues(gpa: std.mem.Allocator, store: *Store, a: ValId, b: ValId) EvalError!ValId {
    return switch (store.get(a)) {
        .unit => a,
        .real => |ra| store.put(gpa, .{ .real = ra + store.get(b).real }),
        .pair => |pa| blk: {
            const pb = store.get(b).pair;
            break :blk store.put(gpa, .{ .pair = .{ try addValues(gpa, store, pa[0], pb[0]), try addValues(gpa, store, pa[1], pb[1]) } });
        },
        .array => |aa| blk: {
            const ab = store.get(b).array;
            if (aa.len != ab.len) return error.RuntimeTypeError;
            const out = try gpa.alloc(ValId, aa.len);
            errdefer gpa.free(out);
            for (0..aa.len) |k| out[k] = try addValues(gpa, store, aa[k], ab[k]);
            break :blk store.put(gpa, .{ .array = out });
        },
        else => error.RuntimeTypeError,
    };
}
