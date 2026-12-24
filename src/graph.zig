//! Irreducible Categorical Circuit IR, Linearity Validator & Static Memory Planner.
//!
//! A `Graph` is a typed morphism `inputs -> outputs` built purely from atomic chips
//! wired in series (`;`), parallel (`⊗`), choice (`⊕`), and feedback (`Tr_⊕` / `Scan`).
//!
//! Validation enforces:
//!   - Exact wire typing across all nodes and sub-graphs.
//!   - Theorem 1 (No-Cloning & Leak-Freedom): every non-copyable wire (`!isCopyable`)
//!     must have exact `uses[w] == 1`.
//!   - Zero function-coloring keywords: `is_differentiable` (lives in D) and `is_pure`
//!     (no Cap / extern) are derived directly from the graph's wires and ops.

const std = @import("std");
const types = @import("types.zig");
const TypeId = types.TypeId;
const TypePool = types.TypePool;

pub const Wire = u32;
pub const SubGraphId = u32;
pub const ReduceKind = enum { add, max };

pub const Op = union(enum) {
    // Literals & Casts
    const_unit,
    const_real: f64,
    const_bits: u64,
    cast_bits_to_real,
    cast_real_to_bits,

    // Smooth Differentiable Math (D)
    add,
    mul,
    rcp,
    rsqrt,
    exp2,
    log2,

    // Discrete Systems Math (Bits)
    iadd,
    isub,
    imul,
    idiv,
    nand,
    shl,
    shr,

    // Bridge: Numbers -> Bool (1 ⊕ 1)
    lt_real,
    lt_bits,
    eq_bits,

    // Structural Wiring & Data (⊗, ⊕, T^N)
    pair, // (A, B) -> A ⊗ B
    unpack, // A ⊗ B -> (A, B) (strictly linear 2-output)
    fst, // A ⊗ B -> A (requires B copyable/droppable)
    snd, // A ⊗ B -> B (requires A copyable/droppable)
    inl: TypeId, // A -> A ⊕ B (payload = B)
    inr: TypeId, // B -> A ⊕ B (payload = A)
    pack_array: u32, // (T, ..., T) -> T^N
    unpack_array: u32, // T^N -> (T, ..., T)
    reshape: struct { outer: u32, inner: u32 }, // Zero-cost flat-slot isomorphism in D (`T[A][B] ⇄ U[C][D]`)
    index, // (T^N, Bits) -> T
    set, // (T^N, Bits, T) -> T^N
    scatter_add, // (T^N, Bits, T) -> T^N (exact adjoint of index in D)

    // Choice & Feedback (⊕, Tr_⊕, Counted Bidirectional Multi-Array Scan Tr_⊗)
    branch: struct { left: SubGraphId, right: SubGraphId },
    loop_sum: struct { step: SubGraphId }, // Tr_⊕: step(S) -> B ⊕ S
    scan: struct { step: SubGraphId, steps: u32, reverse: bool = false }, // Tr_⊗: step(S, X...) -> (S, Y...)

    // Collective Array Functors (Map, Contraction Σ_N/Max_N, Diagonal Δ_N in D)
    map: struct { body: SubGraphId, len: u32 },
    reduce: struct { kind: ReduceKind, len: u32 }, // R^N -> R (sum or max)
    max_grad: u32, // (x: R^N, m: R, dz: R) -> dX: R^N (adjoint of reduce(.max))
    broadcast: u32, // T -> T^N

    // Bilinear Matrix Contraction & Triangular Linear Solve (Tensor Core `mma.sync` + Warp `shfl.sync` in D)
    transpose: struct { rows: u32, cols: u32 }, // Mat[rows, cols] -> Mat[cols, rows]
    matmul: struct { m: u32, n: u32, k: u32, trans_a: bool, trans_b: bool },
    tril: struct { n: u32, include_diag: bool }, // Mat[n, n] -> Mat[n, n] lower-triangular mask
    tri_solve: struct { n: u32, cols: u32, upper: bool = false }, // (I + tril_1(L)) W = R -> W

    // Higher-Order Linear Closures (⊗ ⊣ ⊸) & Benton LNL Adjunction (F ⊣ U, !A)
    curry: struct { body: SubGraphId }, // env... -> (A ⊸ B)
    apply, // (A ⊸ B, A) -> B
    box, // A -> !A (Benton promotion: requires copyable or pure-env closure)
    unbox, // !A -> A (Benton dereliction)

    // Linear Dynamic Heap Buffer & OS File Capabilities (strictly in L, zero GC, zero libc!)
    alloc_buf, // (len_words: Bits) -> Buf
    load_buf: bool, // (b: Buf, idx: Bits) -> (Buf, Bits)  [false=u64 word, true=u8 byte]
    store_buf: bool, // (b: Buf, idx: Bits, val: Bits) -> Buf [false=u64 word, true=u8 byte]
    free_buf, // (b: Buf) -> 1
    open_file, // (path: Buf, flags: Bits) -> (Buf, File)
    read_file, // (f: File, b: Buf, nbytes: Bits) -> (File, Buf, Bits)
    write_file, // (f: File, b: Buf, nbytes: Bits) -> (File, Buf, Bits)
    write_stdout, // (b: Buf, nbytes: Bits) -> (Buf, Bits)
    close_file, // (f: File) -> 1

    // Module-level native function call (non-D C/L subroutines compiled once via CALL rel32)
    call: u32,
};

comptime {
    if (@typeInfo(Op).@"union".field_names.len > 58) @compileError("Sapphire_min violation: Stage 0 Op IR ceiling exceeded (<= 58; Stage 0 is frozen)");
}

pub const Node = struct {
    op: Op,
    in_start: u32,
    in_len: u32,
    out_start: u32,
    out_len: u32,
};

pub const ValidateError = error{
    WireOutOfBounds,
    WireUseBeforeDef,
    ArityMismatch,
    TypeMismatch,
    LinearUseViolation,
    LinearLeakViolation,
    InvalidSubGraph,
    OutOfMemory,
};

pub const Report = struct {
    is_differentiable: bool, // Lives strictly in smooth Reverse-Derivative subcategory D
    is_pure: bool, // Contains zero Cap tokens and zero extern ops
    total_wires: usize,
    linear_wires: usize,
    total_slots: usize,
    peak_slots: usize,
    inplace_reuses: usize,
};

pub const Graph = struct {
    inputs: std.ArrayList(Wire) = .empty,
    outputs: std.ArrayList(Wire) = .empty,
    wires: std.ArrayList(TypeId) = .empty,
    nodes: std.ArrayList(Node) = .empty,
    in_wires: std.ArrayList(Wire) = .empty,
    out_wires: std.ArrayList(Wire) = .empty,
    sub_graphs: std.ArrayList(Graph) = .empty,

    pub fn deinit(self: *Graph, gpa: std.mem.Allocator) void {
        for (self.sub_graphs.items) |*sg| sg.deinit(gpa);
        self.sub_graphs.deinit(gpa);
        self.out_wires.deinit(gpa);
        self.in_wires.deinit(gpa);
        self.nodes.deinit(gpa);
        self.wires.deinit(gpa);
        self.outputs.deinit(gpa);
        self.inputs.deinit(gpa);
    }

    pub fn addInput(self: *Graph, gpa: std.mem.Allocator, ty: TypeId) !Wire {
        const w: Wire = @intCast(self.wires.items.len);
        try self.wires.append(gpa, ty);
        try self.inputs.append(gpa, w);
        return w;
    }

    pub fn addOutput(self: *Graph, gpa: std.mem.Allocator, w: Wire) !void {
        try self.outputs.append(gpa, w);
    }

    pub fn addSubGraph(self: *Graph, gpa: std.mem.Allocator, sg: Graph) !SubGraphId {
        const id: SubGraphId = @intCast(self.sub_graphs.items.len);
        try self.sub_graphs.append(gpa, sg);
        return id;
    }

    pub fn emitMulti(
        self: *Graph,
        gpa: std.mem.Allocator,
        op: Op,
        ins: []const Wire,
        out_types: []const TypeId,
    ) ![]const Wire {
        const in_start: u32 = @intCast(self.in_wires.items.len);
        try self.in_wires.appendSlice(gpa, ins);
        const out_start: u32 = @intCast(self.out_wires.items.len);
        for (out_types) |ty| {
            const w: Wire = @intCast(self.wires.items.len);
            try self.wires.append(gpa, ty);
            try self.out_wires.append(gpa, w);
        }
        try self.nodes.append(gpa, .{
            .op = op,
            .in_start = in_start,
            .in_len = @intCast(ins.len),
            .out_start = out_start,
            .out_len = @intCast(out_types.len),
        });
        return self.out_wires.items[out_start .. out_start + out_types.len];
    }

    pub fn emit(self: *Graph, gpa: std.mem.Allocator, op: Op, ins: []const Wire, out_ty: TypeId) !Wire {
        const outs = try self.emitMulti(gpa, op, ins, &.{out_ty});
        return outs[0];
    }

    pub fn nodeInputs(self: *const Graph, n: Node) []const Wire {
        return self.in_wires.items[n.in_start .. n.in_start + n.in_len];
    }

    pub fn nodeOutputs(self: *const Graph, n: Node) []const Wire {
        return self.out_wires.items[n.out_start .. n.out_start + n.out_len];
    }

    /// Formal validation + Theorem 1 linearity check + automatic D/C/L capability & memory plan.
    pub fn validate(self: *const Graph, gpa: std.mem.Allocator, tp: *const TypePool) ValidateError!Report {
        const nw = self.wires.items.len;
        const defined = try gpa.alloc(bool, nw);
        defer gpa.free(defined);
        @memset(defined, false);

        const uses = try gpa.alloc(u32, nw);
        defer gpa.free(uses);
        @memset(uses, 0);

        for (self.inputs.items) |w| {
            if (w >= nw) return error.WireOutOfBounds;
            defined[w] = true;
        }

        var is_diff = true;
        var is_pure = true;
        const boxable = try gpa.alloc(bool, nw);
        defer gpa.free(boxable);
        for (self.wires.items, 0..) |ty, wi| {
            // Discrete `Bits` index wires are permitted as constant parameters (0 tangent space)
            // when all outputs are additive and no non-smooth ops touch them.
            if (!tp.isAdditive(ty) and ty != TypePool.BITS) is_diff = false;
            if (tp.hasCap(ty)) is_pure = false;
            boxable[wi] = tp.isCopyable(ty);
        }
        for (self.outputs.items) |ow| {
            if (ow < nw and !tp.isAdditive(self.wires.items[ow])) is_diff = false;
        }

        for (self.nodes.items) |n| {
            const ins = self.nodeInputs(n);
            const outs = self.nodeOutputs(n);
            for (ins) |w| {
                if (w >= nw) return error.WireOutOfBounds;
                if (!defined[w]) return error.WireUseBeforeDef;
                uses[w] += 1;
            }
            try self.checkNodeTypes(gpa, tp, n.op, ins, outs, &is_diff, &is_pure, boxable);
            for (outs) |w| {
                if (w >= nw) return error.WireOutOfBounds;
                defined[w] = true;
            }
        }

        for (self.outputs.items) |w| {
            if (w >= nw) return error.WireOutOfBounds;
            if (!defined[w]) return error.WireUseBeforeDef;
            uses[w] += 1;
        }

        // Theorem 1 (No-Cloning & Leak-Freedom): every non-copyable wire must have uses[w] == 1.
        var linear_wires: usize = 0;
        for (self.wires.items, 0..) |ty, wi| {
            if (!tp.isCopyable(ty)) {
                linear_wires += 1;
                if (uses[wi] == 0) return error.LinearLeakViolation;
                if (uses[wi] > 1) return error.LinearUseViolation;
            }
        }

        // Layer 2 Static Memory Plan: exact zero-GC peak slots & in-place buffer reuses.
        const mem = try self.planMemory(gpa, tp, uses);

        return .{
            .is_differentiable = is_diff,
            .is_pure = is_pure,
            .total_wires = nw,
            .linear_wires = linear_wires,
            .total_slots = mem.total_slots,
            .peak_slots = mem.peak_slots,
            .inplace_reuses = mem.inplace_reuses,
        };
    }

    fn checkNodeTypes(
        self: *const Graph,
        gpa: std.mem.Allocator,
        tp: *const TypePool,
        op: Op,
        ins: []const Wire,
        outs: []const Wire,
        is_diff: *bool,
        is_pure: *bool,
        boxable: []bool,
    ) ValidateError!void {
        const wt = self.wires.items;
        switch (op) {
            .const_unit => {
                if (ins.len != 0 or outs.len != 1) return error.ArityMismatch;
                if (wt[outs[0]] != TypePool.UNIT) return error.TypeMismatch;
            },
            .const_real => {
                if (ins.len != 0 or outs.len != 1) return error.ArityMismatch;
                if (wt[outs[0]] != TypePool.REAL) return error.TypeMismatch;
            },
            .const_bits => {
                is_diff.* = false;
                if (ins.len != 0 or outs.len != 1) return error.ArityMismatch;
                if (wt[outs[0]] != TypePool.BITS) return error.TypeMismatch;
            },
            .cast_bits_to_real => {
                is_diff.* = false;
                if (ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                if (wt[ins[0]] != TypePool.BITS or wt[outs[0]] != TypePool.REAL) return error.TypeMismatch;
            },
            .cast_real_to_bits => {
                is_diff.* = false;
                if (ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                if (wt[ins[0]] != TypePool.REAL or wt[outs[0]] != TypePool.BITS) return error.TypeMismatch;
            },
            .add, .mul => {
                if (ins.len != 2 or outs.len != 1) return error.ArityMismatch;
                if (wt[ins[0]] != TypePool.REAL or wt[ins[1]] != TypePool.REAL or wt[outs[0]] != TypePool.REAL) return error.TypeMismatch;
            },
            .rcp, .rsqrt, .exp2, .log2 => {
                if (ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                if (wt[ins[0]] != TypePool.REAL or wt[outs[0]] != TypePool.REAL) return error.TypeMismatch;
            },
            .iadd, .isub, .imul, .idiv, .nand, .shl, .shr => {
                is_diff.* = false;
                if (ins.len != 2 or outs.len != 1) return error.ArityMismatch;
                if (wt[ins[0]] != TypePool.BITS or wt[ins[1]] != TypePool.BITS or wt[outs[0]] != TypePool.BITS) return error.TypeMismatch;
            },
            .lt_real => {
                is_diff.* = false;
                if (ins.len != 2 or outs.len != 1) return error.ArityMismatch;
                if (wt[ins[0]] != TypePool.REAL or wt[ins[1]] != TypePool.REAL) return error.TypeMismatch;
                const ot = tp.get(wt[outs[0]]);
                if (ot != .sum or ot.sum.a != TypePool.UNIT or ot.sum.b != TypePool.UNIT) return error.TypeMismatch;
            },
            .lt_bits, .eq_bits => {
                is_diff.* = false;
                if (ins.len != 2 or outs.len != 1) return error.ArityMismatch;
                if (wt[ins[0]] != TypePool.BITS or wt[ins[1]] != TypePool.BITS) return error.TypeMismatch;
                const ot = tp.get(wt[outs[0]]);
                if (ot != .sum or ot.sum.a != TypePool.UNIT or ot.sum.b != TypePool.UNIT) return error.TypeMismatch;
            },
            .pair => {
                if (ins.len != 2 or outs.len != 1) return error.ArityMismatch;
                const ot = tp.get(wt[outs[0]]);
                if (ot != .tensor or ot.tensor.a != wt[ins[0]] or ot.tensor.b != wt[ins[1]]) return error.TypeMismatch;
            },
            .unpack => {
                if (ins.len != 1 or outs.len != 2) return error.ArityMismatch;
                const it = tp.get(wt[ins[0]]);
                if (it != .tensor or wt[outs[0]] != it.tensor.a or wt[outs[1]] != it.tensor.b) return error.TypeMismatch;
            },
            .fst => {
                if (ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                const it = tp.get(wt[ins[0]]);
                if (it != .tensor or wt[outs[0]] != it.tensor.a) return error.TypeMismatch;
                if (!tp.isCopyable(it.tensor.b)) return error.LinearLeakViolation;
            },
            .snd => {
                if (ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                const it = tp.get(wt[ins[0]]);
                if (it != .tensor or wt[outs[0]] != it.tensor.b) return error.TypeMismatch;
                if (!tp.isCopyable(it.tensor.a)) return error.LinearLeakViolation;
            },
            .inl => |right_ty| {
                is_diff.* = false;
                if (ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                const ot = tp.get(wt[outs[0]]);
                if (ot != .sum or ot.sum.a != wt[ins[0]] or ot.sum.b != right_ty) return error.TypeMismatch;
            },
            .inr => |left_ty| {
                is_diff.* = false;
                if (ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                const ot = tp.get(wt[outs[0]]);
                if (ot != .sum or ot.sum.a != left_ty or ot.sum.b != wt[ins[0]]) return error.TypeMismatch;
            },
            .pack_array => |n| {
                if (ins.len != n or outs.len != 1) return error.ArityMismatch;
                const ot = tp.get(wt[outs[0]]);
                if (ot != .array or ot.array.len != n) return error.TypeMismatch;
                for (ins) |w| if (wt[w] != ot.array.elem) return error.TypeMismatch;
            },
            .unpack_array => |n| {
                if (ins.len != 1 or outs.len != n) return error.ArityMismatch;
                const it = tp.get(wt[ins[0]]);
                if (it != .array or it.array.len != n) return error.TypeMismatch;
                for (outs) |w| if (wt[w] != it.array.elem) return error.TypeMismatch;
            },
            .reshape => {
                if (ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                if (!tp.isAdditive(wt[ins[0]]) or !tp.isAdditive(wt[outs[0]])) return error.TypeMismatch;
                if (tp.flatSlots(wt[ins[0]]) != tp.flatSlots(wt[outs[0]])) return error.TypeMismatch;
            },
            .index => {
                if (ins.len != 2 or outs.len != 1) return error.ArityMismatch;
                const at = tp.get(wt[ins[0]]);
                if (at != .array or wt[ins[1]] != TypePool.BITS or wt[outs[0]] != at.array.elem) return error.TypeMismatch;
            },
            .set => {
                is_diff.* = false;
                if (ins.len != 3 or outs.len != 1) return error.ArityMismatch;
                const at = tp.get(wt[ins[0]]);
                if (at != .array or wt[ins[1]] != TypePool.BITS or wt[ins[2]] != at.array.elem or wt[outs[0]] != wt[ins[0]]) return error.TypeMismatch;
            },
            .scatter_add => {
                if (ins.len != 3 or outs.len != 1) return error.ArityMismatch;
                const at = tp.get(wt[ins[0]]);
                if (at != .array or wt[ins[1]] != TypePool.BITS or wt[ins[2]] != at.array.elem or wt[outs[0]] != wt[ins[0]]) return error.TypeMismatch;
                if (!tp.isAdditive(at.array.elem)) return error.TypeMismatch;
            },
            .branch => |br| {
                is_diff.* = false;
                if (ins.len < 1 or outs.len < 1) return error.ArityMismatch;
                if (br.left >= self.sub_graphs.items.len or br.right >= self.sub_graphs.items.len) return error.InvalidSubGraph;
                const st = tp.get(wt[ins[0]]);
                if (st != .sum) return error.TypeMismatch;
                const lg = &self.sub_graphs.items[br.left];
                const rg = &self.sub_graphs.items[br.right];
                if (lg.inputs.items.len != ins.len or rg.inputs.items.len != ins.len) return error.ArityMismatch;
                if (lg.outputs.items.len != outs.len or rg.outputs.items.len != outs.len) return error.ArityMismatch;
                if (lg.wires.items[lg.inputs.items[0]] != st.sum.a) return error.TypeMismatch;
                if (rg.wires.items[rg.inputs.items[0]] != st.sum.b) return error.TypeMismatch;
                for (ins[1..], 1..) |env_w, k| {
                    if (lg.wires.items[lg.inputs.items[k]] != wt[env_w]) return error.TypeMismatch;
                    if (rg.wires.items[rg.inputs.items[k]] != wt[env_w]) return error.TypeMismatch;
                }
                for (outs, 0..) |ow, k| {
                    if (lg.wires.items[lg.outputs.items[k]] != wt[ow]) return error.TypeMismatch;
                    if (rg.wires.items[rg.outputs.items[k]] != wt[ow]) return error.TypeMismatch;
                }
                const lr = try lg.validate(gpa, tp);
                const rr = try rg.validate(gpa, tp);
                if (!lr.is_pure or !rr.is_pure) is_pure.* = false;
            },
            .loop_sum => |lp| {
                is_diff.* = false;
                if (ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                if (lp.step >= self.sub_graphs.items.len) return error.InvalidSubGraph;
                const sg = &self.sub_graphs.items[lp.step];
                if (sg.inputs.items.len != 1 or sg.outputs.items.len != 1) return error.ArityMismatch;
                const s_ty = wt[ins[0]];
                const b_ty = wt[outs[0]];
                if (sg.wires.items[sg.inputs.items[0]] != s_ty) return error.TypeMismatch;
                const step_out = tp.get(sg.wires.items[sg.outputs.items[0]]);
                if (step_out != .sum or step_out.sum.a != b_ty or step_out.sum.b != s_ty) return error.TypeMismatch;
                const sr = try sg.validate(gpa, tp);
                if (!sr.is_pure) is_pure.* = false;
            },
            .scan => |sc| {
                if (ins.len < 2 or outs.len < 1) return error.ArityMismatch;
                if (sc.step >= self.sub_graphs.items.len) return error.InvalidSubGraph;
                const sg = &self.sub_graphs.items[sc.step];
                if (sg.inputs.items.len != ins.len or sg.outputs.items.len != outs.len) return error.ArityMismatch;
                const s_ty = wt[ins[0]];
                if (wt[outs[0]] != s_ty or sg.wires.items[sg.inputs.items[0]] != s_ty or sg.wires.items[sg.outputs.items[0]] != s_ty) return error.TypeMismatch;
                for (ins[1..], 1..) |iw, i| {
                    const xt = tp.get(wt[iw]);
                    if (xt != .array or xt.array.len != sc.steps or sg.wires.items[sg.inputs.items[i]] != xt.array.elem) return error.TypeMismatch;
                }
                for (outs[1..], 1..) |ow, j| {
                    const yt = tp.get(wt[ow]);
                    if (yt != .array or yt.array.len != sc.steps or sg.wires.items[sg.outputs.items[j]] != yt.array.elem) return error.TypeMismatch;
                }
                const sr = try sg.validate(gpa, tp);
                if (!sr.is_differentiable) is_diff.* = false;
                if (!sr.is_pure) is_pure.* = false;
            },
            .map => |m| {
                if (m.len == 0 or m.body >= self.sub_graphs.items.len) return error.InvalidSubGraph;
                const bg = &self.sub_graphs.items[m.body];
                if (ins.len != bg.inputs.items.len or outs.len != bg.outputs.items.len) return error.ArityMismatch;
                for (ins, 0..) |iw, i| {
                    const it = tp.get(wt[iw]);
                    if (it != .array or it.array.len != m.len or it.array.elem != bg.wires.items[bg.inputs.items[i]]) return error.TypeMismatch;
                }
                for (outs, 0..) |ow, j| {
                    const ot = tp.get(wt[ow]);
                    if (ot != .array or ot.array.len != m.len or ot.array.elem != bg.wires.items[bg.outputs.items[j]]) return error.TypeMismatch;
                }
                const br = try bg.validate(gpa, tp);
                if (!br.is_differentiable) is_diff.* = false;
                if (!br.is_pure) is_pure.* = false;
            },
            .reduce => |r| {
                if (r.len == 0 or ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                const it = tp.get(wt[ins[0]]);
                if (it != .array or it.array.len != r.len or it.array.elem != TypePool.REAL or wt[outs[0]] != TypePool.REAL) return error.TypeMismatch;
            },
            .max_grad => |n| {
                if (n == 0 or ins.len != 3 or outs.len != 1) return error.ArityMismatch;
                const it = tp.get(wt[ins[0]]);
                if (it != .array or it.array.len != n or it.array.elem != TypePool.REAL) return error.TypeMismatch;
                if (wt[ins[1]] != TypePool.REAL or wt[ins[2]] != TypePool.REAL or wt[outs[0]] != wt[ins[0]]) return error.TypeMismatch;
            },
            .broadcast => |n| {
                if (n == 0 or ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                const ot = tp.get(wt[outs[0]]);
                if (ot != .array or ot.array.len != n or ot.array.elem != wt[ins[0]]) return error.TypeMismatch;
            },
            .transpose => |tr| {
                if (tr.rows == 0 or tr.cols == 0 or ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                const it = tp.get(wt[ins[0]]);
                const ot = tp.get(wt[outs[0]]);
                if (it != .array or it.array.len != tr.rows or ot != .array or ot.array.len != tr.cols) return error.TypeMismatch;
                const iin = tp.get(it.array.elem);
                const oin = tp.get(ot.array.elem);
                if (iin != .array or iin.array.len != tr.cols or iin.array.elem != TypePool.REAL) return error.TypeMismatch;
                if (oin != .array or oin.array.len != tr.rows or oin.array.elem != TypePool.REAL) return error.TypeMismatch;
            },
            .matmul => |mm| {
                if (mm.m == 0 or mm.n == 0 or mm.k == 0 or ins.len != 2 or outs.len != 1) return error.ArityMismatch;
                const ar = if (mm.trans_a) mm.k else mm.m;
                const ac = if (mm.trans_a) mm.m else mm.k;
                const br = if (mm.trans_b) mm.n else mm.k;
                const bc = if (mm.trans_b) mm.k else mm.n;
                const at = tp.get(wt[ins[0]]);
                const bt = tp.get(wt[ins[1]]);
                const ct = tp.get(wt[outs[0]]);
                if (at != .array or at.array.len != ar or bt != .array or bt.array.len != br or ct != .array or ct.array.len != mm.m) return error.TypeMismatch;
                const ain = tp.get(at.array.elem);
                const bin = tp.get(bt.array.elem);
                const cin = tp.get(ct.array.elem);
                if (ain != .array or ain.array.len != ac or ain.array.elem != TypePool.REAL) return error.TypeMismatch;
                if (bin != .array or bin.array.len != bc or bin.array.elem != TypePool.REAL) return error.TypeMismatch;
                if (cin != .array or cin.array.len != mm.n or cin.array.elem != TypePool.REAL) return error.TypeMismatch;
            },
            .tril => |tl| {
                if (tl.n == 0 or ins.len != 1 or outs.len != 1 or wt[ins[0]] != wt[outs[0]]) return error.TypeMismatch;
                const it = tp.get(wt[ins[0]]);
                if (it != .array or it.array.len != tl.n) return error.TypeMismatch;
                const iin = tp.get(it.array.elem);
                if (iin != .array or iin.array.len != tl.n or iin.array.elem != TypePool.REAL) return error.TypeMismatch;
            },
            .tri_solve => |ts| {
                if (ts.n == 0 or ts.cols == 0 or ins.len != 2 or outs.len != 1) return error.ArityMismatch;
                const lt = tp.get(wt[ins[0]]);
                const rt = tp.get(wt[ins[1]]);
                if (wt[outs[0]] != wt[ins[1]] or lt != .array or lt.array.len != ts.n or rt != .array or rt.array.len != ts.n) return error.TypeMismatch;
                const lin = tp.get(lt.array.elem);
                const rin = tp.get(rt.array.elem);
                if (lin != .array or lin.array.len != ts.n or lin.array.elem != TypePool.REAL) return error.TypeMismatch;
                if (rin != .array or rin.array.len != ts.cols or rin.array.elem != TypePool.REAL) return error.TypeMismatch;
            },
            .curry => |c| {
                is_diff.* = false;
                if (outs.len != 1 or c.body >= self.sub_graphs.items.len) return error.InvalidSubGraph;
                const ot = tp.get(wt[outs[0]]);
                if (ot != .lin_fn) return error.TypeMismatch;
                const bg = &self.sub_graphs.items[c.body];
                if (bg.inputs.items.len != ins.len + 1 or bg.outputs.items.len != 1) return error.ArityMismatch;
                if (bg.wires.items[bg.inputs.items[0]] != ot.lin_fn.dom) return error.TypeMismatch;
                if (bg.wires.items[bg.outputs.items[0]] != ot.lin_fn.cod) return error.TypeMismatch;
                var all_env_copyable = true;
                for (ins, 0..) |ew, i| {
                    if (bg.wires.items[bg.inputs.items[i + 1]] != wt[ew]) return error.TypeMismatch;
                    if (!tp.isCopyable(wt[ew])) all_env_copyable = false;
                }
                const br = try bg.validate(gpa, tp);
                if (!br.is_pure) is_pure.* = false;
                boxable[outs[0]] = all_env_copyable and br.is_pure;
            },
            .apply => {
                is_diff.* = false;
                if (ins.len != 2 or outs.len != 1) return error.ArityMismatch;
                const ft = tp.get(wt[ins[0]]);
                if (ft != .lin_fn or ft.lin_fn.dom != wt[ins[1]] or ft.lin_fn.cod != wt[outs[0]]) return error.TypeMismatch;
            },
            .box => {
                is_diff.* = false;
                if (ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                const ot = tp.get(wt[outs[0]]);
                if (ot != .bang or ot.bang != wt[ins[0]]) return error.TypeMismatch;
                if (!boxable[ins[0]]) return error.LinearUseViolation;
            },
            .unbox => {
                is_diff.* = false;
                if (ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                const it = tp.get(wt[ins[0]]);
                if (it != .bang or it.bang != wt[outs[0]]) return error.TypeMismatch;
                boxable[outs[0]] = true;
            },
            .alloc_buf => {
                is_diff.* = false;
                is_pure.* = false;
                if (ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                const ot = tp.get(wt[outs[0]]);
                if (wt[ins[0]] != TypePool.BITS or ot != .cap or ot.cap != .buf) return error.TypeMismatch;
            },
            .load_buf => {
                is_diff.* = false;
                is_pure.* = false;
                if (ins.len != 2 or outs.len != 2) return error.ArityMismatch;
                const b0 = tp.get(wt[ins[0]]);
                const b1 = tp.get(wt[outs[0]]);
                if (b0 != .cap or b0.cap != .buf or wt[ins[1]] != TypePool.BITS or b1 != .cap or b1.cap != .buf or wt[outs[1]] != TypePool.BITS) return error.TypeMismatch;
            },
            .store_buf => {
                is_diff.* = false;
                is_pure.* = false;
                if (ins.len != 3 or outs.len != 1) return error.ArityMismatch;
                const b0 = tp.get(wt[ins[0]]);
                const b1 = tp.get(wt[outs[0]]);
                if (b0 != .cap or b0.cap != .buf or wt[ins[1]] != TypePool.BITS or wt[ins[2]] != TypePool.BITS or b1 != .cap or b1.cap != .buf) return error.TypeMismatch;
            },
            .free_buf => {
                is_diff.* = false;
                is_pure.* = false;
                if (ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                const b0 = tp.get(wt[ins[0]]);
                if (b0 != .cap or b0.cap != .buf or wt[outs[0]] != TypePool.UNIT) return error.TypeMismatch;
            },
            .open_file => {
                is_diff.* = false;
                is_pure.* = false;
                if (ins.len != 2 or outs.len != 2) return error.ArityMismatch;
                const b0 = tp.get(wt[ins[0]]);
                const b1 = tp.get(wt[outs[0]]);
                const f1 = tp.get(wt[outs[1]]);
                if (b0 != .cap or b0.cap != .buf or wt[ins[1]] != TypePool.BITS) return error.TypeMismatch;
                if (b1 != .cap or b1.cap != .buf or f1 != .cap or f1.cap != .file) return error.TypeMismatch;
            },
            .read_file, .write_file => {
                is_diff.* = false;
                is_pure.* = false;
                if (ins.len != 3 or outs.len != 3) return error.ArityMismatch;
                const f0 = tp.get(wt[ins[0]]);
                const b0 = tp.get(wt[ins[1]]);
                const f1 = tp.get(wt[outs[0]]);
                const b1 = tp.get(wt[outs[1]]);
                if (f0 != .cap or f0.cap != .file or b0 != .cap or b0.cap != .buf or wt[ins[2]] != TypePool.BITS) return error.TypeMismatch;
                if (f1 != .cap or f1.cap != .file or b1 != .cap or b1.cap != .buf or wt[outs[2]] != TypePool.BITS) return error.TypeMismatch;
            },
            .write_stdout => {
                is_diff.* = false;
                is_pure.* = false;
                if (ins.len != 2 or outs.len != 2) return error.ArityMismatch;
                const b0 = tp.get(wt[ins[0]]);
                const b1 = tp.get(wt[outs[0]]);
                if (b0 != .cap or b0.cap != .buf or wt[ins[1]] != TypePool.BITS) return error.TypeMismatch;
                if (b1 != .cap or b1.cap != .buf or wt[outs[1]] != TypePool.BITS) return error.TypeMismatch;
            },
            .close_file => {
                is_diff.* = false;
                is_pure.* = false;
                if (ins.len != 1 or outs.len != 1) return error.ArityMismatch;
                const f0 = tp.get(wt[ins[0]]);
                if (f0 != .cap or f0.cap != .file or wt[outs[0]] != TypePool.UNIT) return error.TypeMismatch;
            },
            .call => {
                is_diff.* = false;
                is_pure.* = false;
            },
        }
    }

    fn planMemory(
        self: *const Graph,
        gpa: std.mem.Allocator,
        tp: *const TypePool,
        uses: []const u32,
    ) !struct { total_slots: usize, peak_slots: usize, inplace_reuses: usize } {
        const rem = try gpa.dupe(u32, uses);
        defer gpa.free(rem);

        var live_slots: usize = 0;
        var peak_slots: usize = 0;
        var total_slots: usize = 0;
        var inplace_reuses: usize = 0;

        for (self.inputs.items) |w| {
            const sz = tp.flatSlots(self.wires.items[w]);
            total_slots += sz;
            if (rem[w] > 0) {
                live_slots += sz;
                peak_slots = @max(peak_slots, live_slots);
            }
        }

        for (self.nodes.items) |n| {
            const ins = self.nodeInputs(n);
            const outs = self.nodeOutputs(n);

            // Count how many inputs hit their final use on this node (eligible for in-place overwrite!).
            var dying_used = try gpa.alloc(bool, ins.len);
            defer gpa.free(dying_used);
            @memset(dying_used, false);

            for (outs) |ow| {
                const osz = tp.flatSlots(self.wires.items[ow]);
                total_slots += osz;
                var reused = false;
                if (osz > 0) {
                    for (ins, 0..) |iw, ii| {
                        if (!dying_used[ii] and rem[iw] == 1 and tp.flatSlots(self.wires.items[iw]) == osz) {
                            dying_used[ii] = true;
                            reused = true;
                            inplace_reuses += 1;
                            break;
                        }
                    }
                }
                if (!reused and rem[ow] > 0) {
                    live_slots += osz;
                    peak_slots = @max(peak_slots, live_slots);
                }
            }

            // Release all inputs whose final reader was this node (and were not already recycled in-place).
            for (ins, 0..) |iw, ii| {
                rem[iw] -= 1;
                if (rem[iw] == 0 and !dying_used[ii]) {
                    live_slots -= tp.flatSlots(self.wires.items[iw]);
                }
            }
        }

        return .{ .total_slots = total_slots, .peak_slots = peak_slots, .inplace_reuses = inplace_reuses };
    }

    /// Deep-clones a Graph (including all nested sub-graphs).
    pub fn clone(self: *const Graph, gpa: std.mem.Allocator) !Graph {
        var out = Graph{};
        errdefer out.deinit(gpa);
        try out.inputs.appendSlice(gpa, self.inputs.items);
        try out.outputs.appendSlice(gpa, self.outputs.items);
        try out.wires.appendSlice(gpa, self.wires.items);
        try out.nodes.appendSlice(gpa, self.nodes.items);
        try out.in_wires.appendSlice(gpa, self.in_wires.items);
        try out.out_wires.appendSlice(gpa, self.out_wires.items);
        for (self.sub_graphs.items) |*sg| {
            try out.sub_graphs.append(gpa, try sg.clone(gpa));
        }
        return out;
    }

    /// Inlines `src` into `self` by wiring `src.inputs` to `mapped_inputs`; returns newly emitted output wires.
    pub fn inlineGraph(self: *Graph, gpa: std.mem.Allocator, src: *const Graph, mapped_inputs: []const Wire) ![]Wire {
        std.debug.assert(mapped_inputs.len == src.inputs.items.len);
        const sg_off: u32 = @intCast(self.sub_graphs.items.len);
        for (src.sub_graphs.items) |*sg| {
            try self.sub_graphs.append(gpa, try sg.clone(gpa));
        }

        const wmap = try gpa.alloc(Wire, src.wires.items.len);
        defer gpa.free(wmap);
        for (src.inputs.items, 0..) |sw, i| wmap[sw] = mapped_inputs[i];

        var tmp_in: std.ArrayList(Wire) = .empty;
        defer tmp_in.deinit(gpa);
        var tmp_out_ty: std.ArrayList(TypeId) = .empty;
        defer tmp_out_ty.deinit(gpa);

        for (src.nodes.items) |n| {
            tmp_in.clearRetainingCapacity();
            tmp_out_ty.clearRetainingCapacity();
            for (src.nodeInputs(n)) |iw| try tmp_in.append(gpa, wmap[iw]);
            for (src.nodeOutputs(n)) |ow| try tmp_out_ty.append(gpa, src.wires.items[ow]);
            var op = n.op;
            switch (op) {
                .branch => |*b| {
                    b.left += sg_off;
                    b.right += sg_off;
                },
                .loop_sum => |*l| l.step += sg_off,
                .scan => |*s| s.step += sg_off,
                .map => |*m| m.body += sg_off,
                .curry => |*c| c.body += sg_off,
                else => {},
            }
            const new_outs = try self.emitMulti(gpa, op, tmp_in.items, tmp_out_ty.items);
            for (src.nodeOutputs(n), 0..) |ow, i| wmap[ow] = new_outs[i];
        }

        const res = try gpa.alloc(Wire, src.outputs.items.len);
        for (src.outputs.items, 0..) |ow, i| res[i] = wmap[ow];
        return res;
    }

    /// Categorical sequential composition `f ; g` (plugs outputs of `f` into inputs of `g`).
    pub fn compose(gpa: std.mem.Allocator, f: *const Graph, g: *const Graph) !Graph {
        std.debug.assert(f.outputs.items.len == g.inputs.items.len);
        var out = Graph{};
        errdefer out.deinit(gpa);
        const f_ins = try gpa.alloc(Wire, f.inputs.items.len);
        defer gpa.free(f_ins);
        for (f.inputs.items, 0..) |w, i| f_ins[i] = try out.addInput(gpa, f.wires.items[w]);
        const mid = try out.inlineGraph(gpa, f, f_ins);
        defer gpa.free(mid);
        const final_outs = try out.inlineGraph(gpa, g, mid);
        defer gpa.free(final_outs);
        for (final_outs) |ow| try out.addOutput(gpa, ow);
        return out;
    }
};
