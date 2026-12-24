//! Direct Raw NVIDIA `.ptx` Backend (`Lower_PTX: D -> PTX`).
//!
//! Emits native PTX assembly directly from any validated Sapphire graph in `D` —
//! ZERO Zig/LLVM NVPTX compiler in the loop!
//!
//! Features:
//!   - Targets both Blackwell (`sm_120a`, `.version 8.7`) and Ampere (`sm_86`, `.version 7.5`).
//!   - Automatic `128-bit` `ld.global.v4.f32` / `st.global.v4.f32` vectorization on 4-wide (`Quat`) ports.
//!   - Automatic peephole `neg.f32` (`mul(-1, x)`) and `fma.rn.f32` (`add(mul(a, b), c)`) fusion.
//!   - Zero-instruction structural wiring (`pair`, `unpack`, `pack_array`, `unpack_array` = pure register aliasing).
//!   - Register-resident `Scan` (`Tr_⊗`) loops keeping recurrent state `S` in FP32 registers across all `T` steps.

const std = @import("std");
const types = @import("types.zig");
const graph_mod = @import("graph.zig");
const TypePool = types.TypePool;
const Graph = graph_mod.Graph;
const Wire = graph_mod.Wire;

pub const PtxTarget = enum {
    sm_120a,
    sm_86,

    pub fn ptxVersion(self: PtxTarget) []const u8 {
        return switch (self) {
            .sm_120a => "8.7",
            .sm_86 => "7.5",
        };
    }

    pub fn archName(self: PtxTarget) []const u8 {
        return switch (self) {
            .sm_120a => "sm_120a",
            .sm_86 => "sm_86",
        };
    }
};

pub const IoPrecision = enum {
    f32,
    bf16,

    pub fn elemBytes(self: IoPrecision) usize {
        return switch (self) {
            .f32 => 4,
            .bf16 => 2,
        };
    }
};

pub const PtxError = error{
    NotDifferentiable,
    UnsupportedOpInPtx,
    OutOfMemory,
} || graph_mod.ValidateError;

const PtxBody = struct {
    buf: std.ArrayList(u8) = .empty,
    next_f: u32 = 0,
    next_r: u32 = 8,
    next_rd: u32 = 4,
    next_p: u32 = 1,
    next_lbl: u32 = 0,

    fn deinit(self: *PtxBody, gpa: std.mem.Allocator) void {
        self.buf.deinit(gpa);
    }

    fn allocF(self: *PtxBody) u32 {
        const r = self.next_f;
        self.next_f += 1;
        return r;
    }

    fn allocR(self: *PtxBody) u32 {
        const r = self.next_r;
        self.next_r += 1;
        return r;
    }

    fn allocRd(self: *PtxBody) u32 {
        const r = self.next_rd;
        self.next_rd += 1;
        return r;
    }

    fn allocP(self: *PtxBody) u32 {
        const p = self.next_p;
        self.next_p += 1;
        return p;
    }

    fn emitFmt(self: *PtxBody, gpa: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !void {
        try self.buf.print(gpa, fmt, args);
    }
};

fn f32HexBits(val: f64) u32 {
    return @bitCast(@as(f32, @floatCast(val)));
}

fn emitUnpackBf16x2(b: *PtxBody, gpa: std.mem.Allocator, packed_r: u32, f_lo: u32, f_hi: u32) !void {
    const t0 = b.allocR();
    const t1 = b.allocR();
    try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 16;\n", .{ t0, packed_r });
    try b.emitFmt(gpa, "    mov.b32 %f{d}, %r{d};\n", .{ f_lo, t0 });
    try b.emitFmt(gpa, "    and.b32 %r{d}, %r{d}, 0xFFFF0000;\n", .{ t1, packed_r });
    try b.emitFmt(gpa, "    mov.b32 %f{d}, %r{d};\n", .{ f_hi, t1 });
}

/// Emits a vectorized global load (`v4.f32` for FP32; `v4.u32`/`v2.u32` + bitcast for BF16) into FP32 `regs`.
fn emitVecLoad(b: *PtxBody, gpa: std.mem.Allocator, ptr_reg: u32, byte_off: usize, regs: []const u32, prec: IoPrecision) !void {
    var i: usize = 0;
    switch (prec) {
        .f32 => {
            while (i + 4 <= regs.len) : (i += 4) {
                try b.emitFmt(gpa, "    ld.global.v4.f32 {{%f{d}, %f{d}, %f{d}, %f{d}}}, [%rd{d}+{d}];\n", .{
                    regs[i], regs[i + 1], regs[i + 2], regs[i + 3], ptr_reg, byte_off + i * 4,
                });
            }
            while (i < regs.len) : (i += 1) {
                try b.emitFmt(gpa, "    ld.global.f32 %f{d}, [%rd{d}+{d}];\n", .{ regs[i], ptr_reg, byte_off + i * 4 });
            }
        },
        .bf16 => {
            while (i + 8 <= regs.len) : (i += 8) {
                const p = [4]u32{ b.allocR(), b.allocR(), b.allocR(), b.allocR() };
                try b.emitFmt(gpa, "    ld.global.v4.u32 {{%r{d}, %r{d}, %r{d}, %r{d}}}, [%rd{d}+{d}];\n", .{
                    p[0], p[1], p[2], p[3], ptr_reg, byte_off + i * 2,
                });
                for (0..4) |k| try emitUnpackBf16x2(b, gpa, p[k], regs[i + 2 * k], regs[i + 2 * k + 1]);
            }
            while (i + 4 <= regs.len) : (i += 4) {
                const p0 = b.allocR();
                const p1 = b.allocR();
                try b.emitFmt(gpa, "    ld.global.v2.u32 {{%r{d}, %r{d}}}, [%rd{d}+{d}];\n", .{ p0, p1, ptr_reg, byte_off + i * 2 });
                try emitUnpackBf16x2(b, gpa, p0, regs[i], regs[i + 1]);
                try emitUnpackBf16x2(b, gpa, p1, regs[i + 2], regs[i + 3]);
            }
            while (i + 2 <= regs.len) : (i += 2) {
                const p0 = b.allocR();
                try b.emitFmt(gpa, "    ld.global.u32 %r{d}, [%rd{d}+{d}];\n", .{ p0, ptr_reg, byte_off + i * 2 });
                try emitUnpackBf16x2(b, gpa, p0, regs[i], regs[i + 1]);
            }
            while (i < regs.len) : (i += 1) {
                const t0 = b.allocR();
                try b.emitFmt(gpa, "    ld.global.u16 %r{d}, [%rd{d}+{d}];\n", .{ t0, ptr_reg, byte_off + i * 2 });
                try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 16;\n", .{ t0, t0 });
                try b.emitFmt(gpa, "    mov.b32 %f{d}, %r{d};\n", .{ regs[i], t0 });
            }
        },
    }
}

/// Emits a vectorized global store (`v4.f32` for FP32; `cvt.rn.bf16x2.f32` + `v4.u32`/`v2.u32` for BF16).
fn emitVecStore(b: *PtxBody, gpa: std.mem.Allocator, ptr_reg: u32, byte_off: usize, regs: []const u32, prec: IoPrecision) !void {
    var i: usize = 0;
    switch (prec) {
        .f32 => {
            while (i + 4 <= regs.len) : (i += 4) {
                try b.emitFmt(gpa, "    st.global.v4.f32 [%rd{d}+{d}], {{%f{d}, %f{d}, %f{d}, %f{d}}};\n", .{
                    ptr_reg, byte_off + i * 4, regs[i], regs[i + 1], regs[i + 2], regs[i + 3],
                });
            }
            while (i < regs.len) : (i += 1) {
                try b.emitFmt(gpa, "    st.global.f32 [%rd{d}+{d}], %f{d};\n", .{ ptr_reg, byte_off + i * 4, regs[i] });
            }
        },
        .bf16 => {
            while (i + 8 <= regs.len) : (i += 8) {
                const p = [4]u32{ b.allocR(), b.allocR(), b.allocR(), b.allocR() };
                for (0..4) |k| try b.emitFmt(gpa, "    cvt.rn.bf16x2.f32 %r{d}, %f{d}, %f{d};\n", .{ p[k], regs[i + 2 * k + 1], regs[i + 2 * k] });
                try b.emitFmt(gpa, "    st.global.v4.u32 [%rd{d}+{d}], {{%r{d}, %r{d}, %r{d}, %r{d}}};\n", .{
                    ptr_reg, byte_off + i * 2, p[0], p[1], p[2], p[3],
                });
            }
            while (i + 4 <= regs.len) : (i += 4) {
                const p0 = b.allocR();
                const p1 = b.allocR();
                try b.emitFmt(gpa, "    cvt.rn.bf16x2.f32 %r{d}, %f{d}, %f{d};\n", .{ p0, regs[i + 1], regs[i] });
                try b.emitFmt(gpa, "    cvt.rn.bf16x2.f32 %r{d}, %f{d}, %f{d};\n", .{ p1, regs[i + 3], regs[i + 2] });
                try b.emitFmt(gpa, "    st.global.v2.u32 [%rd{d}+{d}], {{%r{d}, %r{d}}};\n", .{ ptr_reg, byte_off + i * 2, p0, p1 });
            }
            while (i + 2 <= regs.len) : (i += 2) {
                const p0 = b.allocR();
                try b.emitFmt(gpa, "    cvt.rn.bf16x2.f32 %r{d}, %f{d}, %f{d};\n", .{ p0, regs[i + 1], regs[i] });
                try b.emitFmt(gpa, "    st.global.u32 [%rd{d}+{d}], %r{d};\n", .{ ptr_reg, byte_off + i * 2, p0 });
            }
            while (i < regs.len) : (i += 1) {
                const p0 = b.allocR();
                try b.emitFmt(gpa, "    cvt.rn.bf16x2.f32 %r{d}, %f{d}, %f{d};\n", .{ p0, regs[i], regs[i] });
                try b.emitFmt(gpa, "    st.global.u16 [%rd{d}+{d}], %r{d};\n", .{ ptr_reg, byte_off + i * 2, p0 });
            }
        },
    }
}

/// Emits scalar register-level PTX for a feed-forward sub-graph (zero global memory traffic).
/// `in_reg_lists[i]` gives the flat FP32 register list for `g.inputs[i]`.
/// Returns flat FP32 register lists for `g.outputs[0..k]`.
fn emitPureBody(
    gpa: std.mem.Allocator,
    tp: *const TypePool,
    g: *const Graph,
    b: *PtxBody,
    in_reg_lists: []const []const u32,
) PtxError![][]u32 {
    const nw = g.wires.items.len;
    const nn = g.nodes.items.len;

    // Count wire uses & detect single-use `mul` candidates for FMA fusion!
    const uses = try gpa.alloc(u32, nw);
    defer gpa.free(uses);
    @memset(uses, 0);
    for (g.nodes.items) |n| {
        for (g.nodeInputs(n)) |iw| uses[iw] += 1;
    }
    for (g.outputs.items) |ow| uses[ow] += 1;

    const const_val = try gpa.alloc(?f64, nw);
    defer gpa.free(const_val);
    @memset(const_val, null);

    const mul_def = try gpa.alloc(?[2]Wire, nw);
    defer gpa.free(mul_def);
    @memset(mul_def, null);

    const fused_mul = try gpa.alloc(bool, nn);
    defer gpa.free(fused_mul);
    @memset(fused_mul, false);

    const wire_def_node = try gpa.alloc(?usize, nw);
    defer gpa.free(wire_def_node);
    @memset(wire_def_node, null);

    for (g.nodes.items, 0..) |n, ni| {
        const ins = g.nodeInputs(n);
        const outs = g.nodeOutputs(n);
        for (outs) |ow| wire_def_node[ow] = ni;
        switch (n.op) {
            .const_real => |c| const_val[outs[0]] = c,
            .mul => {
                // Only mark as FMA-fusable if neither input is `-1.0` (negation stays `neg.f32`).
                const is_neg = (const_val[ins[0]] != null and const_val[ins[0]].? == -1.0) or
                    (const_val[ins[1]] != null and const_val[ins[1]].? == -1.0);
                if (!is_neg and uses[outs[0]] == 1) mul_def[outs[0]] = .{ ins[0], ins[1] };
            },
            .add => {
                if (mul_def[ins[0]] != null) {
                    fused_mul[wire_def_node[ins[0]].?] = true;
                } else if (mul_def[ins[1]] != null) {
                    fused_mul[wire_def_node[ins[1]].?] = true;
                }
            },
            else => {},
        }
    }

    const wregs = try gpa.alloc([]u32, nw);
    defer {
        for (wregs) |sl| if (sl.len > 0) gpa.free(sl);
        gpa.free(wregs);
    }
    @memset(wregs, &.{});

    for (g.inputs.items, 0..) |iw, i| {
        wregs[iw] = try gpa.dupe(u32, in_reg_lists[i]);
    }

    for (g.nodes.items, 0..) |n, ni| {
        if (fused_mul[ni]) continue; // Fused directly into downstream `fma.rn.f32`!
        const ins = g.nodeInputs(n);
        const outs = g.nodeOutputs(n);
        switch (n.op) {
            .const_unit => {},
            .const_real => |c| {
                const r = b.allocF();
                try b.emitFmt(gpa, "    mov.f32 %f{d}, 0f{X:0>8};\n", .{ r, f32HexBits(c) });
                wregs[outs[0]] = try gpa.dupe(u32, &.{r});
            },
            .add => {
                const r = b.allocF();
                if (mul_def[ins[0]]) |ab| {
                    try b.emitFmt(gpa, "    fma.rn.f32 %f{d}, %f{d}, %f{d}, %f{d};\n", .{ r, wregs[ab[0]][0], wregs[ab[1]][0], wregs[ins[1]][0] });
                } else if (mul_def[ins[1]]) |ab| {
                    try b.emitFmt(gpa, "    fma.rn.f32 %f{d}, %f{d}, %f{d}, %f{d};\n", .{ r, wregs[ab[0]][0], wregs[ab[1]][0], wregs[ins[0]][0] });
                } else {
                    try b.emitFmt(gpa, "    add.f32 %f{d}, %f{d}, %f{d};\n", .{ r, wregs[ins[0]][0], wregs[ins[1]][0] });
                }
                wregs[outs[0]] = try gpa.dupe(u32, &.{r});
            },
            .mul => {
                const r = b.allocF();
                if (const_val[ins[0]] != null and const_val[ins[0]].? == -1.0) {
                    try b.emitFmt(gpa, "    neg.f32 %f{d}, %f{d};\n", .{ r, wregs[ins[1]][0] });
                } else if (const_val[ins[1]] != null and const_val[ins[1]].? == -1.0) {
                    try b.emitFmt(gpa, "    neg.f32 %f{d}, %f{d};\n", .{ r, wregs[ins[0]][0] });
                } else {
                    try b.emitFmt(gpa, "    mul.f32 %f{d}, %f{d}, %f{d};\n", .{ r, wregs[ins[0]][0], wregs[ins[1]][0] });
                }
                wregs[outs[0]] = try gpa.dupe(u32, &.{r});
            },
            .rcp => {
                const r = b.allocF();
                try b.emitFmt(gpa, "    rcp.rn.f32 %f{d}, %f{d};\n", .{ r, wregs[ins[0]][0] });
                wregs[outs[0]] = try gpa.dupe(u32, &.{r});
            },
            .rsqrt => {
                const s = b.allocF();
                const r = b.allocF();
                try b.emitFmt(gpa, "    sqrt.rn.f32 %f{d}, %f{d};\n", .{ s, wregs[ins[0]][0] });
                try b.emitFmt(gpa, "    rcp.rn.f32 %f{d}, %f{d};\n", .{ r, s });
                wregs[outs[0]] = try gpa.dupe(u32, &.{r});
            },
            .exp2 => {
                const r = b.allocF();
                try b.emitFmt(gpa, "    ex2.approx.ftz.f32 %f{d}, %f{d};\n", .{ r, wregs[ins[0]][0] });
                wregs[outs[0]] = try gpa.dupe(u32, &.{r});
            },
            .log2 => {
                const r = b.allocF();
                try b.emitFmt(gpa, "    lg2.approx.ftz.f32 %f{d}, %f{d};\n", .{ r, wregs[ins[0]][0] });
                wregs[outs[0]] = try gpa.dupe(u32, &.{r});
            },
            // Zero-instruction structural wiring (pure register aliasing!)
            .pair => {
                const a = wregs[ins[0]];
                const c = wregs[ins[1]];
                const dst = try gpa.alloc(u32, a.len + c.len);
                @memcpy(dst[0..a.len], a);
                @memcpy(dst[a.len..], c);
                wregs[outs[0]] = dst;
            },
            .unpack => {
                const src = wregs[ins[0]];
                const sa = tp.flatSlots(g.wires.items[outs[0]]);
                wregs[outs[0]] = try gpa.dupe(u32, src[0..sa]);
                wregs[outs[1]] = try gpa.dupe(u32, src[sa..]);
            },
            .fst => {
                const sa = tp.flatSlots(g.wires.items[outs[0]]);
                wregs[outs[0]] = try gpa.dupe(u32, wregs[ins[0]][0..sa]);
            },
            .snd => {
                const sb = tp.flatSlots(g.wires.items[outs[0]]);
                const src = wregs[ins[0]];
                wregs[outs[0]] = try gpa.dupe(u32, src[src.len - sb ..]);
            },
            .pack_array => {
                var tot: usize = 0;
                for (ins) |iw| tot += wregs[iw].len;
                const dst = try gpa.alloc(u32, tot);
                var off: usize = 0;
                for (ins) |iw| {
                    const sl = wregs[iw];
                    @memcpy(dst[off .. off + sl.len], sl);
                    off += sl.len;
                }
                wregs[outs[0]] = dst;
            },
            .unpack_array => |len| {
                const src = wregs[ins[0]];
                const esz = src.len / @as(usize, len);
                for (0..len) |k| {
                    wregs[outs[k]] = try gpa.dupe(u32, src[k * esz .. (k + 1) * esz]);
                }
            },
            else => return error.UnsupportedOpInPtx,
        }
    }

    const res = try gpa.alloc([]u32, g.outputs.items.len);
    for (g.outputs.items, 0..) |ow, i| res[i] = try gpa.dupe(u32, wregs[ow]);
    return res;
}

/// Emits a complete, standalone `.ptx` module containing entry kernel `entry_name` for batched `g` in `D`.
/// Supports both pure feed-forward graphs (e.g. `Q-GLU` fwd & auto-bwd Lens) and single-`Scan` recurrent kernels
/// (e.g. `1D` Cayley `Scan` with FP32 register-resident state loop!).
pub fn emitKernelPtx(
    gpa: std.mem.Allocator,
    tp: *const TypePool,
    g: *const Graph,
    entry_name: []const u8,
    target: PtxTarget,
    io_prec: IoPrecision,
) PtxError![]u8 {
    const rep = try g.validate(gpa, tp);
    if (!rep.is_differentiable) return error.NotDifferentiable;
    const eb = io_prec.elemBytes();

    var body = PtxBody{};
    defer body.deinit(gpa);

    // Check if `g` is a canonical single-Scan kernel (`inputs = (h0: S, xs: X^T)`, `outputs = (hT: S, ys: Y^T)`).
    const is_top_scan = (g.nodes.items.len == 1 and g.nodes.items[0].op == .scan);

    // Compute thread index `idx = ctaid.x * ntid.x + tid.x`; guard `idx >= N`.
    try body.emitFmt(gpa, "    mov.u32 %r0, %ctaid.x;\n", .{});
    try body.emitFmt(gpa, "    mov.u32 %r1, %ntid.x;\n", .{});
    try body.emitFmt(gpa, "    mov.u32 %r2, %tid.x;\n", .{});
    try body.emitFmt(gpa, "    mad.lo.u32 %r3, %r0, %r1, %r2;\n", .{});
    try body.emitFmt(gpa, "    ld.param.u32 %r4, [N];\n", .{});
    try body.emitFmt(gpa, "    setp.ge.u32 %p0, %r3, %r4;\n", .{});
    try body.emitFmt(gpa, "    @%p0 bra EXIT;\n", .{});

    if (is_top_scan) {
        const sc = g.nodes.items[0].op.scan;
        const sg = &g.sub_graphs.items[sc.step];
        const s_slots = tp.flatSlots(g.wires.items[g.inputs.items[0]]);
        const x_elem_slots = tp.flatSlots(tp.get(g.wires.items[g.inputs.items[1]]).array.elem);
        const y_elem_slots = tp.flatSlots(tp.get(g.wires.items[g.outputs.items[1]]).array.elem);

        // Load h0 into persistent FP32 state registers `s_regs[0..s_slots]`!
        const s_regs = try gpa.alloc(u32, s_slots);
        defer gpa.free(s_regs);
        for (0..s_slots) |i| s_regs[i] = body.allocF();

        const rd_h0 = body.allocRd();
        const rd_h0_off = body.allocRd();
        try body.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_0];\n", .{rd_h0});
        try body.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r3, {d};\n", .{ rd_h0_off, s_slots * eb });
        try body.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_h0, rd_h0, rd_h0_off });
        try emitVecLoad(&body, gpa, rd_h0, 0, s_regs, io_prec);

        // Base pointers for `xs[idx, t]` and `ys[idx, t]`.
        const rd_xs = body.allocRd();
        const rd_ys = body.allocRd();
        const rd_tmp = body.allocRd();
        try body.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_1];\n", .{rd_xs});
        try body.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r3, {d};\n", .{ rd_tmp, @as(usize, sc.steps) * x_elem_slots * eb });
        try body.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_xs, rd_xs, rd_tmp });

        try body.emitFmt(gpa, "    ld.param.u64 %rd{d}, [out_1];\n", .{rd_ys});
        try body.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r3, {d};\n", .{ rd_tmp, @as(usize, sc.steps) * y_elem_slots * eb });
        try body.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_ys, rd_ys, rd_tmp });

        // Loop `r_t = 0 .. sc.steps` keeping `s_regs` live in FP32 registers!
        const r_t = body.allocR();
        const p_loop = body.allocP();
        const lbl = body.next_lbl;
        body.next_lbl += 1;
        try body.emitFmt(gpa, "    mov.u32 %r{d}, 0;\n", .{r_t});
        try body.emitFmt(gpa, "LOOP_{d}:\n", .{lbl});

        const x_regs = try gpa.alloc(u32, x_elem_slots);
        defer gpa.free(x_regs);
        for (0..x_elem_slots) |i| x_regs[i] = body.allocF();
        try emitVecLoad(&body, gpa, rd_xs, 0, x_regs, io_prec);

        const step_outs = try emitPureBody(gpa, tp, sg, &body, &.{ s_regs, x_regs });
        defer {
            for (step_outs) |sl| gpa.free(sl);
            gpa.free(step_outs);
        }
        // Carry state `h_next -> s_regs` and emit `y_t`.
        for (0..s_slots) |i| {
            try body.emitFmt(gpa, "    mov.f32 %f{d}, %f{d};\n", .{ s_regs[i], step_outs[0][i] });
        }
        try emitVecStore(&body, gpa, rd_ys, 0, step_outs[1], io_prec);

        try body.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, {d};\n", .{ rd_xs, rd_xs, x_elem_slots * eb });
        try body.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, {d};\n", .{ rd_ys, rd_ys, y_elem_slots * eb });
        try body.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, 1;\n", .{ r_t, r_t });
        try body.emitFmt(gpa, "    setp.lt.u32 %p{d}, %r{d}, {d};\n", .{ p_loop, r_t, sc.steps });
        try body.emitFmt(gpa, "    @%p{d} bra LOOP_{d};\n", .{ p_loop, lbl });

        // Store final state `hT` to `out_0[idx]`.
        const rd_hT = body.allocRd();
        try body.emitFmt(gpa, "    ld.param.u64 %rd{d}, [out_0];\n", .{rd_hT});
        try body.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_hT, rd_hT, rd_h0_off });
        try emitVecStore(&body, gpa, rd_hT, 0, s_regs, io_prec);
    } else {
        // Pure feed-forward batched kernel: load every input, evaluate fused body, store every output.
        const in_regs = try gpa.alloc([]u32, g.inputs.items.len);
        defer {
            for (in_regs) |sl| gpa.free(sl);
            gpa.free(in_regs);
        }
        for (g.inputs.items, 0..) |iw, i| {
            const w = tp.flatSlots(g.wires.items[iw]);
            in_regs[i] = try gpa.alloc(u32, w);
            for (0..w) |k| in_regs[i][k] = body.allocF();
            const rd_p = body.allocRd();
            const rd_o = body.allocRd();
            try body.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_{d}];\n", .{ rd_p, i });
            try body.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r3, {d};\n", .{ rd_o, w * eb });
            try body.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_p, rd_p, rd_o });
            try emitVecLoad(&body, gpa, rd_p, 0, in_regs[i], io_prec);
        }

        const const_in_regs = try gpa.alloc([]const u32, in_regs.len);
        defer gpa.free(const_in_regs);
        for (in_regs, 0..) |sl, i| const_in_regs[i] = sl;

        const out_regs = try emitPureBody(gpa, tp, g, &body, const_in_regs);
        defer {
            for (out_regs) |sl| gpa.free(sl);
            gpa.free(out_regs);
        }

        for (out_regs, 0..) |regs, j| {
            const w = regs.len;
            const rd_p = body.allocRd();
            const rd_o = body.allocRd();
            try body.emitFmt(gpa, "    ld.param.u64 %rd{d}, [out_{d}];\n", .{ rd_p, j });
            try body.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r3, {d};\n", .{ rd_o, w * eb });
            try body.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_p, rd_p, rd_o });
            try emitVecStore(&body, gpa, rd_p, 0, regs, io_prec);
        }
    }

    try body.emitFmt(gpa, "EXIT:\n    ret;\n", .{});

    // Assemble final `.ptx` module header + exact register declarations + body.
    var ptx: std.ArrayList(u8) = .empty;
    errdefer ptx.deinit(gpa);

    try ptx.print(gpa, "// Generated directly by Sapphire PTX Backend (zero LLVM, zero Zig NVPTX)\n", .{});
    try ptx.print(gpa, ".version {s}\n.target {s}\n.address_size 64\n\n", .{ target.ptxVersion(), target.archName() });
    try ptx.print(gpa, ".visible .entry {s}(\n", .{entry_name});
    for (0..g.inputs.items.len) |i| try ptx.print(gpa, "    .param .u64 in_{d},\n", .{i});
    for (0..g.outputs.items.len) |j| try ptx.print(gpa, "    .param .u64 out_{d},\n", .{j});
    try ptx.print(gpa, "    .param .u32 N\n)\n{{\n", .{});
    try ptx.print(gpa, "    .reg .pred %p<{d}>;\n", .{@max(@as(u32, 2), body.next_p)});
    try ptx.print(gpa, "    .reg .b32 %r<{d}>;\n", .{body.next_r});
    try ptx.print(gpa, "    .reg .u64 %rd<{d}>;\n", .{body.next_rd});
    try ptx.print(gpa, "    .reg .f32 %f<{d}>;\n\n", .{@max(@as(u32, 1), body.next_f)});
    try ptx.appendSlice(gpa, body.buf.items);
    try ptx.appendSlice(gpa, "}\n");

    return ptx.toOwnedSlice(gpa);
}
