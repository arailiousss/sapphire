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
    fp8,

    pub fn elemBytes(self: IoPrecision) usize {
        return switch (self) {
            .f32 => 4,
            .bf16 => 2,
            .fp8 => 1,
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
        .fp8 => {
            while (i + 4 <= regs.len) : (i += 4) {
                const p0 = b.allocR();
                const t0 = b.allocR();
                const t1 = b.allocR();
                try b.emitFmt(gpa, "    ld.global.u32 %r{d}, [%rd{d}+{d}];\n", .{ p0, ptr_reg, byte_off + i });
                try b.emitFmt(gpa, "    mov.b32 {{%rs0, %rs1}}, %r{d};\n", .{p0});
                try b.emitFmt(gpa, "    cvt.rn.f16x2.e4m3x2 %r{d}, %rs0;\n", .{t0});
                try b.emitFmt(gpa, "    mov.b32 {{%rs2, %rs3}}, %r{d};\n", .{t0});
                try b.emitFmt(gpa, "    cvt.f32.f16 %f{d}, %rs2;\n", .{regs[i]});
                try b.emitFmt(gpa, "    cvt.f32.f16 %f{d}, %rs3;\n", .{regs[i + 1]});
                try b.emitFmt(gpa, "    cvt.rn.f16x2.e4m3x2 %r{d}, %rs1;\n", .{t1});
                try b.emitFmt(gpa, "    mov.b32 {{%rs2, %rs3}}, %r{d};\n", .{t1});
                try b.emitFmt(gpa, "    cvt.f32.f16 %f{d}, %rs2;\n", .{regs[i + 2]});
                try b.emitFmt(gpa, "    cvt.f32.f16 %f{d}, %rs3;\n", .{regs[i + 3]});
            }
            while (i + 2 <= regs.len) : (i += 2) {
                const t0 = b.allocR();
                try b.emitFmt(gpa, "    ld.global.b16 %rs0, [%rd{d}+{d}];\n", .{ ptr_reg, byte_off + i });
                try b.emitFmt(gpa, "    cvt.rn.f16x2.e4m3x2 %r{d}, %rs0;\n", .{t0});
                try b.emitFmt(gpa, "    mov.b32 {{%rs1, %rs2}}, %r{d};\n", .{t0});
                try b.emitFmt(gpa, "    cvt.f32.f16 %f{d}, %rs1;\n", .{regs[i]});
                try b.emitFmt(gpa, "    cvt.f32.f16 %f{d}, %rs2;\n", .{regs[i + 1]});
            }
            while (i < regs.len) : (i += 1) {
                const t0 = b.allocR();
                const t1 = b.allocR();
                try b.emitFmt(gpa, "    ld.global.u8 %r{d}, [%rd{d}+{d}];\n", .{ t0, ptr_reg, byte_off + i });
                try b.emitFmt(gpa, "    cvt.u16.u32 %rs0, %r{d};\n", .{t0});
                try b.emitFmt(gpa, "    cvt.rn.f16x2.e4m3x2 %r{d}, %rs0;\n", .{t1});
                try b.emitFmt(gpa, "    mov.b32 {{%rs1, %rs2}}, %r{d};\n", .{t1});
                try b.emitFmt(gpa, "    cvt.f32.f16 %f{d}, %rs1;\n", .{regs[i]});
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
        .fp8 => {
            while (i + 4 <= regs.len) : (i += 4) {
                const p0 = b.allocR();
                try b.emitFmt(gpa, "    cvt.rn.satfinite.e4m3x2.f32 %rs0, %f{d}, %f{d};\n", .{ regs[i + 1], regs[i] });
                try b.emitFmt(gpa, "    cvt.rn.satfinite.e4m3x2.f32 %rs1, %f{d}, %f{d};\n", .{ regs[i + 3], regs[i + 2] });
                try b.emitFmt(gpa, "    mov.b32 %r{d}, {{%rs0, %rs1}};\n", .{p0});
                try b.emitFmt(gpa, "    st.global.u32 [%rd{d}+{d}], %r{d};\n", .{ ptr_reg, byte_off + i, p0 });
            }
            while (i + 2 <= regs.len) : (i += 2) {
                try b.emitFmt(gpa, "    cvt.rn.satfinite.e4m3x2.f32 %rs0, %f{d}, %f{d};\n", .{ regs[i + 1], regs[i] });
                try b.emitFmt(gpa, "    st.global.b16 [%rd{d}+{d}], %rs0;\n", .{ ptr_reg, byte_off + i });
            }
            while (i < regs.len) : (i += 1) {
                const p0 = b.allocR();
                try b.emitFmt(gpa, "    cvt.rn.satfinite.e4m3x2.f32 %rs0, %f{d}, %f{d};\n", .{ regs[i], regs[i] });
                try b.emitFmt(gpa, "    cvt.u32.u16 %r{d}, %rs0;\n", .{p0});
                try b.emitFmt(gpa, "    st.global.u8 [%rd{d}+{d}], %r{d};\n", .{ ptr_reg, byte_off + i, p0 });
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

/// Returns the CTA block size (`256` or `32`) if `g` is a 1D collective (`map`/`reduce`/`broadcast`/`max_grad`) kernel,
/// or `null` for standard elementwise / `Scan` / `Matmul` / `Embed` kernels.
pub fn collectiveLen(g: *const Graph) ?u32 {
    var found: ?u32 = null;
    for (g.nodes.items) |n| {
        const len: u32 = switch (n.op) {
            .map => |m| m.len,
            .reduce => |r| r.len,
            .max_grad => |l| l,
            .broadcast => |l| l,
            else => continue,
        };
        if (found) |prev| {
            if (prev != len) return null;
        } else found = len;
    }
    return found;
}

pub const EmbedPlan = struct {
    vocab: u32,
    dim: u32,
    is_bwd: bool,
};

/// Detects 2D table embedding forward (`index(Mat[V,D], Bits) -> R[D]`) or its exact auto-backward `R(embed)`.
pub fn embedPlan(tp: *const TypePool, g: *const Graph) ?EmbedPlan {
    if (g.inputs.items.len < 2) return null;
    const t0 = tp.get(g.wires.items[g.inputs.items[0]]);
    if (t0 != .array) return null;
    const row_t = tp.get(t0.array.elem);
    if (row_t != .array or row_t.array.elem != TypePool.REAL) return null;
    if (g.wires.items[g.inputs.items[1]] != TypePool.BITS) return null;

    var has_index = false;
    var has_scatter = false;
    for (g.nodes.items) |n| {
        switch (n.op) {
            .index => has_index = true,
            .scatter_add => has_scatter = true,
            .const_real, .broadcast => {},
            else => return null,
        }
    }
    if (!has_index) return null;
    if (!has_scatter and g.inputs.items.len == 2 and g.outputs.items.len == 1) {
        return .{ .vocab = t0.array.len, .dim = row_t.array.len, .is_bwd = false };
    }
    if (has_scatter and g.inputs.items.len == 3 and g.outputs.items.len == 2) {
        return .{ .vocab = t0.array.len, .dim = row_t.array.len, .is_bwd = true };
    }
    return null;
}

pub fn collectiveBlockDim(g: *const Graph) ?u32 {
    const l = collectiveLen(g) orelse return null;
    if (l < 32 or (l % 32) != 0) return null;
    return if (l >= 256 and (l % 256) == 0) 256 else 32;
}

pub fn isSymmetricSyrk(g: *const Graph) bool {
    if (g.nodes.items.len != 1 or g.nodes.items[0].op != .matmul) return false;
    const ins = g.nodeInputs(g.nodes.items[0]);
    const mm = g.nodes.items[0].op.matmul;
    return ins[0] == ins[1] and mm.m == mm.n and mm.trans_a != mm.trans_b;
}

pub fn matmulLaunch(g: *const Graph, batch: u32) ?struct { grid_x: u32, block_x: u32 } {
    if (g.nodes.items.len != 1 or g.nodes.items[0].op != .matmul) return null;
    const mm = g.nodes.items[0].op.matmul;
    if ((mm.m % 32) != 0 or (mm.n % 64) != 0 or (mm.k % 32) != 0) return null;
    if (isSymmetricSyrk(g)) {
        if ((mm.m % 64) != 0) return null;
        const t = mm.m / 64;
        return .{ .grid_x = batch * (t * (t + 1) / 2), .block_x = 128 };
    }
    const tm = (mm.m + 63) / 64;
    return .{ .grid_x = batch * tm * (mm.n / 64), .block_x = 128 };
}

pub fn triSolveLaunch(g: *const Graph, batch: u32) ?struct { grid_x: u32, block_x: u32 } {
    if (g.nodes.items.len != 1 or g.nodes.items[0].op != .tri_solve) return null;
    const ts = g.nodes.items[0].op.tri_solve;
    if (ts.n != 32) return null;
    return .{ .grid_x = batch * ((ts.cols + 3) / 4), .block_x = 128 };
}

pub const ScanPlan = struct {
    block_dim: u32,
    smem_bytes: u32,
};

/// Returns CTA `block_dim` & `.shared` trajectory bytes if `g` is a scan pipeline (single scan,
/// `T(scan)` RTRL, or fused fwd+rev `R(scan)` BPTT with on-chip `.shared` trajectory caching).
pub fn scanPipelinePlan(tp: *const TypePool, g: *const Graph) ?ScanPlan {
    var has_scan = false;
    for (g.nodes.items) |n| {
        switch (n.op) {
            .scan => has_scan = true,
            .pair, .unpack, .const_real, .const_unit => {},
            else => return null,
        }
    }
    if (!has_scan) return null;

    var smem_floats_per_thr: usize = 0;
    for (g.nodes.items) |n| {
        if (n.op != .scan) continue;
        const sc = n.op.scan;
        const outs = g.nodeOutputs(n);
        for (outs[1..]) |ow| {
            var is_out = false;
            for (g.outputs.items) |go| if (go == ow) {
                is_out = true;
                break;
            };
            if (!is_out) {
                const es = tp.flatSlots(tp.get(g.wires.items[ow]).array.elem);
                smem_floats_per_thr += @as(usize, sc.steps) * es;
            }
        }
    }
    if (smem_floats_per_thr == 0) return .{ .block_dim = 256, .smem_bytes = 0 };
    for ([_]u32{ 256, 128, 64, 32 }) |bs| {
        const bytes = @as(usize, bs) * smem_floats_per_thr * 4;
        if (bytes <= 49152) return .{ .block_dim = bs, .smem_bytes = @intCast(bytes) };
    }
    return null;
}

pub fn scanBlockDim(tp: *const TypePool, g: *const Graph) u32 {
    return if (scanPipelinePlan(tp, g)) |p| p.block_dim else 256;
}

fn emitTileLoadToSmem(
    b: *PtxBody,
    gpa: std.mem.Allocator,
    rd_base: u32,
    r_mn0: u32,
    r_ko: u32,
    mn_dim: u32,
    k_dim: u32,
    k_is_inner: bool,
    smem_byte_off: u32,
    r_sbase: u32,
    prec: IoPrecision,
) !void {
    const eb = prec.elemBytes();
    if (k_is_inner) {
        // Matrix is [MN, K] row-major -> store directly into smem[64][40] (stride = 80B, 16B aligned).
        const smem_stride: u32 = 80;
        const r_rsub = b.allocR();
        const r_csub = b.allocR();
        try b.emitFmt(gpa, "    shr.u32 %r{d}, %r2, 2;\n", .{r_rsub});
        try b.emitFmt(gpa, "    and.b32 %r{d}, %r2, 3;\n", .{r_csub});
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 3;\n", .{ r_csub, r_csub });
        for (0..2) |h| {
            const r_rl = b.allocR();
            const r_gr = b.allocR();
            const r_gc = b.allocR();
            const rd_off = b.allocRd();
            const rd_g = b.allocRd();
            const r_sm = b.allocR();
            const r_sc = b.allocR();
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_rl, r_rsub, h * 32 });
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_gr, r_mn0, r_rl });
            if ((mn_dim % 64) != 0) try b.emitFmt(gpa, "    min.u32 %r{d}, %r{d}, {d};\n", .{ r_gr, r_gr, mn_dim - 1 });
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_gc, r_ko, r_csub });
            try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, {d}, %r{d};\n", .{ r_gr, r_gr, k_dim, r_gc });
            try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r{d}, {d};\n", .{ rd_off, r_gr, eb });
            try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_g, rd_base, rd_off });

            const p = [4]u32{ b.allocR(), b.allocR(), b.allocR(), b.allocR() };
            if (prec == .bf16) {
                try b.emitFmt(gpa, "    ld.global.v4.u32 {{%r{d}, %r{d}, %r{d}, %r{d}}}, [%rd{d}+0];\n", .{ p[0], p[1], p[2], p[3], rd_g });
            } else {
                var fs: [8]u32 = undefined;
                for (0..8) |q| fs[q] = b.allocF();
                try b.emitFmt(gpa, "    ld.global.v4.f32 {{%f{d}, %f{d}, %f{d}, %f{d}}}, [%rd{d}+0];\n", .{ fs[0], fs[1], fs[2], fs[3], rd_g });
                try b.emitFmt(gpa, "    ld.global.v4.f32 {{%f{d}, %f{d}, %f{d}, %f{d}}}, [%rd{d}+16];\n", .{ fs[4], fs[5], fs[6], fs[7], rd_g });
                for (0..4) |q| try b.emitFmt(gpa, "    cvt.rn.bf16x2.f32 %r{d}, %f{d}, %f{d};\n", .{ p[q], fs[2 * q + 1], fs[2 * q] });
            }
            try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 1;\n", .{ r_sc, r_csub });
            try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, {d}, %r{d};\n", .{ r_sm, r_rl, smem_stride, r_sc });
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_sm, r_sm, r_sbase });
            try b.emitFmt(gpa, "    st.shared.v4.u32 [%r{d}+{d}], {{%r{d}, %r{d}, %r{d}, %r{d}}};\n", .{ r_sm, smem_byte_off, p[0], p[1], p[2], p[3] });
        }
    } else {
        // Matrix is [K, MN] row-major -> store directly 128-bit into smem[32][72] (stride = 144B, 16B aligned);
        // hardware `ldmatrix.sync.aligned.m8n8.x4.trans` transposes at 0 extra cycles!
        const smem_stride: u32 = 144;
        const r_ksub = b.allocR();
        const r_msub = b.allocR();
        try b.emitFmt(gpa, "    shr.u32 %r{d}, %r2, 3;\n", .{r_ksub});
        try b.emitFmt(gpa, "    and.b32 %r{d}, %r2, 7;\n", .{r_msub});
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 3;\n", .{ r_msub, r_msub });
        for (0..2) |h| {
            const r_kl = b.allocR();
            const r_gk = b.allocR();
            const r_gm = b.allocR();
            const rd_off = b.allocRd();
            const rd_g = b.allocRd();
            const r_sm = b.allocR();
            const r_mb = b.allocR();
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_kl, r_ksub, h * 16 });
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_gk, r_ko, r_kl });
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_gm, r_mn0, r_msub });
            if ((mn_dim % 64) != 0) try b.emitFmt(gpa, "    min.u32 %r{d}, %r{d}, {d};\n", .{ r_gm, r_gm, mn_dim - 8 });
            try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, {d}, %r{d};\n", .{ r_gk, r_gk, mn_dim, r_gm });
            try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r{d}, {d};\n", .{ rd_off, r_gk, eb });
            try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_g, rd_base, rd_off });

            const p = [4]u32{ b.allocR(), b.allocR(), b.allocR(), b.allocR() };
            if (prec == .bf16) {
                try b.emitFmt(gpa, "    ld.global.v4.u32 {{%r{d}, %r{d}, %r{d}, %r{d}}}, [%rd{d}+0];\n", .{ p[0], p[1], p[2], p[3], rd_g });
            } else {
                var fs: [8]u32 = undefined;
                for (0..8) |q| fs[q] = b.allocF();
                try b.emitFmt(gpa, "    ld.global.v4.f32 {{%f{d}, %f{d}, %f{d}, %f{d}}}, [%rd{d}+0];\n", .{ fs[0], fs[1], fs[2], fs[3], rd_g });
                try b.emitFmt(gpa, "    ld.global.v4.f32 {{%f{d}, %f{d}, %f{d}, %f{d}}}, [%rd{d}+16];\n", .{ fs[4], fs[5], fs[6], fs[7], rd_g });
                for (0..4) |q| try b.emitFmt(gpa, "    cvt.rn.bf16x2.f32 %r{d}, %f{d}, %f{d};\n", .{ p[q], fs[2 * q + 1], fs[2 * q] });
            }
            try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 1;\n", .{ r_mb, r_msub });
            try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, {d}, %r{d};\n", .{ r_sm, r_kl, smem_stride, r_mb });
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_sm, r_sm, r_sbase });
            try b.emitFmt(gpa, "    st.shared.v4.u32 [%r{d}+{d}], {{%r{d}, %r{d}, %r{d}, %r{d}}};\n", .{ r_sm, smem_byte_off, p[0], p[1], p[2], p[3] });
        }
    }
}

/// Loads a `64x64` FP8 (`e4m3`) tile into K-contiguous `smem[64][80]` (16B-aligned, 5120B).
/// When `k_is_inner` (`[MN, K]`): 2x coalesced 128-bit `ld.global.v4.u32` -> `st.shared.v4.u32`.
/// When `!k_is_inner` (`[K, MN]`): 2x coalesced `4x4` byte micro-blocks transposed in registers via `prmt.b32`.
fn emitTileLoadFp8ToSmem(
    b: *PtxBody,
    gpa: std.mem.Allocator,
    rd_base: u32,
    r_mn0: u32,
    r_ko: u32,
    mn_dim: u32,
    k_dim: u32,
    k_is_inner: bool,
    smem_byte_off: u32,
    r_sbase: u32,
) !void {
    if (k_is_inner) {
        const r_rsub = b.allocR();
        const r_csub = b.allocR();
        try b.emitFmt(gpa, "    shr.u32 %r{d}, %r2, 2;\n", .{r_rsub});
        try b.emitFmt(gpa, "    and.b32 %r{d}, %r2, 3;\n", .{r_csub});
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 4;\n", .{ r_csub, r_csub });
        for (0..2) |h| {
            const r_rl = b.allocR();
            const r_gr = b.allocR();
            const r_gc = b.allocR();
            const rd_off = b.allocRd();
            const rd_g = b.allocRd();
            const r_sm = b.allocR();
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_rl, r_rsub, h * 32 });
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_gr, r_mn0, r_rl });
            if ((mn_dim % 64) != 0) try b.emitFmt(gpa, "    min.u32 %r{d}, %r{d}, {d};\n", .{ r_gr, r_gr, mn_dim - 1 });
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_gc, r_ko, r_csub });
            try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, {d}, %r{d};\n", .{ r_gr, r_gr, k_dim, r_gc });
            try b.emitFmt(gpa, "    cvt.u64.u32 %rd{d}, %r{d};\n", .{ rd_off, r_gr });
            try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_g, rd_base, rd_off });

            const p = [4]u32{ b.allocR(), b.allocR(), b.allocR(), b.allocR() };
            try b.emitFmt(gpa, "    ld.global.v4.u32 {{%r{d}, %r{d}, %r{d}, %r{d}}}, [%rd{d}+0];\n", .{ p[0], p[1], p[2], p[3], rd_g });
            try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, 80, %r{d};\n", .{ r_sm, r_rl, r_csub });
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_sm, r_sm, r_sbase });
            try b.emitFmt(gpa, "    st.shared.v4.u32 [%r{d}+{d}], {{%r{d}, %r{d}, %r{d}, %r{d}}};\n", .{ r_sm, smem_byte_off, p[0], p[1], p[2], p[3] });
        }
    } else {
        const r_k4 = b.allocR();
        const r_m4 = b.allocR();
        try b.emitFmt(gpa, "    shr.u32 %r{d}, %r2, 4;\n", .{r_k4});
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 2;\n", .{ r_k4, r_k4 });
        try b.emitFmt(gpa, "    and.b32 %r{d}, %r2, 15;\n", .{r_m4});
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 2;\n", .{ r_m4, r_m4 });
        for (0..2) |h| {
            const r_kl = b.allocR();
            const r_gk = b.allocR();
            const r_gm = b.allocR();
            const rd_off = b.allocRd();
            const rd_g = b.allocRd();
            const r_sm = b.allocR();
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_kl, r_k4, h * 32 });
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_gk, r_ko, r_kl });
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_gm, r_mn0, r_m4 });
            if ((mn_dim % 64) != 0) try b.emitFmt(gpa, "    min.u32 %r{d}, %r{d}, {d};\n", .{ r_gm, r_gm, mn_dim - 4 });
            try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, {d}, %r{d};\n", .{ r_gk, r_gk, mn_dim, r_gm });
            try b.emitFmt(gpa, "    cvt.u64.u32 %rd{d}, %r{d};\n", .{ rd_off, r_gk });
            try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_g, rd_base, rd_off });

            const p = [4]u32{ b.allocR(), b.allocR(), b.allocR(), b.allocR() };
            const t = [4]u32{ b.allocR(), b.allocR(), b.allocR(), b.allocR() };
            for (0..4) |row| {
                try b.emitFmt(gpa, "    ld.global.u32 %r{d}, [%rd{d}+{d}];\n", .{ p[row], rd_g, row * @as(usize, mn_dim) });
            }
            try b.emitFmt(gpa, "    prmt.b32 %r{d}, %r{d}, %r{d}, 0x5140;\n", .{ t[0], p[0], p[1] });
            try b.emitFmt(gpa, "    prmt.b32 %r{d}, %r{d}, %r{d}, 0x7362;\n", .{ t[1], p[0], p[1] });
            try b.emitFmt(gpa, "    prmt.b32 %r{d}, %r{d}, %r{d}, 0x5140;\n", .{ t[2], p[2], p[3] });
            try b.emitFmt(gpa, "    prmt.b32 %r{d}, %r{d}, %r{d}, 0x7362;\n", .{ t[3], p[2], p[3] });
            try b.emitFmt(gpa, "    prmt.b32 %r{d}, %r{d}, %r{d}, 0x5410;\n", .{ p[0], t[0], t[2] });
            try b.emitFmt(gpa, "    prmt.b32 %r{d}, %r{d}, %r{d}, 0x7632;\n", .{ p[1], t[0], t[2] });
            try b.emitFmt(gpa, "    prmt.b32 %r{d}, %r{d}, %r{d}, 0x5410;\n", .{ p[2], t[1], t[3] });
            try b.emitFmt(gpa, "    prmt.b32 %r{d}, %r{d}, %r{d}, 0x7632;\n", .{ p[3], t[1], t[3] });

            try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, 80, %r{d};\n", .{ r_sm, r_m4, r_kl });
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_sm, r_sm, r_sbase });
            for (0..4) |row| {
                try b.emitFmt(gpa, "    st.shared.u32 [%r{d}+{d}], %r{d};\n", .{ r_sm, smem_byte_off + @as(u32, @intCast(row)) * 80, p[row] });
            }
        }
    }
}

/// Emits a 64x64x32 tiled Tensor Core `mma.sync.aligned.m16n8k16` + `ldmatrix.sync.aligned.m8n8.x4` GEMM kernel
/// (4 warps = 128 threads, 10 KiB smem, 128-bit coalesced global/shared I/O for ALL 4 layouts, 0 spills sm_120a & sm_86!).
/// Supports zero-op `SYRK` (`is_syrk`), fused residual epilogue `C = A·B + res_scale * D` (`has_residual`).
fn emitMatmulTensorCoreBody(
    gpa: std.mem.Allocator,
    b: *PtxBody,
    mm: @FieldType(graph_mod.Op, "matmul"),
    prec: IoPrecision,
    is_syrk: bool,
    res_scale: ?f64,
) PtxError!void {
    const eb = prec.elemBytes();
    const is_fp8 = (prec == .fp8);
    const a_k_smem = !mm.trans_a or is_fp8;
    const b_k_smem = mm.trans_b or is_fp8;
    const bk: u32 = if (is_fp8) 64 else 32;
    const tiles_n = mm.n / 64;
    const tiles_mn = if (is_syrk) tiles_n * (tiles_n + 1) / 2 else ((mm.m + 63) / 64) * tiles_n;

    // Decode 1D CTA id into (batch_idx, tile_m, tile_n); guard batch_idx >= N.
    const r_batch = b.allocR();
    const r_rem = b.allocR();
    const r_tm = b.allocR();
    const r_tn = b.allocR();
    const r_m0 = b.allocR();
    const r_n0 = b.allocR();
    try b.emitFmt(gpa, "    mov.u32 %r0, %ctaid.x;\n", .{});
    try b.emitFmt(gpa, "    mov.u32 %r2, %tid.x;\n", .{});
    try b.emitFmt(gpa, "    ld.param.u32 %r4, [N];\n", .{});
    try b.emitFmt(gpa, "    div.u32 %r{d}, %r0, {d};\n", .{ r_batch, tiles_mn });
    try b.emitFmt(gpa, "    setp.ge.u32 %p0, %r{d}, %r4;\n", .{r_batch});
    try b.emitFmt(gpa, "    @%p0 bra EXIT;\n", .{});
    try b.emitFmt(gpa, "    rem.u32 %r{d}, %r0, {d};\n", .{ r_rem, tiles_mn });
    if (is_syrk) {
        // Exact branch-free rectangular fold of upper triangle `0 <= tm <= tn < tiles_n`.
        const r_rr = b.allocR();
        const r_cc = b.allocR();
        const r_tml = b.allocR();
        const r_tnl = b.allocR();
        const p_up = b.allocP();
        if ((tiles_n % 2) == 0) {
            const r_tnh = b.allocR();
            try b.emitFmt(gpa, "    div.u32 %r{d}, %r{d}, {d};\n", .{ r_rr, r_rem, tiles_n + 1 });
            try b.emitFmt(gpa, "    rem.u32 %r{d}, %r{d}, {d};\n", .{ r_cc, r_rem, tiles_n + 1 });
            try b.emitFmt(gpa, "    setp.gt.u32 %p{d}, %r{d}, %r{d};\n", .{ p_up, r_cc, r_rr });
            try b.emitFmt(gpa, "    sub.u32 %r{d}, {d}, %r{d};\n", .{ r_tml, tiles_n - 1, r_rr });
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_tnl, r_tml, r_cc });
            try b.emitFmt(gpa, "    sub.u32 %r{d}, %r{d}, 1;\n", .{ r_tnh, r_cc });
            try b.emitFmt(gpa, "    selp.u32 %r{d}, %r{d}, %r{d}, %p{d};\n", .{ r_tm, r_rr, r_tml, p_up });
            try b.emitFmt(gpa, "    selp.u32 %r{d}, %r{d}, %r{d}, %p{d};\n", .{ r_tn, r_tnh, r_tnl, p_up });
        } else {
            try b.emitFmt(gpa, "    div.u32 %r{d}, %r{d}, {d};\n", .{ r_rr, r_rem, tiles_n });
            try b.emitFmt(gpa, "    rem.u32 %r{d}, %r{d}, {d};\n", .{ r_cc, r_rem, tiles_n });
            try b.emitFmt(gpa, "    setp.ge.u32 %p{d}, %r{d}, %r{d};\n", .{ p_up, r_cc, r_rr });
            try b.emitFmt(gpa, "    sub.u32 %r{d}, {d}, %r{d};\n", .{ r_tml, tiles_n, r_rr });
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_tnl, r_tml, r_cc });
            try b.emitFmt(gpa, "    selp.u32 %r{d}, %r{d}, %r{d}, %p{d};\n", .{ r_tm, r_rr, r_tml, p_up });
            try b.emitFmt(gpa, "    selp.u32 %r{d}, %r{d}, %r{d}, %p{d};\n", .{ r_tn, r_cc, r_tnl, p_up });
        }
    } else {
        try b.emitFmt(gpa, "    div.u32 %r{d}, %r{d}, {d};\n", .{ r_tm, r_rem, tiles_n });
        try b.emitFmt(gpa, "    rem.u32 %r{d}, %r{d}, {d};\n", .{ r_tn, r_rem, tiles_n });
    }
    try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 6;\n", .{ r_m0, r_tm });
    try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 6;\n", .{ r_n0, r_tn });

    // Batch-adjusted global base pointers for A, B, C (SYRK shares in_0!).
    const rd_a = b.allocRd();
    const rd_c = b.allocRd();
    const rd_boff = b.allocRd();
    try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_0];\n", .{rd_a});
    try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r{d}, {d};\n", .{ rd_boff, r_batch, @as(usize, mm.m) * @as(usize, mm.k) * eb });
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_a, rd_a, rd_boff });

    const rd_b = if (is_syrk) rd_a else blk: {
        const rb = b.allocRd();
        try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_1];\n", .{rb});
        try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r{d}, {d};\n", .{ rd_boff, r_batch, @as(usize, mm.k) * @as(usize, mm.n) * eb });
        try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rb, rb, rd_boff });
        break :blk rb;
    };

    try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [out_0];\n", .{rd_c});
    try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r{d}, {d};\n", .{ rd_boff, r_batch, @as(usize, mm.m) * @as(usize, mm.n) * eb });
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_c, rd_c, rd_boff });

    var rd_d: u32 = 0;
    if (res_scale != null) {
        rd_d = b.allocRd();
        const res_param: usize = if (is_syrk) 1 else 2;
        try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_{d}];\n", .{ rd_d, res_param });
        try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_d, rd_d, rd_boff });
    }

    // Warp / lane / MMA coordinates (`2x2` warp grid over 64x64 tile: each warp computes 32x32).
    const r_warp = b.allocR();
    const r_lane = b.allocR();
    const r_grp = b.allocR();
    const r_tidx = b.allocR();
    const r_wm = b.allocR();
    const r_wn = b.allocR();
    const r_sbase = b.allocR();
    try b.emitFmt(gpa, "    shr.u32 %r{d}, %r2, 5;\n", .{r_warp});
    try b.emitFmt(gpa, "    and.b32 %r{d}, %r2, 31;\n", .{r_lane});
    try b.emitFmt(gpa, "    shr.u32 %r{d}, %r{d}, 2;\n", .{ r_grp, r_lane });
    try b.emitFmt(gpa, "    and.b32 %r{d}, %r{d}, 3;\n", .{ r_tidx, r_lane });
    try b.emitFmt(gpa, "    shr.u32 %r{d}, %r{d}, 1;\n", .{ r_wm, r_warp });
    try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 5;\n", .{ r_wm, r_wm });
    try b.emitFmt(gpa, "    and.b32 %r{d}, %r{d}, 1;\n", .{ r_wn, r_warp });
    try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 5;\n", .{ r_wn, r_wn });
    try b.emitFmt(gpa, "    mov.u32 %r{d}, smem;\n", .{r_sbase});

    // Precompute per-lane `ldmatrix.x4` base shared pointers for A (`+0`) and B (`+5120`).
    const r_ldm_a = b.allocR();
    const r_ldm_b = b.allocR();
    const r_l7 = b.allocR();
    const r_l15 = b.allocR();
    const r_lhi = b.allocR();
    const r_lmid = b.allocR();
    try b.emitFmt(gpa, "    and.b32 %r{d}, %r{d}, 7;\n", .{ r_l7, r_lane });
    try b.emitFmt(gpa, "    and.b32 %r{d}, %r{d}, 15;\n", .{ r_l15, r_lane });
    try b.emitFmt(gpa, "    shr.u32 %r{d}, %r{d}, 4;\n", .{ r_lhi, r_lane });
    try b.emitFmt(gpa, "    shr.u32 %r{d}, %r{d}, 3;\n", .{ r_lmid, r_lane });
    try b.emitFmt(gpa, "    and.b32 %r{d}, %r{d}, 1;\n", .{ r_lmid, r_lmid });

    if (a_k_smem) {
        // A in smem[64][80B] (K-contiguous): row = wm + (lane & 15), col_bytes = (lane >> 4) * 16
        const r_ra = b.allocR();
        const r_ca = b.allocR();
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_ra, r_wm, r_l15 });
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 4;\n", .{ r_ca, r_lhi });
        try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, 80, %r{d};\n", .{ r_ldm_a, r_ra, r_ca });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_ldm_a, r_ldm_a, r_sbase });
    } else {
        // A in smem[32][72] (144B): k = (lane & 7) + (lane >> 4)*8, m_bytes = (wm + ((lane>>3)&1)*8) * 2
        const r_ka = b.allocR();
        const r_ma = b.allocR();
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 3;\n", .{ r_ka, r_lhi });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_ka, r_ka, r_l7 });
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 3;\n", .{ r_ma, r_lmid });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_ma, r_ma, r_wm });
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 1;\n", .{ r_ma, r_ma });
        try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, 144, %r{d};\n", .{ r_ldm_a, r_ka, r_ma });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_ldm_a, r_ldm_a, r_sbase });
    }

    if (b_k_smem) {
        // B in smem[64][80B] (K-contiguous) at +5120: n = wn + (lane & 7) + (lane >> 4)*8, k_bytes = ((lane>>3)&1) * 16
        const r_nb = b.allocR();
        const r_kb = b.allocR();
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 3;\n", .{ r_nb, r_lhi });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_nb, r_nb, r_l7 });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_nb, r_nb, r_wn });
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 4;\n", .{ r_kb, r_lmid });
        try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, 80, %r{d};\n", .{ r_ldm_b, r_nb, r_kb });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_ldm_b, r_ldm_b, r_sbase });
    } else {
        // B in smem[32][72] (144B) at +5120: k = (lane & 15), n_bytes = (wn + (lane >> 4)*8) * 2
        const r_nb = b.allocR();
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 3;\n", .{ r_nb, r_lhi });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_nb, r_nb, r_wn });
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 1;\n", .{ r_nb, r_nb });
        try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, 144, %r{d};\n", .{ r_ldm_b, r_l15, r_nb });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_ldm_b, r_ldm_b, r_sbase });
    }

    // Zero 32 FP32 accumulator registers `c[mi][ni][0..3]`.
    var acc: [2][4][4]u32 = undefined;
    for (0..2) |mi| {
        for (0..4) |ni| {
            for (0..4) |q| {
                acc[mi][ni][q] = b.allocF();
                try b.emitFmt(gpa, "    mov.f32 %f{d}, 0f00000000;\n", .{acc[mi][ni][q]});
            }
        }
    }

    // Main K-tile loop (`ko = 0 .. mm.k` step `32`).
    const r_ko = b.allocR();
    const p_k = b.allocP();
    try b.emitFmt(gpa, "    mov.u32 %r{d}, 0;\n", .{r_ko});
    try b.emitFmt(gpa, "K_LOOP:\n", .{});

    if (is_fp8) {
        try emitTileLoadFp8ToSmem(b, gpa, rd_a, r_m0, r_ko, mm.m, mm.k, !mm.trans_a, 0, r_sbase);
        try emitTileLoadFp8ToSmem(b, gpa, rd_b, r_n0, r_ko, mm.n, mm.k, mm.trans_b, 5120, r_sbase);
    } else {
        try emitTileLoadToSmem(b, gpa, rd_a, r_m0, r_ko, mm.m, mm.k, !mm.trans_a, 0, r_sbase, prec);
        try emitTileLoadToSmem(b, gpa, rd_b, r_n0, r_ko, mm.n, mm.k, mm.trans_b, 5120, r_sbase, prec);
    }
    try b.emitFmt(gpa, "    bar.sync 0;\n", .{});

    // Two k-steps (32B each: k=16 BF16 or k=32 FP8) using 4 hardware `ldmatrix.x4` loads + 16 Tensor Core `mma.sync` ops!
    var a_reg: [2][4]u32 = undefined;
    var b_reg: [4][2]u32 = undefined;
    for (0..2) |mi| for (0..4) |q| {
        a_reg[mi][q] = b.allocR();
    };
    for (0..4) |ni| for (0..2) |q| {
        b_reg[ni][q] = b.allocR();
    };

    const a_op: []const u8 = if (a_k_smem) "ldmatrix.sync.aligned.m8n8.x4.shared.b16" else "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16";
    const b_op: []const u8 = if (b_k_smem) "ldmatrix.sync.aligned.m8n8.x4.shared.b16" else "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16";
    const mma_op: []const u8 = if (is_fp8)
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"
    else
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";
    const r_addr = b.allocR();

    for ([_]u32{ 0, 16 }) |kk| {
        for (0..2) |mi| {
            const off_a: u32 = if (a_k_smem)
                @as(u32, @intCast(mi)) * 16 * 80 + kk * 2
            else
                kk * 144 + @as(u32, @intCast(mi)) * 16 * 2;
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_addr, r_ldm_a, off_a });
            try b.emitFmt(gpa, "    {s} {{%r{d}, %r{d}, %r{d}, %r{d}}}, [%r{d}];\n", .{
                a_op, a_reg[mi][0], a_reg[mi][1], a_reg[mi][2], a_reg[mi][3], r_addr,
            });
        }
        for (0..2) |ni2| {
            const off_b: u32 = 5120 + (if (b_k_smem)
                @as(u32, @intCast(ni2)) * 16 * 80 + kk * 2
            else
                kk * 144 + @as(u32, @intCast(ni2)) * 16 * 2);
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_addr, r_ldm_b, off_b });
            try b.emitFmt(gpa, "    {s} {{%r{d}, %r{d}, %r{d}, %r{d}}}, [%r{d}];\n", .{
                b_op, b_reg[ni2 * 2][0], b_reg[ni2 * 2][1], b_reg[ni2 * 2 + 1][0], b_reg[ni2 * 2 + 1][1], r_addr,
            });
        }
        for (0..2) |mi| {
            for (0..4) |ni| {
                const d = acc[mi][ni];
                const af = a_reg[mi];
                const bf = b_reg[ni];
                try b.emitFmt(gpa, "    {s} {{%f{d}, %f{d}, %f{d}, %f{d}}}, {{%r{d}, %r{d}, %r{d}, %r{d}}}, {{%r{d}, %r{d}}}, {{%f{d}, %f{d}, %f{d}, %f{d}}};\n", .{
                    mma_op, d[0], d[1], d[2], d[3], af[0], af[1], af[2], af[3], bf[0], bf[1], d[0], d[1], d[2], d[3],
                });
            }
        }
    }

    try b.emitFmt(gpa, "    bar.sync 0;\n", .{});
    try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_ko, r_ko, bk });
    try b.emitFmt(gpa, "    setp.lt.u32 %p{d}, %r{d}, {d};\n", .{ p_k, r_ko, mm.k });
    try b.emitFmt(gpa, "    @%p{d} bra K_LOOP;\n", .{p_k});

    // Epilogue: store 32 FP32 accumulators to C[batch, M, N] (`v2.f32` or `cvt.rn.bf16x2.f32` + `u32`).
    const r_wmg = b.allocR();
    const r_rbase = b.allocR();
    const r_cbase = b.allocR();
    const r_t2 = b.allocR();
    try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_wmg, r_wm, r_grp });
    try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_rbase, r_m0, r_wmg });
    if ((mm.m % 64) != 0) {
        const p_moob = b.allocP();
        try b.emitFmt(gpa, "    setp.ge.u32 %p{d}, %r{d}, {d};\n", .{ p_moob, r_rbase, mm.m });
        try b.emitFmt(gpa, "    @%p{d} bra EXIT;\n", .{p_moob});
    }
    try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 1;\n", .{ r_t2, r_tidx });
    try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_cbase, r_n0, r_wn });
    try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_cbase, r_cbase, r_t2 });

    const r_pack = b.allocR();
    var f_rscale: u32 = 0;
    if (res_scale) |rs| {
        if (rs != 1.0) {
            f_rscale = b.allocF();
            try b.emitFmt(gpa, "    mov.f32 %f{d}, 0f{X:0>8};\n", .{ f_rscale, f32HexBits(rs) });
        }
    }
    for (0..2) |mi| {
        const r_row0 = b.allocR();
        const r_row1 = b.allocR();
        const rd_p0 = b.allocRd();
        const rd_p1 = b.allocRd();
        const rd_t0 = b.allocRd();
        const rd_t1 = b.allocRd();
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_row0, r_rbase, mi * 16 });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, 8;\n", .{ r_row1, r_row0 });
        try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, {d}, %r{d};\n", .{ r_row0, r_row0, mm.n, r_cbase });
        try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r{d}, {d};\n", .{ rd_t0, r_row0, eb });
        try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_p0, rd_c, rd_t0 });
        try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, {d}, %r{d};\n", .{ r_row1, r_row1, mm.n, r_cbase });
        try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r{d}, {d};\n", .{ rd_t1, r_row1, eb });
        try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_p1, rd_c, rd_t1 });

        var rd_d0: u32 = 0;
        var rd_d1: u32 = 0;
        if (res_scale != null) {
            rd_d0 = b.allocRd();
            rd_d1 = b.allocRd();
            try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_d0, rd_d, rd_t0 });
            try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_d1, rd_d, rd_t1 });
        }

        for (0..4) |ni| {
            const d = acc[mi][ni];
            const col_byte_off = ni * 8 * eb;
            if (res_scale) |rs| {
                const fr = [4]u32{ b.allocF(), b.allocF(), b.allocF(), b.allocF() };
                try emitVecLoad(b, gpa, rd_d0, col_byte_off, fr[0..2], prec);
                try emitVecLoad(b, gpa, rd_d1, col_byte_off, fr[2..4], prec);
                for (0..4) |q| {
                    if (rs == 1.0) {
                        try b.emitFmt(gpa, "    add.f32 %f{d}, %f{d}, %f{d};\n", .{ d[q], d[q], fr[q] });
                    } else {
                        try b.emitFmt(gpa, "    fma.rn.f32 %f{d}, %f{d}, %f{d}, %f{d};\n", .{ d[q], f_rscale, fr[q], d[q] });
                    }
                }
            }
            if (prec == .fp8) {
                try b.emitFmt(gpa, "    cvt.rn.satfinite.e4m3x2.f32 %rs0, %f{d}, %f{d};\n", .{ d[1], d[0] });
                try b.emitFmt(gpa, "    st.global.b16 [%rd{d}+{d}], %rs0;\n", .{ rd_p0, col_byte_off });
                try b.emitFmt(gpa, "    cvt.rn.satfinite.e4m3x2.f32 %rs0, %f{d}, %f{d};\n", .{ d[3], d[2] });
                try b.emitFmt(gpa, "    st.global.b16 [%rd{d}+{d}], %rs0;\n", .{ rd_p1, col_byte_off });
            } else if (prec == .bf16) {
                try b.emitFmt(gpa, "    cvt.rn.bf16x2.f32 %r{d}, %f{d}, %f{d};\n", .{ r_pack, d[1], d[0] });
                try b.emitFmt(gpa, "    st.global.u32 [%rd{d}+{d}], %r{d};\n", .{ rd_p0, col_byte_off, r_pack });
                try b.emitFmt(gpa, "    cvt.rn.bf16x2.f32 %r{d}, %f{d}, %f{d};\n", .{ r_pack, d[3], d[2] });
                try b.emitFmt(gpa, "    st.global.u32 [%rd{d}+{d}], %r{d};\n", .{ rd_p1, col_byte_off, r_pack });
            } else {
                try b.emitFmt(gpa, "    st.global.v2.f32 [%rd{d}+{d}], {{%f{d}, %f{d}}};\n", .{ rd_p0, col_byte_off, d[0], d[1] });
                try b.emitFmt(gpa, "    st.global.v2.f32 [%rd{d}+{d}], {{%f{d}, %f{d}}};\n", .{ rd_p1, col_byte_off, d[2], d[3] });
            }
        }
    }

    // SYRK symmetric mirror: for off-diagonal tiles (tm < tn), also write lower triangle C[col, row]!
    if (is_syrk) {
        const p_diag = b.allocP();
        try b.emitFmt(gpa, "    setp.eq.u32 %p{d}, %r{d}, %r{d};\n", .{ p_diag, r_tm, r_tn });
        try b.emitFmt(gpa, "    @%p{d} bra EXIT;\n", .{p_diag});
        const r_mc = b.allocR();
        const r_mr = b.allocR();
        const r_idx = b.allocR();
        const rd_m0 = b.allocRd();
        const rd_m1 = b.allocRd();
        const rd_mt = b.allocRd();
        const row_stride_bytes: usize = @as(usize, mm.n) * eb;
        for (0..4) |ni| {
            try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_mc, r_cbase, ni * 8 });
            for (0..2) |mi| {
                const d = acc[mi][ni];
                try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_mr, r_rbase, mi * 16 });
                try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, {d}, %r{d};\n", .{ r_idx, r_mc, mm.n, r_mr });
                try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r{d}, {d};\n", .{ rd_mt, r_idx, eb });
                try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_m0, rd_c, rd_mt });
                try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, {d};\n", .{ rd_m1, rd_m0, row_stride_bytes });
                if (prec == .fp8) {
                    try b.emitFmt(gpa, "    cvt.rn.satfinite.e4m3x2.f32 %rs0, %f{d}, %f{d};\n", .{ d[1], d[0] });
                    try b.emitFmt(gpa, "    cvt.u32.u16 %r{d}, %rs0;\n", .{r_pack});
                    try b.emitFmt(gpa, "    st.global.u8 [%rd{d}+0], %r{d};\n", .{ rd_m0, r_pack });
                    try b.emitFmt(gpa, "    shr.u32 %r{d}, %r{d}, 8;\n", .{ r_pack, r_pack });
                    try b.emitFmt(gpa, "    st.global.u8 [%rd{d}+0], %r{d};\n", .{ rd_m1, r_pack });
                    try b.emitFmt(gpa, "    cvt.rn.satfinite.e4m3x2.f32 %rs0, %f{d}, %f{d};\n", .{ d[3], d[2] });
                    try b.emitFmt(gpa, "    cvt.u32.u16 %r{d}, %rs0;\n", .{r_pack});
                    try b.emitFmt(gpa, "    st.global.u8 [%rd{d}+8], %r{d};\n", .{ rd_m0, r_pack });
                    try b.emitFmt(gpa, "    shr.u32 %r{d}, %r{d}, 8;\n", .{ r_pack, r_pack });
                    try b.emitFmt(gpa, "    st.global.u8 [%rd{d}+8], %r{d};\n", .{ rd_m1, r_pack });
                } else if (prec == .bf16) {
                    try b.emitFmt(gpa, "    cvt.rn.bf16x2.f32 %r{d}, %f{d}, %f{d};\n", .{ r_pack, d[1], d[0] });
                    try b.emitFmt(gpa, "    mov.b32 {{%rs0, %rs1}}, %r{d};\n", .{r_pack});
                    try b.emitFmt(gpa, "    st.global.b16 [%rd{d}+0], %rs0;\n", .{rd_m0});
                    try b.emitFmt(gpa, "    st.global.b16 [%rd{d}+0], %rs1;\n", .{rd_m1});
                    try b.emitFmt(gpa, "    cvt.rn.bf16x2.f32 %r{d}, %f{d}, %f{d};\n", .{ r_pack, d[3], d[2] });
                    try b.emitFmt(gpa, "    mov.b32 {{%rs0, %rs1}}, %r{d};\n", .{r_pack});
                    try b.emitFmt(gpa, "    st.global.b16 [%rd{d}+16], %rs0;\n", .{rd_m0});
                    try b.emitFmt(gpa, "    st.global.b16 [%rd{d}+16], %rs1;\n", .{rd_m1});
                } else {
                    try b.emitFmt(gpa, "    st.global.f32 [%rd{d}+0], %f{d};\n", .{ rd_m0, d[0] });
                    try b.emitFmt(gpa, "    st.global.f32 [%rd{d}+0], %f{d};\n", .{ rd_m1, d[1] });
                    try b.emitFmt(gpa, "    st.global.f32 [%rd{d}+32], %f{d};\n", .{ rd_m0, d[2] });
                    try b.emitFmt(gpa, "    st.global.f32 [%rd{d}+32], %f{d};\n", .{ rd_m1, d[3] });
                }
            }
        }
    }
}

fn emitCoalescedLoad(
    b: *PtxBody,
    gpa: std.mem.Allocator,
    param_idx: usize,
    rd_row_off: u32,
    bs: u32,
    regs: []const u32,
    prec: IoPrecision,
) !void {
    const eb = prec.elemBytes();
    const k: u32 = @intCast(regs.len);
    const vec: u32 = if (prec == .bf16 and (k % 8) == 0) 8 else if ((k % 4) == 0) 4 else if (prec == .bf16 and (k % 2) == 0) 2 else 1;
    const chunks = k / vec;
    const rd_base = b.allocRd();
    const rd_t = b.allocRd();
    const rd_addr = b.allocRd();
    try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_{d}];\n", .{ rd_base, param_idx });
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_base, rd_base, rd_row_off });
    try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r2, {d};\n", .{ rd_t, @as(usize, vec) * eb });
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_addr, rd_base, rd_t });
    for (0..chunks) |c| {
        try emitVecLoad(b, gpa, rd_addr, c * @as(usize, bs) * @as(usize, vec) * eb, regs[c * vec .. (c + 1) * vec], prec);
    }
}

fn emitCoalescedStore(
    b: *PtxBody,
    gpa: std.mem.Allocator,
    param_idx: usize,
    rd_row_off: u32,
    bs: u32,
    regs: []const u32,
    prec: IoPrecision,
) !void {
    const eb = prec.elemBytes();
    const k: u32 = @intCast(regs.len);
    const vec: u32 = if (prec == .bf16 and (k % 8) == 0) 8 else if ((k % 4) == 0) 4 else if (prec == .bf16 and (k % 2) == 0) 2 else 1;
    const chunks = k / vec;
    const rd_base = b.allocRd();
    const rd_t = b.allocRd();
    const rd_addr = b.allocRd();
    try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [out_{d}];\n", .{ rd_base, param_idx });
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_base, rd_base, rd_row_off });
    try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r2, {d};\n", .{ rd_t, @as(usize, vec) * eb });
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_addr, rd_base, rd_t });
    for (0..chunks) |c| {
        try emitVecStore(b, gpa, rd_addr, c * @as(usize, bs) * @as(usize, vec) * eb, regs[c * vec .. (c + 1) * vec], prec);
    }
}

/// Emits a 4-warp (`128`-thread) warp-shuffle `shfl.sync.idx.b32` unit lower/upper-triangular linear solver
/// `(I + tril_1(L)) W = R` (`N = 32`, arbitrary `cols`, `4.2 KiB` bank-conflict-free `.shared`, `0` spills!).
fn emitTriSolve32KernelBody(
    gpa: std.mem.Allocator,
    b: *PtxBody,
    ts: @FieldType(graph_mod.Op, "tri_solve"),
    prec: IoPrecision,
) PtxError!void {
    const eb = prec.elemBytes();
    const col_tiles = (ts.cols + 3) / 4;
    const r_batch = b.allocR();
    const r_ct = b.allocR();
    const r_warp = b.allocR();
    const r_lane = b.allocR();
    const r_col = b.allocR();
    try b.emitFmt(gpa, "    mov.u32 %r0, %ctaid.x;\n", .{});
    try b.emitFmt(gpa, "    mov.u32 %r2, %tid.x;\n", .{});
    try b.emitFmt(gpa, "    ld.param.u32 %r4, [N];\n", .{});
    try b.emitFmt(gpa, "    div.u32 %r{d}, %r0, {d};\n", .{ r_batch, col_tiles });
    try b.emitFmt(gpa, "    setp.ge.u32 %p0, %r{d}, %r4;\n", .{r_batch});
    try b.emitFmt(gpa, "    @%p0 bra EXIT;\n", .{});
    try b.emitFmt(gpa, "    rem.u32 %r{d}, %r0, {d};\n", .{ r_ct, col_tiles });
    try b.emitFmt(gpa, "    shr.u32 %r{d}, %r2, 5;\n", .{r_warp});
    try b.emitFmt(gpa, "    and.b32 %r{d}, %r2, 31;\n", .{r_lane});
    try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, 4, %r{d};\n", .{ r_col, r_ct, r_warp });

    // Cooperatively load `L[32][32]` into bank-conflict-free `smem[32][33]` (stride = 132B, 128 threads x 8 elems = 1024).
    const rd_l = b.allocRd();
    const rd_bo = b.allocRd();
    const r_sb = b.allocR();
    try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_0];\n", .{rd_l});
    try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r{d}, {d};\n", .{ rd_bo, r_batch, @as(usize, 32 * 32) * eb });
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_l, rd_l, rd_bo });
    try b.emitFmt(gpa, "    mov.u32 %r{d}, smem;\n", .{r_sb});

    const r_li = b.allocR();
    const r_lr = b.allocR();
    const r_lc = b.allocR();
    const rd_lo = b.allocRd();
    const rd_lp = b.allocRd();
    const r_so = b.allocR();
    const f_lv = b.allocF();
    for (0..8) |u| {
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r2, {d};\n", .{ r_li, u * 128 });
        try b.emitFmt(gpa, "    shr.u32 %r{d}, %r{d}, 5;\n", .{ r_lr, r_li });
        try b.emitFmt(gpa, "    and.b32 %r{d}, %r{d}, 31;\n", .{ r_lc, r_li });
        try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r{d}, {d};\n", .{ rd_lo, r_li, eb });
        try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_lp, rd_l, rd_lo });
        try emitVecLoad(b, gpa, rd_lp, 0, &.{f_lv}, prec);
        try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, 132, %r{d};\n", .{ r_so, r_lr, r_sb });
        try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, 4, %r{d};\n", .{ r_so, r_lc, r_so });
        try b.emitFmt(gpa, "    st.shared.f32 [%r{d}], %f{d};\n", .{ r_so, f_lv });
    }
    try b.emitFmt(gpa, "    bar.sync 0;\n", .{});

    const p_coob = b.allocP();
    try b.emitFmt(gpa, "    setp.ge.u32 %p{d}, %r{d}, {d};\n", .{ p_coob, r_col, ts.cols });
    try b.emitFmt(gpa, "    @%p{d} bra EXIT;\n", .{p_coob});

    // Load `f_w = R[batch, lane, col]`.
    const rd_r = b.allocRd();
    const rd_w = b.allocRd();
    const r_el = b.allocR();
    const rd_eo = b.allocRd();
    const f_w = b.allocF();
    try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_1];\n", .{rd_r});
    try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [out_0];\n", .{rd_w});
    try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r{d}, {d};\n", .{ rd_bo, r_batch, @as(usize, 32) * @as(usize, ts.cols) * eb });
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_r, rd_r, rd_bo });
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_w, rd_w, rd_bo });
    try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, {d}, %r{d};\n", .{ r_el, r_lane, ts.cols, r_col });
    try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r{d}, {d};\n", .{ rd_eo, r_el, eb });
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_r, rd_r, rd_eo });
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_w, rd_w, rd_eo });
    try emitVecLoad(b, gpa, rd_r, 0, &.{f_w}, prec);

    // 32-step warp shuffle solve: `shfl.sync.idx.b32` + `fma.rn.f32`!
    const r_j = b.allocR();
    const r_saddr = b.allocR();
    const p_upd = b.allocP();
    const p_lp = b.allocP();
    const f_wj = b.allocF();
    const f_lij = b.allocF();
    const f_nl = b.allocF();
    if (!ts.upper) {
        try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, 132, %r{d};\n", .{ r_saddr, r_lane, r_sb });
        try b.emitFmt(gpa, "    mov.u32 %r{d}, 0;\n", .{r_j});
        try b.emitFmt(gpa, "TRI_LP:\n", .{});
        try b.emitFmt(gpa, "    shfl.sync.idx.b32 %f{d}, %f{d}, %r{d}, 31, 0xffffffff;\n", .{ f_wj, f_w, r_j });
        try b.emitFmt(gpa, "    setp.gt.u32 %p{d}, %r{d}, %r{d};\n", .{ p_upd, r_lane, r_j });
        try b.emitFmt(gpa, "    @%p{d} ld.shared.f32 %f{d}, [%r{d}];\n", .{ p_upd, f_lij, r_saddr });
        try b.emitFmt(gpa, "    @%p{d} neg.f32 %f{d}, %f{d};\n", .{ p_upd, f_nl, f_lij });
        try b.emitFmt(gpa, "    @%p{d} fma.rn.f32 %f{d}, %f{d}, %f{d}, %f{d};\n", .{ p_upd, f_w, f_nl, f_wj, f_w });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, 4;\n", .{ r_saddr, r_saddr });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, 1;\n", .{ r_j, r_j });
        try b.emitFmt(gpa, "    setp.lt.u32 %p{d}, %r{d}, 32;\n", .{ p_lp, r_j });
        try b.emitFmt(gpa, "    @%p{d} bra TRI_LP;\n", .{p_lp});
    } else {
        // Upper solve `(I + L^T) dR = dW`: j = 31 down to 0, reads `smem[j, lane]` (`addr = smem + j*132 + lane*4`).
        try b.emitFmt(gpa, "    mad.lo.u32 %r{d}, %r{d}, 4, %r{d};\n", .{ r_saddr, r_lane, r_sb });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_saddr, r_saddr, 31 * 132 });
        try b.emitFmt(gpa, "    mov.u32 %r{d}, 31;\n", .{r_j});
        try b.emitFmt(gpa, "TRI_LP:\n", .{});
        try b.emitFmt(gpa, "    shfl.sync.idx.b32 %f{d}, %f{d}, %r{d}, 31, 0xffffffff;\n", .{ f_wj, f_w, r_j });
        try b.emitFmt(gpa, "    setp.lt.u32 %p{d}, %r{d}, %r{d};\n", .{ p_upd, r_lane, r_j });
        try b.emitFmt(gpa, "    @%p{d} ld.shared.f32 %f{d}, [%r{d}];\n", .{ p_upd, f_lij, r_saddr });
        try b.emitFmt(gpa, "    @%p{d} neg.f32 %f{d}, %f{d};\n", .{ p_upd, f_nl, f_lij });
        try b.emitFmt(gpa, "    @%p{d} fma.rn.f32 %f{d}, %f{d}, %f{d}, %f{d};\n", .{ p_upd, f_w, f_nl, f_wj, f_w });
        try b.emitFmt(gpa, "    sub.u32 %r{d}, %r{d}, 132;\n", .{ r_saddr, r_saddr });
        try b.emitFmt(gpa, "    setp.gt.u32 %p{d}, %r{d}, 0;\n", .{ p_lp, r_j });
        try b.emitFmt(gpa, "    sub.u32 %r{d}, %r{d}, 1;\n", .{ r_j, r_j });
        try b.emitFmt(gpa, "    @%p{d} bra TRI_LP;\n", .{p_lp});
    }

    try emitVecStore(b, gpa, rd_w, 0, &.{f_w}, prec);
}

/// Emits a coalesced 256-thread CTA kernel (`1` CTA per token row) for 2D table embedding
/// forward (`index(Mat[V, D], tok) -> R[D]`) and auto-backward (`R(embed)` with atomic `red.global.add.f32`).
fn emitEmbedKernelBody(
    gpa: std.mem.Allocator,
    b: *PtxBody,
    ep: EmbedPlan,
    prec: IoPrecision,
) PtxError!void {
    if (ep.is_bwd and prec != .f32) return error.UnsupportedOpInPtx;
    const eb = prec.elemBytes();
    try b.emitFmt(gpa, "    mov.u32 %r0, %ctaid.x;\n", .{});
    try b.emitFmt(gpa, "    mov.u32 %r2, %tid.x;\n", .{});
    try b.emitFmt(gpa, "    ld.param.u32 %r4, [N];\n", .{});
    try b.emitFmt(gpa, "    setp.ge.u32 %p0, %r0, %r4;\n", .{});
    try b.emitFmt(gpa, "    @%p0 bra EXIT;\n", .{});

    const rd_tokp = b.allocRd();
    const rd_to = b.allocRd();
    const rd_tok = b.allocRd();
    const rd_trow = b.allocRd();
    const rd_yrow = b.allocRd();
    try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_1];\n", .{rd_tokp});
    try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r0, 8;\n", .{rd_to});
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_tokp, rd_tokp, rd_to });
    try b.emitFmt(gpa, "    ld.global.u64 %rd{d}, [%rd{d}];\n", .{ rd_tok, rd_tokp });
    try b.emitFmt(gpa, "    mul.lo.u64 %rd{d}, %rd{d}, {d};\n", .{ rd_trow, rd_tok, @as(usize, ep.dim) * eb });
    try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r0, {d};\n", .{ rd_yrow, @as(usize, ep.dim) * eb });

    const rd_tab = b.allocRd();
    const rd_y = b.allocRd();
    try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_0];\n", .{rd_tab});
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_tab, rd_tab, rd_trow });
    try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [out_0];\n", .{rd_y});
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_y, rd_y, rd_yrow });

    var rd_dy: u32 = 0;
    var rd_dt: u32 = 0;
    if (ep.is_bwd) {
        rd_dy = b.allocRd();
        rd_dt = b.allocRd();
        try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_2];\n", .{rd_dy});
        try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_dy, rd_dy, rd_yrow });
        try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [out_1];\n", .{rd_dt});
        try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_dt, rd_dt, rd_trow });
    }

    const r_col = b.allocR();
    const p_c = b.allocP();
    const rd_co = b.allocRd();
    const rd_a = b.allocRd();
    const f_v = b.allocF();
    try b.emitFmt(gpa, "    mov.u32 %r{d}, %r2;\n", .{r_col});
    try b.emitFmt(gpa, "EMB_LP:\n", .{});
    try b.emitFmt(gpa, "    setp.ge.u32 %p{d}, %r{d}, {d};\n", .{ p_c, r_col, ep.dim });
    try b.emitFmt(gpa, "    @%p{d} bra EXIT;\n", .{p_c});
    try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r{d}, {d};\n", .{ rd_co, r_col, eb });
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_a, rd_tab, rd_co });
    try emitVecLoad(b, gpa, rd_a, 0, &.{f_v}, prec);
    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_a, rd_y, rd_co });
    try emitVecStore(b, gpa, rd_a, 0, &.{f_v}, prec);
    if (ep.is_bwd) {
        const f_dy = b.allocF();
        try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_a, rd_dy, rd_co });
        try b.emitFmt(gpa, "    ld.global.f32 %f{d}, [%rd{d}];\n", .{ f_dy, rd_a });
        try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_a, rd_dt, rd_co });
        try b.emitFmt(gpa, "    red.global.add.f32 [%rd{d}], %f{d};\n", .{ rd_a, f_dy });
    }
    try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, 256;\n", .{ r_col, r_col });
    try b.emitFmt(gpa, "    bra EMB_LP;\n", .{});
}

/// Emits a warp/CTA-collective kernel (`1` CTA per row, `shfl.sync.bfly.b32` warp sum/max reductions)
/// for any graph in `D` built from `map`, `reduce(.add/.max)`, `max_grad`, `broadcast`, `index`, `scatter_add`, and scalar ops!
fn emitCollectiveKernelBody(
    gpa: std.mem.Allocator,
    tp: *const TypePool,
    g: *const Graph,
    b: *PtxBody,
    len: u32,
    bs: u32,
    prec: IoPrecision,
) PtxError!void {
    const eb = prec.elemBytes();
    const k_loc: u32 = len / bs;
    const vec: u32 = if (prec == .bf16 and (k_loc % 8) == 0) 8 else if ((k_loc % 4) == 0) 4 else if (prec == .bf16 and (k_loc % 2) == 0) 2 else 1;
    const n_warps: u32 = bs / 32;

    // %r0 = ctaid.x (row), %r2 = tid.x (0..bs-1), %r4 = N (number of rows).
    try b.emitFmt(gpa, "    mov.u32 %r0, %ctaid.x;\n", .{});
    try b.emitFmt(gpa, "    mov.u32 %r2, %tid.x;\n", .{});
    try b.emitFmt(gpa, "    ld.param.u32 %r4, [N];\n", .{});
    try b.emitFmt(gpa, "    setp.ge.u32 %p0, %r0, %r4;\n", .{});
    try b.emitFmt(gpa, "    @%p0 bra EXIT;\n", .{});

    const rd_row_off = b.allocRd();
    try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r0, {d};\n", .{ rd_row_off, @as(usize, len) * eb });

    // Precompute warp/lane indices & shared-memory pointers if multi-warp CTA.
    var r_swarp: u32 = 0;
    var r_slane: u32 = 0;
    var p_lane0: u32 = 0;
    var p_warp0: u32 = 0;
    var p_in_w: u32 = 0;
    var p_tid0: u32 = 0;
    if (n_warps > 1) {
        const r_lane = b.allocR();
        const r_warp = b.allocR();
        const r_sbase = b.allocR();
        const r_woff = b.allocR();
        const r_loff = b.allocR();
        r_swarp = b.allocR();
        r_slane = b.allocR();
        p_lane0 = b.allocP();
        p_warp0 = b.allocP();
        p_in_w = b.allocP();
        p_tid0 = b.allocP();
        try b.emitFmt(gpa, "    and.b32 %r{d}, %r2, 31;\n", .{r_lane});
        try b.emitFmt(gpa, "    shr.u32 %r{d}, %r2, 5;\n", .{r_warp});
        try b.emitFmt(gpa, "    mov.u32 %r{d}, smem;\n", .{r_sbase});
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 2;\n", .{ r_woff, r_warp });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_swarp, r_sbase, r_woff });
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r{d}, 2;\n", .{ r_loff, r_lane });
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_slane, r_sbase, r_loff });
        try b.emitFmt(gpa, "    setp.eq.u32 %p{d}, %r{d}, 0;\n", .{ p_lane0, r_lane });
        try b.emitFmt(gpa, "    setp.eq.u32 %p{d}, %r{d}, 0;\n", .{ p_warp0, r_warp });
        try b.emitFmt(gpa, "    setp.lt.u32 %p{d}, %r{d}, {d};\n", .{ p_in_w, r_lane, n_warps });
        try b.emitFmt(gpa, "    setp.eq.u32 %p{d}, %r2, 0;\n", .{p_tid0});
    }

    const nw = g.wires.items.len;
    const wregs = try gpa.alloc([]u32, nw);
    defer {
        for (wregs) |sl| if (sl.len > 0) gpa.free(sl);
        gpa.free(wregs);
    }
    @memset(wregs, &.{});
    const wbits = try gpa.alloc(?u32, nw);
    defer gpa.free(wbits);
    @memset(wbits, null);

    // Load inputs (R[len] -> k_loc regs, R -> 1 reg, Bits -> 1 u32 reg).
    for (g.inputs.items, 0..) |iw, i| {
        const ty = tp.get(g.wires.items[iw]);
        if (ty == .array and ty.array.len == len and ty.array.elem == TypePool.REAL) {
            const regs = try gpa.alloc(u32, k_loc);
            for (0..k_loc) |k| regs[k] = b.allocF();
            try emitCoalescedLoad(b, gpa, i, rd_row_off, bs, regs, prec);
            wregs[iw] = regs;
        } else if (ty == .real) {
            const r = b.allocF();
            const rd_p = b.allocRd();
            const rd_o = b.allocRd();
            try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_{d}];\n", .{ rd_p, i });
            try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r0, {d};\n", .{ rd_o, eb });
            try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_p, rd_p, rd_o });
            try emitVecLoad(b, gpa, rd_p, 0, &.{r}, prec);
            wregs[iw] = try gpa.dupe(u32, &.{r});
        } else if (ty == .bits) {
            const rd_p = b.allocRd();
            const rd_o = b.allocRd();
            const rd_v = b.allocRd();
            const r_b = b.allocR();
            try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_{d}];\n", .{ rd_p, i });
            try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r0, 8;\n", .{rd_o});
            try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_p, rd_p, rd_o });
            try b.emitFmt(gpa, "    ld.global.u64 %rd{d}, [%rd{d}];\n", .{ rd_v, rd_p });
            try b.emitFmt(gpa, "    cvt.u32.u64 %r{d}, %rd{d};\n", .{ r_b, rd_v });
            wbits[iw] = r_b;
        } else return error.UnsupportedOpInPtx;
    }

    // Lower nodes sequentially.
    for (g.nodes.items) |n| {
        const ins = g.nodeInputs(n);
        const outs = g.nodeOutputs(n);
        switch (n.op) {
            .const_real => |c| {
                const r = b.allocF();
                try b.emitFmt(gpa, "    mov.f32 %f{d}, 0f{X:0>8};\n", .{ r, f32HexBits(c) });
                wregs[outs[0]] = try gpa.dupe(u32, &.{r});
            },
            .add => {
                const r = b.allocF();
                try b.emitFmt(gpa, "    add.f32 %f{d}, %f{d}, %f{d};\n", .{ r, wregs[ins[0]][0], wregs[ins[1]][0] });
                wregs[outs[0]] = try gpa.dupe(u32, &.{r});
            },
            .mul => {
                const r = b.allocF();
                try b.emitFmt(gpa, "    mul.f32 %f{d}, %f{d}, %f{d};\n", .{ r, wregs[ins[0]][0], wregs[ins[1]][0] });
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
            .broadcast => {
                // Zero-instruction register alias across all `k_loc` local lanes!
                const r_in = wregs[ins[0]][0];
                const dst = try gpa.alloc(u32, k_loc);
                @memset(dst, r_in);
                wregs[outs[0]] = dst;
            },
            .reduce => |red| {
                const op_s: []const u8 = if (red.kind == .add) "add.f32" else "max.f32";
                const id_hex: []const u8 = if (red.kind == .add) "0f00000000" else "0fFF800000";
                const src = wregs[ins[0]];
                var acc = src[0];
                for (1..k_loc) |k| {
                    const nxt = b.allocF();
                    try b.emitFmt(gpa, "    {s} %f{d}, %f{d}, %f{d};\n", .{ op_s, nxt, acc, src[k] });
                    acc = nxt;
                }
                for ([_]u32{ 16, 8, 4, 2, 1 }) |mask| {
                    const sh = b.allocF();
                    const nxt = b.allocF();
                    try b.emitFmt(gpa, "    shfl.sync.bfly.b32 %f{d}, %f{d}, {d}, 31, 0xffffffff;\n", .{ sh, acc, mask });
                    try b.emitFmt(gpa, "    {s} %f{d}, %f{d}, %f{d};\n", .{ op_s, nxt, acc, sh });
                    acc = nxt;
                }
                if (n_warps > 1) {
                    const lbl = b.next_lbl;
                    b.next_lbl += 1;
                    try b.emitFmt(gpa, "    bar.sync 0;\n", .{});
                    try b.emitFmt(gpa, "    @%p{d} st.shared.f32 [%r{d}], %f{d};\n", .{ p_lane0, r_swarp, acc });
                    try b.emitFmt(gpa, "    bar.sync 0;\n", .{});
                    try b.emitFmt(gpa, "    @%p{d} bra RED_W0_{d};\n", .{ p_warp0, lbl });
                    try b.emitFmt(gpa, "    bra RED_DN_{d};\n", .{lbl});
                    try b.emitFmt(gpa, "RED_W0_{d}:\n", .{lbl});
                    var wv = b.allocF();
                    try b.emitFmt(gpa, "    mov.f32 %f{d}, {s};\n", .{ wv, id_hex });
                    try b.emitFmt(gpa, "    @%p{d} ld.shared.f32 %f{d}, [%r{d}];\n", .{ p_in_w, wv, r_slane });
                    var m: u32 = n_warps >> 1;
                    while (m >= 1) : (m >>= 1) {
                        const sh = b.allocF();
                        const nxt = b.allocF();
                        try b.emitFmt(gpa, "    shfl.sync.bfly.b32 %f{d}, %f{d}, {d}, 31, 0xffffffff;\n", .{ sh, wv, m });
                        try b.emitFmt(gpa, "    {s} %f{d}, %f{d}, %f{d};\n", .{ op_s, nxt, wv, sh });
                        wv = nxt;
                    }
                    try b.emitFmt(gpa, "    @%p{d} st.shared.f32 [smem], %f{d};\n", .{ p_tid0, wv });
                    try b.emitFmt(gpa, "RED_DN_{d}:\n", .{lbl});
                    try b.emitFmt(gpa, "    bar.sync 0;\n", .{});
                    const res_r = b.allocF();
                    try b.emitFmt(gpa, "    ld.shared.f32 %f{d}, [smem];\n", .{res_r});
                    acc = res_r;
                }
                wregs[outs[0]] = try gpa.dupe(u32, &.{acc});
            },
            .max_grad => {
                const src = wregs[ins[0]];
                const r_m = wregs[ins[1]][0];
                const r_dz = wregs[ins[2]][0];
                const dst = try gpa.alloc(u32, k_loc);
                const f_z = b.allocF();
                try b.emitFmt(gpa, "    mov.f32 %f{d}, 0f00000000;\n", .{f_z});
                for (0..k_loc) |k| {
                    const p_eq = b.allocP();
                    const r_o = b.allocF();
                    try b.emitFmt(gpa, "    setp.eq.f32 %p{d}, %f{d}, %f{d};\n", .{ p_eq, src[k], r_m });
                    try b.emitFmt(gpa, "    selp.f32 %f{d}, %f{d}, %f{d}, %p{d};\n", .{ r_o, r_dz, f_z, p_eq });
                    dst[k] = r_o;
                }
                wregs[outs[0]] = dst;
            },
            .index => {
                const src = wregs[ins[0]];
                const r_tgt = wbits[ins[1]] orelse return error.UnsupportedOpInPtx;
                const r_col = b.allocR();
                const r_tv = b.allocR();
                try b.emitFmt(gpa, "    bar.sync 0;\n", .{});
                try b.emitFmt(gpa, "    mul.lo.u32 %r{d}, %r2, {d};\n", .{ r_tv, vec });
                for (0..k_loc) |k| {
                    const c = @as(u32, @intCast(k)) / vec;
                    const lv = @as(u32, @intCast(k)) % vec;
                    const p_hit = b.allocP();
                    try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_col, r_tv, c * bs * vec + lv });
                    try b.emitFmt(gpa, "    setp.eq.u32 %p{d}, %r{d}, %r{d};\n", .{ p_hit, r_col, r_tgt });
                    try b.emitFmt(gpa, "    @%p{d} st.shared.f32 [smem], %f{d};\n", .{ p_hit, src[k] });
                }
                try b.emitFmt(gpa, "    bar.sync 0;\n", .{});
                const r_out = b.allocF();
                try b.emitFmt(gpa, "    ld.shared.f32 %f{d}, [smem];\n", .{r_out});
                wregs[outs[0]] = try gpa.dupe(u32, &.{r_out});
            },
            .scatter_add => {
                const base = wregs[ins[0]];
                const r_tgt = wbits[ins[1]] orelse return error.UnsupportedOpInPtx;
                const r_dv = wregs[ins[2]][0];
                const dst = try gpa.alloc(u32, k_loc);
                const r_col = b.allocR();
                const r_tv = b.allocR();
                try b.emitFmt(gpa, "    mul.lo.u32 %r{d}, %r2, {d};\n", .{ r_tv, vec });
                for (0..k_loc) |k| {
                    const c = @as(u32, @intCast(k)) / vec;
                    const lv = @as(u32, @intCast(k)) % vec;
                    const p_hit = b.allocP();
                    const r_s = b.allocF();
                    const r_o = b.allocF();
                    try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_col, r_tv, c * bs * vec + lv });
                    try b.emitFmt(gpa, "    setp.eq.u32 %p{d}, %r{d}, %r{d};\n", .{ p_hit, r_col, r_tgt });
                    try b.emitFmt(gpa, "    add.f32 %f{d}, %f{d}, %f{d};\n", .{ r_s, base[k], r_dv });
                    try b.emitFmt(gpa, "    selp.f32 %f{d}, %f{d}, %f{d}, %p{d};\n", .{ r_o, r_s, base[k], p_hit });
                    dst[k] = r_o;
                }
                wregs[outs[0]] = dst;
            },
            .map => |m| {
                const bg = &g.sub_graphs.items[m.body];
                const out_lists = try gpa.alloc([]u32, outs.len);
                errdefer {
                    for (out_lists) |sl| gpa.free(sl);
                    gpa.free(out_lists);
                }
                for (0..outs.len) |j| out_lists[j] = try gpa.alloc(u32, k_loc);
                const lane_in = try gpa.alloc([]const u32, ins.len);
                defer gpa.free(lane_in);
                const lane_buf = try gpa.alloc([1]u32, ins.len);
                defer gpa.free(lane_buf);
                for (0..k_loc) |k| {
                    for (ins, 0..) |iw, i| {
                        lane_buf[i] = .{wregs[iw][k]};
                        lane_in[i] = &lane_buf[i];
                    }
                    const lo = try emitPureBody(gpa, tp, bg, b, lane_in);
                    defer {
                        for (lo) |sl| gpa.free(sl);
                        gpa.free(lo);
                    }
                    for (0..outs.len) |j| out_lists[j][k] = lo[j][0];
                }
                for (outs, 0..) |ow, j| wregs[ow] = out_lists[j];
                gpa.free(out_lists);
            },
            else => return error.UnsupportedOpInPtx,
        }
    }

    // Store outputs.
    for (g.outputs.items, 0..) |ow, j| {
        const ty = tp.get(g.wires.items[ow]);
        if (ty == .array and ty.array.len == len and ty.array.elem == TypePool.REAL) {
            try emitCoalescedStore(b, gpa, j, rd_row_off, bs, wregs[ow], prec);
        } else if (ty == .real) {
            const p_t0 = b.allocP();
            const lbl = b.next_lbl;
            b.next_lbl += 1;
            try b.emitFmt(gpa, "    setp.ne.u32 %p{d}, %r2, 0;\n", .{p_t0});
            try b.emitFmt(gpa, "    @%p{d} bra SKIP_ST_{d};\n", .{ p_t0, lbl });
            const rd_p = b.allocRd();
            const rd_o = b.allocRd();
            try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [out_{d}];\n", .{ rd_p, j });
            try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r0, {d};\n", .{ rd_o, eb });
            try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_p, rd_p, rd_o });
            try emitVecStore(b, gpa, rd_p, 0, wregs[ow], prec);
            try b.emitFmt(gpa, "SKIP_ST_{d}:\n", .{lbl});
        } else return error.UnsupportedOpInPtx;
    }
}

/// Emits a multi-array, bidirectional, or fused fwd+rev `Scan` pipeline (`cayley_1d`, `T(cayley_1d)` RTRL,
/// and `R(cayley_1d)` auto-BPTT with zero-bank-conflict `.shared` trajectory caching `smem[t][k][tid]`!).
fn emitScanPipelineBody(
    gpa: std.mem.Allocator,
    tp: *const TypePool,
    g: *const Graph,
    b: *PtxBody,
    bs: u32,
    io_prec: IoPrecision,
) PtxError!void {
    const eb = io_prec.elemBytes();
    const nw = g.wires.items.len;

    const in_param = try gpa.alloc(?usize, nw);
    defer gpa.free(in_param);
    @memset(in_param, null);
    for (g.inputs.items, 0..) |iw, i| in_param[iw] = i;

    const out_param = try gpa.alloc(?usize, nw);
    defer gpa.free(out_param);
    @memset(out_param, null);
    for (g.outputs.items, 0..) |ow, j| out_param[ow] = j;

    const is_scan_arr = try gpa.alloc(bool, nw);
    defer gpa.free(is_scan_arr);
    @memset(is_scan_arr, false);
    const smem_off_f = try gpa.alloc(?usize, nw);
    defer gpa.free(smem_off_f);
    @memset(smem_off_f, null);

    var cur_smem_f: usize = 0;
    for (g.nodes.items) |n| {
        if (n.op != .scan) continue;
        const sc = n.op.scan;
        for (g.nodeInputs(n)[1..]) |iw| is_scan_arr[iw] = true;
        for (g.nodeOutputs(n)[1..]) |ow| {
            is_scan_arr[ow] = true;
            if (out_param[ow] == null and smem_off_f[ow] == null) {
                smem_off_f[ow] = cur_smem_f;
                const es = tp.flatSlots(tp.get(g.wires.items[ow]).array.elem);
                cur_smem_f += @as(usize, sc.steps) * es;
            }
        }
    }

    var r_sbase: u32 = 0;
    if (cur_smem_f > 0) {
        r_sbase = b.allocR();
        const r_tid4 = b.allocR();
        try b.emitFmt(gpa, "    mov.u32 %r{d}, smem;\n", .{r_sbase});
        try b.emitFmt(gpa, "    shl.b32 %r{d}, %r2, 2;\n", .{r_tid4});
        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, %r{d};\n", .{ r_sbase, r_sbase, r_tid4 });
    }

    const wregs = try gpa.alloc([]u32, nw);
    defer {
        for (wregs) |sl| if (sl.len > 0) gpa.free(sl);
        gpa.free(wregs);
    }
    @memset(wregs, &.{});

    // Load all non-scan-array inputs into FP32 registers.
    for (g.inputs.items, 0..) |iw, i| {
        if (is_scan_arr[iw]) continue;
        const w = tp.flatSlots(g.wires.items[iw]);
        wregs[iw] = try gpa.alloc(u32, w);
        for (0..w) |k| wregs[iw][k] = b.allocF();
        const rd_p = b.allocRd();
        const rd_o = b.allocRd();
        try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_{d}];\n", .{ rd_p, i });
        try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r3, {d};\n", .{ rd_o, w * eb });
        try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_p, rd_p, rd_o });
        try emitVecLoad(b, gpa, rd_p, 0, wregs[iw], io_prec);
    }

    const out_stored = try gpa.alloc(bool, g.outputs.items.len);
    defer gpa.free(out_stored);
    @memset(out_stored, false);

    for (g.nodes.items) |n| {
        const ins = g.nodeInputs(n);
        const outs = g.nodeOutputs(n);
        switch (n.op) {
            .const_unit => {},
            .const_real => |c| {
                const r = b.allocF();
                try b.emitFmt(gpa, "    mov.f32 %f{d}, 0f{X:0>8};\n", .{ r, f32HexBits(c) });
                wregs[outs[0]] = try gpa.dupe(u32, &.{r});
            },
            .pair => {
                const ra = wregs[ins[0]];
                const rb = wregs[ins[1]];
                const dst = try gpa.alloc(u32, ra.len + rb.len);
                @memcpy(dst[0..ra.len], ra);
                @memcpy(dst[ra.len..], rb);
                wregs[outs[0]] = dst;
            },
            .unpack => {
                const sa = tp.flatSlots(g.wires.items[outs[0]]);
                const src = wregs[ins[0]];
                wregs[outs[0]] = try gpa.dupe(u32, src[0..sa]);
                wregs[outs[1]] = try gpa.dupe(u32, src[sa..]);
            },
            .scan => |sc| {
                const sg = &g.sub_graphs.items[sc.step];
                const s_slots = tp.flatSlots(g.wires.items[ins[0]]);
                const n_x = ins.len - 1;
                const n_y = outs.len - 1;

                // Mutable FP32 state registers seeded from initial state wire.
                const s_regs = try gpa.alloc(u32, s_slots);
                for (0..s_slots) |k| {
                    s_regs[k] = b.allocF();
                    try b.emitFmt(gpa, "    mov.f32 %f{d}, %f{d};\n", .{ s_regs[k], wregs[ins[0]][k] });
                }

                // Initialize global/shared pointers for every input & output scan array.
                const in_ptrs = try gpa.alloc(u32, n_x);
                defer gpa.free(in_ptrs);
                const in_es = try gpa.alloc(usize, n_x);
                defer gpa.free(in_es);
                const in_is_smem = try gpa.alloc(bool, n_x);
                defer gpa.free(in_is_smem);
                for (0..n_x) |i| {
                    const iw = ins[1 + i];
                    in_es[i] = tp.flatSlots(tp.get(g.wires.items[iw]).array.elem);
                    if (smem_off_f[iw]) |soff| {
                        in_is_smem[i] = true;
                        const r_p = b.allocR();
                        const t0: usize = if (sc.reverse) sc.steps - 1 else 0;
                        const byte_off = (soff + t0 * in_es[i]) * @as(usize, bs) * 4;
                        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_p, r_sbase, byte_off });
                        in_ptrs[i] = r_p;
                    } else {
                        in_is_smem[i] = false;
                        const rd_p = b.allocRd();
                        const rd_t = b.allocRd();
                        if (in_param[iw]) |pi| {
                            try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [in_{d}];\n", .{ rd_p, pi });
                        } else if (out_param[iw]) |po| {
                            try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [out_{d}];\n", .{ rd_p, po });
                        } else return error.UnsupportedOpInPtx;
                        try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r3, {d};\n", .{ rd_t, @as(usize, sc.steps) * in_es[i] * eb });
                        try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_p, rd_p, rd_t });
                        if (sc.reverse and sc.steps > 1) {
                            try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, {d};\n", .{ rd_p, rd_p, @as(usize, sc.steps - 1) * in_es[i] * eb });
                        }
                        in_ptrs[i] = rd_p;
                    }
                }

                const out_ptrs = try gpa.alloc(u32, n_y);
                defer gpa.free(out_ptrs);
                const out_es = try gpa.alloc(usize, n_y);
                defer gpa.free(out_es);
                const out_is_smem = try gpa.alloc(bool, n_y);
                defer gpa.free(out_is_smem);
                for (0..n_y) |j| {
                    const ow = outs[1 + j];
                    out_es[j] = tp.flatSlots(tp.get(g.wires.items[ow]).array.elem);
                    if (smem_off_f[ow]) |soff| {
                        out_is_smem[j] = true;
                        const r_p = b.allocR();
                        const t0: usize = if (sc.reverse) sc.steps - 1 else 0;
                        const byte_off = (soff + t0 * out_es[j]) * @as(usize, bs) * 4;
                        try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, {d};\n", .{ r_p, r_sbase, byte_off });
                        out_ptrs[j] = r_p;
                    } else if (out_param[ow]) |po| {
                        out_is_smem[j] = false;
                        out_stored[po] = true;
                        const rd_p = b.allocRd();
                        const rd_t = b.allocRd();
                        try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [out_{d}];\n", .{ rd_p, po });
                        try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r3, {d};\n", .{ rd_t, @as(usize, sc.steps) * out_es[j] * eb });
                        try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_p, rd_p, rd_t });
                        if (sc.reverse and sc.steps > 1) {
                            try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, {d};\n", .{ rd_p, rd_p, @as(usize, sc.steps - 1) * out_es[j] * eb });
                        }
                        out_ptrs[j] = rd_p;
                    } else return error.UnsupportedOpInPtx;
                }

                // Loop `r_t = 0 .. sc.steps` keeping `s_regs` live in FP32 registers!
                const r_t = b.allocR();
                const p_loop = b.allocP();
                const lbl = b.next_lbl;
                b.next_lbl += 1;
                try b.emitFmt(gpa, "    mov.u32 %r{d}, 0;\n", .{r_t});
                try b.emitFmt(gpa, "LOOP_{d}:\n", .{lbl});

                const step_in_regs = try gpa.alloc([]const u32, ins.len);
                defer gpa.free(step_in_regs);
                step_in_regs[0] = s_regs;
                const loaded_x = try gpa.alloc([]u32, n_x);
                defer {
                    for (loaded_x) |sl| gpa.free(sl);
                    gpa.free(loaded_x);
                }
                for (0..n_x) |i| {
                    loaded_x[i] = try gpa.alloc(u32, in_es[i]);
                    for (0..in_es[i]) |k| loaded_x[i][k] = b.allocF();
                    if (in_is_smem[i]) {
                        for (0..in_es[i]) |k| {
                            try b.emitFmt(gpa, "    ld.shared.f32 %f{d}, [%r{d}+{d}];\n", .{ loaded_x[i][k], in_ptrs[i], k * @as(usize, bs) * 4 });
                        }
                    } else {
                        try emitVecLoad(b, gpa, in_ptrs[i], 0, loaded_x[i], io_prec);
                    }
                    step_in_regs[1 + i] = loaded_x[i];
                }

                const step_outs = try emitPureBody(gpa, tp, sg, b, step_in_regs);
                defer {
                    for (step_outs) |sl| gpa.free(sl);
                    gpa.free(step_outs);
                }
                // Store step array outputs FIRST (in case step_outs[1..] aliases s_regs, e.g. saving h_t!).
                for (0..n_y) |j| {
                    if (out_is_smem[j]) {
                        for (0..out_es[j]) |k| {
                            try b.emitFmt(gpa, "    st.shared.f32 [%r{d}+{d}], %f{d};\n", .{ out_ptrs[j], k * @as(usize, bs) * 4, step_outs[1 + j][k] });
                        }
                    } else {
                        try emitVecStore(b, gpa, out_ptrs[j], 0, step_outs[1 + j], io_prec);
                    }
                }
                for (0..s_slots) |k| {
                    try b.emitFmt(gpa, "    mov.f32 %f{d}, %f{d};\n", .{ s_regs[k], step_outs[0][k] });
                }

                // Advance every array pointer forward (`add`) or backward (`sub`).
                const op_dir: []const u8 = if (sc.reverse) "sub" else "add";
                for (0..n_x) |i| {
                    if (in_is_smem[i]) {
                        try b.emitFmt(gpa, "    {s}.u32 %r{d}, %r{d}, {d};\n", .{ op_dir, in_ptrs[i], in_ptrs[i], in_es[i] * @as(usize, bs) * 4 });
                    } else {
                        try b.emitFmt(gpa, "    {s}.u64 %rd{d}, %rd{d}, {d};\n", .{ op_dir, in_ptrs[i], in_ptrs[i], in_es[i] * eb });
                    }
                }
                for (0..n_y) |j| {
                    if (out_is_smem[j]) {
                        try b.emitFmt(gpa, "    {s}.u32 %r{d}, %r{d}, {d};\n", .{ op_dir, out_ptrs[j], out_ptrs[j], out_es[j] * @as(usize, bs) * 4 });
                    } else {
                        try b.emitFmt(gpa, "    {s}.u64 %rd{d}, %rd{d}, {d};\n", .{ op_dir, out_ptrs[j], out_ptrs[j], out_es[j] * eb });
                    }
                }
                try b.emitFmt(gpa, "    add.u32 %r{d}, %r{d}, 1;\n", .{ r_t, r_t });
                try b.emitFmt(gpa, "    setp.lt.u32 %p{d}, %r{d}, {d};\n", .{ p_loop, r_t, sc.steps });
                try b.emitFmt(gpa, "    @%p{d} bra LOOP_{d};\n", .{ p_loop, lbl });

                wregs[outs[0]] = s_regs;
                // Eagerly flush final state output if it's a graph output (frees its regs before next scan!).
                if (out_param[outs[0]]) |po| {
                    out_stored[po] = true;
                    const rd_p = b.allocRd();
                    const rd_o = b.allocRd();
                    try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [out_{d}];\n", .{ rd_p, po });
                    try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r3, {d};\n", .{ rd_o, s_slots * eb });
                    try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_p, rd_p, rd_o });
                    try emitVecStore(b, gpa, rd_p, 0, s_regs, io_prec);
                }
            },
            else => return error.UnsupportedOpInPtx,
        }
    }

    // Store any remaining non-array graph outputs (e.g., unpacked `(hT, thT)` from `T(scan)`).
    for (g.outputs.items, 0..) |ow, j| {
        if (out_stored[j]) continue;
        const regs = wregs[ow];
        const rd_p = b.allocRd();
        const rd_o = b.allocRd();
        try b.emitFmt(gpa, "    ld.param.u64 %rd{d}, [out_{d}];\n", .{ rd_p, j });
        try b.emitFmt(gpa, "    mul.wide.u32 %rd{d}, %r3, {d};\n", .{ rd_o, regs.len * eb });
        try b.emitFmt(gpa, "    add.u64 %rd{d}, %rd{d}, %rd{d};\n", .{ rd_p, rd_p, rd_o });
        try emitVecStore(b, gpa, rd_p, 0, regs, io_prec);
    }
}

/// Emits a complete, standalone `.ptx` module containing entry kernel `entry_name` for batched `g` in `D`.
/// Supports feed-forward, collective (`map`/`reduce`/`broadcast`), Tensor Core `matmul`/`SYRK`, and
/// single/multi-array/fused-BPTT `Scan` pipelines!
pub fn emitKernelPtx(
    gpa: std.mem.Allocator,
    tp: *const TypePool,
    g: *const Graph,
    entry_name: []const u8,
    target: PtxTarget,
    io_prec: IoPrecision,
) PtxError![]u8 {
    if (io_prec == .fp8 and target != .sm_120a) return error.UnsupportedOpInPtx;
    const rep = try g.validate(gpa, tp);
    if (!rep.is_differentiable) return error.NotDifferentiable;
    const eb = io_prec.elemBytes();

    var body = PtxBody{};
    defer body.deinit(gpa);

    const is_top_matmul = (g.nodes.items.len == 1 and g.nodes.items[0].op == .matmul);
    const is_top_tri = (g.nodes.items.len == 1 and g.nodes.items[0].op == .tri_solve);
    const is_syrk = isSymmetricSyrk(g);
    const emb_plan = embedPlan(tp, g);
    const coll_bs = collectiveBlockDim(g);
    const scan_plan = scanPipelinePlan(tp, g);
    var smem_bytes: u32 = 0;

    if (is_top_matmul) {
        const mm = g.nodes.items[0].op.matmul;
        const k_align: u32 = if (io_prec == .fp8) 64 else 32;
        if ((mm.m % 32) != 0 or (mm.n % 64) != 0 or (mm.k % k_align) != 0) return error.UnsupportedOpInPtx;
        smem_bytes = 10240;
        try emitMatmulTensorCoreBody(gpa, &body, mm, io_prec, is_syrk, null);
    } else if (is_top_tri) {
        const ts = g.nodes.items[0].op.tri_solve;
        if (ts.n != 32) return error.UnsupportedOpInPtx;
        smem_bytes = 32 * 33 * 4;
        try emitTriSolve32KernelBody(gpa, &body, ts, io_prec);
    } else if (emb_plan) |ep| {
        try emitEmbedKernelBody(gpa, &body, ep, io_prec);
    } else if (coll_bs) |bs| {
        const len = collectiveLen(g).?;
        smem_bytes = 32;
        try emitCollectiveKernelBody(gpa, tp, g, &body, len, bs, io_prec);
    } else {
        // Compute thread index `idx = ctaid.x * ntid.x + tid.x`; guard `idx >= N`.
        try body.emitFmt(gpa, "    mov.u32 %r0, %ctaid.x;\n", .{});
        try body.emitFmt(gpa, "    mov.u32 %r1, %ntid.x;\n", .{});
        try body.emitFmt(gpa, "    mov.u32 %r2, %tid.x;\n", .{});
        try body.emitFmt(gpa, "    mad.lo.u32 %r3, %r0, %r1, %r2;\n", .{});
        try body.emitFmt(gpa, "    ld.param.u32 %r4, [N];\n", .{});
        try body.emitFmt(gpa, "    setp.ge.u32 %p0, %r3, %r4;\n", .{});
        try body.emitFmt(gpa, "    @%p0 bra EXIT;\n", .{});

        if (scan_plan) |sp| {
            smem_bytes = sp.smem_bytes;
            try emitScanPipelineBody(gpa, tp, g, &body, sp.block_dim, io_prec);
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
    if (smem_bytes == 32) {
        try ptx.print(gpa, "    .shared .align 4 .f32 smem[8];\n", .{});
    } else if (smem_bytes > 0) {
        try ptx.print(gpa, "    .shared .align 16 .b8 smem[{d}];\n", .{smem_bytes});
    }
    try ptx.print(gpa, "    .reg .pred %p<{d}>;\n", .{@max(@as(u32, 2), body.next_p)});
    if ((is_syrk and io_prec == .bf16) or io_prec == .fp8) try ptx.print(gpa, "    .reg .b16 %rs<4>;\n", .{});
    try ptx.print(gpa, "    .reg .b32 %r<{d}>;\n", .{body.next_r});
    try ptx.print(gpa, "    .reg .u64 %rd<{d}>;\n", .{body.next_rd});
    try ptx.print(gpa, "    .reg .f32 %f<{d}>;\n\n", .{@max(@as(u32, 1), body.next_f)});
    try ptx.appendSlice(gpa, body.buf.items);
    try ptx.appendSlice(gpa, "}\n");

    return ptx.toOwnedSlice(gpa);
}

/// Emits a fused Tensor Core `mma.sync` GEMM + Scaled Residual Add (`C = A·B + res_scale * D`) kernel!
pub fn emitMatmulFusedPtx(
    gpa: std.mem.Allocator,
    mm: @FieldType(graph_mod.Op, "matmul"),
    is_syrk: bool,
    res_scale: ?f64,
    entry_name: []const u8,
    target: PtxTarget,
    io_prec: IoPrecision,
) PtxError![]u8 {
    if (io_prec == .fp8 and target != .sm_120a) return error.UnsupportedOpInPtx;
    const k_align: u32 = if (io_prec == .fp8) 64 else 32;
    if ((mm.m % 32) != 0 or (mm.n % 64) != 0 or (mm.k % k_align) != 0) return error.UnsupportedOpInPtx;
    var body = PtxBody{};
    defer body.deinit(gpa);
    try emitMatmulTensorCoreBody(gpa, &body, mm, io_prec, is_syrk, res_scale);
    try body.emitFmt(gpa, "EXIT:\n    ret;\n", .{});

    const n_in: usize = (if (is_syrk) @as(usize, 1) else 2) + (if (res_scale != null) @as(usize, 1) else 0);
    var ptx: std.ArrayList(u8) = .empty;
    errdefer ptx.deinit(gpa);
    try ptx.print(gpa, "// Generated directly by Sapphire PTX Backend (Fused Tensor Core Epilogue)\n", .{});
    try ptx.print(gpa, ".version {s}\n.target {s}\n.address_size 64\n\n", .{ target.ptxVersion(), target.archName() });
    try ptx.print(gpa, ".visible .entry {s}(\n", .{entry_name});
    for (0..n_in) |i| try ptx.print(gpa, "    .param .u64 in_{d},\n", .{i});
    try ptx.print(gpa, "    .param .u64 out_0,\n    .param .u32 N\n)\n{{\n", .{});
    try ptx.print(gpa, "    .shared .align 16 .b8 smem[10240];\n", .{});
    try ptx.print(gpa, "    .reg .pred %p<{d}>;\n", .{@max(@as(u32, 2), body.next_p)});
    if ((is_syrk and io_prec == .bf16) or io_prec == .fp8) try ptx.print(gpa, "    .reg .b16 %rs<4>;\n", .{});
    try ptx.print(gpa, "    .reg .b32 %r<{d}>;\n", .{body.next_r});
    try ptx.print(gpa, "    .reg .u64 %rd<{d}>;\n", .{body.next_rd});
    try ptx.print(gpa, "    .reg .f32 %f<{d}>;\n\n", .{@max(@as(u32, 1), body.next_f)});
    try ptx.appendSlice(gpa, body.buf.items);
    try ptx.appendSlice(gpa, "}\n");
    return ptx.toOwnedSlice(gpa);
}
