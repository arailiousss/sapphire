//! Direct Raw Native x86_64 Machine-Code CPU Backend (`Lower_x86: Graph -> NativeFn`).
//!
//! Emits executable SysV x86_64 machine code directly into `mmap(PROT_READ|PROT_WRITE|PROT_EXEC)`
//! memory via pure Linux syscalls — ZERO LLVM, ZERO C compiler, ZERO `libc`!
//!
//! Covers all three worlds of Sapphire's irreducible triangle:
//!   - `D`: SSE2 FP64 arithmetic (`addsd`/`mulsd`/`divsd`/`sqrtsd`), counted `Scan` (`Tr_⊗`),
//!          and collective `map`/`reduce_add`/`broadcast` loops.
//!   - `C`: 64-bit integer ALU, comparisons (`Bool = 1 ⊕ 1`), `branch` (`⊕`), and
//!          Turing-complete Elgot `loop_sum` (`Tr_⊕`) native loops.
//!   - `L`: Zero-GC static slot stack frame with zero-instruction structural wiring.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("types.zig");
const graph_mod = @import("graph.zig");
const TypeId = types.TypeId;
const TypePool = types.TypePool;
const Graph = graph_mod.Graph;
const Wire = graph_mod.Wire;

pub const NativeFn = *const fn (in_slots: [*]const u64, out_slots: [*]u64) callconv(.c) void;

pub const X86Error = error{
    UnsupportedTarget,
    UnsupportedOpInX86,
    MmapFailed,
    OutOfMemory,
} || graph_mod.ValidateError;

pub const CompiledFn = struct {
    mem: []align(std.heap.page_size_min) u8,
    code_len: usize,
    in_slots: usize,
    out_slots: usize,

    pub fn call(self: *const CompiledFn, ins: []const u64, outs: []u64) void {
        const f: NativeFn = @ptrCast(self.mem.ptr);
        f(ins.ptr, outs.ptr);
    }

    pub fn deinit(self: *CompiledFn) void {
        if (builtin.os.tag == .linux) {
            _ = std.os.linux.munmap(self.mem.ptr, self.mem.len);
        }
        self.mem = &.{};
    }
};

/// Exact flat 64-bit slot count for any Sapphire type (including sums `1 + max(A, B)`).
pub fn slotSize(tp: *const TypePool, ty: TypeId) usize {
    return switch (tp.get(ty)) {
        .zero, .unit => 0,
        .real, .bits, .cap => 1,
        .tensor => |p| slotSize(tp, p.a) + slotSize(tp, p.b),
        .sum => |s| 1 + @max(slotSize(tp, s.a), slotSize(tp, s.b)),
        .array => |a| @as(usize, a.len) * slotSize(tp, a.elem),
        .bang => |b| slotSize(tp, b),
        .lin_fn => 0,
    };
}

const CallPatch = struct {
    patch_pos: usize,
    callee_idx: u32,
};

const Asm = struct {
    gpa: std.mem.Allocator,
    code: std.ArrayList(u8) = .empty,
    call_patches: std.ArrayList(CallPatch) = .empty,
    next_slot: usize = 0,

    fn deinit(self: *Asm) void {
        self.call_patches.deinit(self.gpa);
        self.code.deinit(self.gpa);
    }

    fn allocSlots(self: *Asm, n: usize) usize {
        const base = self.next_slot;
        self.next_slot += n;
        return base;
    }

    fn emit(self: *Asm, bytes: []const u8) !void {
        try self.code.appendSlice(self.gpa, bytes);
    }

    fn emitU32(self: *Asm, v: u32) !void {
        try self.code.appendSlice(self.gpa, std.mem.asBytes(&v));
    }

    fn emitI32(self: *Asm, v: i32) !void {
        try self.code.appendSlice(self.gpa, std.mem.asBytes(&v));
    }

    fn emitU64(self: *Asm, v: u64) !void {
        try self.code.appendSlice(self.gpa, std.mem.asBytes(&v));
    }

    fn disp(slot: usize) u32 {
        return @intCast(slot * 8);
    }

    fn ldRaxSlot(self: *Asm, slot: usize) !void {
        try self.emit(&.{ 0x48, 0x8B, 0x84, 0x24 });
        try self.emitU32(disp(slot));
    }

    fn ldRcxSlot(self: *Asm, slot: usize) !void {
        try self.emit(&.{ 0x48, 0x8B, 0x8C, 0x24 });
        try self.emitU32(disp(slot));
    }

    fn stRaxSlot(self: *Asm, slot: usize) !void {
        try self.emit(&.{ 0x48, 0x89, 0x84, 0x24 });
        try self.emitU32(disp(slot));
    }

    fn ldXmm0Slot(self: *Asm, slot: usize) !void {
        try self.emit(&.{ 0xF2, 0x0F, 0x10, 0x84, 0x24 });
        try self.emitU32(disp(slot));
    }

    fn ldXmm1Slot(self: *Asm, slot: usize) !void {
        try self.emit(&.{ 0xF2, 0x0F, 0x10, 0x8C, 0x24 });
        try self.emitU32(disp(slot));
    }

    fn stXmm0Slot(self: *Asm, slot: usize) !void {
        try self.emit(&.{ 0xF2, 0x0F, 0x11, 0x84, 0x24 });
        try self.emitU32(disp(slot));
    }

    fn movRaxImm64(self: *Asm, v: u64) !void {
        try self.emit(&.{ 0x48, 0xB8 });
        try self.emitU64(v);
    }

    fn copySlots(self: *Asm, dst: usize, src: usize, count: usize) !void {
        if (dst == src or count == 0) return;
        if (count > 16) {
            try self.emit(&.{ 0x4D, 0x31, 0xC0 }); // xor r8, r8
            const lp = self.code.items.len;
            try self.ldRaxIndexedR8(src);
            try self.stRaxIndexedR8(dst);
            try self.emit(&.{ 0x49, 0x83, 0xC0, 0x01 }); // add r8, 1
            try self.emit(&.{ 0x49, 0x81, 0xF8 }); // cmp r8, count
            try self.emitU32(@intCast(count));
            const jb = try self.emitJumpPlaceholder(&.{ 0x0F, 0x82 });
            self.patchJump(jb, lp);
            return;
        }
        for (0..count) |k| {
            try self.ldRaxSlot(src + k);
            try self.stRaxSlot(dst + k);
        }
    }

    /// Emits a conditional/unconditional rel32 jump and returns the patch offset of its i32 disp.
    fn emitJumpPlaceholder(self: *Asm, op: []const u8) !usize {
        try self.emit(op);
        const pos = self.code.items.len;
        try self.emitI32(0);
        return pos;
    }

    fn patchJump(self: *Asm, patch_pos: usize, target_pos: usize) void {
        const rel: i32 = @intCast(@as(isize, @intCast(target_pos)) - @as(isize, @intCast(patch_pos + 4)));
        @memcpy(self.code.items[patch_pos .. patch_pos + 4], std.mem.asBytes(&rel));
    }

    /// Indexed load: `rax = [rsp + r9*8 + base_slot*8]`
    fn ldRaxIndexedR9(self: *Asm, base_slot: usize) !void {
        try self.emit(&.{ 0x4A, 0x8B, 0x84, 0xCC });
        try self.emitU32(disp(base_slot));
    }

    /// Indexed store: `[rsp + r9*8 + base_slot*8] = rax`
    fn stRaxIndexedR9(self: *Asm, base_slot: usize) !void {
        try self.emit(&.{ 0x4A, 0x89, 0x84, 0xCC });
        try self.emitU32(disp(base_slot));
    }

    /// Indexed load: `rax = [rsp + r8*8 + base_slot*8]`
    fn ldRaxIndexedR8(self: *Asm, base_slot: usize) !void {
        try self.emit(&.{ 0x4A, 0x8B, 0x84, 0xC4 });
        try self.emitU32(disp(base_slot));
    }

    /// Indexed store: `[rsp + r8*8 + base_slot*8] = rax`
    fn stRaxIndexedR8(self: *Asm, base_slot: usize) !void {
        try self.emit(&.{ 0x4A, 0x89, 0x84, 0xC4 });
        try self.emitU32(disp(base_slot));
    }
};

fn emitGraphBody(
    gpa: std.mem.Allocator,
    tp: *const TypePool,
    fns: []const Graph,
    g: *const Graph,
    a: *Asm,
    in_slot_bases: []const usize,
    out_slot_bases: []const usize,
) X86Error!void {
    const nw = g.wires.items.len;
    const wslot = try gpa.alloc(usize, nw);
    defer gpa.free(wslot);
    @memset(wslot, 0);

    for (g.inputs.items, 0..) |iw, i| wslot[iw] = in_slot_bases[i];

    for (g.nodes.items) |n| {
        const ins = g.nodeInputs(n);
        const outs = g.nodeOutputs(n);
        switch (n.op) {
            .const_unit => {},
            .const_real => |c| {
                const s = a.allocSlots(1);
                try a.movRaxImm64(@bitCast(c));
                try a.stRaxSlot(s);
                wslot[outs[0]] = s;
            },
            .const_bits => |c| {
                const s = a.allocSlots(1);
                try a.movRaxImm64(c);
                try a.stRaxSlot(s);
                wslot[outs[0]] = s;
            },
            .cast_bits_to_real => {
                const s = a.allocSlots(1);
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.emit(&.{ 0xF2, 0x48, 0x0F, 0x2A, 0xC0 }); // cvtsi2sd xmm0, rax
                try a.stXmm0Slot(s);
                wslot[outs[0]] = s;
            },
            .cast_real_to_bits => {
                const s = a.allocSlots(1);
                try a.ldXmm0Slot(wslot[ins[0]]);
                try a.emit(&.{ 0xF2, 0x48, 0x0F, 0x2C, 0xC0 }); // cvttsd2si rax, xmm0
                try a.stRaxSlot(s);
                wslot[outs[0]] = s;
            },
            .add => {
                const s = a.allocSlots(1);
                try a.ldXmm0Slot(wslot[ins[0]]);
                try a.ldXmm1Slot(wslot[ins[1]]);
                try a.emit(&.{ 0xF2, 0x0F, 0x58, 0xC1 }); // addsd xmm0, xmm1
                try a.stXmm0Slot(s);
                wslot[outs[0]] = s;
            },
            .mul => {
                const s = a.allocSlots(1);
                try a.ldXmm0Slot(wslot[ins[0]]);
                try a.ldXmm1Slot(wslot[ins[1]]);
                try a.emit(&.{ 0xF2, 0x0F, 0x59, 0xC1 }); // mulsd xmm0, xmm1
                try a.stXmm0Slot(s);
                wslot[outs[0]] = s;
            },
            .rcp => {
                const s = a.allocSlots(1);
                try a.movRaxImm64(@bitCast(@as(f64, 1.0)));
                try a.emit(&.{ 0x66, 0x48, 0x0F, 0x6E, 0xC0 }); // movq xmm0, rax
                try a.ldXmm1Slot(wslot[ins[0]]);
                try a.emit(&.{ 0xF2, 0x0F, 0x5E, 0xC1 }); // divsd xmm0, xmm1
                try a.stXmm0Slot(s);
                wslot[outs[0]] = s;
            },
            .rsqrt => {
                const s = a.allocSlots(1);
                try a.movRaxImm64(@bitCast(@as(f64, 1.0)));
                try a.emit(&.{ 0x66, 0x48, 0x0F, 0x6E, 0xC0 }); // movq xmm0, rax
                try a.ldXmm1Slot(wslot[ins[0]]);
                try a.emit(&.{ 0xF2, 0x0F, 0x51, 0xC9 }); // sqrtsd xmm1, xmm1
                try a.emit(&.{ 0xF2, 0x0F, 0x5E, 0xC1 }); // divsd xmm0, xmm1
                try a.stXmm0Slot(s);
                wslot[outs[0]] = s;
            },
            .log2 => {
                // Native x87 hardware `fyl2x` (exact IEEE FP64, zero libc/libm!)
                const s = a.allocSlots(1);
                try a.emit(&.{ 0xD9, 0xE8 }); // fld1
                try a.emit(&.{ 0xDD, 0x84, 0x24 }); // fld qword [rsp + disp32]
                try a.emitU32(Asm.disp(wslot[ins[0]]));
                try a.emit(&.{ 0xD9, 0xF1 }); // fyl2x
                try a.emit(&.{ 0xDD, 0x9C, 0x24 }); // fstp qword [rsp + disp32]
                try a.emitU32(Asm.disp(s));
                wslot[outs[0]] = s;
            },
            .exp2 => {
                // Native x87 hardware `frndint` + `f2xm1` + `fscale` (exact IEEE FP64, zero libc/libm!)
                const s = a.allocSlots(1);
                try a.emit(&.{ 0xDD, 0x84, 0x24 }); // fld qword [rsp + disp32]
                try a.emitU32(Asm.disp(wslot[ins[0]]));
                try a.emit(&.{ 0xD9, 0xC0, 0xD9, 0xFC, 0xDC, 0xE9, 0xD9, 0xC9, 0xD9, 0xF0, 0xD9, 0xE8, 0xDE, 0xC1, 0xD9, 0xFD, 0xDD, 0xD9 });
                try a.emit(&.{ 0xDD, 0x9C, 0x24 }); // fstp qword [rsp + disp32]
                try a.emitU32(Asm.disp(s));
                wslot[outs[0]] = s;
            },
            .iadd => {
                const s = a.allocSlots(1);
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.ldRcxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0x01, 0xC8 }); // add rax, rcx
                try a.stRaxSlot(s);
                wslot[outs[0]] = s;
            },
            .isub => {
                const s = a.allocSlots(1);
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.ldRcxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0x29, 0xC8 }); // sub rax, rcx
                try a.stRaxSlot(s);
                wslot[outs[0]] = s;
            },
            .imul => {
                const s = a.allocSlots(1);
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.ldRcxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0x0F, 0xAF, 0xC1 }); // imul rax, rcx
                try a.stRaxSlot(s);
                wslot[outs[0]] = s;
            },
            .idiv => {
                const s = a.allocSlots(1);
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.ldRcxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0x31, 0xD2, 0x48, 0xF7, 0xF1 }); // xor rdx,rdx; div rcx
                try a.stRaxSlot(s);
                wslot[outs[0]] = s;
            },
            .nand => {
                const s = a.allocSlots(1);
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.ldRcxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0x21, 0xC8, 0x48, 0xF7, 0xD0 }); // and rax,rcx; not rax
                try a.stRaxSlot(s);
                wslot[outs[0]] = s;
            },
            .shl => {
                const s = a.allocSlots(1);
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.ldRcxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0xD3, 0xE0 }); // shl rax, cl
                try a.stRaxSlot(s);
                wslot[outs[0]] = s;
            },
            .shr => {
                const s = a.allocSlots(1);
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.ldRcxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0xD3, 0xE8 }); // shr rax, cl
                try a.stRaxSlot(s);
                wslot[outs[0]] = s;
            },
            .lt_real => {
                const s = a.allocSlots(1);
                try a.ldXmm0Slot(wslot[ins[0]]);
                try a.ldXmm1Slot(wslot[ins[1]]);
                try a.emit(&.{ 0x66, 0x0F, 0x2E, 0xC1, 0x0F, 0x93, 0xC0, 0x48, 0x0F, 0xB6, 0xC0 }); // ucomisd; setae al; movzx rax, al
                try a.stRaxSlot(s);
                wslot[outs[0]] = s;
            },
            .lt_bits => {
                const s = a.allocSlots(1);
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.ldRcxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0x39, 0xC8, 0x0F, 0x93, 0xC0, 0x48, 0x0F, 0xB6, 0xC0 }); // cmp rax,rcx; setae al; movzx rax, al
                try a.stRaxSlot(s);
                wslot[outs[0]] = s;
            },
            .eq_bits => {
                const s = a.allocSlots(1);
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.ldRcxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0x39, 0xC8, 0x0F, 0x95, 0xC0, 0x48, 0x0F, 0xB6, 0xC0 }); // cmp rax,rcx; setne al; movzx rax, al
                try a.stRaxSlot(s);
                wslot[outs[0]] = s;
            },
            .pair => {
                const sa = slotSize(tp, g.wires.items[ins[0]]);
                const sb = slotSize(tp, g.wires.items[ins[1]]);
                const base = a.allocSlots(sa + sb);
                try a.copySlots(base, wslot[ins[0]], sa);
                try a.copySlots(base + sa, wslot[ins[1]], sb);
                wslot[outs[0]] = base;
            },
            .unpack => {
                const sa = slotSize(tp, g.wires.items[outs[0]]);
                wslot[outs[0]] = wslot[ins[0]];
                wslot[outs[1]] = wslot[ins[0]] + sa;
            },
            .fst => wslot[outs[0]] = wslot[ins[0]],
            .snd => {
                const pt = tp.get(g.wires.items[ins[0]]).tensor;
                wslot[outs[0]] = wslot[ins[0]] + slotSize(tp, pt.a);
            },
            .inl => {
                const osz = slotSize(tp, g.wires.items[outs[0]]);
                const psz = slotSize(tp, g.wires.items[ins[0]]);
                const base = a.allocSlots(osz);
                try a.movRaxImm64(0);
                try a.stRaxSlot(base);
                try a.copySlots(base + 1, wslot[ins[0]], psz);
                wslot[outs[0]] = base;
            },
            .inr => {
                const osz = slotSize(tp, g.wires.items[outs[0]]);
                const psz = slotSize(tp, g.wires.items[ins[0]]);
                const base = a.allocSlots(osz);
                try a.movRaxImm64(1);
                try a.stRaxSlot(base);
                try a.copySlots(base + 1, wslot[ins[0]], psz);
                wslot[outs[0]] = base;
            },
            .pack_array => |len| {
                const esz = slotSize(tp, tp.get(g.wires.items[outs[0]]).array.elem);
                const base = a.allocSlots(@as(usize, len) * esz);
                for (0..len) |k| try a.copySlots(base + k * esz, wslot[ins[k]], esz);
                wslot[outs[0]] = base;
            },
            .unpack_array => |len| {
                const esz = slotSize(tp, tp.get(g.wires.items[ins[0]]).array.elem);
                for (0..len) |k| wslot[outs[k]] = wslot[ins[0]] + k * esz;
            },
            .reshape, .box, .unbox => wslot[outs[0]] = wslot[ins[0]],
            .transpose => |tr| {
                const base = a.allocSlots(@as(usize, tr.rows) * tr.cols);
                wslot[outs[0]] = base;
                for (0..tr.rows) |r| {
                    for (0..tr.cols) |c| {
                        try a.ldRaxSlot(wslot[ins[0]] + r * tr.cols + c);
                        try a.stRaxSlot(base + c * tr.rows + r);
                    }
                }
            },
            .tril => |tl| {
                const base = a.allocSlots(@as(usize, tl.n) * tl.n);
                wslot[outs[0]] = base;
                for (0..tl.n) |r| {
                    for (0..tl.n) |c| {
                        const keep = if (tl.include_diag) c <= r else c < r;
                        if (keep) {
                            try a.ldRaxSlot(wslot[ins[0]] + r * tl.n + c);
                        } else {
                            try a.emit(&.{ 0x48, 0x31, 0xC0 }); // xor rax, rax (0.0)
                        }
                        try a.stRaxSlot(base + r * tl.n + c);
                    }
                }
            },
            .matmul => |mm| {
                const base = a.allocSlots(@as(usize, mm.m) * mm.n);
                wslot[outs[0]] = base;
                for (0..mm.m) |i| {
                    for (0..mm.n) |j| {
                        try a.emit(&.{ 0x66, 0x0F, 0x57, 0xC0 }); // xorpd xmm0, xmm0
                        for (0..mm.k) |p| {
                            const a_off = if (mm.trans_a) p * mm.m + i else i * mm.k + p;
                            const b_off = if (mm.trans_b) j * mm.k + p else p * mm.n + j;
                            try a.ldXmm1Slot(wslot[ins[0]] + a_off);
                            try a.emit(&.{ 0xF2, 0x0F, 0x59, 0x8C, 0x24 }); // mulsd xmm1, [rsp + disp32]
                            try a.emitU32(Asm.disp(wslot[ins[1]] + b_off));
                            try a.emit(&.{ 0xF2, 0x0F, 0x58, 0xC1 }); // addsd xmm0, xmm1
                        }
                        try a.stXmm0Slot(base + i * mm.n + j);
                    }
                }
            },
            .tri_solve => |ts| {
                const base = a.allocSlots(@as(usize, ts.n) * ts.cols);
                wslot[outs[0]] = base;
                try a.copySlots(base, wslot[ins[1]], @as(usize, ts.n) * ts.cols);
                if (!ts.upper) {
                    for (0..ts.n) |i| {
                        for (0..ts.cols) |c| {
                            try a.ldXmm0Slot(base + i * ts.cols + c);
                            for (0..i) |j| {
                                try a.ldXmm1Slot(wslot[ins[0]] + i * ts.n + j);
                                try a.emit(&.{ 0xF2, 0x0F, 0x59, 0x8C, 0x24 }); // mulsd xmm1, [rsp + disp32]
                                try a.emitU32(Asm.disp(base + j * ts.cols + c));
                                try a.emit(&.{ 0xF2, 0x0F, 0x5C, 0xC1 }); // subsd xmm0, xmm1
                            }
                            try a.stXmm0Slot(base + i * ts.cols + c);
                        }
                    }
                } else {
                    var i: usize = ts.n;
                    while (i > 0) {
                        i -= 1;
                        for (0..ts.cols) |c| {
                            try a.ldXmm0Slot(base + i * ts.cols + c);
                            for (i + 1..ts.n) |j| {
                                try a.ldXmm1Slot(wslot[ins[0]] + j * ts.n + i);
                                try a.emit(&.{ 0xF2, 0x0F, 0x59, 0x8C, 0x24 }); // mulsd xmm1, [rsp + disp32]
                                try a.emitU32(Asm.disp(base + j * ts.cols + c));
                                try a.emit(&.{ 0xF2, 0x0F, 0x5C, 0xC1 }); // subsd xmm0, xmm1
                            }
                            try a.stXmm0Slot(base + i * ts.cols + c);
                        }
                    }
                }
            },
            .branch => |br| {
                const b_outs = try gpa.alloc(usize, outs.len);
                defer gpa.free(b_outs);
                for (outs, 0..) |ow, j| {
                    b_outs[j] = a.allocSlots(slotSize(tp, g.wires.items[ow]));
                    wslot[ow] = b_outs[j];
                }
                const arm_ins = try gpa.alloc(usize, ins.len);
                defer gpa.free(arm_ins);
                arm_ins[0] = wslot[ins[0]] + 1; // payload slot right after tag!
                for (ins[1..], 1..) |iw, k| arm_ins[k] = wslot[iw];

                try a.ldRaxSlot(wslot[ins[0]]);
                try a.emit(&.{ 0x48, 0x85, 0xC0 }); // test rax, rax
                const j_right = try a.emitJumpPlaceholder(&.{ 0x0F, 0x85 }); // jne right
                try emitGraphBody(gpa, tp, fns, &g.sub_graphs.items[br.left], a, arm_ins, b_outs);
                const j_done = try a.emitJumpPlaceholder(&.{0xE9}); // jmp done
                a.patchJump(j_right, a.code.items.len);
                try emitGraphBody(gpa, tp, fns, &g.sub_graphs.items[br.right], a, arm_ins, b_outs);
                a.patchJump(j_done, a.code.items.len);
            },
            .loop_sum => |lp| {
                const sg = &g.sub_graphs.items[lp.step];
                const s_sz = slotSize(tp, g.wires.items[ins[0]]);
                const out_sz = slotSize(tp, g.wires.items[outs[0]]);
                const step_out_ty = sg.wires.items[sg.outputs.items[0]];
                const step_out_sz = slotSize(tp, step_out_ty);

                const st_base = a.allocSlots(s_sz);
                const res_base = a.allocSlots(step_out_sz);
                const fin_base = a.allocSlots(out_sz);
                wslot[outs[0]] = fin_base;

                try a.copySlots(st_base, wslot[ins[0]], s_sz);
                const loop_top = a.code.items.len;
                try emitGraphBody(gpa, tp, fns, sg, a, &.{st_base}, &.{res_base});
                try a.ldRaxSlot(res_base); // tag: 0 = done (inl), 1 = continue (inr)
                try a.emit(&.{ 0x48, 0x85, 0xC0 }); // test rax, rax
                const j_done = try a.emitJumpPlaceholder(&.{ 0x0F, 0x84 }); // je done
                try a.copySlots(st_base, res_base + 1, s_sz);
                const j_back = try a.emitJumpPlaceholder(&.{0xE9}); // jmp loop_top
                a.patchJump(j_back, loop_top);
                a.patchJump(j_done, a.code.items.len);
                try a.copySlots(fin_base, res_base + 1, out_sz);
            },
            .scan => |sc| {
                const sg = &g.sub_graphs.items[sc.step];
                const s_sz = slotSize(tp, g.wires.items[ins[0]]);
                const n_x = ins.len - 1;
                const n_y = outs.len - 1;

                const st_base = a.allocSlots(s_sz);
                const st_nxt = a.allocSlots(s_sz);
                wslot[outs[0]] = st_base;

                const x_szs = try gpa.alloc(usize, n_x);
                defer gpa.free(x_szs);
                const x_curs = try gpa.alloc(usize, n_x);
                defer gpa.free(x_curs);
                for (0..n_x) |i| {
                    x_szs[i] = slotSize(tp, tp.get(g.wires.items[ins[1 + i]]).array.elem);
                    x_curs[i] = a.allocSlots(x_szs[i]);
                }

                const y_szs = try gpa.alloc(usize, n_y);
                defer gpa.free(y_szs);
                const y_curs = try gpa.alloc(usize, n_y);
                defer gpa.free(y_curs);
                for (0..n_y) |j| {
                    y_szs[j] = slotSize(tp, tp.get(g.wires.items[outs[1 + j]]).array.elem);
                    y_curs[j] = a.allocSlots(y_szs[j]);
                    wslot[outs[1 + j]] = a.allocSlots(@as(usize, sc.steps) * y_szs[j]);
                }

                const step_ins = try gpa.alloc(usize, ins.len);
                defer gpa.free(step_ins);
                step_ins[0] = st_base;
                for (0..n_x) |i| step_ins[1 + i] = x_curs[i];

                const step_outs = try gpa.alloc(usize, outs.len);
                defer gpa.free(step_outs);
                step_outs[0] = st_nxt;
                for (0..n_y) |j| step_outs[1 + j] = y_curs[j];

                try a.copySlots(st_base, wslot[ins[0]], s_sz);
                const idx_slot = a.allocSlots(1);
                try a.movRaxImm64(if (sc.reverse) sc.steps - 1 else 0);
                try a.stRaxSlot(idx_slot);
                const lp_top = a.code.items.len;

                for (0..n_x) |i| {
                    try a.movRaxImm64(x_szs[i]);
                    try a.ldRcxSlot(idx_slot);
                    try a.emit(&.{ 0x48, 0x0F, 0xAF, 0xC1, 0x49, 0x89, 0xC1 }); // imul rax,rcx; mov r9,rax
                    for (0..x_szs[i]) |k| {
                        try a.ldRaxIndexedR9(wslot[ins[1 + i]] + k);
                        try a.stRaxSlot(x_curs[i] + k);
                    }
                }

                try emitGraphBody(gpa, tp, fns, sg, a, step_ins, step_outs);
                try a.copySlots(st_base, st_nxt, s_sz);

                for (0..n_y) |j| {
                    try a.movRaxImm64(y_szs[j]);
                    try a.ldRcxSlot(idx_slot);
                    try a.emit(&.{ 0x48, 0x0F, 0xAF, 0xC1, 0x49, 0x89, 0xC1 }); // imul rax,rcx; mov r9,rax
                    for (0..y_szs[j]) |k| {
                        try a.ldRaxSlot(y_curs[j] + k);
                        try a.stRaxIndexedR9(wslot[outs[1 + j]] + k);
                    }
                }

                if (sc.reverse) {
                    try a.ldRaxSlot(idx_slot);
                    try a.emit(&.{ 0x48, 0x85, 0xC0 }); // test rax, rax
                    const j_end = try a.emitJumpPlaceholder(&.{ 0x0F, 0x84 }); // je end
                    try a.emit(&.{ 0x48, 0x83, 0xE8, 0x01 }); // sub rax, 1
                    try a.stRaxSlot(idx_slot);
                    const j_bk = try a.emitJumpPlaceholder(&.{0xE9});
                    a.patchJump(j_bk, lp_top);
                    a.patchJump(j_end, a.code.items.len);
                } else {
                    try a.ldRaxSlot(idx_slot);
                    try a.emit(&.{ 0x48, 0x83, 0xC0, 0x01 }); // add rax, 1
                    try a.stRaxSlot(idx_slot);
                    try a.emit(&.{ 0x48, 0x3D }); // cmp rax, imm32
                    try a.emitU32(sc.steps);
                    const j_lp = try a.emitJumpPlaceholder(&.{ 0x0F, 0x82 }); // jb lp_top
                    a.patchJump(j_lp, lp_top);
                }
            },
            .broadcast => |len| {
                const esz = slotSize(tp, g.wires.items[ins[0]]);
                const base = a.allocSlots(@as(usize, len) * esz);
                wslot[outs[0]] = base;
                if (esz == 1) {
                    try a.ldRaxSlot(wslot[ins[0]]);
                    try a.emit(&.{ 0x4D, 0x31, 0xC0 }); // xor r8, r8
                    const lp = a.code.items.len;
                    try a.stRaxIndexedR8(base);
                    try a.emit(&.{ 0x49, 0x83, 0xC0, 0x01 });
                    try a.emit(&.{ 0x49, 0x81, 0xF8 });
                    try a.emitU32(len);
                    const jb = try a.emitJumpPlaceholder(&.{ 0x0F, 0x82 });
                    a.patchJump(jb, lp);
                } else {
                    for (0..len) |t| try a.copySlots(base + t * esz, wslot[ins[0]], esz);
                }
            },
            .reduce => |r| {
                const s = a.allocSlots(1);
                wslot[outs[0]] = s;
                if (r.kind == .add) {
                    try a.emit(&.{ 0x66, 0x0F, 0x57, 0xC0 }); // xorpd xmm0, xmm0
                } else {
                    try a.movRaxImm64(0xFFF0000000000000); // -inf
                    try a.emit(&.{ 0x66, 0x48, 0x0F, 0x6E, 0xC0 }); // movq xmm0, rax
                }
                try a.emit(&.{ 0x4D, 0x31, 0xC0 }); // xor r8, r8
                const lp = a.code.items.len;
                try a.ldRaxIndexedR8(wslot[ins[0]]);
                try a.emit(&.{ 0x66, 0x48, 0x0F, 0x6E, 0xC8 }); // movq xmm1, rax
                if (r.kind == .add) {
                    try a.emit(&.{ 0xF2, 0x0F, 0x58, 0xC1 }); // addsd xmm0, xmm1
                } else {
                    try a.emit(&.{ 0xF2, 0x0F, 0x5F, 0xC1 }); // maxsd xmm0, xmm1
                }
                try a.emit(&.{ 0x49, 0x83, 0xC0, 0x01 }); // add r8, 1
                try a.emit(&.{ 0x49, 0x81, 0xF8 }); // cmp r8, len
                try a.emitU32(r.len);
                const jb = try a.emitJumpPlaceholder(&.{ 0x0F, 0x82 });
                a.patchJump(jb, lp);
                try a.stXmm0Slot(s);
            },
            .max_grad => |len| {
                const base = a.allocSlots(len);
                wslot[outs[0]] = base;
                try a.ldXmm1Slot(wslot[ins[1]]); // m
                try a.emit(&.{ 0x4D, 0x31, 0xC0 }); // xor r8, r8
                const lp = a.code.items.len;
                try a.ldRaxIndexedR8(wslot[ins[0]]);
                try a.emit(&.{ 0x66, 0x48, 0x0F, 0x6E, 0xC0 }); // movq xmm0, rax
                try a.emit(&.{ 0x66, 0x0F, 0x2E, 0xC1 }); // ucomisd xmm0, xmm1
                const j_ne = try a.emitJumpPlaceholder(&.{ 0x0F, 0x85 }); // jne zero
                try a.ldRaxSlot(wslot[ins[2]]); // dz
                const j_st = try a.emitJumpPlaceholder(&.{0xE9});
                a.patchJump(j_ne, a.code.items.len);
                try a.emit(&.{ 0x48, 0x31, 0xC0 }); // xor rax, rax (0.0)
                a.patchJump(j_st, a.code.items.len);
                try a.stRaxIndexedR8(base);
                try a.emit(&.{ 0x49, 0x83, 0xC0, 0x01 });
                try a.emit(&.{ 0x49, 0x81, 0xF8 });
                try a.emitU32(len);
                const jb = try a.emitJumpPlaceholder(&.{ 0x0F, 0x82 });
                a.patchJump(jb, lp);
            },
            .index => {
                const esz = slotSize(tp, g.wires.items[outs[0]]);
                const base = a.allocSlots(esz);
                wslot[outs[0]] = base;
                try a.movRaxImm64(esz);
                try a.ldRcxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0x0F, 0xAF, 0xC1, 0x49, 0x89, 0xC1 }); // imul rax,rcx; mov r9,rax
                for (0..esz) |k| {
                    try a.ldRaxIndexedR9(wslot[ins[0]] + k);
                    try a.stRaxSlot(base + k);
                }
            },
            .scatter_add => {
                const arr_sz = slotSize(tp, g.wires.items[outs[0]]);
                const esz = slotSize(tp, g.wires.items[ins[2]]);
                const base = a.allocSlots(arr_sz);
                wslot[outs[0]] = base;
                try a.copySlots(base, wslot[ins[0]], arr_sz);
                try a.movRaxImm64(esz);
                try a.ldRcxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0x0F, 0xAF, 0xC1, 0x49, 0x89, 0xC1 }); // imul rax,rcx; mov r9,rax
                for (0..esz) |k| {
                    try a.ldRaxIndexedR9(base + k);
                    try a.emit(&.{ 0x66, 0x48, 0x0F, 0x6E, 0xC0 }); // movq xmm0, rax
                    try a.ldXmm1Slot(wslot[ins[2]] + k);
                    try a.emit(&.{ 0xF2, 0x0F, 0x58, 0xC1 }); // addsd xmm0, xmm1
                    try a.emit(&.{ 0x66, 0x48, 0x0F, 0x7E, 0xC0 }); // movq rax, xmm0
                    try a.stRaxIndexedR9(base + k);
                }
            },
            .map => |m| {
                const bg = &g.sub_graphs.items[m.body];
                const in_cur = try gpa.alloc(usize, ins.len);
                defer gpa.free(in_cur);
                const in_sz = try gpa.alloc(usize, ins.len);
                defer gpa.free(in_sz);
                const out_cur = try gpa.alloc(usize, outs.len);
                defer gpa.free(out_cur);
                const out_sz = try gpa.alloc(usize, outs.len);
                defer gpa.free(out_sz);
                for (ins, 0..) |iw, i| {
                    in_sz[i] = slotSize(tp, tp.get(g.wires.items[iw]).array.elem);
                    in_cur[i] = a.allocSlots(in_sz[i]);
                }
                for (outs, 0..) |ow, j| {
                    out_sz[j] = slotSize(tp, tp.get(g.wires.items[ow]).array.elem);
                    out_cur[j] = a.allocSlots(out_sz[j]);
                    wslot[ow] = a.allocSlots(@as(usize, m.len) * out_sz[j]);
                }
                const idx_slot = a.allocSlots(1);
                try a.movRaxImm64(0);
                try a.stRaxSlot(idx_slot);
                const lp = a.code.items.len;
                for (ins, 0..) |iw, i| {
                    try a.movRaxImm64(in_sz[i]);
                    try a.ldRcxSlot(idx_slot);
                    try a.emit(&.{ 0x48, 0x0F, 0xAF, 0xC1, 0x49, 0x89, 0xC1 }); // imul rax,rcx; mov r9,rax
                    for (0..in_sz[i]) |k| {
                        try a.ldRaxIndexedR9(wslot[iw] + k);
                        try a.stRaxSlot(in_cur[i] + k);
                    }
                }
                try emitGraphBody(gpa, tp, fns, bg, a, in_cur, out_cur);
                for (outs, 0..) |ow, j| {
                    try a.movRaxImm64(out_sz[j]);
                    try a.ldRcxSlot(idx_slot);
                    try a.emit(&.{ 0x48, 0x0F, 0xAF, 0xC1, 0x49, 0x89, 0xC1 }); // imul rax,rcx; mov r9,rax
                    for (0..out_sz[j]) |k| {
                        try a.ldRaxSlot(out_cur[j] + k);
                        try a.stRaxIndexedR9(wslot[ow] + k);
                    }
                }
                try a.ldRaxSlot(idx_slot);
                try a.emit(&.{ 0x48, 0x83, 0xC0, 0x01 }); // add rax, 1
                try a.stRaxSlot(idx_slot);
                try a.emit(&.{ 0x48, 0x3D });
                try a.emitU32(m.len);
                const jb = try a.emitJumpPlaceholder(&.{ 0x0F, 0x82 });
                a.patchJump(jb, lp);
            },
            .alloc_buf => {
                // Linux SYS_mmap(0, (len+1)*8, PROT_RW, MAP_PRIVATE|ANON, -1, 0); store byte size at [ptr], return ptr+8.
                const sz_slot = a.allocSlots(1);
                const out_slot = a.allocSlots(1);
                wslot[outs[0]] = out_slot;
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.emit(&.{ 0x48, 0x83, 0xC0, 0x01, 0x48, 0xC1, 0xE0, 0x03 }); // add rax,1; shl rax,3
                try a.stRaxSlot(sz_slot);
                try a.emit(&.{ 0x48, 0x89, 0xC6, 0x48, 0x31, 0xFF }); // mov rsi,rax; xor rdi,rdi
                try a.emit(&.{ 0x48, 0xC7, 0xC2, 0x03, 0x00, 0x00, 0x00 }); // mov rdx, 3 (PROT_READ|PROT_WRITE)
                try a.emit(&.{ 0x49, 0xC7, 0xC2, 0x22, 0x00, 0x00, 0x00 }); // mov r10, 0x22 (MAP_PRIVATE|ANON)
                try a.emit(&.{ 0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF }); // mov r8, -1
                try a.emit(&.{ 0x4D, 0x31, 0xC9 }); // xor r9, r9
                try a.emit(&.{ 0x48, 0xC7, 0xC0, 0x09, 0x00, 0x00, 0x00, 0x0F, 0x05 }); // mov rax,9; syscall
                try a.ldRcxSlot(sz_slot);
                try a.emit(&.{ 0x48, 0x89, 0x08, 0x48, 0x83, 0xC0, 0x08 }); // mov [rax],rcx; add rax,8
                try a.stRaxSlot(out_slot);
            },
            .load_buf => |is_byte| {
                const v_slot = a.allocSlots(1);
                wslot[outs[0]] = wslot[ins[0]];
                wslot[outs[1]] = v_slot;
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.ldRcxSlot(wslot[ins[1]]);
                if (is_byte) {
                    try a.emit(&.{ 0x48, 0x0F, 0xB6, 0x04, 0x08 }); // movzx rax, byte [rax + rcx]
                } else {
                    try a.emit(&.{ 0x48, 0x8B, 0x04, 0xC8 }); // mov rax, [rax + rcx*8]
                }
                try a.stRaxSlot(v_slot);
            },
            .store_buf => |is_byte| {
                wslot[outs[0]] = wslot[ins[0]];
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.ldRcxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0x8B, 0x94, 0x24 }); // mov rdx, [rsp + disp32]
                try a.emitU32(Asm.disp(wslot[ins[2]]));
                if (is_byte) {
                    try a.emit(&.{ 0x88, 0x14, 0x08 }); // mov byte [rax + rcx], dl
                } else {
                    try a.emit(&.{ 0x48, 0x89, 0x14, 0xC8 }); // mov [rax + rcx*8], rdx
                }
            },
            .free_buf => {
                // Linux SYS_munmap(ptr - 8, [ptr - 8])
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.emit(&.{ 0x48, 0x83, 0xE8, 0x08, 0x48, 0x89, 0xC7, 0x48, 0x8B, 0x30 }); // sub rax,8; mov rdi,rax; mov rsi,[rax]
                try a.emit(&.{ 0x48, 0xC7, 0xC0, 0x0B, 0x00, 0x00, 0x00, 0x0F, 0x05 }); // mov rax,11; syscall
            },
            .open_file => {
                // Linux SYS_openat(AT_FDCWD=-100, path_buf, flags, 0o755) -> fd
                const fd_slot = a.allocSlots(1);
                wslot[outs[0]] = wslot[ins[0]];
                wslot[outs[1]] = fd_slot;
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.emit(&.{ 0x48, 0x89, 0xC6 }); // mov rsi, rax (path)
                try a.ldRaxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0x89, 0xC2 }); // mov rdx, rax (flags)
                try a.emit(&.{ 0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF }); // mov rdi, -100 (AT_FDCWD)
                try a.emit(&.{ 0x49, 0xC7, 0xC2, 0xED, 0x01, 0x00, 0x00 }); // mov r10, 0o755
                try a.emit(&.{ 0x48, 0xC7, 0xC0, 0x01, 0x01, 0x00, 0x00, 0x0F, 0x05 }); // mov rax, 257; syscall
                try a.stRaxSlot(fd_slot);
            },
            .read_file, .write_file => {
                const n_slot = a.allocSlots(1);
                wslot[outs[0]] = wslot[ins[0]];
                wslot[outs[1]] = wslot[ins[1]];
                wslot[outs[2]] = n_slot;
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.emit(&.{ 0x48, 0x89, 0xC7 }); // mov rdi, fd
                try a.ldRaxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0x89, 0xC6 }); // mov rsi, buf
                try a.ldRaxSlot(wslot[ins[2]]);
                try a.emit(&.{ 0x48, 0x89, 0xC2 }); // mov rdx, nbytes
                if (n.op == .read_file) {
                    try a.emit(&.{ 0x48, 0x31, 0xC0, 0x0F, 0x05 }); // xor rax,rax (SYS_read); syscall
                } else {
                    try a.emit(&.{ 0x48, 0xC7, 0xC0, 0x01, 0x00, 0x00, 0x00, 0x0F, 0x05 }); // mov rax,1 (SYS_write); syscall
                }
                try a.stRaxSlot(n_slot);
            },
            .write_stdout => {
                const n_slot = a.allocSlots(1);
                wslot[outs[0]] = wslot[ins[0]];
                wslot[outs[1]] = n_slot;
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.emit(&.{ 0x48, 0x89, 0xC6 }); // mov rsi, buf
                try a.ldRaxSlot(wslot[ins[1]]);
                try a.emit(&.{ 0x48, 0x89, 0xC2 }); // mov rdx, nbytes
                try a.emit(&.{ 0x48, 0xC7, 0xC7, 0x01, 0x00, 0x00, 0x00 }); // mov rdi, 1
                try a.emit(&.{ 0x48, 0xC7, 0xC0, 0x01, 0x00, 0x00, 0x00, 0x0F, 0x05 }); // mov rax, 1; syscall
                try a.stRaxSlot(n_slot);
            },
            .close_file => {
                try a.ldRaxSlot(wslot[ins[0]]);
                try a.emit(&.{ 0x48, 0x89, 0xC7 }); // mov rdi, fd
                try a.emit(&.{ 0x48, 0xC7, 0xC0, 0x03, 0x00, 0x00, 0x00, 0x0F, 0x05 }); // mov rax, 3 (SYS_close); syscall
            },
            .call => |fn_idx| {
                const callee = &fns[fn_idx];
                var in_total: usize = 0;
                for (callee.inputs.items) |iw| in_total += slotSize(tp, callee.wires.items[iw]);
                var out_total: usize = 0;
                for (callee.outputs.items) |ow| out_total += slotSize(tp, callee.wires.items[ow]);

                const arg_base = a.allocSlots(in_total);
                const ret_base = a.allocSlots(out_total);
                var in_off: usize = 0;
                for (ins) |iw| {
                    const sz = slotSize(tp, g.wires.items[iw]);
                    try a.copySlots(arg_base + in_off, wslot[iw], sz);
                    in_off += sz;
                }
                try a.emit(&.{ 0x48, 0x8D, 0xBC, 0x24 }); // lea rdi, [rsp + disp32]
                try a.emitU32(Asm.disp(arg_base));
                try a.emit(&.{ 0x48, 0x8D, 0xB4, 0x24 }); // lea rsi, [rsp + disp32]
                try a.emitU32(Asm.disp(ret_base));
                try a.emit(&.{0xE8}); // call rel32
                const patch_pos = a.code.items.len;
                try a.emitI32(0);
                try a.call_patches.append(a.gpa, .{ .patch_pos = patch_pos, .callee_idx = fn_idx });

                var out_off: usize = 0;
                for (outs) |ow| {
                    const sz = slotSize(tp, g.wires.items[ow]);
                    wslot[ow] = ret_base + out_off;
                    out_off += sz;
                }
            },
            else => return error.UnsupportedOpInX86,
        }
    }

    for (g.outputs.items, 0..) |ow, j| {
        const sz = slotSize(tp, g.wires.items[ow]);
        try a.copySlots(out_slot_bases[j], wslot[ow], sz);
    }
}

fn collectCalls(g: *const Graph, reachable: []bool, queue: *std.ArrayList(usize), gpa: std.mem.Allocator) !void {
    for (g.nodes.items) |n| {
        if (n.op == .call) {
            const idx: usize = n.op.call;
            if (idx < reachable.len and !reachable[idx]) {
                reachable[idx] = true;
                try queue.append(gpa, idx);
            }
        }
    }
    for (g.sub_graphs.items) |*sg| try collectCalls(sg, reachable, queue, gpa);
}

fn emitOneFn(gpa: std.mem.Allocator, tp: *const TypePool, fns: []const Graph, g: *const Graph, a: *Asm) X86Error!struct { in_slots: usize, out_slots: usize } {
    _ = try g.validate(gpa, tp);
    a.next_slot = 0;

    // SysV x86_64 prologue: push r12, r13; mov r12, rdi; mov r13, rsi; sub rsp, <frame>
    try a.emit(&.{ 0x41, 0x54, 0x41, 0x55 }); // push r12; push r13
    try a.emit(&.{ 0x49, 0x89, 0xFC, 0x49, 0x89, 0xF5 }); // mov r12, rdi; mov r13, rsi
    try a.emit(&.{ 0x48, 0x81, 0xEC }); // sub rsp, imm32
    const sub_patch = a.code.items.len;
    try a.emitU32(0);

    // Load flat input slots from `[r12 + ...]` into local stack slots.
    const in_bases = try gpa.alloc(usize, g.inputs.items.len);
    defer gpa.free(in_bases);
    var in_off: usize = 0;
    for (g.inputs.items, 0..) |iw, i| {
        const sz = slotSize(tp, g.wires.items[iw]);
        in_bases[i] = a.allocSlots(sz);
        if (sz > 16) {
            try a.emit(&.{ 0x4D, 0x31, 0xC0 }); // xor r8, r8
            const lp = a.code.items.len;
            try a.emit(&.{ 0x4B, 0x8B, 0x84, 0xC4 }); // mov rax, [r12 + r8*8 + disp32]
            try a.emitU32(@intCast(in_off * 8));
            try a.stRaxIndexedR8(in_bases[i]);
            try a.emit(&.{ 0x49, 0x83, 0xC0, 0x01 });
            try a.emit(&.{ 0x49, 0x81, 0xF8 });
            try a.emitU32(@intCast(sz));
            const jb = try a.emitJumpPlaceholder(&.{ 0x0F, 0x82 });
            a.patchJump(jb, lp);
        } else {
            for (0..sz) |k| {
                try a.emit(&.{ 0x49, 0x8B, 0x84, 0x24 }); // mov rax, [r12 + disp32]
                try a.emitU32(@intCast((in_off + k) * 8));
                try a.stRaxSlot(in_bases[i] + k);
            }
        }
        in_off += sz;
    }

    const out_bases = try gpa.alloc(usize, g.outputs.items.len);
    defer gpa.free(out_bases);
    var out_off: usize = 0;
    for (g.outputs.items, 0..) |ow, j| {
        const sz = slotSize(tp, g.wires.items[ow]);
        out_bases[j] = a.allocSlots(sz);
        out_off += sz;
    }

    try emitGraphBody(gpa, tp, fns, g, a, in_bases, out_bases);

    // Store flat output slots to `[r13 + ...]`.
    var w_off: usize = 0;
    for (g.outputs.items, 0..) |ow, j| {
        const sz = slotSize(tp, g.wires.items[ow]);
        if (sz > 16) {
            try a.emit(&.{ 0x4D, 0x31, 0xC0 }); // xor r8, r8
            const lp = a.code.items.len;
            try a.ldRaxIndexedR8(out_bases[j]);
            try a.emit(&.{ 0x4B, 0x89, 0x84, 0xC5 }); // mov [r13 + r8*8 + disp32], rax
            try a.emitU32(@intCast(w_off * 8));
            try a.emit(&.{ 0x49, 0x83, 0xC0, 0x01 });
            try a.emit(&.{ 0x49, 0x81, 0xF8 });
            try a.emitU32(@intCast(sz));
            const jb = try a.emitJumpPlaceholder(&.{ 0x0F, 0x82 });
            a.patchJump(jb, lp);
        } else {
            for (0..sz) |k| {
                try a.ldRaxSlot(out_bases[j] + k);
                try a.emit(&.{ 0x49, 0x89, 0x85 }); // mov [r13 + disp32], rax
                try a.emitU32(@intCast((w_off + k) * 8));
            }
        }
        w_off += sz;
    }

    // Patch exact 16-byte-aligned stack frame size & emit epilogue.
    const frame_bytes: u32 = @intCast(((a.next_slot * 8) + 15) & ~@as(usize, 15));
    @memcpy(a.code.items[sub_patch .. sub_patch + 4], std.mem.asBytes(&frame_bytes));
    try a.emit(&.{ 0x48, 0x81, 0xC4 }); // add rsp, imm32
    try a.emitU32(frame_bytes);
    try a.emit(&.{ 0x41, 0x5D, 0x41, 0x5C, 0xC3 }); // pop r13; pop r12; ret

    return .{ .in_slots = in_off, .out_slots = out_off };
}

/// Emits raw executable SysV x86_64 machine-code bytes for a full module (`entry_idx` placed at offset 0,
/// reachable `Op.call` targets emitted once and linked via `CALL rel32`).
pub fn emitModuleMachineCode(
    gpa: std.mem.Allocator,
    tp: *const TypePool,
    fns: []const Graph,
    entry_idx: usize,
) X86Error!struct { code: []u8, in_slots: usize, out_slots: usize } {
    const reachable = try gpa.alloc(bool, fns.len);
    defer gpa.free(reachable);
    @memset(reachable, false);
    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(gpa);
    reachable[entry_idx] = true;
    try queue.append(gpa, entry_idx);
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        try collectCalls(&fns[queue.items[head]], reachable, &queue, gpa);
    }

    var a = Asm{ .gpa = gpa };
    errdefer a.code.deinit(gpa);
    defer a.call_patches.deinit(gpa);

    const fn_offsets = try gpa.alloc(usize, fns.len);
    defer gpa.free(fn_offsets);
    @memset(fn_offsets, 0);

    fn_offsets[entry_idx] = 0;
    const entry_io = try emitOneFn(gpa, tp, fns, &fns[entry_idx], &a);
    for (0..fns.len) |idx| {
        if (!reachable[idx] or idx == entry_idx) continue;
        fn_offsets[idx] = a.code.items.len;
        _ = try emitOneFn(gpa, tp, fns, &fns[idx], &a);
    }
    for (a.call_patches.items) |cp| a.patchJump(cp.patch_pos, fn_offsets[cp.callee_idx]);

    return .{ .code = try a.code.toOwnedSlice(gpa), .in_slots = entry_io.in_slots, .out_slots = entry_io.out_slots };
}

/// Emits raw executable SysV x86_64 machine-code bytes for a single graph `g`.
pub fn emitMachineCode(gpa: std.mem.Allocator, tp: *const TypePool, g: *const Graph) X86Error!struct { code: []u8, in_slots: usize, out_slots: usize } {
    return emitModuleMachineCode(gpa, tp, &.{g.*}, 0);
}

/// Compiles a module entry function (and all reachable `Op.call` callees) into executable native Linux x86_64 machine code!
pub fn compileModuleX86(gpa: std.mem.Allocator, tp: *const TypePool, fns: []const Graph, entry_idx: usize) X86Error!CompiledFn {
    if (builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return error.UnsupportedTarget;
    const mc = try emitModuleMachineCode(gpa, tp, fns, entry_idx);
    defer gpa.free(mc.code);

    const page_sz = std.heap.page_size_min;
    const map_len = (mc.code.len + page_sz - 1) & ~(page_sz - 1);
    const rc = std.os.linux.mmap(
        null,
        map_len,
        .{ .READ = true, .WRITE = true, .EXEC = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    if (rc > std.math.maxInt(usize) - 4096) return error.MmapFailed;
    const mem: []align(page_sz) u8 = @as([*]align(page_sz) u8, @ptrFromInt(rc))[0..map_len];
    @memcpy(mem[0..mc.code.len], mc.code);
    return .{
        .mem = mem,
        .code_len = mc.code.len,
        .in_slots = mc.in_slots,
        .out_slots = mc.out_slots,
    };
}

/// Compiles any validated single Sapphire graph into executable native Linux x86_64 machine code!
pub fn compileX86(gpa: std.mem.Allocator, tp: *const TypePool, g: *const Graph) X86Error!CompiledFn {
    return compileModuleX86(gpa, tp, &.{g.*}, 0);
}
