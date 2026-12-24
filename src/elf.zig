//! Direct Raw Static Linux x86_64 ELF64 Executable Emitter (0 LLVM, 0 ld, 0 libc).
//!
//! Emits a standalone ~1 KiB Linux x86_64 ELF64 executable binary directly from any
//! Sapphire graph `(Bits?) -> Bits`: parses optional decimal `argv[1]`, calls the
//! `src/x86.zig` machine-code body, prints the decimal `u64` result via `SYS_write`,
//! and exits via `SYS_exit`.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("types.zig");
const graph_mod = @import("graph.zig");
const x86 = @import("x86.zig");
const TypePool = types.TypePool;
const Graph = graph_mod.Graph;

fn putU16(buf: *std.ArrayList(u8), gpa: std.mem.Allocator, v: u16) !void {
    try buf.appendSlice(gpa, std.mem.asBytes(&v));
}

fn putU32(buf: *std.ArrayList(u8), gpa: std.mem.Allocator, v: u32) !void {
    try buf.appendSlice(gpa, std.mem.asBytes(&v));
}

fn putU64(buf: *std.ArrayList(u8), gpa: std.mem.Allocator, v: u64) !void {
    try buf.appendSlice(gpa, std.mem.asBytes(&v));
}

fn patchRel32(buf: []u8, patch_pos: usize, target_pos: usize) void {
    const rel: i32 = @intCast(@as(isize, @intCast(target_pos)) - @as(isize, @intCast(patch_pos + 4)));
    @memcpy(buf[patch_pos .. patch_pos + 4], std.mem.asBytes(&rel));
}

/// Emits a complete standalone static Linux x86_64 ELF64 executable image for:
///   - `(Bits?) -> Bits` (parses optional decimal `argv[1]`), OR
///   - `(Buf, Bits) -> Bits` (copies raw NUL-terminated `argv[1]` bytes into a linear `Buf` + `len`!).
pub fn emitStaticElf64(gpa: std.mem.Allocator, tp: *const TypePool, g: *const Graph) ![]u8 {
    if (g.outputs.items.len != 1 or g.wires.items[g.outputs.items[0]] != TypePool.BITS) return error.TypeMismatch;
    const is_argv_buf = (g.inputs.items.len == 2 and
        tp.get(g.wires.items[g.inputs.items[0]]) == .cap and
        tp.get(g.wires.items[g.inputs.items[0]]).cap == .buf and
        g.wires.items[g.inputs.items[1]] == TypePool.BITS);
    if (!is_argv_buf) {
        if (g.inputs.items.len > 1) return error.ArityMismatch;
        if (g.inputs.items.len == 1 and g.wires.items[g.inputs.items[0]] != TypePool.BITS) return error.TypeMismatch;
    }

    const mc = try x86.emitMachineCode(gpa, tp, g);
    defer gpa.free(mc.code);

    // Build `_start` entry stub + appended function machine code.
    var code: std.ArrayList(u8) = .empty;
    defer code.deinit(gpa);

    if (is_argv_buf) {
        // Compute `r14 = strlen(argv[1])` (or 0 if argc < 2), `r15 = argv[1]`.
        try code.appendSlice(gpa, &.{ 0x4D, 0x31, 0xF6, 0x4D, 0x31, 0xFF }); // xor r14,r14; xor r15,r15
        try code.appendSlice(gpa, &.{ 0x48, 0x83, 0x3C, 0x24, 0x02, 0x0F, 0x82 }); // cmp qword [rsp], 2; jb
        const j_no_s = code.items.len;
        try putU32(&code, gpa, 0);
        try code.appendSlice(gpa, &.{ 0x4C, 0x8B, 0x7C, 0x24, 0x10 }); // mov r15, [rsp + 16]
        const len_lp = code.items.len;
        try code.appendSlice(gpa, &.{ 0x43, 0x80, 0x3C, 0x37, 0x00, 0x0F, 0x84 }); // cmp byte [r15+r14], 0; je
        const j_len_dn = code.items.len;
        try putU32(&code, gpa, 0);
        try code.appendSlice(gpa, &.{ 0x49, 0xFF, 0xC6, 0xE9 }); // inc r14; jmp len_lp
        const j_len_bk = code.items.len;
        try putU32(&code, gpa, 0);
        patchRel32(code.items, j_len_bk, len_lp);
        const len_dn = code.items.len;
        patchRel32(code.items, j_no_s, len_dn);
        patchRel32(code.items, j_len_dn, len_dn);

        // Allocate linear `Buf` via SYS_mmap(0, r14 + 16, PROT_RW, MAP_PRIVATE|ANON, -1, 0) with [ptr-8]=size!
        try code.appendSlice(gpa, &.{ 0x49, 0x8D, 0x76, 0x10 }); // lea rsi, [r14 + 16]
        try code.appendSlice(gpa, &.{ 0x49, 0x89, 0xF5 }); // mov r13, rsi (save alloc bytes)
        try code.appendSlice(gpa, &.{ 0x48, 0x31, 0xFF }); // xor rdi, rdi
        try code.appendSlice(gpa, &.{ 0x48, 0xC7, 0xC2, 0x03, 0x00, 0x00, 0x00 }); // mov rdx, 3
        try code.appendSlice(gpa, &.{ 0x49, 0xC7, 0xC2, 0x22, 0x00, 0x00, 0x00 }); // mov r10, 0x22
        try code.appendSlice(gpa, &.{ 0x49, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0xFF }); // mov r8, -1
        try code.appendSlice(gpa, &.{ 0x4D, 0x31, 0xC9 }); // xor r9, r9
        try code.appendSlice(gpa, &.{ 0x48, 0xC7, 0xC0, 0x09, 0x00, 0x00, 0x00, 0x0F, 0x05 }); // SYS_mmap
        try code.appendSlice(gpa, &.{ 0x4C, 0x89, 0x28, 0x48, 0x83, 0xC0, 0x08 }); // mov [rax], r13; add rax, 8

        // Copy `r14` bytes from `r15` into `[rax .. rax + r14]` (zero-terminated by mmap!).
        try code.appendSlice(gpa, &.{ 0x48, 0x31, 0xC9 }); // xor rcx, rcx
        const cp_lp = code.items.len;
        try code.appendSlice(gpa, &.{ 0x4C, 0x39, 0xF1, 0x0F, 0x83 }); // cmp rcx, r14; jae cp_dn
        const j_cp_dn = code.items.len;
        try putU32(&code, gpa, 0);
        try code.appendSlice(gpa, &.{ 0x41, 0x8A, 0x14, 0x0F }); // mov dl, [r15 + rcx]
        try code.appendSlice(gpa, &.{ 0x88, 0x14, 0x08 }); // mov [rax + rcx], dl
        try code.appendSlice(gpa, &.{ 0x48, 0xFF, 0xC1, 0xE9 }); // inc rcx; jmp cp_lp
        const j_cp_bk = code.items.len;
        try putU32(&code, gpa, 0);
        patchRel32(code.items, j_cp_bk, cp_lp);
        patchRel32(code.items, j_cp_dn, code.items.len);

        // Call compiled Sapphire function `(in_slots = [rax(Buf), r14(len)], out_slots = rsp + 16)`.
        try code.appendSlice(gpa, &.{ 0x48, 0x83, 0xEC, 0x40 }); // sub rsp, 64
        try code.appendSlice(gpa, &.{ 0x48, 0x89, 0x04, 0x24 }); // mov [rsp], rax
        try code.appendSlice(gpa, &.{ 0x4C, 0x89, 0x74, 0x24, 0x08 }); // mov [rsp + 8], r14
    } else {
        // Parse optional decimal `argv[1]` into `rax` (defaults to 0 when `argc < 2`).
        try code.appendSlice(gpa, &.{ 0x48, 0x31, 0xC0 }); // xor rax, rax
        try code.appendSlice(gpa, &.{ 0x48, 0x83, 0x3C, 0x24, 0x02 }); // cmp qword [rsp], 2
        try code.appendSlice(gpa, &.{ 0x0F, 0x82 }); // jb .arg_done
        const j_no_arg = code.items.len;
        try putU32(&code, gpa, 0);

        try code.appendSlice(gpa, &.{ 0x48, 0x8B, 0x4C, 0x24, 0x10 }); // mov rcx, [rsp + 16] (argv[1])
        const parse_lp = code.items.len;
        try code.appendSlice(gpa, &.{ 0x48, 0x0F, 0xB6, 0x11 }); // movzx rdx, byte [rcx]
        try code.appendSlice(gpa, &.{ 0x48, 0x83, 0xEA, 0x30 }); // sub rdx, '0'
        try code.appendSlice(gpa, &.{ 0x48, 0x83, 0xFA, 0x09 }); // cmp rdx, 9
        try code.appendSlice(gpa, &.{ 0x0F, 0x87 }); // ja .arg_done
        const j_done_digit = code.items.len;
        try putU32(&code, gpa, 0);
        try code.appendSlice(gpa, &.{ 0x48, 0x6B, 0xC0, 0x0A }); // imul rax, rax, 10
        try code.appendSlice(gpa, &.{ 0x48, 0x01, 0xD0 }); // add rax, rdx
        try code.appendSlice(gpa, &.{ 0x48, 0xFF, 0xC1 }); // inc rcx
        try code.appendSlice(gpa, &.{0xE9}); // jmp .parse_lp
        const j_back_parse = code.items.len;
        try putU32(&code, gpa, 0);
        patchRel32(code.items, j_back_parse, parse_lp);

        const arg_done = code.items.len;
        patchRel32(code.items, j_no_arg, arg_done);
        patchRel32(code.items, j_done_digit, arg_done);

        // Call compiled Sapphire function `(in_slots = rsp, out_slots = rsp + 16)`.
        try code.appendSlice(gpa, &.{ 0x48, 0x83, 0xEC, 0x40 }); // sub rsp, 64
        try code.appendSlice(gpa, &.{ 0x48, 0x89, 0x04, 0x24 }); // mov [rsp], rax
    }
    try code.appendSlice(gpa, &.{ 0x48, 0x89, 0xE7 }); // mov rdi, rsp
    try code.appendSlice(gpa, &.{ 0x48, 0x8D, 0x74, 0x24, 0x10 }); // lea rsi, [rsp + 16]
    try code.appendSlice(gpa, &.{0xE8}); // call fn_body
    const call_patch = code.items.len;
    try putU32(&code, gpa, 0);

    // Format u64 result `[rsp + 16]` as decimal + '\n' into `[rsp + 32 .. 63]`.
    try code.appendSlice(gpa, &.{ 0x48, 0x8B, 0x44, 0x24, 0x10 }); // mov rax, [rsp + 16]
    try code.appendSlice(gpa, &.{ 0x48, 0x8D, 0x7C, 0x24, 0x3F }); // lea rdi, [rsp + 63]
    try code.appendSlice(gpa, &.{ 0xC6, 0x07, 0x0A }); // mov byte [rdi], '\n'
    try code.appendSlice(gpa, &.{ 0x48, 0xC7, 0xC1, 0x0A, 0x00, 0x00, 0x00 }); // mov rcx, 10
    const fmt_lp = code.items.len;
    try code.appendSlice(gpa, &.{ 0x48, 0x31, 0xD2, 0x48, 0xF7, 0xF1 }); // xor rdx, rdx; div rcx
    try code.appendSlice(gpa, &.{ 0x80, 0xC2, 0x30 }); // add dl, '0'
    try code.appendSlice(gpa, &.{ 0x48, 0xFF, 0xCF, 0x88, 0x17 }); // dec rdi; mov [rdi], dl
    try code.appendSlice(gpa, &.{ 0x48, 0x85, 0xC0, 0x0F, 0x85 }); // test rax, rax; jne fmt_lp
    const j_fmt = code.items.len;
    try putU32(&code, gpa, 0);
    patchRel32(code.items, j_fmt, fmt_lp);

    // SYS_write(1, rdi, (rsp + 64) - rdi) + SYS_exit(0)
    try code.appendSlice(gpa, &.{ 0x48, 0x8D, 0x54, 0x24, 0x40, 0x48, 0x29, 0xFA }); // lea rdx,[rsp+64]; sub rdx,rdi
    try code.appendSlice(gpa, &.{ 0x48, 0x89, 0xFE }); // mov rsi, rdi
    try code.appendSlice(gpa, &.{ 0x48, 0xC7, 0xC7, 0x01, 0x00, 0x00, 0x00 }); // mov rdi, 1
    try code.appendSlice(gpa, &.{ 0x48, 0xC7, 0xC0, 0x01, 0x00, 0x00, 0x00, 0x0F, 0x05 }); // mov rax,1; syscall
    try code.appendSlice(gpa, &.{ 0x48, 0x31, 0xFF }); // xor rdi, rdi
    try code.appendSlice(gpa, &.{ 0x48, 0xC7, 0xC0, 0x3C, 0x00, 0x00, 0x00, 0x0F, 0x05 }); // mov rax,60; syscall

    const fn_off = code.items.len;
    patchRel32(code.items, call_patch, fn_off);
    try code.appendSlice(gpa, mc.code);

    // Assemble ELF64 Header (64B) + Single PT_LOAD Program Header (56B) + Code at 0x400078!
    const base_vaddr: u64 = 0x400000;
    const hdr_bytes: u64 = 64 + 56;
    const total_size: u64 = hdr_bytes + code.items.len;

    var elf: std.ArrayList(u8) = .empty;
    errdefer elf.deinit(gpa);

    // Elf64_Ehdr (64 bytes)
    try elf.appendSlice(gpa, &.{ 0x7F, 'E', 'L', 'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0 }); // e_ident
    try putU16(&elf, gpa, 2); // ET_EXEC
    try putU16(&elf, gpa, 62); // EM_X86_64
    try putU32(&elf, gpa, 1); // EV_CURRENT
    try putU64(&elf, gpa, base_vaddr + hdr_bytes); // e_entry
    try putU64(&elf, gpa, 64); // e_phoff
    try putU64(&elf, gpa, 0); // e_shoff
    try putU32(&elf, gpa, 0); // e_flags
    try putU16(&elf, gpa, 64); // e_ehsize
    try putU16(&elf, gpa, 56); // e_phentsize
    try putU16(&elf, gpa, 1); // e_phnum
    try putU16(&elf, gpa, 0); // e_shentsize
    try putU16(&elf, gpa, 0); // e_shnum
    try putU16(&elf, gpa, 0); // e_shstrndx

    // Elf64_Phdr (56 bytes): PT_LOAD, PF_R | PF_X = 5
    try putU32(&elf, gpa, 1); // PT_LOAD
    try putU32(&elf, gpa, 5); // PF_R | PF_X
    try putU64(&elf, gpa, 0); // p_offset
    try putU64(&elf, gpa, base_vaddr); // p_vaddr
    try putU64(&elf, gpa, base_vaddr); // p_paddr
    try putU64(&elf, gpa, total_size); // p_filesz
    try putU64(&elf, gpa, total_size); // p_memsz
    try putU64(&elf, gpa, 0x1000); // p_align

    try elf.appendSlice(gpa, code.items);
    return elf.toOwnedSlice(gpa);
}

/// Emits and writes a standalone executable static Linux x86_64 ELF64 binary (`0o755`) to `path`.
pub fn writeExecutableElf64(
    gpa: std.mem.Allocator,
    io: std.Io,
    tp: *const TypePool,
    g: *const Graph,
    path: []const u8,
) !usize {
    const img = try emitStaticElf64(gpa, tp, g);
    defer gpa.free(img);
    const f = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, img);
    if (builtin.os.tag == .linux) {
        _ = std.os.linux.fchmod(f.handle, 0o755);
    }
    return img.len;
}
