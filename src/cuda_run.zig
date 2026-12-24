//! Minimal CUDA Driver & `ptxas` Verification Runner for Sapphire Raw PTX.
//!
//! Assembles Sapphire-emitted `.ptx` with `ptxas -O3 -v` on `sm_120a` & `sm_86`
//! (enforcing 0 spills / 0 stack frame) and executes live cubins on the GPU via `libcuda`.

const std = @import("std");
const build_options = @import("build_options");
const ptx_mod = @import("ptx.zig");

pub const CUresult = c_int;
pub const CUdevice = c_int;
pub const CUcontext = ?*anyopaque;
pub const CUmodule = ?*anyopaque;
pub const CUfunction = ?*anyopaque;
pub const CUstream = ?*anyopaque;
pub const CUevent = ?*anyopaque;
pub const CUdeviceptr = u64;

pub extern "c" fn cuInit(Flags: c_uint) CUresult;
pub extern "c" fn cuDeviceGet(device: *CUdevice, ordinal: c_int) CUresult;
pub extern "c" fn cuDeviceGetName(name: [*]u8, len: c_int, dev: CUdevice) CUresult;
pub extern "c" fn cuDevicePrimaryCtxRetain(pctx: *CUcontext, dev: CUdevice) CUresult;
pub extern "c" fn cuCtxSetCurrent(ctx: CUcontext) CUresult;
pub extern "c" fn cuModuleLoadData(module: *CUmodule, image: *const anyopaque) CUresult;
pub extern "c" fn cuModuleUnload(hmod: CUmodule) CUresult;
pub extern "c" fn cuModuleGetFunction(hfunc: *CUfunction, hmod: CUmodule, name: [*:0]const u8) CUresult;
pub extern "c" fn cuMemAlloc_v2(dptr: *CUdeviceptr, bytesize: usize) CUresult;
pub extern "c" fn cuMemFree_v2(dptr: CUdeviceptr) CUresult;
pub extern "c" fn cuMemcpyHtoD_v2(dstDevice: CUdeviceptr, srcHost: *const anyopaque, ByteCount: usize) CUresult;
pub extern "c" fn cuMemcpyDtoH_v2(dstHost: *anyopaque, srcDevice: CUdeviceptr, ByteCount: usize) CUresult;
pub extern "c" fn cuLaunchKernel(
    f: CUfunction,
    gridDimX: c_uint,
    gridDimY: c_uint,
    gridDimZ: c_uint,
    blockDimX: c_uint,
    blockDimY: c_uint,
    blockDimZ: c_uint,
    sharedMemBytes: c_uint,
    hStream: CUstream,
    kernelParams: ?[*]?*anyopaque,
    extra: ?[*]?*anyopaque,
) CUresult;
pub extern "c" fn cuCtxSynchronize() CUresult;
pub extern "c" fn cuEventCreate(phEvent: *CUevent, Flags: c_uint) CUresult;
pub extern "c" fn cuEventDestroy_v2(hEvent: CUevent) CUresult;
pub extern "c" fn cuEventRecord(hEvent: CUevent, hStream: CUstream) CUresult;
pub extern "c" fn cuEventSynchronize(hEvent: CUevent) CUresult;
pub extern "c" fn cuEventElapsedTime(pMilliseconds: *f32, hStart: CUevent, hEnd: CUevent) CUresult;

pub fn check(rc: CUresult, label: []const u8) void {
    if (rc != 0) std.debug.panic("CUDA error in {s}: rc={d}", .{ label, rc });
}

pub const PtxasResult = struct {
    cubin: []u8,
    regs: u32,
    zero_spills: bool,
};

/// Invokes `ptxas -arch=<target> -O3 -v` on `ptx_src`, returning the assembled cubin,
/// register count, and verifying `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`.
pub fn assemblePtx(
    gpa: std.mem.Allocator,
    io: std.Io,
    ptx_src: []const u8,
    target: ptx_mod.PtxTarget,
    tag: []const u8,
) !PtxasResult {
    const ptx_path = try std.fmt.allocPrint(gpa, "/tmp/sapphire_{s}_{s}.ptx", .{ tag, target.archName() });
    defer gpa.free(ptx_path);
    const cubin_path = try std.fmt.allocPrint(gpa, "/tmp/sapphire_{s}_{s}.cubin", .{ tag, target.archName() });
    defer gpa.free(cubin_path);

    {
        const f = try std.Io.Dir.cwd().createFile(io, ptx_path, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, ptx_src);
    }
    defer std.Io.Dir.cwd().deleteFile(io, ptx_path) catch {};

    const arch_arg = try std.fmt.allocPrint(gpa, "-arch={s}", .{target.archName()});
    defer gpa.free(arch_arg);

    const run = try std.process.run(gpa, io, .{
        .argv = &.{ build_options.ptxas_path, arch_arg, "-O3", "-v", ptx_path, "-o", cubin_path },
    });
    defer gpa.free(run.stdout);
    defer gpa.free(run.stderr);
    defer std.Io.Dir.cwd().deleteFile(io, cubin_path) catch {};

    switch (run.term) {
        .exited => |code| if (code != 0) {
            std.debug.print("ptxas failed ({s}):\n{s}\n", .{ target.archName(), run.stderr });
            return error.PtxasFailed;
        },
        else => return error.PtxasFailed,
    }

    const zero_spills = std.mem.indexOf(u8, run.stderr, "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads") != null;
    var regs: u32 = 0;
    if (std.mem.indexOf(u8, run.stderr, "Used ")) |pos| {
        const rest = run.stderr[pos + 5 ..];
        var end: usize = 0;
        while (end < rest.len and rest[end] >= '0' and rest[end] <= '9') : (end += 1) {}
        if (end > 0) regs = std.fmt.parseInt(u32, rest[0..end], 10) catch 0;
    }

    const cubin = try std.Io.Dir.cwd().readFileAlloc(io, cubin_path, gpa, .limited(16 * 1024 * 1024));
    return .{ .cubin = cubin, .regs = regs, .zero_spills = zero_spills };
}

pub const GpuBenchResult = struct {
    max_err: f64,
    elapsed_ms: f64,
    gb_per_s: f64,
};

pub fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% 0x7FFF +% lsb;
    return @truncate(rounded >> 16);
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub const RunTiming = struct {
    elapsed_ms: f64,
    gb_per_s: f64,
};

/// Executes a Sapphire cubin kernel `(in_0..in_{m-1}, out_0..out_{k-1}, N)` with explicit `(grid_x, block_x)`.
pub fn runGridKernel(
    comptime T: type,
    gpa: std.mem.Allocator,
    cubin: []const u8,
    entry_name: [:0]const u8,
    host_ins: []const []const T,
    host_outs: []const []T,
    n_elems: u32,
    grid_x: u32,
    block_x: u32,
    warmup: u32,
    iters: u32,
) !RunTiming {
    check(cuInit(0), "cuInit");
    var dev: CUdevice = 0;
    check(cuDeviceGet(&dev, 0), "cuDeviceGet");
    var ctx: CUcontext = null;
    check(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    check(cuCtxSetCurrent(ctx), "cuCtxSetCurrent");

    var mod: CUmodule = null;
    check(cuModuleLoadData(&mod, cubin.ptr), "cuModuleLoadData");
    defer _ = cuModuleUnload(mod);

    var func: CUfunction = null;
    check(cuModuleGetFunction(&func, mod, entry_name), "cuModuleGetFunction");

    const n_in = host_ins.len;
    const n_out = host_outs.len;
    const d_ptrs = try gpa.alloc(CUdeviceptr, n_in + n_out);
    defer gpa.free(d_ptrs);
    @memset(d_ptrs, 0);
    defer for (d_ptrs) |p| if (p != 0) {
        _ = cuMemFree_v2(p);
    };

    var total_bytes: usize = 0;
    for (host_ins, 0..) |buf, i| {
        const nb = buf.len * @sizeOf(T);
        total_bytes += nb;
        check(cuMemAlloc_v2(&d_ptrs[i], nb), "cuMemAlloc(in)");
        check(cuMemcpyHtoD_v2(d_ptrs[i], buf.ptr, nb), "cuMemcpyHtoD");
    }
    for (host_outs, 0..) |buf, j| {
        const nb = buf.len * @sizeOf(T);
        total_bytes += nb;
        check(cuMemAlloc_v2(&d_ptrs[n_in + j], nb), "cuMemAlloc(out)");
    }

    var n_arg: u32 = n_elems;
    const params = try gpa.alloc(?*anyopaque, n_in + n_out + 1);
    defer gpa.free(params);
    for (0..n_in + n_out) |i| params[i] = @ptrCast(&d_ptrs[i]);
    params[n_in + n_out] = @ptrCast(&n_arg);

    const block: c_uint = block_x;
    const grid: c_uint = grid_x;

    for (0..warmup) |_| {
        check(cuLaunchKernel(func, grid, 1, 1, block, 1, 1, 0, null, params.ptr, null), "cuLaunch(warm)");
    }
    check(cuCtxSynchronize(), "cuCtxSync(warm)");

    var ev0: CUevent = null;
    var ev1: CUevent = null;
    check(cuEventCreate(&ev0, 0), "ev0");
    check(cuEventCreate(&ev1, 0), "ev1");
    defer _ = cuEventDestroy_v2(ev0);
    defer _ = cuEventDestroy_v2(ev1);

    check(cuEventRecord(ev0, null), "rec0");
    for (0..iters) |_| {
        check(cuLaunchKernel(func, grid, 1, 1, block, 1, 1, 0, null, params.ptr, null), "cuLaunch(bench)");
    }
    check(cuEventRecord(ev1, null), "rec1");
    check(cuEventSynchronize(ev1), "sync1");
    var ms_f32: f32 = 0.0;
    check(cuEventElapsedTime(&ms_f32, ev0, ev1), "elapsed");

    for (host_outs, 0..) |buf, j| {
        check(cuMemcpyDtoH_v2(buf.ptr, d_ptrs[n_in + j], buf.len * @sizeOf(T)), "cuMemcpyDtoH");
    }

    const per_iter_ms = @as(f64, ms_f32) / @as(f64, @floatFromInt(iters));
    const gb_s = (@as(f64, @floatFromInt(total_bytes)) / 1e9) / (per_iter_ms / 1e3);
    return .{ .elapsed_ms = per_iter_ms, .gb_per_s = gb_s };
}

pub fn runBatchedKernel(
    comptime T: type,
    gpa: std.mem.Allocator,
    cubin: []const u8,
    entry_name: [:0]const u8,
    host_ins: []const []const T,
    host_outs: []const []T,
    n_elems: u32,
    warmup: u32,
    iters: u32,
) !RunTiming {
    return runGridKernel(T, gpa, cubin, entry_name, host_ins, host_outs, n_elems, (n_elems + 255) / 256, 256, warmup, iters);
}
