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
pub const CUgraph = ?*anyopaque;
pub const CUgraphExec = ?*anyopaque;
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
pub extern "c" fn cuStreamCreate(phStream: *CUstream, Flags: c_uint) CUresult;
pub extern "c" fn cuStreamDestroy_v2(hStream: CUstream) CUresult;
pub extern "c" fn cuStreamSynchronize(hStream: CUstream) CUresult;
pub extern "c" fn cuStreamWaitEvent(hStream: CUstream, hEvent: CUevent, Flags: c_uint) CUresult;
pub extern "c" fn cuStreamBeginCapture_v2(hStream: CUstream, mode: c_int) CUresult;
pub extern "c" fn cuStreamEndCapture(hStream: CUstream, phGraph: *CUgraph) CUresult;
pub extern "c" fn cuGraphInstantiateWithFlags(phGraphExec: *CUgraphExec, hGraph: CUgraph, flags: u64) CUresult;
pub extern "c" fn cuGraphLaunch(hGraphExec: CUgraphExec, hStream: CUstream) CUresult;
pub extern "c" fn cuGraphExecDestroy(hGraphExec: CUgraphExec) CUresult;
pub extern "c" fn cuGraphDestroy(hGraph: CUgraph) CUresult;

pub fn ensureCtx() void {
    check(cuInit(0), "cuInit");
    var dev: CUdevice = 0;
    check(cuDeviceGet(&dev, 0), "cuDeviceGet");
    var ctx: CUcontext = null;
    check(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    check(cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
}

pub const KernelSpec = struct {
    func: CUfunction,
    grid_x: u32,
    block_x: u32,
    stream_idx: u1, // 0 = s0, 1 = s1 (concurrent dual-stream execution!)
    params: []?*anyopaque,
};

/// Executes a multi-kernel DAG on 2 concurrent CUDA streams (`s0 || s1` with event fork/join),
/// captures it into a native CUDA Graph (`CUgraphExec`), replays it `iters` times, and returns median/mean `ms`.
pub fn runDualStreamGraph(
    pre_k: KernelSpec,
    branch_s0: KernelSpec,
    branch_s1: KernelSpec,
    post_ks: []const KernelSpec,
    warmup: u32,
    iters: u32,
) !f64 {
    ensureCtx();
    var s0: CUstream = null;
    var s1: CUstream = null;
    var ev_fork: CUevent = null;
    var ev_join: CUevent = null;
    var ev_t0: CUevent = null;
    var ev_t1: CUevent = null;
    check(cuStreamCreate(&s0, 1), "s0");
    defer _ = cuStreamDestroy_v2(s0);
    check(cuStreamCreate(&s1, 1), "s1");
    defer _ = cuStreamDestroy_v2(s1);
    check(cuEventCreate(&ev_fork, 2), "ev_fork"); // CU_EVENT_DISABLE_TIMING = 2
    defer _ = cuEventDestroy_v2(ev_fork);
    check(cuEventCreate(&ev_join, 2), "ev_join");
    defer _ = cuEventDestroy_v2(ev_join);
    check(cuEventCreate(&ev_t0, 0), "ev_t0");
    defer _ = cuEventDestroy_v2(ev_t0);
    check(cuEventCreate(&ev_t1, 0), "ev_t1");
    defer _ = cuEventDestroy_v2(ev_t1);

    // Capture concurrent fork-join DAG into a native CUDA Graph on `s0` (CU_STREAM_CAPTURE_MODE_GLOBAL = 0).
    check(cuStreamBeginCapture_v2(s0, 0), "beginCap");
    check(cuLaunchKernel(pre_k.func, pre_k.grid_x, 1, 1, pre_k.block_x, 1, 1, 0, s0, pre_k.params.ptr, null), "pre");
    check(cuEventRecord(ev_fork, s0), "recFork");
    check(cuStreamWaitEvent(s1, ev_fork, 0), "waitFork");
    // Concurrent dual-stream Tensor Core projections: `s0 || s1`!
    check(cuLaunchKernel(branch_s0.func, branch_s0.grid_x, 1, 1, branch_s0.block_x, 1, 1, 0, s0, branch_s0.params.ptr, null), "br0");
    check(cuLaunchKernel(branch_s1.func, branch_s1.grid_x, 1, 1, branch_s1.block_x, 1, 1, 0, s1, branch_s1.params.ptr, null), "br1");
    check(cuEventRecord(ev_join, s1), "recJoin");
    check(cuStreamWaitEvent(s0, ev_join, 0), "waitJoin");
    for (post_ks) |pk| {
        check(cuLaunchKernel(pk.func, pk.grid_x, 1, 1, pk.block_x, 1, 1, 0, s0, pk.params.ptr, null), "post");
    }
    var graph: CUgraph = null;
    check(cuStreamEndCapture(s0, &graph), "endCap");
    defer _ = cuGraphDestroy(graph);

    var gexec: CUgraphExec = null;
    check(cuGraphInstantiateWithFlags(&gexec, graph, 0), "instGraph");
    defer _ = cuGraphExecDestroy(gexec);

    for (0..warmup) |_| check(cuGraphLaunch(gexec, s0), "warmGraph");
    check(cuStreamSynchronize(s0), "syncWarm");

    check(cuEventRecord(ev_t0, s0), "t0");
    for (0..iters) |_| check(cuGraphLaunch(gexec, s0), "runGraph");
    check(cuEventRecord(ev_t1, s0), "t1");
    check(cuEventSynchronize(ev_t1), "syncT1");
    var ms: f32 = 0.0;
    check(cuEventElapsedTime(&ms, ev_t0, ev_t1), "elapsedGraph");
    return @as(f64, ms) / @as(f64, @floatFromInt(iters));
}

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

    var spill_lines: usize = 0;
    var zero_spills = true;
    var regs: u32 = 0;
    var lines = std.mem.splitScalar(u8, run.stderr, '\n');
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, "bytes stack frame") != null) {
            spill_lines += 1;
            if (std.mem.indexOf(u8, line, "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads") == null) {
                zero_spills = false;
            }
        }
        if (std.mem.indexOf(u8, line, "Used ")) |pos| {
            const rest = line[pos + 5 ..];
            var end: usize = 0;
            while (end < rest.len and rest[end] >= '0' and rest[end] <= '9') : (end += 1) {}
            if (end > 0) regs = @max(regs, std.fmt.parseInt(u32, rest[0..end], 10) catch 0);
        }
    }
    if (spill_lines == 0) zero_spills = false;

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

/// Exact IEEE/OCP FP8 E4M3FN (`e4m3`, bias=7, max=448.0, NaN=0x7F/0xFF) -> FP32.
pub fn e4m3ToF32(b: u8) f32 {
    const sign: f32 = if ((b & 0x80) != 0) -1.0 else 1.0;
    const exp: i32 = @intCast((b >> 3) & 0xF);
    const mant: u32 = b & 0x7;
    if (exp == 15 and mant == 7) return std.math.nan(f32);
    if (exp == 0) return sign * @as(f32, @floatFromInt(mant)) * (1.0 / 512.0);
    const scale = std.math.ldexp(@as(f32, 1.0), exp - 7);
    return sign * (1.0 + @as(f32, @floatFromInt(mant)) * 0.125) * scale;
}

/// Exact round-to-nearest-even saturating FP32 -> IEEE/OCP FP8 E4M3FN (`cvt.rn.satfinite.e4m3x2.f32`).
pub fn f32ToE4m3(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const sign: u8 = @truncate((bits >> 24) & 0x80);
    if (std.math.isNan(x)) return sign | 0x7F;
    const ax: f32 = @abs(x);
    if (ax >= 448.0) return sign | 0x7E;
    // Exact nearest-even lookup over the 127 non-negative finite E4M3FN codes (0x00..0x7E).
    var best_code: u8 = 0;
    var best_dist: f32 = ax;
    var code: u8 = 1;
    while (code <= 0x7E) : (code += 1) {
        const v = e4m3ToF32(code);
        const d = @abs(ax - v);
        if (d < best_dist or (d == best_dist and (code & 1) == 0)) {
            best_dist = d;
            best_code = code;
        }
    }
    return sign | best_code;
}

/// Byte length of a contiguous Coalesced-SF OCP MXFP8 matrix (`[R*C e4m3 | (C/64)*R*2 ue8m0]`).
pub fn mxfp8Bytes(rows: usize, cols: usize) usize {
    return rows * cols + rows * (cols / 32);
}

/// Exact round-up-to-power-of-2 OCP `ue8m0` scale (`cvt.rp.satfinite.ue8m0x2.f32`).
pub fn f32ToUe8m0Rp(x: f32) u8 {
    if (x <= 0.0) return 0;
    const bits: u32 = @bitCast(x);
    var exp: u32 = (bits >> 23) & 0xFF;
    const mant: u32 = bits & 0x7FFFFF;
    if (exp == 0) return 1;
    if (mant != 0 and exp < 254) exp += 1;
    return @intCast(@min(exp, 254));
}

pub fn ue8m0ToF32(e: u8) f32 {
    if (e == 0) return 0.0;
    return @bitCast(@as(u32, e) << 23);
}

pub fn ue8m0ToInvF32(e: u8) f32 {
    if (e == 0) return 0.0;
    if (e >= 254) return @bitCast(@as(u32, 0x00400000));
    return @bitCast((254 - @as(u32, e)) << 23);
}

/// Quantizes row-major `src[rows * cols]` FP32 into Sapphire's 1-buffer Coalesced-SF OCP MXFP8 layout:
/// `data[r*cols + c]` (`e4m3`) followed by `sf[((c>>6)*rows + r)*2 + ((c>>5)&1)]` (`ue8m0`).
pub fn quantizeMxfp8Mat(rows: usize, cols: usize, src: []const f32, dst: []u8) void {
    const data_len = rows * cols;
    const n_kb = cols / 32;
    for (0..rows) |r| {
        for (0..n_kb) |kb| {
            var amax: f32 = 0.0;
            for (0..32) |j| amax = @max(amax, @abs(src[r * cols + kb * 32 + j]));
            const sf: u8 = if (amax > 1.0e-30) f32ToUe8m0Rp(amax * @as(f32, @bitCast(@as(u32, 0x3B124924)))) else 127;
            const inv_s = ue8m0ToInvF32(sf);
            for (0..32) |j| {
                dst[r * cols + kb * 32 + j] = f32ToE4m3(src[r * cols + kb * 32 + j] * inv_s);
            }
            dst[data_len + ((kb >> 1) * rows + r) * 2 + (kb & 1)] = sf;
        }
    }
}

/// Dequantizes element `(r, c)` from a Coalesced-SF OCP MXFP8 buffer back to exact `f64`.
pub fn dequantizeMxfp8Val(rows: usize, cols: usize, buf: []const u8, r: usize, c: usize) f64 {
    const q = e4m3ToF32(buf[r * cols + c]);
    const sf = buf[rows * cols + ((c >> 6) * rows + r) * 2 + ((c >> 5) & 1)];
    return @as(f64, q) * @as(f64, ue8m0ToF32(sf));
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

/// Executes any mixed-type GPU kernel (`f32`, `bf16`, `u64` Bits, shared tables) using raw byte buffers.
pub fn runRawGridKernel(
    gpa: std.mem.Allocator,
    cubin: []const u8,
    entry_name: [:0]const u8,
    in_bytes: []const []const u8,
    out_bytes: []const []u8,
    n_items: u32,
    grid_x: u32,
    block_x: u32,
    zero_outputs: bool,
) !f64 {
    ensureCtx();
    var mod: CUmodule = null;
    check(cuModuleLoadData(&mod, cubin.ptr), "cuModuleLoadData");
    defer _ = cuModuleUnload(mod);
    var func: CUfunction = null;
    check(cuModuleGetFunction(&func, mod, entry_name.ptr), "cuModuleGetFunction");

    const d_ins = try gpa.alloc(CUdeviceptr, in_bytes.len);
    defer gpa.free(d_ins);
    const d_outs = try gpa.alloc(CUdeviceptr, out_bytes.len);
    defer gpa.free(d_outs);

    for (in_bytes, 0..) |b, i| {
        check(cuMemAlloc_v2(&d_ins[i], b.len), "allocIn");
        check(cuMemcpyHtoD_v2(d_ins[i], b.ptr, b.len), "h2d");
    }
    defer for (d_ins) |dp| {
        _ = cuMemFree_v2(dp);
    };
    for (out_bytes, 0..) |b, j| {
        check(cuMemAlloc_v2(&d_outs[j], b.len), "allocOut");
        if (zero_outputs) {
            @memset(b, 0);
            check(cuMemcpyHtoD_v2(d_outs[j], b.ptr, b.len), "zeroOut");
        }
    }
    defer for (d_outs) |dp| {
        _ = cuMemFree_v2(dp);
    };

    var n_arg: u32 = n_items;
    const params = try gpa.alloc(?*anyopaque, in_bytes.len + out_bytes.len + 1);
    defer gpa.free(params);
    for (0..in_bytes.len) |i| params[i] = @ptrCast(&d_ins[i]);
    for (0..out_bytes.len) |j| params[in_bytes.len + j] = @ptrCast(&d_outs[j]);
    params[in_bytes.len + out_bytes.len] = @ptrCast(&n_arg);

    var ev0: CUevent = null;
    var ev1: CUevent = null;
    check(cuEventCreate(&ev0, 0), "ev0");
    defer _ = cuEventDestroy_v2(ev0);
    check(cuEventCreate(&ev1, 0), "ev1");
    defer _ = cuEventDestroy_v2(ev1);

    check(cuEventRecord(ev0, null), "rec0");
    check(cuLaunchKernel(func, grid_x, 1, 1, block_x, 1, 1, 0, null, params.ptr, null), "launchRaw");
    check(cuEventRecord(ev1, null), "rec1");
    check(cuEventSynchronize(ev1), "sync1");
    var ms: f32 = 0.0;
    check(cuEventElapsedTime(&ms, ev0, ev1), "elapsed");

    for (out_bytes, 0..) |b, j| check(cuMemcpyDtoH_v2(b.ptr, d_outs[j], b.len), "d2h");
    return @as(f64, ms);
}
