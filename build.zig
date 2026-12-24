const std = @import("std");

fn pathExists(io: std.Io, p: []const u8) bool {
    std.Io.Dir.cwd().access(io, p, .{}) catch return false;
    return true;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const io = b.graph.io;

    const cuda_dir_opt = b.option([]const u8, "cuda-dir", "CUDA directory containing ptxas") orelse
        b.graph.environ_map.get("CUDA_HOME") orelse
        b.graph.environ_map.get("CUDA_PATH");
    const ptxas_user = b.option([]const u8, "ptxas", "Explicit path to ptxas binary");

    var found_ptxas: ?[]const u8 = ptxas_user;
    if (found_ptxas == null) {
        var cands: [8][]const u8 = undefined;
        var n: usize = 0;
        if (cuda_dir_opt) |cd| {
            cands[n] = b.fmt("{s}/bin/ptxas", .{cd});
            n += 1;
            cands[n] = b.fmt("{s}/ptxas", .{cd});
            n += 1;
        }
        cands[n] = "/usr/local/cuda/bin/ptxas";
        n += 1;
        cands[n] = "/opt/cuda/bin/ptxas";
        n += 1;
        cands[n] = "/usr/bin/ptxas";
        n += 1;
        cands[n] = "../quaternion-householder-network/vendor/cuda/ptxas";
        n += 1;
        for (cands[0..n]) |cand| {
            if (pathExists(io, cand)) {
                found_ptxas = std.Io.Dir.cwd().realPathFileAlloc(io, cand, b.allocator) catch cand;
                break;
            }
        }
    }

    const cuda_opt = b.option(bool, "cuda", "Enable live CUDA/ptxas verification (default: auto-detect)");
    const enable_cuda = cuda_opt orelse (found_ptxas != null);
    if (enable_cuda and found_ptxas == null) {
        @panic("CUDA enabled but ptxas not found; pass -Dptxas=<path> or -Dcuda=false");
    }

    const opts = b.addOptions();
    opts.addOption(bool, "enable_cuda", enable_cuda);
    opts.addOption([]const u8, "ptxas_path", found_ptxas orelse "");

    const mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = enable_cuda,
    });
    mod.addOptions("build_options", opts);
    mod.addAnonymousImport("qhn_core_sph", .{ .root_source_file = b.path("examples/qhn_core.sph") });
    if (enable_cuda) {
        for ([_][]const u8{ "/usr/lib", "/usr/lib64", "/usr/lib/x86_64-linux-gnu" }) |sys_lib| {
            if (pathExists(io, sys_lib)) mod.addLibraryPath(.{ .cwd_relative = sys_lib });
        }
        mod.linkSystemLibrary("cuda", .{});
    }

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = enable_cuda,
        .imports = &.{.{ .name = "sapphire", .module = mod }},
    });
    const exe = b.addExecutable(.{
        .name = "sapphire",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const tests = b.addTest(.{
        .root_module = mod,
    });
    const run_tests = b.addRunArtifact(tests);

    const run_verify = b.addRunArtifact(exe);
    run_verify.addArg("verify");

    b.getInstallStep().dependOn(&tests.step);
    b.step("test", "Run Sapphire categorical kernel, autodiff & PTX tests").dependOn(&run_tests.step);
    b.step("verify", "Run full Sapphire verification suite (including live GPU PTX when CUDA enabled)").dependOn(&run_verify.step);
}
