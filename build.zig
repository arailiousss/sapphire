const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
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
    b.step("test", "Run Sapphire Milestone-0 categorical kernel & QHN oracle tests").dependOn(&run_tests.step);
    b.step("verify", "Run Sapphire verification suite").dependOn(&run_verify.step);
}
