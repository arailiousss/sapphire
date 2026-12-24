const std = @import("std");
const sapphire = @import("sapphire");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next(); // argv[0]

    const cmd = args_it.next() orelse "verify";
    if (std.mem.eql(u8, cmd, "verify")) {
        try sapphire.runVerify(gpa, io, true);
    } else if (std.mem.eql(u8, cmd, "ptx")) {
        const which = args_it.next() orelse "qglu_bwd";
        var tp = try sapphire.TypePool.init(gpa);
        defer tp.deinit(gpa);
        if (std.mem.eql(u8, which, "qglu")) {
            var g = try sapphire.buildQhnQGlu(gpa, &tp);
            defer g.deinit(gpa);
            var opt = try sapphire.rewrite.optimizeGraph(gpa, &tp, &g);
            defer opt.deinit(gpa);
            const src = try sapphire.ptx.emitKernelPtx(gpa, &tp, &opt, "qglu_fwd", .sm_120a);
            defer gpa.free(src);
            std.debug.print("{s}", .{src});
        } else if (std.mem.eql(u8, which, "qglu_bwd")) {
            var g = try sapphire.buildQhnQGlu(gpa, &tp);
            defer g.deinit(gpa);
            var lens = try sapphire.diff.diffGraph(gpa, &tp, &g);
            defer lens.deinit(gpa);
            var opt = try sapphire.rewrite.optimizeGraph(gpa, &tp, &lens);
            defer opt.deinit(gpa);
            const src = try sapphire.ptx.emitKernelPtx(gpa, &tp, &opt, "qglu_bwd_lens", .sm_120a);
            defer gpa.free(src);
            std.debug.print("{s}", .{src});
        } else if (std.mem.eql(u8, which, "cayley")) {
            var g = try sapphire.buildQhnCayley1dScan(gpa, &tp, 32);
            defer g.deinit(gpa);
            var opt = try sapphire.rewrite.optimizeGraph(gpa, &tp, &g);
            defer opt.deinit(gpa);
            const src = try sapphire.ptx.emitKernelPtx(gpa, &tp, &opt, "cayley_1d_scan", .sm_120a);
            defer gpa.free(src);
            std.debug.print("{s}", .{src});
        } else {
            std.debug.print("Unknown kernel '{s}'. Choose: qglu | qglu_bwd | cayley\n", .{which});
            return error.UnknownKernel;
        }
    } else {
        std.debug.print("Usage: sapphire [verify | ptx <qglu|qglu_bwd|cayley>]\n", .{});
        return error.UnknownCommand;
    }
}
