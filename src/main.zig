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
    } else if (std.mem.eql(u8, cmd, "compile")) {
        const path = args_it.next() orelse {
            std.debug.print("Usage: sapphire compile <file.sph> [fn] [--diff|--jvp] [--opt] [--ptx] [--arch sm_120a|sm_86]\n", .{});
            return error.MissingPath;
        };
        var fn_name: ?[]const u8 = null;
        var do_diff = false;
        var do_jvp = false;
        var do_opt = false;
        var do_ptx = false;
        var io_prec: sapphire.ptx.IoPrecision = .f32;
        var arch: sapphire.ptx.PtxTarget = .sm_120a;

        while (args_it.next()) |arg| {
            if (std.mem.eql(u8, arg, "--diff")) {
                do_diff = true;
            } else if (std.mem.eql(u8, arg, "--jvp")) {
                do_jvp = true;
            } else if (std.mem.eql(u8, arg, "--opt")) {
                do_opt = true;
            } else if (std.mem.eql(u8, arg, "--ptx")) {
                do_ptx = true;
            } else if (std.mem.eql(u8, arg, "--bf16")) {
                io_prec = .bf16;
            } else if (std.mem.eql(u8, arg, "--arch")) {
                const a = args_it.next() orelse return error.MissingArch;
                if (std.mem.eql(u8, a, "sm_120a")) arch = .sm_120a else if (std.mem.eql(u8, a, "sm_86")) arch = .sm_86 else return error.UnknownArch;
            } else if (fn_name == null) {
                fn_name = arg;
            } else return error.UnknownFlag;
        }

        const src = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(4 * 1024 * 1024));
        defer gpa.free(src);
        var tp = try sapphire.TypePool.init(gpa);
        defer tp.deinit(gpa);
        var mod = try sapphire.parser.parseModule(gpa, &tp, src);
        defer mod.deinit(gpa);

        if (fn_name == null) {
            for (mod.fns.items) |*f| {
                const rep = try f.graph.validate(gpa, &tp);
                const tier: []const u8 = if (rep.is_differentiable) "D (smooth/pure)" else if (rep.is_pure) "C (pure)" else "L (linear)";
                std.debug.print("  fn {s}: tier={s} | nodes={d} | slots={d}->{d} peak ({d} in-place)\n", .{
                    f.name, tier, f.graph.nodes.items.len, rep.total_slots, rep.peak_slots, rep.inplace_reuses,
                });
            }
            return;
        }

        const base = mod.getFn(fn_name.?) orelse return error.UnknownFunction;
        const base_rep = try base.validate(gpa, &tp);
        var cur = if (do_diff)
            try sapphire.diff.diffGraph(gpa, &tp, base)
        else if (do_jvp)
            try sapphire.diff.jvpGraph(gpa, &tp, base)
        else
            try base.clone(gpa);
        defer cur.deinit(gpa);

        if (do_opt or do_ptx) {
            const opt = try sapphire.rewrite.optimizeGraph(gpa, &tp, &cur);
            cur.deinit(gpa);
            cur = opt;
        }
        const rep = try cur.validate(gpa, &tp);
        if (do_ptx) {
            const ptx_src = try sapphire.ptx.emitKernelPtx(gpa, &tp, &cur, fn_name.?, arch, io_prec);
            defer gpa.free(ptx_src);
            try std.Io.File.stdout().writeStreamingAll(io, ptx_src);
        } else {
            const tier: []const u8 = if (rep.is_differentiable) "D (smooth/pure)" else if (rep.is_pure) "C (pure)" else "L (linear)";
            std.debug.print("[sapphire] {s}: tier={s} | nodes={d}->{d} | slots={d}->{d} peak ({d} in-place)\n", .{
                fn_name.?, tier, base.nodes.items.len, cur.nodes.items.len, base_rep.peak_slots, rep.peak_slots, rep.inplace_reuses,
            });
        }
    } else {
        std.debug.print("Usage: sapphire [verify | compile <file.sph> [fn] [--diff|--jvp] [--opt] [--ptx] [--arch sm_120a|sm_86]]\n", .{});
        return error.UnknownCommand;
    }
}
