const std = @import("std");
const sapphire = @import("sapphire");

fn loadModuleOrReport(gpa: std.mem.Allocator, io: std.Io, tp: *sapphire.TypePool, path: []const u8, src: []const u8) !sapphire.parser.Module {
    var diag = sapphire.parser.Diagnostic{};
    return sapphire.parser.parseFileDiag(gpa, io, tp, path, src, &diag) catch |err| {
        if (sapphire.parser.formatDiagnostic(gpa, path, src, diag)) |msg| {
            defer gpa.free(msg);
            std.debug.print("{s}", .{msg});
        } else |_| {}
        return err;
    };
}

fn validateOrReport(entry: *const sapphire.parser.FnEntry, gpa: std.mem.Allocator, tp: *const sapphire.TypePool, path: []const u8, src: []const u8) !sapphire.graph.Report {
    var diag = sapphire.parser.Diagnostic{};
    return sapphire.parser.validateEntryDiag(entry, gpa, tp, &diag) catch |err| {
        if (sapphire.parser.formatDiagnostic(gpa, path, src, diag)) |msg| {
            defer gpa.free(msg);
            std.debug.print("{s}", .{msg});
        } else |_| {}
        return err;
    };
}

fn optimizeModule(gpa: std.mem.Allocator, tp: *const sapphire.TypePool, mod: *const sapphire.parser.Module, path: []const u8, src: []const u8) ![]sapphire.Graph {
    const out = try gpa.alloc(sapphire.Graph, mod.fns.items.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |*g| g.deinit(gpa);
        gpa.free(out);
    }
    for (mod.fns.items, 0..) |*fe, i| {
        _ = try validateOrReport(fe, gpa, tp, path, src);
        out[i] = try sapphire.rewrite.optimizeGraph(gpa, tp, &fe.graph);
        built = i + 1;
    }
    return out;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next(); // argv[0]

    const cmd = args_it.next() orelse "verify";
    if (std.mem.eql(u8, cmd, "verify")) {
        try sapphire.runVerify(gpa, io, true);
    } else if (std.mem.eql(u8, cmd, "run")) {
        const path = args_it.next() orelse {
            std.debug.print("Usage: sapphire run <file.sph> <fn> [arg0 arg1 ...]\n", .{});
            return error.MissingPath;
        };
        const fn_name = args_it.next() orelse return error.MissingFunction;
        const src = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(4 * 1024 * 1024));
        defer gpa.free(src);
        var tp = try sapphire.TypePool.init(gpa);
        defer tp.deinit(gpa);
        var mod = try loadModuleOrReport(gpa, io, &tp, path, src);
        defer mod.deinit(gpa);
        const entry_idx = mod.getFnIndex(fn_name) orelse return error.UnknownFunction;
        const opt_fns = try optimizeModule(gpa, &tp, &mod, path, src);
        defer {
            for (opt_fns) |*g| g.deinit(gpa);
            gpa.free(opt_fns);
        }
        const opt = &opt_fns[entry_idx];
        var compiled = try sapphire.x86.compileModuleX86(gpa, &tp, opt_fns, entry_idx);
        defer compiled.deinit();

        const in_buf = try gpa.alloc(u64, compiled.in_slots);
        defer gpa.free(in_buf);
        const out_buf = try gpa.alloc(u64, compiled.out_slots);
        defer gpa.free(out_buf);
        @memset(in_buf, 0);
        @memset(out_buf, 0);

        var slot_idx: usize = 0;
        for (opt.inputs.items) |iw| {
            const ty = opt.wires.items[iw];
            const sz = sapphire.x86.slotSize(&tp, ty);
            if (ty == sapphire.TypePool.BITS) {
                const tok = args_it.next() orelse return error.MissingArgument;
                in_buf[slot_idx] = try std.fmt.parseInt(u64, tok, 10);
            } else if (ty == sapphire.TypePool.REAL) {
                const tok = args_it.next() orelse return error.MissingArgument;
                in_buf[slot_idx] = @bitCast(try std.fmt.parseFloat(f64, tok));
            } else {
                for (0..sz) |k| {
                    const tok = args_it.next() orelse return error.MissingArgument;
                    in_buf[slot_idx + k] = @bitCast(try std.fmt.parseFloat(f64, tok));
                }
            }
            slot_idx += sz;
        }
        compiled.call(in_buf, out_buf);

        var out_idx: usize = 0;
        for (opt.outputs.items, 0..) |ow, j| {
            const ty = opt.wires.items[ow];
            const sz = sapphire.x86.slotSize(&tp, ty);
            if (j > 0) std.debug.print(", ", .{});
            if (ty == sapphire.TypePool.BITS) {
                std.debug.print("{d}", .{out_buf[out_idx]});
            } else if (ty == sapphire.TypePool.REAL) {
                std.debug.print("{d}", .{@as(f64, @bitCast(out_buf[out_idx]))});
            } else {
                std.debug.print("[", .{});
                for (0..sz) |k| {
                    if (k > 0) std.debug.print(", ", .{});
                    std.debug.print("{d}", .{@as(f64, @bitCast(out_buf[out_idx + k]))});
                }
                std.debug.print("]", .{});
            }
            out_idx += sz;
        }
        std.debug.print("\n", .{});
    } else if (std.mem.eql(u8, cmd, "build-elf")) {
        const path = args_it.next() orelse {
            std.debug.print("Usage: sapphire build-elf <file.sph> <fn> -o <out>\n", .{});
            return error.MissingPath;
        };
        const fn_name = args_it.next() orelse return error.MissingFunction;
        var out_path: ?[]const u8 = null;
        while (args_it.next()) |arg| {
            if (std.mem.eql(u8, arg, "-o")) {
                out_path = args_it.next() orelse return error.MissingOutPath;
            } else if (out_path == null) {
                out_path = arg;
            } else return error.UnknownFlag;
        }
        const dest = out_path orelse return error.MissingOutPath;
        const src = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(4 * 1024 * 1024));
        defer gpa.free(src);
        var tp = try sapphire.TypePool.init(gpa);
        defer tp.deinit(gpa);
        var mod = try loadModuleOrReport(gpa, io, &tp, path, src);
        defer mod.deinit(gpa);
        const entry_idx = mod.getFnIndex(fn_name) orelse return error.UnknownFunction;
        const opt_fns = try optimizeModule(gpa, &tp, &mod, path, src);
        defer {
            for (opt_fns) |*g| g.deinit(gpa);
            gpa.free(opt_fns);
        }
        const nbytes = try sapphire.elf.writeExecutableModuleElf64(gpa, io, &tp, opt_fns, entry_idx, dest);
        std.debug.print("[sapphire] emitted standalone static Linux x86_64 ELF64: {s} ({d} bytes, 0 LLVM, 0 ld, 0 libc)\n", .{ dest, nbytes });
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
            } else if (std.mem.eql(u8, arg, "--fp8")) {
                io_prec = .fp8;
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
        var mod = try loadModuleOrReport(gpa, io, &tp, path, src);
        defer mod.deinit(gpa);

        if (fn_name == null) {
            for (mod.fns.items) |*f| {
                const rep = try validateOrReport(f, gpa, &tp, path, src);
                const tier: []const u8 = if (rep.is_differentiable) "D (smooth/pure)" else if (rep.is_pure) "C (pure)" else "L (linear)";
                std.debug.print("  fn {s}: tier={s} | nodes={d} | slots={d}->{d} peak ({d} in-place)\n", .{
                    f.name, tier, f.graph.nodes.items.len, rep.total_slots, rep.peak_slots, rep.inplace_reuses,
                });
            }
            return;
        }

        const entry = mod.getFnEntry(fn_name.?) orelse return error.UnknownFunction;
        const base_rep = try validateOrReport(entry, gpa, &tp, path, src);
        const base = &entry.graph;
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
        std.debug.print("Usage: sapphire [verify | run <file.sph> <fn> [args...] | build-elf <file.sph> <fn> -o <out> | compile <file.sph> [fn] [--diff|--jvp] [--opt] [--ptx] [--bf16|--fp8] [--arch sm_120a|sm_86]]\n", .{});
        return error.UnknownCommand;
    }
}
