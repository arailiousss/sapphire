const std = @import("std");
const sapphire = @import("sapphire");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var args_it = try init.minimal.args.iterateAllocator(gpa);
    defer args_it.deinit();
    _ = args_it.next(); // argv[0]

    const cmd = args_it.next() orelse "verify";
    if (std.mem.eql(u8, cmd, "verify")) {
        try sapphire.runVerify(gpa, true);
    } else {
        std.debug.print("Usage: sapphire [verify]\n", .{});
        return error.UnknownCommand;
    }
}
