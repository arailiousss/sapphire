//! Bijective `.sph` Surface Syntax Lexer, Parser & Direct Categorical Graph Lowerer.
//!
//! Maps clean mathematical equations 1-to-1 into Sapphire's irreducible `Graph` IR
//! over the triangle `D ↪ C ⇄ L`:
//!   - Types: `0`, `1`, `R`, `Bits`, `Bool` (`1 | 1`), `Quat` (`R[4]`), `GpuStream`/`VramArena`/`File`/`Allocator` (`Cap`),
//!            `(A, B)` (`⊗`), `A | B` (`⊕`), `T[N]` (`T^N`), `A -o B` (`⊸`), `!A` (Benton `!`), `A => B` (`!A -o B`).
//!   - Wiring: single-assignment wire bindings (`x = e`, `(a, b) = e`), user `fn` calls (`inlineGraph`),
//!             `match c { left(x) => e1, right(y) => e2 }` (`⊕`), `loop(step, s0)` (`Tr_⊕`), `scan(step, h0, xs)` (`Tr_⊗`).
//!   - Zero function-coloring keywords: D/C/L capabilities & linearity are verified by `Graph.validate()`.

const std = @import("std");
const types = @import("types.zig");
const graph_mod = @import("graph.zig");
const TypeId = types.TypeId;
const TypePool = types.TypePool;
const Graph = graph_mod.Graph;
const Wire = graph_mod.Wire;

pub const ParseError = error{
    UnexpectedChar,
    UnexpectedToken,
    ExpectedIdent,
    ExpectedType,
    ExpectedNumber,
    DuplicateBinding,
    UnknownIdent,
    UnknownFunction,
    ArityMismatch,
    TypeMismatch,
    AmbiguousSumType,
    OutOfMemory,
} || graph_mod.ValidateError;

pub const TokenKind = enum {
    eof,
    ident,
    int_lit,
    float_lit,
    str_lit,
    char_lit,
    kw_import,
    kw_struct,
    kw_enum,
    kw_fn,
    kw_match,
    kw_left,
    kw_right,
    kw_scan,
    kw_loop,
    kw_map,
    kw_sum,
    kw_broadcast,
    kw_box,
    kw_unbox,
    kw_inl,
    kw_inr,
    lparen,
    rparen,
    lbracket,
    rbracket,
    lbrace,
    rbrace,
    comma,
    colon,
    colon_colon, // ::
    dot, // .
    eq,
    eq_eq, // ==
    arrow, // ->
    fat_arrow, // =>
    lin_arrow, // -o
    pipe, // |
    bang, // !
    plus,
    minus,
    star,
    slash,
    lt,
};

pub const Token = struct {
    kind: TokenKind,
    text: []const u8,
    line: u32,
    col: u32,
};

pub const Diagnostic = struct {
    line: u32 = 1,
    col: u32 = 1,
    msg: []const u8 = "",
};

/// Formats a compiler diagnostic with `path:line:col`, offending source line, and `^` caret.
pub fn formatDiagnostic(gpa: std.mem.Allocator, path: []const u8, src: []const u8, d: Diagnostic) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(gpa, "{s}:{d}:{d}: error: {s}\n", .{ path, d.line, d.col, d.msg });
    // Extract exact 1-indexed line from `src`.
    var cur_line: u32 = 1;
    var start: usize = 0;
    while (cur_line < d.line and start < src.len) : (start += 1) {
        if (src[start] == '\n') cur_line += 1;
    }
    var end = start;
    while (end < src.len and src[end] != '\n' and src[end] != '\r') : (end += 1) {}
    try out.print(gpa, "  {s}\n  ", .{src[start..end]});
    const pad = if (d.col > 1) d.col - 1 else 0;
    for (0..pad) |_| try out.append(gpa, ' ');
    try out.appendSlice(gpa, "^\n");
    return out.toOwnedSlice(gpa);
}

pub fn tokenize(gpa: std.mem.Allocator, src: []const u8) ParseError![]Token {
    return tokenizeDiag(gpa, src, null);
}

pub fn tokenizeDiag(gpa: std.mem.Allocator, src: []const u8, diag: ?*Diagnostic) ParseError![]Token {
    var out: std.ArrayList(Token) = .empty;
    errdefer out.deinit(gpa);

    var i: usize = 0;
    var line: u32 = 1;
    var line_start: usize = 0;
    while (i < src.len) {
        const c = src[i];
        const col: u32 = @intCast(i - line_start + 1);
        if (c == ' ' or c == '\t' or c == '\r' or c == ';') {
            i += 1;
            continue;
        }
        if (c == '\n') {
            line += 1;
            i += 1;
            line_start = i;
            continue;
        }
        if (c == '/' and i + 1 < src.len and src[i + 1] == '/') {
            while (i < src.len and src[i] != '\n') : (i += 1) {}
            continue;
        }
        if (c == '-' and i + 1 < src.len and src[i + 1] == '>') {
            try out.append(gpa, .{ .kind = .arrow, .text = src[i .. i + 2], .line = line, .col = col });
            i += 2;
            continue;
        }
        if (c == '-' and i + 1 < src.len and src[i + 1] == 'o' and (i + 2 >= src.len or !isIdentCont(src[i + 2]))) {
            try out.append(gpa, .{ .kind = .lin_arrow, .text = src[i .. i + 2], .line = line, .col = col });
            i += 2;
            continue;
        }
        if (c == '=' and i + 1 < src.len and src[i + 1] == '>') {
            try out.append(gpa, .{ .kind = .fat_arrow, .text = src[i .. i + 2], .line = line, .col = col });
            i += 2;
            continue;
        }
        if (c == '=' and i + 1 < src.len and src[i + 1] == '=') {
            try out.append(gpa, .{ .kind = .eq_eq, .text = src[i .. i + 2], .line = line, .col = col });
            i += 2;
            continue;
        }
        if (c == ':' and i + 1 < src.len and src[i + 1] == ':') {
            try out.append(gpa, .{ .kind = .colon_colon, .text = src[i .. i + 2], .line = line, .col = col });
            i += 2;
            continue;
        }
        if (c == '"') {
            const start = i + 1;
            i += 1;
            while (i < src.len and src[i] != '"') {
                if (src[i] == '\\' and i + 1 < src.len) i += 2 else i += 1;
            }
            if (i >= src.len) {
                if (diag) |d| d.* = .{ .line = line, .col = col, .msg = "unterminated string literal" };
                return error.UnexpectedChar;
            }
            try out.append(gpa, .{ .kind = .str_lit, .text = src[start..i], .line = line, .col = col });
            i += 1;
            continue;
        }
        if (c == '\'') {
            const start = i + 1;
            i += 1;
            if (i < src.len and src[i] == '\\') i += 2 else i += 1;
            if (i >= src.len or src[i] != '\'') {
                if (diag) |d| d.* = .{ .line = line, .col = col, .msg = "unterminated char literal" };
                return error.UnexpectedChar;
            }
            try out.append(gpa, .{ .kind = .char_lit, .text = src[start..i], .line = line, .col = col });
            i += 1;
            continue;
        }
        const single: ?TokenKind = switch (c) {
            '(' => .lparen,
            ')' => .rparen,
            '[' => .lbracket,
            ']' => .rbracket,
            '{' => .lbrace,
            '}' => .rbrace,
            ',' => .comma,
            ':' => .colon,
            '.' => .dot,
            '=' => .eq,
            '|' => .pipe,
            '!' => .bang,
            '+' => .plus,
            '-' => .minus,
            '*' => .star,
            '/' => .slash,
            '<' => .lt,
            else => null,
        };
        if (single) |k| {
            try out.append(gpa, .{ .kind = k, .text = src[i .. i + 1], .line = line, .col = col });
            i += 1;
            continue;
        }
        if (c >= '0' and c <= '9') {
            const start = i;
            var is_float = false;
            while (i < src.len and src[i] >= '0' and src[i] <= '9') : (i += 1) {}
            if (i < src.len and src[i] == '.' and i + 1 < src.len and src[i + 1] >= '0' and src[i + 1] <= '9') {
                is_float = true;
                i += 1;
                while (i < src.len and src[i] >= '0' and src[i] <= '9') : (i += 1) {}
            }
            if (i < src.len and (src[i] == 'e' or src[i] == 'E')) {
                is_float = true;
                i += 1;
                if (i < src.len and (src[i] == '+' or src[i] == '-')) i += 1;
                while (i < src.len and src[i] >= '0' and src[i] <= '9') : (i += 1) {}
            }
            try out.append(gpa, .{ .kind = if (is_float) .float_lit else .int_lit, .text = src[start..i], .line = line, .col = col });
            continue;
        }
        if (isIdentStart(c)) {
            const start = i;
            while (i < src.len and isIdentCont(src[i])) : (i += 1) {}
            const txt = src[start..i];
            const kind: TokenKind = if (std.mem.eql(u8, txt, "import"))
                .kw_import
            else if (std.mem.eql(u8, txt, "struct"))
                .kw_struct
            else if (std.mem.eql(u8, txt, "enum"))
                .kw_enum
            else if (std.mem.eql(u8, txt, "fn"))
                .kw_fn
            else if (std.mem.eql(u8, txt, "match"))
                .kw_match
            else if (std.mem.eql(u8, txt, "left"))
                .kw_left
            else if (std.mem.eql(u8, txt, "right"))
                .kw_right
            else if (std.mem.eql(u8, txt, "scan"))
                .kw_scan
            else if (std.mem.eql(u8, txt, "loop"))
                .kw_loop
            else if (std.mem.eql(u8, txt, "map"))
                .kw_map
            else if (std.mem.eql(u8, txt, "sum"))
                .kw_sum
            else if (std.mem.eql(u8, txt, "broadcast"))
                .kw_broadcast
            else if (std.mem.eql(u8, txt, "box"))
                .kw_box
            else if (std.mem.eql(u8, txt, "unbox"))
                .kw_unbox
            else if (std.mem.eql(u8, txt, "inl"))
                .kw_inl
            else if (std.mem.eql(u8, txt, "inr"))
                .kw_inr
            else
                .ident;
            try out.append(gpa, .{ .kind = kind, .text = txt, .line = line, .col = col });
            continue;
        }
        if (diag) |d| d.* = .{ .line = line, .col = col, .msg = "unexpected character" };
        return error.UnexpectedChar;
    }
    try out.append(gpa, .{ .kind = .eof, .text = "", .line = line, .col = @intCast(i - line_start + 1) });
    return out.toOwnedSlice(gpa);
}

fn isIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

fn isIdentCont(c: u8) bool {
    return isIdentStart(c) or (c >= '0' and c <= '9');
}

pub const FieldDef = struct {
    name: []const u8,
    ty: TypeId,
};

pub const StructDef = struct {
    name: []const u8,
    fields: []FieldDef,
    ty: TypeId,
};

pub const VariantDef = struct {
    name: []const u8,
    ty: TypeId,
};

pub const EnumDef = struct {
    name: []const u8,
    variants: []VariantDef,
    ty: TypeId,
    tail_tys: []TypeId,
};

pub const FnEntry = struct {
    name: []const u8,
    line: u32 = 1,
    in_tys: []TypeId = &.{},
    out_tys: []TypeId = &.{},
    body_parsed: bool = false,
    is_diff: bool = false,
    graph: Graph,
};

pub const Module = struct {
    fns: std.ArrayList(FnEntry) = .empty,
    structs: std.ArrayList(StructDef) = .empty,
    enums: std.ArrayList(EnumDef) = .empty,

    pub fn deinit(self: *Module, gpa: std.mem.Allocator) void {
        for (self.fns.items) |*f| {
            gpa.free(f.name);
            if (f.in_tys.len > 0) gpa.free(f.in_tys);
            if (f.out_tys.len > 0) gpa.free(f.out_tys);
            f.graph.deinit(gpa);
        }
        self.fns.deinit(gpa);
        for (self.structs.items) |s| {
            gpa.free(s.name);
            for (s.fields) |fl| gpa.free(fl.name);
            gpa.free(s.fields);
        }
        self.structs.deinit(gpa);
        for (self.enums.items) |e| {
            gpa.free(e.name);
            for (e.variants) |v| gpa.free(v.name);
            gpa.free(e.variants);
            gpa.free(e.tail_tys);
        }
        self.enums.deinit(gpa);
    }

    pub fn getFn(self: *const Module, name: []const u8) ?*const Graph {
        for (self.fns.items) |*f| {
            if (std.mem.eql(u8, f.name, name)) return &f.graph;
        }
        return null;
    }

    pub fn getFnEntry(self: *const Module, name: []const u8) ?*const FnEntry {
        for (self.fns.items) |*f| {
            if (std.mem.eql(u8, f.name, name)) return f;
        }
        return null;
    }

    pub fn getFnIndex(self: *const Module, name: []const u8) ?usize {
        for (self.fns.items, 0..) |*f, idx| {
            if (std.mem.eql(u8, f.name, name)) return idx;
        }
        return null;
    }

    pub fn getStruct(self: *const Module, name: []const u8) ?*const StructDef {
        for (self.structs.items) |*s| {
            if (std.mem.eql(u8, s.name, name)) return s;
        }
        return null;
    }

    pub fn getStructByTypeAndField(self: *const Module, ty: TypeId, field: []const u8) ?struct { s: *const StructDef, idx: usize } {
        for (self.structs.items) |*s| {
            if (s.ty != ty) continue;
            for (s.fields, 0..) |fl, idx| {
                if (std.mem.eql(u8, fl.name, field)) return .{ .s = s, .idx = idx };
            }
        }
        return null;
    }

    pub fn getEnum(self: *const Module, name: []const u8) ?*const EnumDef {
        for (self.enums.items) |*e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }

    pub fn getEnumByType(self: *const Module, ty: TypeId) ?*const EnumDef {
        for (self.enums.items) |*e| {
            if (e.ty == ty) return e;
        }
        return null;
    }
};

const Binding = struct {
    name: []const u8,
    wire: Wire,
};

const Parser = struct {
    gpa: std.mem.Allocator,
    tp: *TypePool,
    mod: *Module,
    toks: []const Token,
    pos: usize = 0,

    fn peek(self: *const Parser) Token {
        return self.toks[self.pos];
    }

    fn peekAt(self: *const Parser, off: usize) Token {
        const idx = self.pos + off;
        return if (idx < self.toks.len) self.toks[idx] else self.toks[self.toks.len - 1];
    }

    fn advance(self: *Parser) Token {
        const t = self.toks[self.pos];
        if (self.pos + 1 < self.toks.len) self.pos += 1;
        return t;
    }

    fn expect(self: *Parser, kind: TokenKind) ParseError!Token {
        const t = self.peek();
        if (t.kind != kind) return error.UnexpectedToken;
        return self.advance();
    }

    fn parseType(self: *Parser) ParseError!TypeId {
        const lhs = try self.parseSumType();
        if (self.peek().kind == .lin_arrow) {
            _ = self.advance();
            const rhs = try self.parseType();
            return self.tp.linFn(self.gpa, lhs, rhs);
        }
        if (self.peek().kind == .fat_arrow) {
            _ = self.advance();
            const rhs = try self.parseType();
            return self.tp.fnType(self.gpa, lhs, rhs);
        }
        return lhs;
    }

    fn parseSumType(self: *Parser) ParseError!TypeId {
        const lhs = try self.parsePostfixType();
        if (self.peek().kind == .pipe) {
            _ = self.advance();
            const rhs = try self.parseSumType();
            return self.tp.sum(self.gpa, lhs, rhs);
        }
        return lhs;
    }

    fn parsePostfixType(self: *Parser) ParseError!TypeId {
        var ty = try self.parseAtomType();
        while (self.peek().kind == .lbracket) {
            _ = self.advance();
            const ntok = try self.expect(.int_lit);
            const len = std.fmt.parseInt(u32, ntok.text, 10) catch return error.ExpectedNumber;
            _ = try self.expect(.rbracket);
            ty = try self.tp.array(self.gpa, ty, len);
        }
        return ty;
    }

    fn parseAtomType(self: *Parser) ParseError!TypeId {
        const t = self.peek();
        switch (t.kind) {
            .bang => {
                _ = self.advance();
                return self.tp.bang(self.gpa, try self.parsePostfixType());
            },
            .int_lit => {
                _ = self.advance();
                if (std.mem.eql(u8, t.text, "0")) return TypePool.ZERO;
                if (std.mem.eql(u8, t.text, "1")) return TypePool.UNIT;
                return error.ExpectedType;
            },
            .ident => {
                _ = self.advance();
                if (std.mem.eql(u8, t.text, "R")) return TypePool.REAL;
                if (std.mem.eql(u8, t.text, "Bits")) return TypePool.BITS;
                if (std.mem.eql(u8, t.text, "Bool")) return self.tp.boolType(self.gpa);
                if (std.mem.eql(u8, t.text, "Quat")) return self.tp.quatType(self.gpa);
                if (std.mem.eql(u8, t.text, "Mat")) {
                    _ = try self.expect(.lbracket);
                    const mtok = try self.expect(.int_lit);
                    const rows = std.fmt.parseInt(u32, mtok.text, 10) catch return error.ExpectedNumber;
                    _ = try self.expect(.comma);
                    const ntok = try self.expect(.int_lit);
                    const cols = std.fmt.parseInt(u32, ntok.text, 10) catch return error.ExpectedNumber;
                    _ = try self.expect(.rbracket);
                    const row_ty = try self.tp.array(self.gpa, TypePool.REAL, cols);
                    return self.tp.array(self.gpa, row_ty, rows);
                }
                if (std.mem.eql(u8, t.text, "GpuStream")) return self.tp.cap(self.gpa, .gpu_stream);
                if (std.mem.eql(u8, t.text, "VramArena")) return self.tp.cap(self.gpa, .vram_arena);
                if (std.mem.eql(u8, t.text, "File")) return self.tp.cap(self.gpa, .file);
                if (std.mem.eql(u8, t.text, "Allocator")) return self.tp.cap(self.gpa, .allocator);
                if (std.mem.eql(u8, t.text, "Buf")) return self.tp.cap(self.gpa, .buf);
                if (self.mod.getStruct(t.text)) |sd| return sd.ty;
                if (self.mod.getEnum(t.text)) |ed| return ed.ty;
                return error.ExpectedType;
            },
            .lparen => {
                _ = self.advance();
                if (self.peek().kind == .rparen) {
                    _ = self.advance();
                    return TypePool.UNIT;
                }
                var elems: std.ArrayList(TypeId) = .empty;
                defer elems.deinit(self.gpa);
                try elems.append(self.gpa, try self.parseType());
                while (self.peek().kind == .comma) {
                    _ = self.advance();
                    try elems.append(self.gpa, try self.parseType());
                }
                _ = try self.expect(.rparen);
                var acc = elems.items[elems.items.len - 1];
                var k = elems.items.len - 1;
                while (k > 0) {
                    k -= 1;
                    acc = try self.tp.tensor(self.gpa, elems.items[k], acc);
                }
                return acc;
            },
            else => return error.ExpectedType,
        }
    }

    fn parseStructDef(self: *Parser) ParseError!void {
        _ = try self.expect(.kw_struct);
        const name_tok = try self.expect(.ident);
        _ = try self.expect(.lbrace);
        var fields: std.ArrayList(FieldDef) = .empty;
        errdefer {
            for (fields.items) |fl| self.gpa.free(fl.name);
            fields.deinit(self.gpa);
        }
        while (self.peek().kind != .rbrace) {
            const fnm = try self.expect(.ident);
            _ = try self.expect(.colon);
            const fty = try self.parseType();
            try fields.append(self.gpa, .{ .name = try self.gpa.dupe(u8, fnm.text), .ty = fty });
            if (self.peek().kind == .comma) _ = self.advance();
        }
        _ = try self.expect(.rbrace);
        if (fields.items.len == 0) return error.ArityMismatch;
        var acc = fields.items[fields.items.len - 1].ty;
        var k = fields.items.len - 1;
        while (k > 0) {
            k -= 1;
            acc = try self.tp.tensor(self.gpa, fields.items[k].ty, acc);
        }
        const nm_dup = try self.gpa.dupe(u8, name_tok.text);
        errdefer self.gpa.free(nm_dup);
        const f_sl = try fields.toOwnedSlice(self.gpa);
        try self.mod.structs.append(self.gpa, .{ .name = nm_dup, .fields = f_sl, .ty = acc });
    }

    fn parseEnumDef(self: *Parser) ParseError!void {
        _ = try self.expect(.kw_enum);
        const name_tok = try self.expect(.ident);
        _ = try self.expect(.lbrace);
        var vars: std.ArrayList(VariantDef) = .empty;
        errdefer {
            for (vars.items) |v| self.gpa.free(v.name);
            vars.deinit(self.gpa);
        }
        while (self.peek().kind != .rbrace) {
            const vnm = try self.expect(.ident);
            const vty = if (self.peek().kind == .colon) blk: {
                _ = self.advance();
                break :blk try self.parseType();
            } else TypePool.UNIT;
            try vars.append(self.gpa, .{ .name = try self.gpa.dupe(u8, vnm.text), .ty = vty });
            if (self.peek().kind == .comma) _ = self.advance();
        }
        _ = try self.expect(.rbrace);
        if (vars.items.len < 2) return error.ArityMismatch;
        const tails = try self.gpa.alloc(TypeId, vars.items.len);
        errdefer self.gpa.free(tails);
        tails[vars.items.len - 1] = vars.items[vars.items.len - 1].ty;
        var k = vars.items.len - 1;
        while (k > 0) {
            k -= 1;
            tails[k] = try self.tp.sum(self.gpa, vars.items[k].ty, tails[k + 1]);
        }
        const nm_dup = try self.gpa.dupe(u8, name_tok.text);
        errdefer self.gpa.free(nm_dup);
        const v_sl = try vars.toOwnedSlice(self.gpa);
        try self.mod.enums.append(self.gpa, .{ .name = nm_dup, .variants = v_sl, .ty = tails[0], .tail_tys = tails });
    }

    const PendingFn = struct {
        fn_idx: usize,
        param_names: [][]const u8,
        body_pos: usize,
    };

    fn parseFnHeader(self: *Parser) ParseError!PendingFn {
        _ = try self.expect(.kw_fn);
        const name_tok = try self.expect(.ident);
        _ = try self.expect(.lparen);

        var param_names: std.ArrayList([]const u8) = .empty;
        errdefer param_names.deinit(self.gpa);
        var in_tys: std.ArrayList(TypeId) = .empty;
        errdefer in_tys.deinit(self.gpa);

        if (self.peek().kind != .rparen) {
            while (true) {
                const pn = try self.expect(.ident);
                _ = try self.expect(.colon);
                const pt = try self.parseType();
                try param_names.append(self.gpa, pn.text);
                try in_tys.append(self.gpa, pt);
                if (self.peek().kind != .comma) break;
                _ = self.advance();
            }
        }
        _ = try self.expect(.rparen);
        _ = try self.expect(.arrow);

        var ret_tys: std.ArrayList(TypeId) = .empty;
        errdefer ret_tys.deinit(self.gpa);
        try ret_tys.append(self.gpa, try self.parseType());
        while (self.peek().kind == .comma) {
            _ = self.advance();
            try ret_tys.append(self.gpa, try self.parseType());
        }

        const body_pos = self.pos;
        _ = try self.expect(.lbrace);
        var depth: usize = 1;
        while (depth > 0) {
            const tk = self.peek();
            if (tk.kind == .eof) return error.UnexpectedToken;
            _ = self.advance();
            if (tk.kind == .lbrace) depth += 1 else if (tk.kind == .rbrace) depth -= 1;
        }

        const name_copy = try self.gpa.dupe(u8, name_tok.text);
        errdefer self.gpa.free(name_copy);
        const in_sl = try in_tys.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(in_sl);
        const out_sl = try ret_tys.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(out_sl);
        const pnames_sl = try param_names.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(pnames_sl);

        const fn_idx = self.mod.fns.items.len;
        try self.mod.fns.append(self.gpa, .{
            .name = name_copy,
            .line = name_tok.line,
            .in_tys = in_sl,
            .out_tys = out_sl,
            .body_parsed = false,
            .is_diff = false,
            .graph = .{},
        });
        return .{ .fn_idx = fn_idx, .param_names = pnames_sl, .body_pos = body_pos };
    }

    fn parseFnBody(self: *Parser, pf: PendingFn) ParseError!void {
        self.pos = pf.body_pos;
        const ce = &self.mod.fns.items[pf.fn_idx];
        var g = Graph{};
        errdefer g.deinit(self.gpa);
        var env: std.ArrayList(Binding) = .empty;
        defer env.deinit(self.gpa);

        for (pf.param_names, 0..) |pn, i| {
            const pw = try g.addInput(self.gpa, ce.in_tys[i]);
            if (!std.mem.eql(u8, pn, "_")) try addBinding(&env, self.gpa, pn, pw);
        }

        _ = try self.expect(.lbrace);
        const out_ws = try self.parseBlock(&g, &env, ce.out_tys);
        defer self.gpa.free(out_ws);
        _ = try self.expect(.rbrace);

        if (out_ws.len != ce.out_tys.len) return error.ArityMismatch;
        for (out_ws, 0..) |ow, i| {
            if (g.wires.items[ow] != ce.out_tys[i]) return error.TypeMismatch;
            try g.addOutput(self.gpa, ow);
        }

        ce.graph = g;
        ce.body_parsed = true;
        ce.is_diff = isGraphSmooth(self.tp, &ce.graph);
    }

    fn emitUserCall(self: *Parser, g: *Graph, callee_idx: usize, args: []const Wire) ParseError![]Wire {
        const ce = &self.mod.fns.items[callee_idx];
        if (args.len != ce.in_tys.len) return error.ArityMismatch;
        for (args, 0..) |aw, i| {
            if (g.wires.items[aw] != ce.in_tys[i]) return error.TypeMismatch;
        }
        const should_inline = ce.body_parsed and (ce.is_diff or
            (ce.graph.nodes.items.len <= 8 and ce.graph.sub_graphs.items.len == 0 and !graphHasCall(&ce.graph)));
        if (should_inline) {
            return g.inlineGraph(self.gpa, &ce.graph, args);
        }
        const outs = try g.emitMulti(self.gpa, .{ .call = @intCast(callee_idx) }, args, ce.out_tys);
        return self.gpa.dupe(Wire, outs);
    }

    fn isBindingStmt(self: *const Parser) bool {
        if (self.peek().kind == .ident and self.peekAt(1).kind == .eq) return true;
        if (self.peek().kind == .lparen) {
            var k: usize = 1;
            while (true) {
                const tk = self.peekAt(k);
                if (tk.kind == .eof) return false;
                if (tk.kind == .rparen) return self.peekAt(k + 1).kind == .eq;
                if (tk.kind != .ident and tk.kind != .comma) return false;
                k += 1;
            }
        }
        return false;
    }

    fn parseBlock(self: *Parser, g: *Graph, env: *std.ArrayList(Binding), expected_outs: []const TypeId) ParseError![]Wire {
        while (self.isBindingStmt()) {
            if (self.peek().kind == .ident) {
                const nm = self.advance().text;
                _ = try self.expect(.eq);
                const ws = try self.parseExprMulti(g, env, null);
                defer self.gpa.free(ws);
                if (ws.len != 1) return error.ArityMismatch;
                if (!std.mem.eql(u8, nm, "_")) try addBinding(env, self.gpa, nm, ws[0]);
            } else {
                _ = try self.expect(.lparen);
                var names: std.ArrayList([]const u8) = .empty;
                defer names.deinit(self.gpa);
                try names.append(self.gpa, (try self.expect(.ident)).text);
                while (self.peek().kind == .comma) {
                    _ = self.advance();
                    try names.append(self.gpa, (try self.expect(.ident)).text);
                }
                _ = try self.expect(.rparen);
                _ = try self.expect(.eq);
                const ws = try self.parseExprMulti(g, env, null);
                defer self.gpa.free(ws);

                if (ws.len == names.items.len) {
                    for (names.items, 0..) |nm, k| {
                        if (!std.mem.eql(u8, nm, "_")) try addBinding(env, self.gpa, nm, ws[k]);
                    }
                } else if (ws.len == 1) {
                    const src_w = ws[0];
                    const sty = self.tp.get(g.wires.items[src_w]);
                    switch (sty) {
                        .array => |a| {
                            if (a.len != names.items.len) return error.ArityMismatch;
                            const elem_tys = try self.gpa.alloc(TypeId, a.len);
                            defer self.gpa.free(elem_tys);
                            @memset(elem_tys, a.elem);
                            const unpacked = try self.gpa.dupe(Wire, try g.emitMulti(self.gpa, .{ .unpack_array = a.len }, &.{src_w}, elem_tys));
                            defer self.gpa.free(unpacked);
                            for (names.items, 0..) |nm, k| {
                                if (!std.mem.eql(u8, nm, "_")) try addBinding(env, self.gpa, nm, unpacked[k]);
                            }
                        },
                        .tensor => {
                            var cur_w = src_w;
                            for (names.items, 0..) |nm, k| {
                                if (k + 1 == names.items.len) {
                                    if (!std.mem.eql(u8, nm, "_")) try addBinding(env, self.gpa, nm, cur_w);
                                } else {
                                    const pt = self.tp.get(g.wires.items[cur_w]);
                                    if (pt != .tensor) return error.TypeMismatch;
                                    const up = try g.emitMulti(self.gpa, .unpack, &.{cur_w}, &.{ pt.tensor.a, pt.tensor.b });
                                    const a_w = up[0];
                                    cur_w = up[1];
                                    if (!std.mem.eql(u8, nm, "_")) try addBinding(env, self.gpa, nm, a_w);
                                }
                            }
                        },
                        else => return error.TypeMismatch,
                    }
                } else return error.ArityMismatch;
            }
        }

        // Final return expression(s): either one multi-output expr (`scan`/`call`) or comma-separated wires.
        const exp0: ?TypeId = if (expected_outs.len > 0) expected_outs[0] else null;
        const first = try self.parseExprMulti(g, env, exp0);
        if (self.peek().kind != .comma) return first;

        var res: std.ArrayList(Wire) = .empty;
        errdefer res.deinit(self.gpa);
        try res.appendSlice(self.gpa, first);
        self.gpa.free(first);
        while (self.peek().kind == .comma) {
            _ = self.advance();
            const exp_k: ?TypeId = if (res.items.len < expected_outs.len) expected_outs[res.items.len] else null;
            const next = try self.parseExprMulti(g, env, exp_k);
            defer self.gpa.free(next);
            try res.appendSlice(self.gpa, next);
        }
        return res.toOwnedSlice(self.gpa);
    }

    fn parseExprMulti(self: *Parser, g: *Graph, env: *const std.ArrayList(Binding), expected_ty: ?TypeId) ParseError![]Wire {
        // Multi-output forms: `scan(...)` or multi-output user `fn(...)` call at top of expr.
        if (self.peek().kind == .kw_scan) {
            _ = self.advance();
            _ = try self.expect(.lparen);
            const fn_tok = try self.expect(.ident);
            _ = try self.expect(.comma);
            const init_w = try self.parseExprSingle(g, env, null);
            _ = try self.expect(.comma);
            const xs_w = try self.parseExprSingle(g, env, null);
            _ = try self.expect(.rparen);

            const step_g = self.mod.getFn(fn_tok.text) orelse return error.UnknownFunction;
            if (step_g.inputs.items.len != 2 or step_g.outputs.items.len != 2) return error.ArityMismatch;
            const xs_ty = self.tp.get(g.wires.items[xs_w]);
            if (xs_ty != .array) return error.TypeMismatch;
            const s_ty = g.wires.items[init_w];
            const y_elem_ty = step_g.wires.items[step_g.outputs.items[1]];
            const ys_ty = try self.tp.array(self.gpa, y_elem_ty, xs_ty.array.len);
            const sg_id = try g.addSubGraph(self.gpa, try step_g.clone(self.gpa));
            const outs = try g.emitMulti(self.gpa, .{ .scan = .{ .step = sg_id, .steps = xs_ty.array.len } }, &.{ init_w, xs_w }, &.{ s_ty, ys_ty });
            return self.gpa.dupe(Wire, outs);
        }
        if (self.peek().kind == .kw_map) {
            return self.parseMap(g, env);
        }
        if (self.peek().kind == .ident and self.peekAt(1).kind == .lparen and self.peekAt(1).line == self.peek().line) {
            const nm = self.peek().text;
            if (std.mem.eql(u8, nm, "load_buf") or std.mem.eql(u8, nm, "load_u8")) {
                const is_byte = std.mem.eql(u8, nm, "load_u8");
                _ = self.advance();
                _ = try self.expect(.lparen);
                const bw = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.comma);
                const iw = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.rparen);
                const bty = try self.tp.cap(self.gpa, .buf);
                const outs = try g.emitMulti(self.gpa, .{ .load_buf = is_byte }, &.{ bw, iw }, &.{ bty, TypePool.BITS });
                return self.gpa.dupe(Wire, outs);
            } else if (std.mem.eql(u8, nm, "open_file")) {
                _ = self.advance();
                _ = try self.expect(.lparen);
                const pw = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.comma);
                const fw = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.rparen);
                const bty = try self.tp.cap(self.gpa, .buf);
                const fty = try self.tp.cap(self.gpa, .file);
                const outs = try g.emitMulti(self.gpa, .open_file, &.{ pw, fw }, &.{ bty, fty });
                return self.gpa.dupe(Wire, outs);
            } else if (std.mem.eql(u8, nm, "read_file") or std.mem.eql(u8, nm, "write_file")) {
                const is_wr = std.mem.eql(u8, nm, "write_file");
                _ = self.advance();
                _ = try self.expect(.lparen);
                const fw = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.comma);
                const bw = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.comma);
                const nw = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.rparen);
                const fty = try self.tp.cap(self.gpa, .file);
                const bty = try self.tp.cap(self.gpa, .buf);
                const outs = try g.emitMulti(self.gpa, if (is_wr) .write_file else .read_file, &.{ fw, bw, nw }, &.{ fty, bty, TypePool.BITS });
                return self.gpa.dupe(Wire, outs);
            } else if (std.mem.eql(u8, nm, "write_stdout")) {
                _ = self.advance();
                _ = try self.expect(.lparen);
                const bw = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.comma);
                const nw = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.rparen);
                const bty = try self.tp.cap(self.gpa, .buf);
                const outs = try g.emitMulti(self.gpa, .write_stdout, &.{ bw, nw }, &.{ bty, TypePool.BITS });
                return self.gpa.dupe(Wire, outs);
            } else if (std.mem.eql(u8, nm, "emit_str")) {
                // Pure syntax sugar: `emit_str(buf, off, "text")` -> chain of `store_u8`s returning `(Buf, off + len)` (0 new IR ops!).
                _ = self.advance();
                _ = try self.expect(.lparen);
                var bw = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.comma);
                const off_w = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.comma);
                const stok = try self.expect(.str_lit);
                _ = try self.expect(.rparen);
                const bty = try self.tp.cap(self.gpa, .buf);
                var k: usize = 0;
                var pos_b: u64 = 0;
                while (k < stok.text.len) {
                    var byte_v: u8 = stok.text[k];
                    if (byte_v == '\\' and k + 1 < stok.text.len) {
                        byte_v = unescapeChar(stok.text[k .. k + 2]) orelse return error.UnexpectedChar;
                        k += 2;
                    } else {
                        k += 1;
                    }
                    const c_off = try g.emit(self.gpa, .{ .const_bits = pos_b }, &.{}, TypePool.BITS);
                    const idx_w = try g.emit(self.gpa, .iadd, &.{ off_w, c_off }, TypePool.BITS);
                    const val_w = try g.emit(self.gpa, .{ .const_bits = byte_v }, &.{}, TypePool.BITS);
                    bw = try g.emit(self.gpa, .{ .store_buf = true }, &.{ bw, idx_w, val_w }, bty);
                    pos_b += 1;
                }
                const c_end = try g.emit(self.gpa, .{ .const_bits = pos_b }, &.{}, TypePool.BITS);
                const end_w = try g.emit(self.gpa, .iadd, &.{ off_w, c_end }, TypePool.BITS);
                return self.gpa.dupe(Wire, &.{ bw, end_w });
            }
            if (self.mod.getFnIndex(self.peek().text)) |callee_idx| {
                if (self.mod.fns.items[callee_idx].out_tys.len > 1) {
                    _ = self.advance();
                    _ = try self.expect(.lparen);
                    var args: std.ArrayList(Wire) = .empty;
                    defer args.deinit(self.gpa);
                    if (self.peek().kind != .rparen) {
                        while (true) {
                            try args.append(self.gpa, try self.parseExprSingle(g, env, null));
                            if (self.peek().kind != .comma) break;
                            _ = self.advance();
                        }
                    }
                    _ = try self.expect(.rparen);
                    return self.emitUserCall(g, callee_idx, args.items);
                }
            }
        }
        const w = try self.parseExprSingle(g, env, expected_ty);
        return self.gpa.dupe(Wire, &.{w});
    }

    fn parseExprSingle(self: *Parser, g: *Graph, env: *const std.ArrayList(Binding), expected_ty: ?TypeId) ParseError!Wire {
        return self.parseCmp(g, env, expected_ty);
    }

    fn parseCmp(self: *Parser, g: *Graph, env: *const std.ArrayList(Binding), expected_ty: ?TypeId) ParseError!Wire {
        const lhs = try self.parseAdd(g, env, expected_ty);
        if (self.peek().kind == .lt or self.peek().kind == .eq_eq) {
            const is_eq = self.advance().kind == .eq_eq;
            const rhs = try self.parseAdd(g, env, null);
            const bt = try self.tp.boolType(self.gpa);
            if (!is_eq and g.wires.items[lhs] == TypePool.REAL and g.wires.items[rhs] == TypePool.REAL) {
                return g.emit(self.gpa, .lt_real, &.{ lhs, rhs }, bt);
            } else if (g.wires.items[lhs] == TypePool.BITS and g.wires.items[rhs] == TypePool.BITS) {
                return g.emit(self.gpa, if (is_eq) .eq_bits else .lt_bits, &.{ lhs, rhs }, bt);
            }
            return error.TypeMismatch;
        }
        return lhs;
    }

    fn parseAdd(self: *Parser, g: *Graph, env: *const std.ArrayList(Binding), expected_ty: ?TypeId) ParseError!Wire {
        var lhs = try self.parseMul(g, env, expected_ty);
        while (self.peek().kind == .plus or self.peek().kind == .minus) {
            const is_sub = self.advance().kind == .minus;
            const rhs = try self.parseMul(g, env, null);
            const lt = g.wires.items[lhs];
            if (lt != g.wires.items[rhs]) return error.TypeMismatch;
            if (lt == TypePool.REAL) {
                if (is_sub) {
                    const m1 = try g.emit(self.gpa, .{ .const_real = -1.0 }, &.{}, TypePool.REAL);
                    const nr = try g.emit(self.gpa, .mul, &.{ m1, rhs }, TypePool.REAL);
                    lhs = try g.emit(self.gpa, .add, &.{ lhs, nr }, TypePool.REAL);
                } else {
                    lhs = try g.emit(self.gpa, .add, &.{ lhs, rhs }, TypePool.REAL);
                }
            } else if (lt == TypePool.BITS) {
                lhs = try g.emit(self.gpa, if (is_sub) .isub else .iadd, &.{ lhs, rhs }, TypePool.BITS);
            } else return error.TypeMismatch;
        }
        return lhs;
    }

    fn parseMul(self: *Parser, g: *Graph, env: *const std.ArrayList(Binding), expected_ty: ?TypeId) ParseError!Wire {
        var lhs = try self.parseUnary(g, env, expected_ty);
        while (self.peek().kind == .star or self.peek().kind == .slash) {
            const is_div = self.advance().kind == .slash;
            const rhs = try self.parseUnary(g, env, null);
            const lt = g.wires.items[lhs];
            if (lt != g.wires.items[rhs]) return error.TypeMismatch;
            if (lt == TypePool.REAL) {
                if (is_div) {
                    const inv = try g.emit(self.gpa, .rcp, &.{rhs}, TypePool.REAL);
                    lhs = try g.emit(self.gpa, .mul, &.{ lhs, inv }, TypePool.REAL);
                } else {
                    lhs = try g.emit(self.gpa, .mul, &.{ lhs, rhs }, TypePool.REAL);
                }
            } else if (lt == TypePool.BITS) {
                lhs = try g.emit(self.gpa, if (is_div) .idiv else .imul, &.{ lhs, rhs }, TypePool.BITS);
            } else return error.TypeMismatch;
        }
        return lhs;
    }

    fn parseUnary(self: *Parser, g: *Graph, env: *const std.ArrayList(Binding), expected_ty: ?TypeId) ParseError!Wire {
        if (self.peek().kind == .minus) {
            _ = self.advance();
            if (self.peek().kind == .float_lit) {
                const tok = self.advance();
                const val = std.fmt.parseFloat(f64, tok.text) catch return error.ExpectedNumber;
                return g.emit(self.gpa, .{ .const_real = -val }, &.{}, TypePool.REAL);
            }
            const x = try self.parseUnary(g, env, null);
            if (g.wires.items[x] != TypePool.REAL) return error.TypeMismatch;
            const m1 = try g.emit(self.gpa, .{ .const_real = -1.0 }, &.{}, TypePool.REAL);
            return g.emit(self.gpa, .mul, &.{ m1, x }, TypePool.REAL);
        }
        return self.parsePostfix(g, env, expected_ty);
    }

    fn parsePostfix(self: *Parser, g: *Graph, env: *const std.ArrayList(Binding), expected_ty: ?TypeId) ParseError!Wire {
        var cur = try self.parsePrimary(g, env, expected_ty);
        while (true) {
            if (self.peek().kind == .dot) {
                _ = self.advance();
                const fld = try self.expect(.ident);
                const hit = self.mod.getStructByTypeAndField(g.wires.items[cur], fld.text) orelse return error.UnknownIdent;
                const n_f = hit.s.fields.len;
                for (0..hit.idx) |_| {
                    const pt = self.tp.get(g.wires.items[cur]).tensor;
                    cur = try g.emit(self.gpa, .snd, &.{cur}, pt.b);
                }
                if (hit.idx + 1 < n_f) {
                    const pt = self.tp.get(g.wires.items[cur]).tensor;
                    cur = try g.emit(self.gpa, .fst, &.{cur}, pt.a);
                }
            } else if (self.peek().kind == .lparen and self.peek().line == self.toks[self.pos - 1].line) {
                const ft = self.tp.get(g.wires.items[cur]);
                if (ft != .lin_fn) return error.TypeMismatch;
                _ = self.advance();
                const arg = try self.parseExprSingle(g, env, ft.lin_fn.dom);
                _ = try self.expect(.rparen);
                cur = try g.emit(self.gpa, .apply, &.{ cur, arg }, ft.lin_fn.cod);
            } else break;
        }
        return cur;
    }

    fn parsePrimary(self: *Parser, g: *Graph, env: *const std.ArrayList(Binding), expected_ty: ?TypeId) ParseError!Wire {
        const t = self.peek();
        switch (t.kind) {
            .float_lit => {
                _ = self.advance();
                const val = std.fmt.parseFloat(f64, t.text) catch return error.ExpectedNumber;
                return g.emit(self.gpa, .{ .const_real = val }, &.{}, TypePool.REAL);
            },
            .int_lit => {
                _ = self.advance();
                const val = std.fmt.parseInt(u64, t.text, 10) catch return error.ExpectedNumber;
                return g.emit(self.gpa, .{ .const_bits = val }, &.{}, TypePool.BITS);
            },
            .char_lit => {
                _ = self.advance();
                const ch = unescapeChar(t.text) orelse return error.UnexpectedChar;
                return g.emit(self.gpa, .{ .const_bits = ch }, &.{}, TypePool.BITS);
            },
            .kw_inl, .kw_inr => {
                const is_left = self.advance().kind == .kw_inl;
                var other_ty: ?TypeId = null;
                if (self.peek().kind == .lbracket) {
                    _ = self.advance();
                    other_ty = try self.parseType();
                    _ = try self.expect(.rbracket);
                }
                _ = try self.expect(.lparen);
                const payload_exp: ?TypeId = if (expected_ty) |et| blk: {
                    const st = self.tp.get(et);
                    break :blk if (st == .sum) (if (is_left) st.sum.a else st.sum.b) else null;
                } else null;
                const val_w = try self.parseExprSingle(g, env, payload_exp);
                _ = try self.expect(.rparen);

                const sum_ty: TypeId = if (other_ty) |ot|
                    if (is_left) try self.tp.sum(self.gpa, g.wires.items[val_w], ot) else try self.tp.sum(self.gpa, ot, g.wires.items[val_w])
                else if (expected_ty) |et| blk: {
                    const st = self.tp.get(et);
                    if (st != .sum) return error.TypeMismatch;
                    break :blk et;
                } else return error.AmbiguousSumType;

                const st = self.tp.get(sum_ty).sum;
                if (g.wires.items[val_w] != (if (is_left) st.a else st.b)) return error.TypeMismatch;
                return g.emit(self.gpa, if (is_left) .{ .inl = st.b } else .{ .inr = st.a }, &.{val_w}, sum_ty);
            },
            .kw_loop => {
                _ = self.advance();
                _ = try self.expect(.lparen);
                const fn_tok = try self.expect(.ident);
                _ = try self.expect(.comma);
                const init_w = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.rparen);

                const step_g = self.mod.getFn(fn_tok.text) orelse return error.UnknownFunction;
                if (step_g.inputs.items.len != 1 or step_g.outputs.items.len != 1) return error.ArityMismatch;
                const step_out = self.tp.get(step_g.wires.items[step_g.outputs.items[0]]);
                if (step_out != .sum) return error.TypeMismatch;
                const sg_id = try g.addSubGraph(self.gpa, try step_g.clone(self.gpa));
                return g.emit(self.gpa, .{ .loop_sum = .{ .step = sg_id } }, &.{init_w}, step_out.sum.a);
            },
            .kw_match => return self.parseMatch(g, env, expected_ty),
            .kw_map => {
                const ws = try self.parseMap(g, env);
                defer self.gpa.free(ws);
                if (ws.len != 1) return error.ArityMismatch;
                return ws[0];
            },
            .kw_sum => {
                _ = self.advance();
                _ = try self.expect(.lparen);
                const xw = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.rparen);
                const xt = self.tp.get(g.wires.items[xw]);
                if (xt != .array or xt.array.elem != TypePool.REAL) return error.TypeMismatch;
                return g.emit(self.gpa, .{ .reduce = .{ .kind = .add, .len = xt.array.len } }, &.{xw}, TypePool.REAL);
            },
            .kw_broadcast => {
                _ = self.advance();
                _ = try self.expect(.lparen);
                const ntok = try self.expect(.int_lit);
                const len = std.fmt.parseInt(u32, ntok.text, 10) catch return error.ExpectedNumber;
                _ = try self.expect(.comma);
                const vw = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.rparen);
                const arr_ty = try self.tp.array(self.gpa, g.wires.items[vw], len);
                return g.emit(self.gpa, .{ .broadcast = len }, &.{vw}, arr_ty);
            },
            .kw_box => {
                _ = self.advance();
                _ = try self.expect(.lparen);
                const inner_exp: ?TypeId = if (expected_ty) |et| blk: {
                    const bt = self.tp.get(et);
                    break :blk if (bt == .bang) bt.bang else null;
                } else null;
                const vw = try self.parseExprSingle(g, env, inner_exp);
                _ = try self.expect(.rparen);
                const bty = try self.tp.bang(self.gpa, g.wires.items[vw]);
                return g.emit(self.gpa, .box, &.{vw}, bty);
            },
            .kw_unbox => {
                _ = self.advance();
                _ = try self.expect(.lparen);
                const vw = try self.parseExprSingle(g, env, null);
                _ = try self.expect(.rparen);
                const bt = self.tp.get(g.wires.items[vw]);
                if (bt != .bang) return error.TypeMismatch;
                return g.emit(self.gpa, .unbox, &.{vw}, bt.bang);
            },
            .kw_fn => return self.parseLambda(g, env, expected_ty),
            .lbracket => {
                _ = self.advance();
                var elems: std.ArrayList(Wire) = .empty;
                defer elems.deinit(self.gpa);
                if (self.peek().kind != .rbracket) {
                    while (true) {
                        try elems.append(self.gpa, try self.parseExprSingle(g, env, null));
                        if (self.peek().kind != .comma) break;
                        _ = self.advance();
                    }
                }
                _ = try self.expect(.rbracket);
                if (elems.items.len == 0) return error.ArityMismatch;
                const elem_ty = g.wires.items[elems.items[0]];
                const arr_ty = try self.tp.array(self.gpa, elem_ty, @intCast(elems.items.len));
                return g.emit(self.gpa, .{ .pack_array = @intCast(elems.items.len) }, elems.items, arr_ty);
            },
            .lparen => {
                _ = self.advance();
                if (self.peek().kind == .rparen) {
                    _ = self.advance();
                    return g.emit(self.gpa, .const_unit, &.{}, TypePool.UNIT);
                }
                var elems: std.ArrayList(Wire) = .empty;
                defer elems.deinit(self.gpa);
                try elems.append(self.gpa, try self.parseExprSingle(g, env, null));
                while (self.peek().kind == .comma) {
                    _ = self.advance();
                    try elems.append(self.gpa, try self.parseExprSingle(g, env, null));
                }
                _ = try self.expect(.rparen);
                if (elems.items.len == 1) return elems.items[0];
                var acc = elems.items[elems.items.len - 1];
                var k = elems.items.len - 1;
                while (k > 0) {
                    k -= 1;
                    const pt = try self.tp.tensor(self.gpa, g.wires.items[elems.items[k]], g.wires.items[acc]);
                    acc = try g.emit(self.gpa, .pair, &.{ elems.items[k], acc }, pt);
                }
                return acc;
            },
            .ident => {
                const tok = self.advance();
                // Named struct construction: `Name { field: expr, ... }` -> right-nested tensor `pair`s!
                if (self.peek().kind == .lbrace) {
                    if (self.mod.getStruct(tok.text)) |sd| {
                        _ = self.advance();
                        const vals = try self.gpa.alloc(?Wire, sd.fields.len);
                        defer self.gpa.free(vals);
                        @memset(vals, null);
                        while (self.peek().kind != .rbrace) {
                            const fnm = try self.expect(.ident);
                            _ = try self.expect(.colon);
                            var fidx: ?usize = null;
                            for (sd.fields, 0..) |fl, idx| if (std.mem.eql(u8, fl.name, fnm.text)) {
                                fidx = idx;
                                break;
                            };
                            const fi = fidx orelse return error.UnknownIdent;
                            vals[fi] = try self.parseExprSingle(g, env, sd.fields[fi].ty);
                            if (self.peek().kind == .comma) _ = self.advance();
                        }
                        _ = try self.expect(.rbrace);
                        for (vals) |v| if (v == null) return error.ArityMismatch;
                        var acc = vals[sd.fields.len - 1].?;
                        var k = sd.fields.len - 1;
                        while (k > 0) {
                            k -= 1;
                            const pt = try self.tp.tensor(self.gpa, g.wires.items[vals[k].?], g.wires.items[acc]);
                            acc = try g.emit(self.gpa, .pair, &.{ vals[k].?, acc }, pt);
                        }
                        return acc;
                    }
                }
                // Tagged enum construction: `EnumName::Variant(payload)` -> right-nested coproduct `inl`/`inr`!
                if (self.peek().kind == .colon_colon) {
                    const ed = self.mod.getEnum(tok.text) orelse return error.ExpectedType;
                    _ = self.advance();
                    const vtok = try self.expect(.ident);
                    var vidx: ?usize = null;
                    for (ed.variants, 0..) |v, idx| if (std.mem.eql(u8, v.name, vtok.text)) {
                        vidx = idx;
                        break;
                    };
                    const vi = vidx orelse return error.UnknownIdent;
                    const pay_w = if (self.peek().kind == .lparen) blk: {
                        _ = self.advance();
                        if (self.peek().kind == .rparen) {
                            _ = self.advance();
                            break :blk try g.emit(self.gpa, .const_unit, &.{}, TypePool.UNIT);
                        }
                        const pw = try self.parseExprSingle(g, env, ed.variants[vi].ty);
                        _ = try self.expect(.rparen);
                        break :blk pw;
                    } else try g.emit(self.gpa, .const_unit, &.{}, TypePool.UNIT);
                    if (g.wires.items[pay_w] != ed.variants[vi].ty) return error.TypeMismatch;
                    var acc = pay_w;
                    if (vi + 1 < ed.variants.len) {
                        acc = try g.emit(self.gpa, .{ .inl = ed.tail_tys[vi + 1] }, &.{acc}, ed.tail_tys[vi]);
                    }
                    var k = vi;
                    while (k > 0) {
                        k -= 1;
                        acc = try g.emit(self.gpa, .{ .inr = ed.variants[k].ty }, &.{acc}, ed.tail_tys[k]);
                    }
                    return acc;
                }
                if (self.peek().kind == .lparen and self.peek().line == tok.line) {
                    if (std.mem.eql(u8, tok.text, "write_str")) {
                        // Pure syntax sugar: `write_str(buf, off, "hello\n")` -> chain of `store_u8`s (0 new IR ops!).
                        _ = self.advance();
                        var bw = try self.parseExprSingle(g, env, null);
                        _ = try self.expect(.comma);
                        const off_w = try self.parseExprSingle(g, env, null);
                        _ = try self.expect(.comma);
                        const stok = try self.expect(.str_lit);
                        _ = try self.expect(.rparen);
                        const bty = try self.tp.cap(self.gpa, .buf);
                        var k: usize = 0;
                        var pos_b: u64 = 0;
                        while (k < stok.text.len) {
                            var byte_v: u8 = stok.text[k];
                            if (byte_v == '\\' and k + 1 < stok.text.len) {
                                byte_v = unescapeChar(stok.text[k .. k + 2]) orelse return error.UnexpectedChar;
                                k += 2;
                            } else {
                                k += 1;
                            }
                            const c_off = try g.emit(self.gpa, .{ .const_bits = pos_b }, &.{}, TypePool.BITS);
                            const idx_w = try g.emit(self.gpa, .iadd, &.{ off_w, c_off }, TypePool.BITS);
                            const val_w = try g.emit(self.gpa, .{ .const_bits = byte_v }, &.{}, TypePool.BITS);
                            bw = try g.emit(self.gpa, .{ .store_buf = true }, &.{ bw, idx_w, val_w }, bty);
                            pos_b += 1;
                        }
                        return bw;
                    }
                    if (std.mem.eql(u8, tok.text, "reshape")) {
                        _ = self.advance();
                        const target_ty = try self.parseType();
                        _ = try self.expect(.comma);
                        const xw = try self.parseExprSingle(g, env, null);
                        _ = try self.expect(.rparen);
                        const dims: [2]u32 = switch (self.tp.get(target_ty)) {
                            .array => |a| switch (self.tp.get(a.elem)) {
                                .array => |b| .{ a.len, b.len },
                                else => .{ a.len, 1 },
                            },
                            else => .{ 1, 1 },
                        };
                        return g.emit(self.gpa, .{ .reshape = .{ .outer = dims[0], .inner = dims[1] } }, &.{xw}, target_ty);
                    }
                    // If `tok` is a local wire of linear-function type `A -o B`, fall through to `parsePostfix`!
                    if (lookupBinding(env, tok.text)) |bw| {
                        if (self.tp.get(g.wires.items[bw]) == .lin_fn) return bw;
                    }
                    return self.parseCall(g, env, tok.text);
                }
                return lookupBinding(env, tok.text) orelse error.UnknownIdent;
            },
            else => return error.UnexpectedToken,
        }
    }

    fn parseLambda(self: *Parser, g: *Graph, env: *const std.ArrayList(Binding), expected_ty: ?TypeId) ParseError!Wire {
        _ = try self.expect(.kw_fn);
        _ = try self.expect(.lparen);
        const param_name = (try self.expect(.ident)).text;
        _ = try self.expect(.colon);
        const param_ty = try self.parseType();
        _ = try self.expect(.rparen);
        _ = try self.expect(.lin_arrow);

        // Pre-scan lambda body tokens to capture ONLY referenced outer bindings (linear-safe!).
        var cap_binds: std.ArrayList(Binding) = .empty;
        defer cap_binds.deinit(self.gpa);
        {
            var k: usize = self.pos;
            if (self.toks[k].kind == .lbrace) {
                var depth: usize = 1;
                k += 1;
                while (k < self.toks.len and depth > 0) : (k += 1) {
                    switch (self.toks[k].kind) {
                        .lbrace => depth += 1,
                        .rbrace => depth -= 1,
                        .ident => {
                            const is_call = k + 1 < self.toks.len and self.toks[k + 1].kind == .lparen and self.toks[k + 1].line == self.toks[k].line;
                            if (!std.mem.eql(u8, self.toks[k].text, param_name) and (!is_call or lookupBinding(env, self.toks[k].text) != null)) {
                                if (lookupBinding(env, self.toks[k].text)) |ow| {
                                    if (lookupBinding(&cap_binds, self.toks[k].text) == null) {
                                        try cap_binds.append(self.gpa, .{ .name = self.toks[k].text, .wire = ow });
                                    }
                                }
                            }
                        },
                        else => {},
                    }
                }
            } else {
                var pdepth: usize = 0;
                const start_line = self.toks[k].line;
                while (k < self.toks.len) : (k += 1) {
                    const tk = self.toks[k];
                    if (pdepth == 0 and (tk.kind == .eof or tk.kind == .rparen or tk.kind == .rbrace or tk.kind == .comma or tk.line != start_line)) break;
                    if (tk.kind == .lparen or tk.kind == .lbracket or tk.kind == .lbrace) pdepth += 1;
                    if (tk.kind == .rparen or tk.kind == .rbracket or tk.kind == .rbrace) {
                        if (pdepth == 0) break;
                        pdepth -= 1;
                    }
                    if (tk.kind == .ident and !std.mem.eql(u8, tk.text, param_name)) {
                        if (lookupBinding(env, tk.text)) |ow| {
                            if (lookupBinding(&cap_binds, tk.text) == null) {
                                try cap_binds.append(self.gpa, .{ .name = tk.text, .wire = ow });
                            }
                        }
                    }
                }
            }
        }

        var lg = Graph{};
        errdefer lg.deinit(self.gpa);
        var lam_env: std.ArrayList(Binding) = .empty;
        defer lam_env.deinit(self.gpa);
        const pw = try lg.addInput(self.gpa, param_ty);
        if (!std.mem.eql(u8, param_name, "_")) try addBinding(&lam_env, self.gpa, param_name, pw);
        for (cap_binds.items) |cb| {
            const cw = try lg.addInput(self.gpa, g.wires.items[cb.wire]);
            try addBinding(&lam_env, self.gpa, cb.name, cw);
        }

        const body_exp: ?TypeId = if (expected_ty) |et| blk: {
            const ft = self.tp.get(et);
            break :blk if (ft == .lin_fn) ft.lin_fn.cod else null;
        } else null;

        const out_w = if (self.peek().kind == .lbrace) blk: {
            _ = self.advance();
            const exp_buf = [1]TypeId{body_exp orelse TypePool.UNIT};
            const exp_sl: []const TypeId = if (body_exp != null) &exp_buf else &.{};
            const ws = try self.parseBlock(&lg, &lam_env, exp_sl);
            defer self.gpa.free(ws);
            _ = try self.expect(.rbrace);
            if (ws.len != 1) return error.ArityMismatch;
            break :blk ws[0];
        } else try self.parseExprSingle(&lg, &lam_env, body_exp);
        try lg.addOutput(self.gpa, out_w);

        const fn_ty = try self.tp.linFn(self.gpa, param_ty, lg.wires.items[out_w]);
        const sg_id = try g.addSubGraph(self.gpa, lg);
        var env_ws: std.ArrayList(Wire) = .empty;
        defer env_ws.deinit(self.gpa);
        for (cap_binds.items) |cb| try env_ws.append(self.gpa, cb.wire);
        return g.emit(self.gpa, .{ .curry = .{ .body = sg_id } }, env_ws.items, fn_ty);
    }

    fn parseMap(self: *Parser, g: *Graph, env: *const std.ArrayList(Binding)) ParseError![]Wire {
        _ = try self.expect(.kw_map);
        _ = try self.expect(.lparen);
        const fn_tok = try self.expect(.ident);
        var args: std.ArrayList(Wire) = .empty;
        defer args.deinit(self.gpa);
        while (self.peek().kind == .comma) {
            _ = self.advance();
            try args.append(self.gpa, try self.parseExprSingle(g, env, null));
        }
        _ = try self.expect(.rparen);
        const body_g = self.mod.getFn(fn_tok.text) orelse return error.UnknownFunction;
        if (args.items.len == 0 or args.items.len != body_g.inputs.items.len) return error.ArityMismatch;
        const a0_ty = self.tp.get(g.wires.items[args.items[0]]);
        if (a0_ty != .array) return error.TypeMismatch;
        const len = a0_ty.array.len;
        var out_tys: std.ArrayList(TypeId) = .empty;
        defer out_tys.deinit(self.gpa);
        for (body_g.outputs.items) |ow| try out_tys.append(self.gpa, try self.tp.array(self.gpa, body_g.wires.items[ow], len));
        const bg_id = try g.addSubGraph(self.gpa, try body_g.clone(self.gpa));
        const outs = try g.emitMulti(self.gpa, .{ .map = .{ .body = bg_id, .len = len } }, args.items, out_tys.items);
        return self.gpa.dupe(Wire, outs);
    }

    fn parseMatch(self: *Parser, g: *Graph, env: *const std.ArrayList(Binding), expected_ty: ?TypeId) ParseError!Wire {
        _ = try self.expect(.kw_match);
        const cond_w = try self.parseExprSingle(g, env, null);
        const sum_t = self.tp.get(g.wires.items[cond_w]);
        if (sum_t != .sum) return error.TypeMismatch;

        _ = try self.expect(.lbrace);
        // Pre-scan the match body tokens to capture ONLY referenced outer env bindings (linear-safe!).
        var cap_binds: std.ArrayList(Binding) = .empty;
        defer cap_binds.deinit(self.gpa);
        {
            var depth: usize = 1;
            var k: usize = self.pos;
            while (k < self.toks.len and depth > 0) : (k += 1) {
                switch (self.toks[k].kind) {
                    .lbrace => depth += 1,
                    .rbrace => depth -= 1,
                    .ident => {
                        const is_arm_pat = (k >= 2 and k + 2 < self.toks.len and
                            self.toks[k - 1].kind == .lparen and self.toks[k + 1].kind == .rparen and self.toks[k + 2].kind == .fat_arrow and
                            (self.toks[k - 2].kind == .kw_left or self.toks[k - 2].kind == .kw_right or
                                (k >= 3 and self.toks[k - 2].kind == .ident and (self.toks[k - 3].kind == .lbrace or self.toks[k - 3].kind == .comma))));
                        const is_call = k + 1 < self.toks.len and
                            ((self.toks[k + 1].kind == .lparen and self.toks[k + 1].line == self.toks[k].line) or
                                self.toks[k + 1].kind == .colon_colon or
                                (self.toks[k + 1].kind == .lbrace and self.mod.getStruct(self.toks[k].text) != null));
                        const is_field = k >= 1 and self.toks[k - 1].kind == .dot;
                        if (!is_arm_pat and !is_call and !is_field) {
                            if (lookupBinding(env, self.toks[k].text)) |ow| {
                                if (lookupBinding(&cap_binds, self.toks[k].text) == null) {
                                    try cap_binds.append(self.gpa, .{ .name = self.toks[k].text, .wire = ow });
                                }
                            }
                        }
                    },
                    else => {},
                }
            }
        }

        // Named Enum match: `match e { V0(x) => ..., V1(y) => ..., ... }` -> right-nested `.branch`!
        if (self.peek().kind == .ident) {
            const ed = self.mod.getEnumByType(g.wires.items[cond_w]) orelse return error.TypeMismatch;
            const n_v = ed.variants.len;
            const arm_gs = try self.gpa.alloc(?Graph, n_v);
            defer {
                for (arm_gs) |*ag| if (ag.*) |*g_item| g_item.deinit(self.gpa);
                self.gpa.free(arm_gs);
            }
            @memset(arm_gs, null);
            var out_ty: ?TypeId = expected_ty;

            while (self.peek().kind != .rbrace) {
                const vtok = try self.expect(.ident);
                var vidx: ?usize = null;
                for (ed.variants, 0..) |v, idx| if (std.mem.eql(u8, v.name, vtok.text)) {
                    vidx = idx;
                    break;
                };
                const vi = vidx orelse return error.UnknownIdent;
                var pat_name: []const u8 = "_";
                if (self.peek().kind == .lparen) {
                    _ = self.advance();
                    if (self.peek().kind != .rparen) pat_name = (try self.expect(.ident)).text;
                    _ = try self.expect(.rparen);
                }
                _ = try self.expect(.fat_arrow);
                var ag = Graph{};
                errdefer ag.deinit(self.gpa);
                const ow = try self.parseBranchArm(&ag, ed.variants[vi].ty, pat_name, g, cap_binds.items, out_ty);
                if (out_ty) |ot| {
                    if (ag.wires.items[ow] != ot) return error.TypeMismatch;
                } else out_ty = ag.wires.items[ow];
                arm_gs[vi] = ag;
                if (self.peek().kind == .comma) _ = self.advance();
            }
            _ = try self.expect(.rbrace);
            for (arm_gs) |ag| if (ag == null) return error.ArityMismatch;

            // Fold variants from right to left into right-nested binary `.branch` nodes!
            var right_g = arm_gs[n_v - 1].?;
            arm_gs[n_v - 1] = null;
            var k = n_v - 2;
            while (k > 0) : (k -= 1) {
                var wrap = Graph{};
                errdefer wrap.deinit(self.gpa);
                const w_cond = try wrap.addInput(self.gpa, ed.tail_tys[k]);
                var w_ins: std.ArrayList(Wire) = .empty;
                defer w_ins.deinit(self.gpa);
                try w_ins.append(self.gpa, w_cond);
                for (cap_binds.items) |cb| try w_ins.append(self.gpa, try wrap.addInput(self.gpa, g.wires.items[cb.wire]));
                const lid = try wrap.addSubGraph(self.gpa, arm_gs[k].?);
                arm_gs[k] = null;
                const rid = try wrap.addSubGraph(self.gpa, right_g);
                const w_out = try wrap.emit(self.gpa, .{ .branch = .{ .left = lid, .right = rid } }, w_ins.items, out_ty.?);
                try wrap.addOutput(self.gpa, w_out);
                right_g = wrap;
            }
            const l_id = try g.addSubGraph(self.gpa, arm_gs[0].?);
            arm_gs[0] = null;
            const r_id = try g.addSubGraph(self.gpa, right_g);
            var br_ins: std.ArrayList(Wire) = .empty;
            defer br_ins.deinit(self.gpa);
            try br_ins.append(self.gpa, cond_w);
            for (cap_binds.items) |cb| try br_ins.append(self.gpa, cb.wire);
            return g.emit(self.gpa, .{ .branch = .{ .left = l_id, .right = r_id } }, br_ins.items, out_ty.?);
        }

        // Parse `left(x) => expr` and `right(y) => expr`
        var lg = Graph{};
        errdefer lg.deinit(self.gpa);
        var rg = Graph{};
        errdefer rg.deinit(self.gpa);

        _ = try self.expect(.kw_left);
        _ = try self.expect(.lparen);
        const l_name = (try self.expect(.ident)).text;
        _ = try self.expect(.rparen);
        _ = try self.expect(.fat_arrow);
        const l_out = try self.parseBranchArm(&lg, sum_t.sum.a, l_name, g, cap_binds.items, expected_ty);
        _ = try self.expect(.comma);

        _ = try self.expect(.kw_right);
        _ = try self.expect(.lparen);
        const r_name = (try self.expect(.ident)).text;
        _ = try self.expect(.rparen);
        _ = try self.expect(.fat_arrow);
        const r_out = try self.parseBranchArm(&rg, sum_t.sum.b, r_name, g, cap_binds.items, expected_ty orelse lg.wires.items[l_out]);
        _ = try self.expect(.rbrace);

        const out_ty = lg.wires.items[l_out];
        if (rg.wires.items[r_out] != out_ty) return error.TypeMismatch;

        const l_id = try g.addSubGraph(self.gpa, lg);
        const r_id = try g.addSubGraph(self.gpa, rg);
        var br_ins: std.ArrayList(Wire) = .empty;
        defer br_ins.deinit(self.gpa);
        try br_ins.append(self.gpa, cond_w);
        for (cap_binds.items) |cb| try br_ins.append(self.gpa, cb.wire);
        return g.emit(self.gpa, .{ .branch = .{ .left = l_id, .right = r_id } }, br_ins.items, out_ty);
    }

    fn parseBranchArm(
        self: *Parser,
        arm_g: *Graph,
        payload_ty: TypeId,
        payload_name: []const u8,
        outer_g: *const Graph,
        cap_binds: []const Binding,
        expected_ty: ?TypeId,
    ) ParseError!Wire {
        var arm_env: std.ArrayList(Binding) = .empty;
        defer arm_env.deinit(self.gpa);
        const pw = try arm_g.addInput(self.gpa, payload_ty);
        if (!std.mem.eql(u8, payload_name, "_")) try addBinding(&arm_env, self.gpa, payload_name, pw);
        for (cap_binds) |cb| {
            const cw = try arm_g.addInput(self.gpa, outer_g.wires.items[cb.wire]);
            if (!std.mem.eql(u8, cb.name, payload_name)) try addBinding(&arm_env, self.gpa, cb.name, cw);
        }
        const ow = if (self.peek().kind == .lbrace) blk: {
            _ = self.advance();
            const exp_buf = [1]TypeId{expected_ty orelse TypePool.UNIT};
            const exp_slice: []const TypeId = if (expected_ty != null) &exp_buf else &.{};
            const ws = try self.parseBlock(arm_g, &arm_env, exp_slice);
            defer self.gpa.free(ws);
            _ = try self.expect(.rbrace);
            if (ws.len != 1) return error.ArityMismatch;
            break :blk ws[0];
        } else try self.parseExprSingle(arm_g, &arm_env, expected_ty);
        try arm_g.addOutput(self.gpa, ow);
        return ow;
    }

    fn parseCall(self: *Parser, g: *Graph, env: *const std.ArrayList(Binding), name: []const u8) ParseError!Wire {
        _ = try self.expect(.lparen);
        var args: std.ArrayList(Wire) = .empty;
        defer args.deinit(self.gpa);
        if (self.peek().kind != .rparen) {
            while (true) {
                try args.append(self.gpa, try self.parseExprSingle(g, env, null));
                if (self.peek().kind != .comma) break;
                _ = self.advance();
            }
        }
        _ = try self.expect(.rparen);
        const a = args.items;

        if (std.mem.eql(u8, name, "rcp")) {
            if (a.len != 1) return error.ArityMismatch;
            return g.emit(self.gpa, .rcp, a, TypePool.REAL);
        } else if (std.mem.eql(u8, name, "rsqrt")) {
            if (a.len != 1) return error.ArityMismatch;
            return g.emit(self.gpa, .rsqrt, a, TypePool.REAL);
        } else if (std.mem.eql(u8, name, "exp2")) {
            if (a.len != 1) return error.ArityMismatch;
            return g.emit(self.gpa, .exp2, a, TypePool.REAL);
        } else if (std.mem.eql(u8, name, "log2")) {
            if (a.len != 1) return error.ArityMismatch;
            return g.emit(self.gpa, .log2, a, TypePool.REAL);
        } else if (std.mem.eql(u8, name, "nand")) {
            if (a.len != 2) return error.ArityMismatch;
            return g.emit(self.gpa, .nand, a, TypePool.BITS);
        } else if (std.mem.eql(u8, name, "shl")) {
            if (a.len != 2) return error.ArityMismatch;
            return g.emit(self.gpa, .shl, a, TypePool.BITS);
        } else if (std.mem.eql(u8, name, "shr")) {
            if (a.len != 2) return error.ArityMismatch;
            return g.emit(self.gpa, .shr, a, TypePool.BITS);
        } else if (std.mem.eql(u8, name, "cast_real")) {
            if (a.len != 1) return error.ArityMismatch;
            return g.emit(self.gpa, .cast_bits_to_real, a, TypePool.REAL);
        } else if (std.mem.eql(u8, name, "cast_bits")) {
            if (a.len != 1) return error.ArityMismatch;
            return g.emit(self.gpa, .cast_real_to_bits, a, TypePool.BITS);
        } else if (std.mem.eql(u8, name, "fst")) {
            if (a.len != 1) return error.ArityMismatch;
            const pt = self.tp.get(g.wires.items[a[0]]);
            if (pt != .tensor) return error.TypeMismatch;
            return g.emit(self.gpa, .fst, a, pt.tensor.a);
        } else if (std.mem.eql(u8, name, "snd")) {
            if (a.len != 1) return error.ArityMismatch;
            const pt = self.tp.get(g.wires.items[a[0]]);
            if (pt != .tensor) return error.TypeMismatch;
            return g.emit(self.gpa, .snd, a, pt.tensor.b);
        } else if (std.mem.eql(u8, name, "max")) {
            if (a.len != 1) return error.ArityMismatch;
            const xt = self.tp.get(g.wires.items[a[0]]);
            if (xt != .array or xt.array.elem != TypePool.REAL) return error.TypeMismatch;
            return g.emit(self.gpa, .{ .reduce = .{ .kind = .max, .len = xt.array.len } }, a, TypePool.REAL);
        } else if (std.mem.eql(u8, name, "index")) {
            if (a.len != 2) return error.ArityMismatch;
            const at = self.tp.get(g.wires.items[a[0]]);
            if (at != .array) return error.TypeMismatch;
            return g.emit(self.gpa, .index, a, at.array.elem);
        } else if (std.mem.eql(u8, name, "scatter_add")) {
            if (a.len != 3) return error.ArityMismatch;
            return g.emit(self.gpa, .scatter_add, a, g.wires.items[a[0]]);
        } else if (std.mem.eql(u8, name, "set")) {
            if (a.len != 3) return error.ArityMismatch;
            return g.emit(self.gpa, .set, a, g.wires.items[a[0]]);
        } else if (std.mem.eql(u8, name, "alloc_buf")) {
            if (a.len != 1) return error.ArityMismatch;
            return g.emit(self.gpa, .alloc_buf, a, try self.tp.cap(self.gpa, .buf));
        } else if (std.mem.eql(u8, name, "store_buf") or std.mem.eql(u8, name, "store_u8")) {
            if (a.len != 3) return error.ArityMismatch;
            return g.emit(self.gpa, .{ .store_buf = std.mem.eql(u8, name, "store_u8") }, a, try self.tp.cap(self.gpa, .buf));
        } else if (std.mem.eql(u8, name, "free_buf")) {
            if (a.len != 1) return error.ArityMismatch;
            return g.emit(self.gpa, .free_buf, a, TypePool.UNIT);
        } else if (std.mem.eql(u8, name, "close_file")) {
            if (a.len != 1) return error.ArityMismatch;
            return g.emit(self.gpa, .close_file, a, TypePool.UNIT);
        } else if (std.mem.eql(u8, name, "tril") or std.mem.eql(u8, name, "tril_strict")) {
            if (a.len != 1) return error.ArityMismatch;
            const ot = self.tp.get(g.wires.items[a[0]]);
            if (ot != .array) return error.TypeMismatch;
            const it = self.tp.get(ot.array.elem);
            if (it != .array or it.array.elem != TypePool.REAL or it.array.len != ot.array.len) return error.TypeMismatch;
            return g.emit(self.gpa, .{ .tril = .{ .n = ot.array.len, .include_diag = std.mem.eql(u8, name, "tril") } }, a, g.wires.items[a[0]]);
        } else if (std.mem.eql(u8, name, "tri_solve")) {
            if (a.len != 2) return error.ArityMismatch;
            const lt = self.tp.get(g.wires.items[a[0]]);
            const rt = self.tp.get(g.wires.items[a[1]]);
            if (lt != .array or rt != .array or lt.array.len != rt.array.len) return error.TypeMismatch;
            const lin = self.tp.get(lt.array.elem);
            const rin = self.tp.get(rt.array.elem);
            if (lin != .array or lin.array.len != lt.array.len or lin.array.elem != TypePool.REAL) return error.TypeMismatch;
            if (rin != .array or rin.array.elem != TypePool.REAL) return error.TypeMismatch;
            return g.emit(self.gpa, .{ .tri_solve = .{ .n = lt.array.len, .cols = rin.array.len, .upper = false } }, a, g.wires.items[a[1]]);
        } else if (std.mem.eql(u8, name, "transpose")) {
            if (a.len != 1) return error.ArityMismatch;
            const ot = self.tp.get(g.wires.items[a[0]]);
            if (ot != .array) return error.TypeMismatch;
            const it = self.tp.get(ot.array.elem);
            if (it != .array or it.array.elem != TypePool.REAL) return error.TypeMismatch;
            const out_row = try self.tp.array(self.gpa, TypePool.REAL, ot.array.len);
            const out_ty = try self.tp.array(self.gpa, out_row, it.array.len);
            return g.emit(self.gpa, .{ .transpose = .{ .rows = ot.array.len, .cols = it.array.len } }, a, out_ty);
        } else if (std.mem.eql(u8, name, "matmul")) {
            if (a.len != 2) return error.ArityMismatch;
            const at = self.tp.get(g.wires.items[a[0]]);
            const bt = self.tp.get(g.wires.items[a[1]]);
            if (at != .array or bt != .array) return error.TypeMismatch;
            const ain = self.tp.get(at.array.elem);
            const bin = self.tp.get(bt.array.elem);
            if (ain != .array or ain.array.elem != TypePool.REAL or bin != .array or bin.array.elem != TypePool.REAL) return error.TypeMismatch;
            if (ain.array.len != bt.array.len) return error.TypeMismatch;
            const m = at.array.len;
            const k = ain.array.len;
            const n = bin.array.len;
            const out_row = try self.tp.array(self.gpa, TypePool.REAL, n);
            const out_ty = try self.tp.array(self.gpa, out_row, m);
            return g.emit(self.gpa, .{ .matmul = .{ .m = m, .n = n, .k = k, .trans_a = false, .trans_b = false } }, a, out_ty);
        } else if (self.mod.getFnIndex(name)) |callee_idx| {
            if (self.mod.fns.items[callee_idx].out_tys.len != 1) return error.ArityMismatch;
            const outs = try self.emitUserCall(g, callee_idx, a);
            defer self.gpa.free(outs);
            return outs[0];
        }
        return error.UnknownFunction;
    }
};

fn unescapeChar(s: []const u8) ?u8 {
    if (s.len == 1) return s[0];
    if (s.len == 2 and s[0] == '\\') {
        return switch (s[1]) {
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            '0' => 0,
            '\\' => '\\',
            '"' => '"',
            '\'' => '\'',
            else => null,
        };
    }
    return null;
}

fn addBinding(env: *std.ArrayList(Binding), gpa: std.mem.Allocator, name: []const u8, w: Wire) ParseError!void {
    if (lookupBinding(env, name) != null) return error.DuplicateBinding;
    try env.append(gpa, .{ .name = name, .wire = w });
}

fn lookupBinding(env: *const std.ArrayList(Binding), name: []const u8) ?Wire {
    for (env.items) |b| {
        if (std.mem.eql(u8, b.name, name)) return b.wire;
    }
    return null;
}

/// Parses a complete `.sph` Sapphire source file into a `Module` of categorical `Graph`s.
pub fn parseModule(gpa: std.mem.Allocator, tp: *TypePool, src: []const u8) ParseError!Module {
    return parseModuleDiag(gpa, tp, src, null);
}

fn isGraphSmooth(tp: *const TypePool, g: *const Graph) bool {
    for (g.wires.items) |ty| {
        if (!tp.isAdditive(ty) and ty != TypePool.BITS) return false;
    }
    for (g.outputs.items) |ow| {
        if (!tp.isAdditive(g.wires.items[ow])) return false;
    }
    for (g.nodes.items) |n| {
        switch (n.op) {
            .const_unit, .const_real, .add, .mul, .rcp, .rsqrt, .exp2, .log2, .pair, .unpack, .fst, .snd, .pack_array, .unpack_array, .reshape, .index, .scatter_add, .reduce, .max_grad, .broadcast, .transpose, .matmul, .tril, .tri_solve => {},
            .scan => |sc| if (!isGraphSmooth(tp, &g.sub_graphs.items[sc.step])) return false,
            .map => |m| if (!isGraphSmooth(tp, &g.sub_graphs.items[m.body])) return false,
            else => return false,
        }
    }
    return true;
}

fn graphHasCall(g: *const Graph) bool {
    for (g.nodes.items) |n| if (n.op == .call) return true;
    for (g.sub_graphs.items) |*sg| if (graphHasCall(sg)) return true;
    return false;
}

fn fillParseDiag(p: *const Parser, diag: ?*Diagnostic, err: anyerror) void {
    if (diag) |d| {
        const tk = if (p.pos > 0 and (err == error.UnknownIdent or err == error.UnknownFunction or err == error.DuplicateBinding))
            p.toks[p.pos - 1]
        else
            p.peek();
        d.* = .{
            .line = tk.line,
            .col = tk.col,
            .msg = switch (err) {
                error.UnexpectedToken => "unexpected token",
                error.ExpectedIdent => "expected identifier",
                error.ExpectedType => "expected type",
                error.ExpectedNumber => "expected number literal",
                error.DuplicateBinding => "duplicate wire binding (single-assignment SSA)",
                error.UnknownIdent => "unknown wire identifier",
                error.UnknownFunction => "unknown function",
                error.ArityMismatch => "argument/return arity mismatch",
                error.TypeMismatch => "type mismatch",
                error.AmbiguousSumType => "ambiguous sum type (specify inl[T]/inr[T])",
                else => @errorName(err),
            },
        };
    }
}

/// Parses `.sph` source into `mod`, supporting top-level `struct`, `enum`, 2-pass `fn` (recursion + `Op.call`), and `import`.
fn parseIntoModule(
    gpa: std.mem.Allocator,
    io_opt: ?std.Io,
    base_dir: ?[]const u8,
    imported: ?*std.ArrayList([]u8),
    tp: *TypePool,
    mod: *Module,
    src: []const u8,
    diag: ?*Diagnostic,
) !void {
    const toks = try tokenizeDiag(gpa, src, diag);
    defer gpa.free(toks);

    var p = Parser{
        .gpa = gpa,
        .tp = tp,
        .mod = mod,
        .toks = toks,
    };
    var pending: std.ArrayList(Parser.PendingFn) = .empty;
    defer {
        for (pending.items) |pf| gpa.free(pf.param_names);
        pending.deinit(gpa);
    }

    // Pass 1: resolve imports, structs, enums, and register all `fn` signatures (enables mutual/self recursion via Op.call!).
    while (p.peek().kind != .eof) {
        if (p.peek().kind == .kw_import) {
            _ = p.advance();
            const stok = try p.expect(.str_lit);
            const io = io_opt orelse return error.UnexpectedToken;
            const imp_path = if (base_dir) |bd|
                try std.fmt.allocPrint(gpa, "{s}/{s}", .{ bd, stok.text })
            else
                try gpa.dupe(u8, stok.text);
            defer gpa.free(imp_path);

            var already = false;
            if (imported) |imp_list| {
                for (imp_list.items) |ep| if (std.mem.eql(u8, ep, imp_path)) {
                    already = true;
                    break;
                };
                if (!already) try imp_list.append(gpa, try gpa.dupe(u8, imp_path));
            }
            if (!already) {
                const sub_src = try std.Io.Dir.cwd().readFileAlloc(io, imp_path, gpa, .limited(4 * 1024 * 1024));
                defer gpa.free(sub_src);
                const sub_dir = std.fs.path.dirname(imp_path);
                try parseIntoModule(gpa, io, sub_dir, imported, tp, mod, sub_src, diag);
            }
            continue;
        }
        switch (p.peek().kind) {
            .kw_struct => p.parseStructDef() catch |err| {
                fillParseDiag(&p, diag, err);
                return err;
            },
            .kw_enum => p.parseEnumDef() catch |err| {
                fillParseDiag(&p, diag, err);
                return err;
            },
            else => {
                const pf = p.parseFnHeader() catch |err| {
                    fillParseDiag(&p, diag, err);
                    return err;
                };
                try pending.append(gpa, pf);
            },
        }
    }

    // Pass 2: parse all function bodies in order.
    for (pending.items) |pf| {
        p.parseFnBody(pf) catch |err| {
            fillParseDiag(&p, diag, err);
            return err;
        };
    }
}

/// Parses `.sph` source string and populates `diag` with exact `line:col` + explanation on error.
pub fn parseModuleDiag(gpa: std.mem.Allocator, tp: *TypePool, src: []const u8, diag: ?*Diagnostic) ParseError!Module {
    var mod = Module{};
    errdefer mod.deinit(gpa);
    parseIntoModule(gpa, null, null, null, tp, &mod, src, diag) catch |err| switch (err) {
        error.UnexpectedChar,
        error.UnexpectedToken,
        error.ExpectedIdent,
        error.ExpectedType,
        error.ExpectedNumber,
        error.DuplicateBinding,
        error.UnknownIdent,
        error.UnknownFunction,
        error.ArityMismatch,
        error.TypeMismatch,
        error.AmbiguousSumType,
        error.OutOfMemory,
        error.WireOutOfBounds,
        error.WireUseBeforeDef,
        error.LinearUseViolation,
        error.LinearLeakViolation,
        error.InvalidSubGraph,
        => |pe| return pe,
        else => return error.UnexpectedToken,
    };
    return mod;
}

/// Parses a `.sph` file from disk, resolving relative `import "other.sph"` statements recursively!
pub fn parseFileDiag(gpa: std.mem.Allocator, io: std.Io, tp: *TypePool, path: []const u8, src: []const u8, diag: ?*Diagnostic) !Module {
    var mod = Module{};
    errdefer mod.deinit(gpa);
    var imported: std.ArrayList([]u8) = .empty;
    defer {
        for (imported.items) |ip| gpa.free(ip);
        imported.deinit(gpa);
    }
    try imported.append(gpa, try gpa.dupe(u8, path));
    const base_dir = std.fs.path.dirname(path);
    try parseIntoModule(gpa, io, base_dir, &imported, tp, &mod, src, diag);
    return mod;
}

/// Validates a parsed `FnEntry` and fills `diag` with a clear Theorem 1 / typing diagnostic on error.
pub fn validateEntryDiag(entry: *const FnEntry, gpa: std.mem.Allocator, tp: *const TypePool, diag: ?*Diagnostic) graph_mod.ValidateError!graph_mod.Report {
    return entry.graph.validate(gpa, tp) catch |err| {
        if (diag) |d| {
            d.* = .{
                .line = entry.line,
                .col = 1,
                .msg = switch (err) {
                    error.LinearLeakViolation => "Theorem 1 violation: linear capability leaked (must be consumed, freed, or closed exactly once)",
                    error.LinearUseViolation => "Theorem 1 violation: linear capability cloned or used after move/free/close",
                    error.TypeMismatch => "IR type mismatch",
                    error.ArityMismatch => "IR arity mismatch",
                    else => @errorName(err),
                },
            };
        }
        return err;
    };
}
