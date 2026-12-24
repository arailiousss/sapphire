//! Irreducible Type Universe for Sapphire's Triangle:
//!
//!   D  --hook-->  C  <-- F -| U -->  L
//!
//!   - L (Linear SMC Closed + Coproducts + Elgot Trace): `⊗ ⊣ ⊸`, `⊕`, `Cap`
//!   - C (Pure Copyable Cartesian Closed via Benton's F ⊣ U): `!A = F(U(A))`, `A => B = !A ⊸ B`
//!   - D (Smooth Reverse-Derivative Subcategory): additive types (`1`, `R`, `⊗`, `T^N`)

const std = @import("std");

pub const TypeId = u32;

pub const CapKind = enum(u8) {
    gpu_stream,
    vram_arena,
    file,
    allocator,
    buf,
};

pub const Type = union(enum) {
    zero, // 0: empty / uninhabited (initial object)
    unit, // 1: unit wire (monoidal identity I)
    real, // R: continuous scalar (lives in D ⊂ C)
    bits, // Bits: 64-bit discrete word (lives in C)
    cap: CapKind, // Linear un-copyable hardware token (lives strictly in L)
    tensor: struct { a: TypeId, b: TypeId }, // A ⊗ B
    sum: struct { a: TypeId, b: TypeId }, // A ⊕ B (Bool = 1 ⊕ 1)
    array: struct { elem: TypeId, len: u32 }, // T^N (Quat = R^4)
    lin_fn: struct { dom: TypeId, cod: TypeId }, // A ⊸ B (right adjoint of ⊗; linear closure)
    bang: TypeId, // !A = F(U(A)): Benton LNL copyable modality
};

comptime {
    if (@typeInfo(Type).@"union".field_names.len > 10) @compileError("Sapphire_min violation: Stage 0 Type constructor ceiling exceeded (<= 10)");
    if (@typeInfo(CapKind).@"enum".field_names.len > 5) @compileError("Sapphire_min violation: Stage 0 CapKind ceiling exceeded (<= 5)");
}

pub const TypePool = struct {
    items: std.ArrayList(Type) = .empty,

    // Canonical base TypeIds pre-interned at indices 0..3.
    pub const ZERO: TypeId = 0;
    pub const UNIT: TypeId = 1;
    pub const REAL: TypeId = 2;
    pub const BITS: TypeId = 3;

    pub fn init(gpa: std.mem.Allocator) !TypePool {
        var self = TypePool{};
        try self.items.append(gpa, .zero);
        try self.items.append(gpa, .unit);
        try self.items.append(gpa, .real);
        try self.items.append(gpa, .bits);
        return self;
    }

    pub fn deinit(self: *TypePool, gpa: std.mem.Allocator) void {
        self.items.deinit(gpa);
    }

    pub fn get(self: *const TypePool, id: TypeId) Type {
        return self.items.items[id];
    }

    pub fn intern(self: *TypePool, gpa: std.mem.Allocator, ty: Type) !TypeId {
        for (self.items.items, 0..) |existing, i| {
            if (std.meta.eql(existing, ty)) return @intCast(i);
        }
        const id: TypeId = @intCast(self.items.items.len);
        try self.items.append(gpa, ty);
        return id;
    }

    pub fn cap(self: *TypePool, gpa: std.mem.Allocator, kind: CapKind) !TypeId {
        return self.intern(gpa, .{ .cap = kind });
    }

    pub fn tensor(self: *TypePool, gpa: std.mem.Allocator, a: TypeId, b: TypeId) !TypeId {
        return self.intern(gpa, .{ .tensor = .{ .a = a, .b = b } });
    }

    pub fn sum(self: *TypePool, gpa: std.mem.Allocator, a: TypeId, b: TypeId) !TypeId {
        return self.intern(gpa, .{ .sum = .{ .a = a, .b = b } });
    }

    pub fn array(self: *TypePool, gpa: std.mem.Allocator, elem: TypeId, len: u32) !TypeId {
        return self.intern(gpa, .{ .array = .{ .elem = elem, .len = len } });
    }

    pub fn linFn(self: *TypePool, gpa: std.mem.Allocator, dom: TypeId, cod: TypeId) !TypeId {
        return self.intern(gpa, .{ .lin_fn = .{ .dom = dom, .cod = cod } });
    }

    pub fn bang(self: *TypePool, gpa: std.mem.Allocator, inner: TypeId) !TypeId {
        return self.intern(gpa, .{ .bang = inner });
    }

    /// Derived Bool = 1 ⊕ 1 (zero extra primitive needed).
    pub fn boolType(self: *TypePool, gpa: std.mem.Allocator) !TypeId {
        return self.sum(gpa, UNIT, UNIT);
    }

    /// Derived Quat = R^4.
    pub fn quatType(self: *TypePool, gpa: std.mem.Allocator) !TypeId {
        return self.array(gpa, REAL, 4);
    }

    /// Girard-Benton Free Theorem: reusable function `A => B` is derived as `(!A) ⊸ B`.
    pub fn fnType(self: *TypePool, gpa: std.mem.Allocator, dom: TypeId, cod: TypeId) !TypeId {
        const b_dom = try self.bang(gpa, dom);
        return self.linFn(gpa, b_dom, cod);
    }

    /// True iff `id` admits copy (Δ) and discard (!) — i.e. lives in Cartesian C.
    /// `Cap` and `A ⊸ B` are strictly linear (Theorem 1 No-Cloning).
    pub fn isCopyable(self: *const TypePool, id: TypeId) bool {
        return switch (self.get(id)) {
            .zero, .unit, .real, .bits, .bang => true,
            .cap, .lin_fn => false,
            .tensor => |p| self.isCopyable(p.a) and self.isCopyable(p.b),
            .sum => |p| self.isCopyable(p.a) and self.isCopyable(p.b),
            .array => |a| self.isCopyable(a.elem),
        };
    }

    /// True iff `id` carries a smooth additive tangent space `(+, 0)` — lives in D ⊂ C (Theorem 3).
    pub fn isAdditive(self: *const TypePool, id: TypeId) bool {
        return switch (self.get(id)) {
            .unit, .real => true,
            .zero, .bits, .cap, .sum, .lin_fn, .bang => false,
            .tensor => |p| self.isAdditive(p.a) and self.isAdditive(p.b),
            .array => |a| self.isAdditive(a.elem),
        };
    }

    /// True iff `id` contains any linear hardware capability token `Cap`.
    pub fn hasCap(self: *const TypePool, id: TypeId) bool {
        return switch (self.get(id)) {
            .cap => true,
            .zero, .unit, .real, .bits => false,
            .tensor => |p| self.hasCap(p.a) or self.hasCap(p.b),
            .sum => |p| self.hasCap(p.a) or self.hasCap(p.b),
            .array => |a| self.hasCap(a.elem),
            .lin_fn => |f| self.hasCap(f.dom) or self.hasCap(f.cod),
            .bang => |inner| self.hasCap(inner),
        };
    }

    /// Exact static flat scalar/slot count for zero-GC static memory planning.
    pub fn flatSlots(self: *const TypePool, id: TypeId) usize {
        return switch (self.get(id)) {
            .zero, .unit => 0,
            .real, .bits, .cap, .lin_fn => 1,
            .bang => |inner| self.flatSlots(inner),
            .tensor => |p| self.flatSlots(p.a) + self.flatSlots(p.b),
            .sum => |p| 1 + @max(self.flatSlots(p.a), self.flatSlots(p.b)),
            .array => |a| self.flatSlots(a.elem) * @as(usize, a.len),
        };
    }
};
