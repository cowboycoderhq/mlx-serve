//! The decoder base: embed, then per layer norm → mixer → seam (residual + the MLP's norm) → MLP → seam (residual +
//! the next layer's norm when the seam fuses it), then the final norm and the head. Composed at comptime from block
//! types; hooks run after the embedding, after each layer and before the head. Serves prefill, decode, verify and,
//! when every block does, batched rows.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const abi = @import("../../abi/plugin.zig");
const block = @import("block.zig");
const run_mod = @import("run.zig");

const Array = ops.Array;
const Graph = ops.Graph;
const Ctx = block.Ctx;

pub const Run = run_mod.Run;
pub const Out = run_mod.Out;

/// A block's output and the norm the seam applies to it: a `PostNormed` block's own (folded into the seam's dispatch).
fn blockOut(comptime B: type, w: *const B.Weights, c: *Ctx, x: Array) !struct { x: Array, norm: Array } {
    if (@hasDecl(B, "Inner")) return .{ .x = try B.Inner.forward(&w.inner, c, x), .norm = w.norm };
    return .{ .x = try B.forward(w, c, x), .norm = .{} };
}

/// `spec`: `.embed`, `.norm`, `.mixer`, `.mlp`, `.seam`, `.head` (block types) and optionally `.hooks`, a type with
/// any of `Extra` (weights the hooks read), `afterEmbed`, `perLayer`, `beforeHead`, each
/// `fn (x: *const Extra, c: *Ctx, h: Array) !Array`. A `perLayer` hook rewrites the residual after the layer's last
/// seam, so the seam then never carries the next layer's norm.
pub fn Decoder(comptime spec: anytype) type {
    const Embed = spec.embed;
    const Norm = spec.norm;
    const Mixer = spec.mixer;
    const Mlp = spec.mlp;
    const Seam = spec.seam;
    const Head = spec.head;
    const Hooks = if (@hasField(@TypeOf(spec), "hooks")) spec.hooks else struct {};
    comptime {
        block.check(Embed, &.{.embed});
        block.check(Norm, &.{.norm});
        block.check(Mixer, &.{.mixer});
        block.check(Mlp, &.{.mlp});
        block.check(Seam, &.{.seam});
        block.check(Head, &.{.head});
    }
    const Extra = if (@hasDecl(Hooks, "Extra")) Hooks.Extra else void;
    const per_layer = @hasDecl(Hooks, "perLayer");

    return struct {
        /// Every block serves `batched_rows` (a plugin never declares it by hand).
        pub const batches_decode = block.allBatch(.{ Embed, Norm, Mixer, Mlp, Seam, Head });
        pub const serves_bidirectional = block.servesBidirectional(Mixer);

        pub const Layer = struct {
            input_norm: Norm.Weights,
            mixer: Mixer.Weights,
            /// The MLP's input norm (`post_attention_layernorm`).
            post_norm: Norm.Weights,
            mlp: Mlp.Weights,
        };

        pub const Weights = struct {
            embed: Embed.Weights,
            layers: []const Layer,
            final_norm: Norm.Weights,
            head: Head.Weights,
            extra: Extra = if (Extra == void) {} else undefined,
        };

        /// One forward of `ids` (`[slots, rows]` int32). Results are owned by `g`.
        pub fn forward(w: *const Weights, shared: *const block.Shared, g: *Graph, ids: Array, run: Run) !Out {
            if (run.mode == .batched_rows and !batches_decode) return error.BatchedRowsUnsupported;
            var c = run.ctx(g, shared);
            var memo: block.Memo = .{ .g = g };
            c.memo = &memo;
            var h = try run.input(g, try Embed.forward(&w.embed, &c, ids), ids);
            if (@hasDecl(Hooks, "afterEmbed")) h = try Hooks.afterEmbed(&w.extra, &c, h);
            var dt = mlx.DtypeTrace.begin("decoder", h, null);
            const armed_abl = if (run.ablation) |ab| try armAblation(g, ab, run.slots) else null;
            const all_layer_abl = if (armed_abl) |ab| ab.target_layer < 0 else false;
            if (all_layer_abl) h = try applyAblation(g, h, armed_abl.?);

            var carried: ?Array = null;
            for (w.layers, 0..) |*L, i| {
                var lg = g.scope();
                defer lg.deinit();
                c.g = &lg;
                c.layer = @intCast(i);
                const normed = carried orelse try Norm.forward(&L.input_norm, &c, h);
                var mixed = try blockOut(Mixer, &L.mixer, &c, normed);
                if (all_layer_abl) mixed.x = try applyAblation(&lg, mixed.x, armed_abl.?);
                const mid = try Seam.mid(&c, h, mixed.x, mixed.norm, Norm, &L.post_norm);
                var m = try blockOut(Mlp, &L.mlp, &c, mid.normed);
                if (all_layer_abl) m.x = try applyAblation(&lg, m.x, armed_abl.?);
                const layer_hit = if (armed_abl) |ab| ab.target_layer == @as(i32, @intCast(i)) else false;
                const next: ?*const Norm.Weights = if (per_layer or layer_hit) null else if (i + 1 < w.layers.len) &w.layers[i + 1].input_norm else &w.final_norm;
                var end = try Seam.end(&c, mid.h, m.x, m.norm, Norm, next);
                if (per_layer) end.h = try Hooks.perLayer(&w.extra, &c, end.h);
                if (layer_hit) end.h = try applyAblation(&lg, end.h, armed_abl.?);

                c.g = g;
                const old_h = h;
                h = try g.keep(end.h);
                g.drop(old_h);
                if (carried) |old| g.drop(old);
                carried = if (end.normed) |n| try g.keep(n) else null;
                dt.layer(h, i);
                try run.capture(g, @intCast(i), h);
                try run.cadence(i, w.layers.len, h);
            }
            dt.end(h);
            c.g = g;
            var final = carried orelse try Norm.forward(&w.final_norm, &c, h);
            if (@hasDecl(Hooks, "beforeHead")) final = try Hooks.beforeHead(&w.extra, &c, final);
            return run.finish(g, &c, final, Head, &w.head);
        }

        /// The model table's `forward` over a `Model` of this base.
        pub fn tableForward(m: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) abi.Verdict {
            const Self = @This();
            return run_mod.tableForward(Self, run_mod.Model(Self).of(m), f, out);
        }
    };
}

const ArmedAblation = struct {
    /// `[slots, 1, hidden]` f32 unit direction.
    r: Array,
    /// `[slots, 1, 1]` f32 strength in [0, 1].
    s: Array,
    /// Optional `[slots, 1, hidden]` f32 adaptive gate vector (Living Weights trigger).
    gate: ?Array = null,
    /// Optional `[slots, 1, hidden]` f32 replacement injection vector.
    inject: ?Array = null,
    /// `[slots, 1, 1]` f32 gate margin and sharpness (only set when `gate != null`).
    margin: Array = .{},
    sharp: Array = .{},
    /// `< 0` = all residual writes; `>= 0` = apply once to `h` at layer `target_layer`.
    target_layer: i32 = -1,
};

fn armAblation(g: *Graph, ab: *const abi.Ablation, slots: c_int) !?ArmedAblation {
    const strengths = ab.strengths.slice();
    if (strengths.len == 0 or @as(c_int, @intCast(strengths.len)) != slots) return error.AblationSlots;
    var any_nonzero = false;
    for (strengths) |v| {
        if (!(v >= 0 and v <= 1)) return error.AblationStrength;
        if (v > 0) any_nonzero = true;
    }
    if (!any_nonzero) return null;
    const dirs: Array = .{ .ctx = ab.directions.ctx };
    if (dirs.ctx == null) return error.AblationShape;
    const dsh = ops.shape(dirs);
    if (dsh.len != 2 or dsh[0] != slots) return error.AblationShape;
    const hidden = dsh[1];
    const r = try g.reshape(try g.astype(dirs, .float32), &.{ slots, 1, hidden });
    const s = try g.fromSlice(f32, strengths, &.{ slots, 1, 1 });
    var out: ArmedAblation = .{ .r = r, .s = s };
    if (ab.hasGates()) {
        const ga: Array = .{ .ctx = ab.gates.ctx };
        const gsh = ops.shape(ga);
        if (gsh.len != 2 or gsh[0] != slots or gsh[1] != hidden) return error.AblationShape;
        out.gate = try g.reshape(try g.astype(ga, .float32), &.{ slots, 1, hidden });
        const ms = ab.marginsSlice();
        const shs = ab.sharpsSlice();
        out.margin = if (ms.len == strengths.len) try g.fromSlice(f32, ms, &.{ slots, 1, 1 }) else try g.scalar(0.0, .float32);
        out.sharp = if (shs.len == strengths.len) try g.fromSlice(f32, shs, &.{ slots, 1, 1 }) else try g.scalar(16.0, .float32);
    }
    if (ab.hasInjects()) {
        const ia: Array = .{ .ctx = ab.injects.ctx };
        const ish = ops.shape(ia);
        if (ish.len != 2 or ish[0] != slots or ish[1] != hidden) return error.AblationShape;
        out.inject = try g.reshape(try g.astype(ia, .float32), &.{ slots, 1, hidden });
    }
    out.target_layer = ab.targetLayer();
    return out;
}

/// Projects out `eff_s * (x · r) * r` (and optionally adds `eff_s * inject`) in f32, returning `x`'s dtype.
/// Static mode: `eff_s = s`. Adaptive mode: `eff_s = s * sigmoid(sharp * (x · gate - margin))`.
fn applyAblation(g: *Graph, x: Array, ab: ArmedAblation) !Array {
    const orig_dt = ops.dtype(x);
    const xf = if (orig_dt == .float32) x else try g.astype(x, .float32);
    const eff_s = if (ab.gate) |gate| blk: {
        const gdot = try g.sum(try g.mul(xf, gate), -1, true);
        const shifted = try g.sub(gdot, ab.margin);
        const scaled = try g.mul(shifted, ab.sharp);
        break :blk try g.mul(ab.s, try g.sigmoid(scaled));
    } else ab.s;
    const proj = try g.sum(try g.mul(xf, ab.r), -1, true);
    var y = try g.sub(xf, try g.mul(try g.mul(eff_s, proj), ab.r));
    if (ab.inject) |inj| y = try g.add(y, try g.mul(eff_s, inj));
    return if (orig_dt == .float32) y else g.astype(y, orig_dt);
}

test "adaptive ablation: static removes direction; gated leaves off-target untouched and erases+injects on-target" {
    const testing = std.testing;
    var g = Graph.init(testing.allocator, mlx.mlx_default_cpu_stream_new());
    defer g.deinit();

    // 1 slot, 2 rows, hidden = 4: r = [1,0,0,0], gate = [0,1,0,0], inject = [0,0,0,2], margin = 0.5, sharp = 16.
    // Row 0 (off-target): x = [3, -1, 0, 0] -> gate_dot = -1 < 0.5 => eff_s ≈ 0 => unchanged [3, -1, 0, 0]
    // Row 1 (on-target):  x = [3, +2, 0, 0] -> gate_dot = +2 > 0.5 => eff_s ≈ 1 => [0, +2, 0, 2]
    const dir_data = [_]f32{ 1, 0, 0, 0 };
    const gate_data = [_]f32{ 0, 1, 0, 0 };
    const inj_data = [_]f32{ 0, 0, 0, 2 };
    const x_data = [_]f32{ 3, -1, 0, 0, 3, 2, 0, 0 };
    const strengths = [_]f32{1.0};
    const margins = [_]f32{0.5};
    const sharps = [_]f32{16.0};

    const dirs = try g.fromSlice(f32, &dir_data, &.{ 1, 4 });
    const gates = try g.fromSlice(f32, &gate_data, &.{ 1, 4 });
    const injects = try g.fromSlice(f32, &inj_data, &.{ 1, 4 });
    const x = try g.fromSlice(f32, &x_data, &.{ 1, 2, 4 });

    // 1. Static ablation (no gate): removes dim 0 from BOTH rows.
    const ab_static: abi.Ablation = .{ .directions = .{ .ctx = dirs.ctx }, .strengths = .of(&strengths) };
    const y_static = try applyAblation(&g, x, (try armAblation(&g, &ab_static, 1)).?);
    try ops.eval(y_static);
    const s_out = mlx.mlx_array_data_float32(y_static).?;
    try testing.expectApproxEqAbs(@as(f32, 0.0), s_out[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, -1.0), s_out[1], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0.0), s_out[4], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 2.0), s_out[5], 1e-5);

    // 2. Adaptive ablation + inject: row 0 stays untouched (~3), row 1 erases dim 0 (~0) and injects dim 3 (~2).
    const ab_adapt: abi.Ablation = .{
        .directions = .{ .ctx = dirs.ctx },
        .strengths = .of(&strengths),
        .gates = .{ .ctx = gates.ctx },
        .injects = .{ .ctx = injects.ctx },
        .margins = .of(&margins),
        .sharps = .of(&sharps),
    };
    const y_adapt = try applyAblation(&g, x, (try armAblation(&g, &ab_adapt, 1)).?);
    try ops.eval(y_adapt);
    const a_out = mlx.mlx_array_data_float32(y_adapt).?;
    try testing.expectApproxEqAbs(@as(f32, 3.0), a_out[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, -1.0), a_out[1], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.0), a_out[3], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.0), a_out[4], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 2.0), a_out[5], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 2.0), a_out[7], 1e-4);
}
