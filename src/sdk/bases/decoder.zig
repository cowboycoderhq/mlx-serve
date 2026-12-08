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
const ablate_proj = @import("../blocks/norms/ablate_proj.zig");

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
            const ablate_embed = if (armed_abl) |ab| (ab.target_layer < 0 and (ab.layer_lo <= 0)) else false;
            if (ablate_embed) h = try applyAblation(g, h, armed_abl.?);

            var carried: ?Array = null;
            for (w.layers, 0..) |*L, i| {
                var lg = g.scope();
                defer lg.deinit();
                c.g = &lg;
                c.layer = @intCast(i);
                const li: i32 = @intCast(i);
                const in_band = if (armed_abl) |ab|
                    (ab.target_layer < 0 and (ab.layer_lo < 0 or (li >= ab.layer_lo and (ab.layer_hi < 0 or li <= ab.layer_hi))))
                else
                    false;
                const band_enter_end = if (armed_abl) |ab|
                    (ab.target_layer < 0 and ab.layer_lo > 0 and li == ab.layer_lo - 1)
                else
                    false;
                const normed = carried orelse try Norm.forward(&L.input_norm, &c, h);
                var mixed = try blockOut(Mixer, &L.mixer, &c, normed);
                const mid = blk: {
                    if (in_band and mixed.norm.ctx == null and @hasDecl(Seam, "midAblated")) {
                        if (try Seam.midAblated(&c, h, mixed.x, Norm, &L.post_norm, armed_abl.?.spec())) |r| break :blk r;
                    }
                    if (in_band) mixed.x = try applyAblation(&lg, mixed.x, armed_abl.?);
                    break :blk try Seam.mid(&c, h, mixed.x, mixed.norm, Norm, &L.post_norm);
                };
                var m = try blockOut(Mlp, &L.mlp, &c, mid.normed);
                const layer_hit = (if (armed_abl) |ab| ab.target_layer == li else false) or band_enter_end;
                const next_norm: ?*const Norm.Weights = if (i + 1 < w.layers.len) &w.layers[i + 1].input_norm else &w.final_norm;
                const end = blk: {
                    if (in_band and m.norm.ctx == null and !per_layer and @hasDecl(Seam, "endAblated")) {
                        if (try Seam.endAblated(&c, mid.h, m.x, Norm, next_norm, armed_abl.?.spec(), false)) |r| break :blk r;
                    }
                    if (layer_hit and m.norm.ctx == null and !per_layer and @hasDecl(Seam, "endAblated")) {
                        if (try Seam.endAblated(&c, mid.h, m.x, Norm, next_norm, armed_abl.?.spec(), true)) |r| break :blk r;
                    }
                    if (in_band) m.x = try applyAblation(&lg, m.x, armed_abl.?);
                    const next: ?*const Norm.Weights = if (per_layer or layer_hit) null else next_norm;
                    var e = try Seam.end(&c, mid.h, m.x, m.norm, Norm, next);
                    if (per_layer) e.h = try Hooks.perLayer(&w.extra, &c, e.h);
                    if (layer_hit) e.h = try applyAblation(&lg, e.h, armed_abl.?);
                    break :blk e;
                };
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
    /// `[slots * rank, hidden]` f32 orthonormal basis rows (zero-copy when already f32).
    r_2d: Array,
    /// `[slots, 3]` f32 `{strength, margin, sharp}` (cached for `slots == 1`).
    params: Array,
    /// Optional `[slots, hidden]` f32 adaptive gate vector (Living Weights trigger).
    gate_2d: ?Array = null,
    /// Optional `[slots, hidden]` f32 replacement injection vector.
    inject_2d: ?Array = null,
    /// Host slices retained for the CPU/unfused fallback path only.
    strengths: []const f32,
    margins: []const f32,
    sharps: []const f32,
    slots: c_int,
    hidden: c_int,
    rank: u32 = 1,
    /// `< 0` = all residual writes (or `[layer_lo, layer_hi]` band); `>= 0` = apply once to `h` at `target_layer`.
    target_layer: i32 = -1,
    layer_lo: i32 = -1,
    layer_hi: i32 = -1,

    fn spec(self: ArmedAblation) ablate_proj.Spec {
        return .{ .r = self.r_2d, .params = self.params, .gate = self.gate_2d, .inject = self.inject_2d, .rank = self.rank };
    }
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
    const rank = ab.rankCount();
    if (rank < 1 or rank > ablate_proj.MAX_RANK) return error.AblationShape;
    const dirs: Array = .{ .ctx = ab.directions.ctx };
    if (dirs.ctx == null) return error.AblationShape;
    const dsh = ops.shape(dirs);
    if (dsh.len != 2 or dsh[0] != slots * @as(c_int, @intCast(rank))) return error.AblationShape;
    const hidden = dsh[1];
    const r_2d = if (ops.dtype(dirs) == .float32) dirs else try g.astype(dirs, .float32);
    const ms = ab.marginsSlice();
    const shs = ab.sharpsSlice();
    var gate_2d: ?Array = null;
    if (ab.hasGates()) {
        const ga: Array = .{ .ctx = ab.gates.ctx };
        const gsh = ops.shape(ga);
        if (gsh.len != 2 or gsh[0] != slots or gsh[1] != hidden) return error.AblationShape;
        gate_2d = if (ops.dtype(ga) == .float32) ga else try g.astype(ga, .float32);
    }
    var inject_2d: ?Array = null;
    if (ab.hasInjects()) {
        const ia: Array = .{ .ctx = ab.injects.ctx };
        const ish = ops.shape(ia);
        if (ish.len != 2 or ish[0] != slots or ish[1] != hidden) return error.AblationShape;
        inject_2d = if (ops.dtype(ia) == .float32) ia else try g.astype(ia, .float32);
    }
    const params = if (slots == 1) blk: {
        const m0: f32 = if (ms.len == 1) ms[0] else 0.0;
        const sh0: f32 = if (shs.len == 1) shs[0] else 16.0;
        break :blk try ablate_proj.cachedParams1(strengths[0], m0, sh0);
    } else blk: {
        const n: usize = @intCast(slots);
        var stack_buf: [192]f32 = undefined;
        const pbuf = if (n * 3 <= stack_buf.len) stack_buf[0 .. n * 3] else try std.heap.c_allocator.alloc(f32, n * 3);
        defer if (n * 3 > stack_buf.len) std.heap.c_allocator.free(pbuf);
        for (0..n) |k| {
            pbuf[k * 3 + 0] = strengths[k];
            pbuf[k * 3 + 1] = if (ms.len == n) ms[k] else 0.0;
            pbuf[k * 3 + 2] = if (shs.len == n) shs[k] else 16.0;
        }
        break :blk try g.fromSlice(f32, pbuf, &.{ slots, 3 });
    };
    return .{
        .r_2d = r_2d,
        .params = params,
        .gate_2d = gate_2d,
        .inject_2d = inject_2d,
        .strengths = strengths,
        .margins = ms,
        .sharps = shs,
        .slots = slots,
        .hidden = hidden,
        .rank = rank,
        .target_layer = ab.targetLayer(),
        .layer_lo = ab.layerLo(),
        .layer_hi = ab.layerHi(),
    };
}

/// Projects out `eff_s * sum_j (x · r_j) * r_j` (and optionally adds `eff_s * inject`) in f32, returning `x`'s dtype.
/// Uses the single-dispatch fused Metal kernel on GPU; falls back to composed MLX ops on CPU or unsupported widths.
fn applyAblation(g: *Graph, x: Array, ab: ArmedAblation) !Array {
    if (try ablate_proj.ablateProj(x, ab.spec(), g.s)) |y| return g.adopt(y);
    var t = g.scope();
    defer t.deinit();
    const orig_dt = ops.dtype(x);
    const xf = if (orig_dt == .float32) x else try t.astype(x, .float32);
    const s = try t.fromSlice(f32, ab.strengths, &.{ ab.slots, 1, 1 });
    const eff_s = if (ab.gate_2d) |gate_2d| blk: {
        const gate = try t.reshape(gate_2d, &.{ ab.slots, 1, ab.hidden });
        const margin = if (ab.margins.len == ab.strengths.len) try t.fromSlice(f32, ab.margins, &.{ ab.slots, 1, 1 }) else try t.scalar(0.0, .float32);
        const sharp = if (ab.sharps.len == ab.strengths.len) try t.fromSlice(f32, ab.sharps, &.{ ab.slots, 1, 1 }) else try t.scalar(16.0, .float32);
        const gdot = try t.sum(try t.mul(xf, gate), -1, true);
        const shifted = try t.sub(gdot, margin);
        const scaled = try t.mul(shifted, sharp);
        break :blk try t.mul(s, try t.sigmoid(scaled));
    } else s;
    var y = xf;
    if (ab.rank == 1) {
        const r = try t.reshape(ab.r_2d, &.{ ab.slots, 1, ab.hidden });
        const proj = try t.sum(try t.mul(xf, r), -1, true);
        y = try t.sub(y, try t.mul(try t.mul(eff_s, proj), r));
    } else {
        const r3 = try t.reshape(ab.r_2d, &.{ ab.slots, @intCast(ab.rank), ab.hidden });
        for (0..ab.rank) |j| {
            const jc: c_int = @intCast(j);
            const rj = try t.slice(r3, &.{ 0, jc, 0 }, &.{ ab.slots, jc + 1, ab.hidden });
            const proj = try t.sum(try t.mul(xf, rj), -1, true);
            y = try t.sub(y, try t.mul(try t.mul(eff_s, proj), rj));
        }
    }
    if (ab.inject_2d) |inj_2d| {
        const inj = try t.reshape(inj_2d, &.{ ab.slots, 1, ab.hidden });
        y = try t.add(y, try t.mul(eff_s, inj));
    }
    return g.keep(if (orig_dt == .float32) y else try t.astype(y, orig_dt));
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

    // 3. Multi-rank (rank=2) orthonormal subspace removes BOTH dims 0 and 1.
    const dir2_data = [_]f32{ 1, 0, 0, 0, 0, 1, 0, 0 };
    const dirs2 = try g.fromSlice(f32, &dir2_data, &.{ 2, 4 });
    const ab_r2: abi.Ablation = .{
        .directions = .{ .ctx = dirs2.ctx },
        .strengths = .of(&strengths),
        .rank = 2,
        .layer_lo = 10,
        .layer_hi = 30,
    };
    const armed2 = (try armAblation(&g, &ab_r2, 1)).?;
    try testing.expectEqual(@as(u32, 2), armed2.rank);
    try testing.expectEqual(@as(i32, 10), armed2.layer_lo);
    try testing.expectEqual(@as(i32, 30), armed2.layer_hi);
    const y_r2 = try applyAblation(&g, x, armed2);
    try ops.eval(y_r2);
    const r2_out = mlx.mlx_array_data_float32(y_r2).?;
    try testing.expectApproxEqAbs(@as(f32, 0.0), r2_out[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0.0), r2_out[1], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0.0), r2_out[4], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0.0), r2_out[5], 1e-5);
}
