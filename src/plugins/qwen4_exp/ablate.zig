//! qwen4_exp: multi-rank fused ablation (`abi.Forward.ablation`). Arms the request once per forward into
//! fused-kernel spec arrays (`sdk/blocks/norms/ablate_proj.zig`: one Metal dispatch per application) and applies it
//! at the trunk's residual writes — the embedding, the `[layer_lo, layer_hi]` band entry, and each active layer's
//! attention and MLP deltas — plus the MTP head's own writes. Zero extra work when no forward carries an ablation.
//!
//! Semantics mirror the generic fused decoder (`sdk/bases/decoder.zig`): `target_layer >= 0` ablates only that
//! layer's writes; `target_layer < 0` with `layer_lo < 0` ablates every residual write (embedding included); with
//! `layer_lo >= 0` the inclusive band `[layer_lo, layer_hi]` is ablated (`layer_hi < 0` = to the last layer), with
//! the band ENTRY flushing the hyper-connection stream and projecting it whole before the first banded layer runs.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ablate_proj = @import("../../sdk/blocks/norms/ablate_proj.zig");

pub const MAX_RANK = ablate_proj.MAX_RANK;

/// An armed forward's ablation: validated fused-spec arrays borrowed from `abi.Ablation` (or small owned casts /
/// per-slot slices), ready for `ablate_proj.ablateProj` on a `[slots, ·, hidden]` tensor.
pub const Armed = struct {
    /// `[slots * rank, hidden]` f32 orthonormal basis rows.
    r: mlx.mlx_array,
    /// `[slots, 3]` f32 `{strength, margin, sharp}` (cached singleton when `slots == 1`).
    params: mlx.mlx_array,
    /// Optional `[slots, hidden]` f32 adaptive gate vector (Living Weights trigger).
    gate: ?mlx.mlx_array = null,
    /// Optional `[slots, hidden]` f32 replacement injection vector.
    inject: ?mlx.mlx_array = null,
    rank: u32,
    slots: c_int,
    hidden: c_int,
    /// `>= 0` = apply only to that layer's writes; `< 0` = all residual writes (or the `[layer_lo, layer_hi]` band).
    target_layer: i32 = -1,
    layer_lo: i32 = -1,
    layer_hi: i32 = -1,
    /// Temporaries this Armed made (dtype casts, per-slot slices, stacked params). Freed on `deinit`;
    /// borrowed handles (`abi.Ablation`'s, the cached `params` singleton) are NOT.
    owned: [8]mlx.mlx_array = @splat(.{ .ctx = null }),

    pub fn spec(self: *const Armed) ablate_proj.Spec {
        return .{
            .r = self.r,
            .params = self.params,
            .gate = self.gate,
            .inject = self.inject,
            .rank = self.rank,
        };
    }

    pub fn deinit(self: *Armed) void {
        for (&self.owned) |*o| if (o.ctx != null) {
            _ = mlx.mlx_array_free(o.*);
            o.* = .{ .ctx = null };
        };
    }
};

/// `target_layer < 0`: writes at every layer in the requested regime.
pub fn allLayers(a: *const Armed) bool {
    return a.target_layer < 0;
}

/// `layer_idx`'s attention/MLP deltas are ablated.
pub fn hitsLayer(a: *const Armed, layer_idx: usize) bool {
    const li: i32 = @intCast(layer_idx);
    if (a.target_layer >= 0) return a.target_layer == li;
    if (a.layer_lo >= 0) {
        if (li < a.layer_lo) return false;
        if (a.layer_hi >= 0 and li > a.layer_hi) return false;
    }
    return true;
}

/// The embedding is ablated (`target_layer < 0`, band starting at or before layer 0).
pub fn hitsEmbedding(a: *const Armed) bool {
    return a.target_layer < 0 and a.layer_lo <= 0;
}

/// `layer_idx` OPENS a band that starts later than layer 0 (`target_layer < 0`, `layer_lo > 0`): the incoming
/// hyper-connection stream is flushed and projected whole before the layer runs.
pub fn bandEntryAt(a: *const Armed, layer_idx: usize) bool {
    return a.target_layer < 0 and a.layer_lo > 0 and @as(i32, @intCast(layer_idx)) == a.layer_lo;
}

const ArmRaw = struct {
    dirs_ctx: ?*anyopaque,
    gates_ctx: ?*anyopaque = null,
    injects_ctx: ?*anyopaque = null,
    strengths: []const f32,
    margins: []const f32 = &.{},
    sharps: []const f32 = &.{},
    rank: u32,
    target_layer: i32 = -1,
    layer_lo: i32 = -1,
    layer_hi: i32 = -1,
};

fn arm(gpa: std.mem.Allocator, s: mlx.mlx_stream, raw: ArmRaw, slots: c_int) !?Armed {
    if (raw.strengths.len == 0 or @as(c_int, @intCast(raw.strengths.len)) != slots) return error.AblationSlots;
    var any_nonzero = false;
    for (raw.strengths) |v| {
        if (!(v >= 0 and v <= 1)) return error.AblationStrength;
        if (v > 0) any_nonzero = true;
    }
    if (!any_nonzero) return null;
    const rank = raw.rank;
    if (rank < 1 or rank > MAX_RANK) return error.AblationRank;
    const dirs: mlx.mlx_array = .{ .ctx = raw.dirs_ctx orelse return error.AblationDirections };
    const dsh = mlx.getShape(dirs);
    if (dsh.len != 2 or dsh[0] != slots * @as(c_int, @intCast(rank))) return error.AblationDirections;
    const hidden = dsh[1];
    var a: Armed = .{
        .r = dirs,
        .params = .{ .ctx = null },
        .rank = rank,
        .slots = slots,
        .hidden = hidden,
        .target_layer = raw.target_layer,
        .layer_lo = raw.layer_lo,
        .layer_hi = raw.layer_hi,
    };
    errdefer a.deinit();
    var owned_n: usize = 0;
    if (mlx.mlx_array_dtype(dirs) != .float32) {
        var rf = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&rf, dirs, .float32, s));
        a.r = rf;
        a.owned[owned_n] = rf;
        owned_n += 1;
    }
    if (raw.gates_ctx) |gc| {
        const ga: mlx.mlx_array = .{ .ctx = gc };
        const gsh = mlx.getShape(ga);
        if (gsh.len != 2 or gsh[0] != slots or gsh[1] != hidden) return error.AblationGate;
        var gf = ga;
        if (mlx.mlx_array_dtype(ga) != .float32) {
            gf = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&gf, ga, .float32, s));
            a.owned[owned_n] = gf;
            owned_n += 1;
        }
        a.gate = gf;
    }
    if (raw.injects_ctx) |ic| {
        const ia: mlx.mlx_array = .{ .ctx = ic };
        const ish = mlx.getShape(ia);
        if (ish.len != 2 or ish[0] != slots or ish[1] != hidden) return error.AblationInject;
        var inf = ia;
        if (mlx.mlx_array_dtype(ia) != .float32) {
            inf = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&inf, ia, .float32, s));
            a.owned[owned_n] = inf;
            owned_n += 1;
        }
        a.inject = inf;
    }
    if (owned_n > 2) return error.AblationOverarmed;
    if (slots == 1) {
        const m0: f32 = if (raw.margins.len == 1) raw.margins[0] else 0.0;
        const sh0: f32 = if (raw.sharps.len == 1) raw.sharps[0] else 16.0;
        // Cached singleton: borrowed from ablate_proj's memo, never freed here.
        a.params = try ablate_proj.cachedParams1(raw.strengths[0], m0, sh0);
    } else {
        const n: usize = @intCast(slots);
        const pbuf = try gpa.alloc(f32, n * 3);
        defer gpa.free(pbuf);
        for (0..n) |k| {
            pbuf[k * 3 + 0] = raw.strengths[k];
            pbuf[k * 3 + 1] = if (raw.margins.len == n) raw.margins[k] else 0.0;
            pbuf[k * 3 + 2] = if (raw.sharps.len == n) raw.sharps[k] else 16.0;
        }
        const p = mlx.mlx_array_new_data(pbuf.ptr, &[_]c_int{ slots, 3 }, 2, .float32);
        if (p.ctx == null) return error.OutOfMemory;
        a.params = p;
        a.owned[owned_n] = p;
        owned_n += 1;
    }
    return a;
}

/// Arm one forward's ablation (`abi.Forward.ablation`), `slots` wide. Null = this forward runs unablated (no
/// nonzero strength, the common host decision before it ever arms a call).
pub fn armFromForward(gpa: std.mem.Allocator, s: mlx.mlx_stream, ab: *const abi.Ablation, slots: c_int) !?Armed {
    return arm(gpa, s, .{
        .dirs_ctx = ab.directions.ctx,
        .gates_ctx = if (ab.hasGates()) ab.gates.ctx else null,
        .injects_ctx = if (ab.hasInjects()) ab.injects.ctx else null,
        .strengths = ab.strengths.slice(),
        .margins = ab.marginsSlice(),
        .sharps = ab.sharpsSlice(),
        .rank = ab.rankCount(),
        .target_layer = ab.targetLayer(),
        .layer_lo = ab.layerLo(),
        .layer_hi = ab.layerHi(),
    }, slots);
}

/// Arm ONE slot of a multi-slot request: the serial per-slot decode loop runs `slots == 1` forwards, so slot
/// `i`'s direction rows (and gate/inject rows) are sliced into small owned arrays (freed by `Armed.deinit`) and
/// its strength/margin/sharp scalars stand alone (folded into the cached `params` singleton by `arm`).
pub fn armSlot(gpa: std.mem.Allocator, s: mlx.mlx_stream, ab: *const abi.Ablation, i: usize) !?Armed {
    const rank = ab.rankCount();
    const dirs: mlx.mlx_array = .{ .ctx = ab.directions.ctx };
    if (dirs.ctx == null) return error.AblationDirections;
    const dsh = mlx.getShape(dirs);
    if (dsh.len != 2) return error.AblationDirections;
    const hidden = dsh[1];
    var a: Armed = undefined;
    var r = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(r);
    try mlx.check(mlx.mlx_slice(
        &r,
        dirs,
        &[_]c_int{ @intCast(i * @as(usize, rank)), 0 },
        2,
        &[_]c_int{ @as(c_int, @intCast((i + 1) * @as(usize, rank))), hidden },
        2,
        &[_]c_int{ 1, 1 },
        2,
        s,
    ));
    var strengths_buf: [1]f32 = .{ab.strengths.slice()[i]};
    const ms = ab.marginsSlice();
    var margins_buf: [1]f32 = .{if (ms.len > i) ms[i] else 0.0};
    const shs = ab.sharpsSlice();
    var sharps_buf: [1]f32 = .{if (shs.len > i) shs[i] else 16.0};
    // Gate/inject rows sliced to `slots == 1` width: `arm` validates against its `slots`.
    var gate_row = mlx.mlx_array_new();
    var inject_row = mlx.mlx_array_new();
    var gate_used = false;
    var inject_used = false;
    defer {
        if (!gate_used) _ = mlx.mlx_array_free(gate_row);
        if (!inject_used) _ = mlx.mlx_array_free(inject_row);
    }
    if (ab.hasGates()) {
        try mlx.check(mlx.mlx_slice(&gate_row, .{ .ctx = ab.gates.ctx }, &[_]c_int{ @intCast(i), 0 }, 2, &[_]c_int{ @as(c_int, @intCast(i)) + 1, hidden }, 2, &[_]c_int{ 1, 1 }, 2, s));
        gate_used = true;
    }
    if (ab.hasInjects()) {
        try mlx.check(mlx.mlx_slice(&inject_row, .{ .ctx = ab.injects.ctx }, &[_]c_int{ @intCast(i), 0 }, 2, &[_]c_int{ @as(c_int, @intCast(i)) + 1, hidden }, 2, &[_]c_int{ 1, 1 }, 2, s));
        inject_used = true;
    }
    a = (try arm(gpa, s, .{
        .dirs_ctx = r.ctx,
        .gates_ctx = if (gate_used) gate_row.ctx else null,
        .injects_ctx = if (inject_used) inject_row.ctx else null,
        .strengths = strengths_buf[0..],
        .margins = margins_buf[0..],
        .sharps = sharps_buf[0..],
        .rank = rank,
        .target_layer = ab.targetLayer(),
        .layer_lo = ab.layerLo(),
        .layer_hi = ab.layerHi(),
    }, 1)) orelse return null;
    // Claim the slices: `arm` copied dtypes only when non-f32, so they may still be borrowed handles.
    try claim(&a, r);
    if (gate_used) try claim(&a, gate_row);
    if (inject_used) try claim(&a, inject_row);
    return a;
}

/// Arm ONE request profile across `lanes` merged batch rows (the MTP head's batched arm): the single-slot
/// direction/gate/inject rows are tiled per lane and the strength replicated, so every lane ablates alike.
pub fn armBroadcastForward(gpa: std.mem.Allocator, s: mlx.mlx_stream, ab: *const abi.Ablation, lanes: c_int) !?Armed {
    if (lanes <= 0) return error.AblationSlots;
    const rank = ab.rankCount();
    const dirs: mlx.mlx_array = .{ .ctx = ab.directions.ctx };
    if (dirs.ctx == null) return error.AblationDirections;
    const dsh = mlx.getShape(dirs);
    if (dsh.len != 2 or dsh[0] != @as(c_int, @intCast(rank))) return error.AblationDirections;
    var tiled_dirs = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(tiled_dirs);
    const reps = [_]c_int{ lanes, 1 };
    try mlx.check(mlx.mlx_tile(&tiled_dirs, dirs, &reps, 2, s));
    var tiled_gate = mlx.mlx_array_new();
    var tiled_inject = mlx.mlx_array_new();
    var gate_used = false;
    var inject_used = false;
    defer {
        if (!gate_used) _ = mlx.mlx_array_free(tiled_gate);
        if (!inject_used) _ = mlx.mlx_array_free(tiled_inject);
    }
    if (ab.hasGates()) {
        try mlx.check(mlx.mlx_tile(&tiled_gate, .{ .ctx = ab.gates.ctx }, &reps, 2, s));
        gate_used = true;
    }
    if (ab.hasInjects()) {
        try mlx.check(mlx.mlx_tile(&tiled_inject, .{ .ctx = ab.injects.ctx }, &reps, 2, s));
        inject_used = true;
    }
    const strengths = try gpa.alloc(f32, @intCast(lanes));
    defer gpa.free(strengths);
    @memset(strengths, ab.strengths.slice()[0]);
    var a = (try arm(gpa, s, .{
        .dirs_ctx = tiled_dirs.ctx,
        .gates_ctx = if (gate_used) tiled_gate.ctx else null,
        .injects_ctx = if (inject_used) tiled_inject.ctx else null,
        .strengths = strengths,
        .rank = rank,
        .target_layer = ab.targetLayer(),
        .layer_lo = ab.layerLo(),
        .layer_hi = ab.layerHi(),
    }, lanes)) orelse return null;
    try claim(&a, tiled_dirs);
    if (gate_used) try claim(&a, tiled_gate);
    if (inject_used) try claim(&a, tiled_inject);
    return a;
}

fn claim(a: *Armed, arr: mlx.mlx_array) !void {
    if (arr.ctx == a.r.ctx or (a.gate != null and arr.ctx == a.gate.?.ctx) or (a.inject != null and arr.ctx == a.inject.?.ctx)) return;
    for (&a.owned) |*o| if (o.ctx == null) {
        o.* = arr;
        return;
    };
    return error.AblationOverarmed;
}

/// Project the armed subspace out of `x` `[slots, ·, hidden]` in one fused dispatch (composed-MLX fallback on CPU
/// or unsupported widths). `x`'s batch must be exactly `slots`. The result is a NEW array in `x`'s dtype.
pub fn apply(x: mlx.mlx_array, a: *const Armed, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(x);
    if (sh.len != 3 or sh[0] != a.slots or sh[2] != a.hidden) return error.AblationShape;
    if (try ablate_proj.ablateProj(x, a.spec(), s)) |y| return y;
    return composeFallback(x, a, s);
}

fn composeFallback(x: mlx.mlx_array, a: *const Armed, s: mlx.mlx_stream) !mlx.mlx_array {
    const orig_dt = mlx.mlx_array_dtype(x);
    var xf = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(xf);
    if (orig_dt == .float32) {
        try mlx.check(mlx.mlx_array_set(&xf, x));
    } else {
        try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
    }
    const rc: c_int = @intCast(a.rank);
    // Effective strength: static `[slots, 1, 1]`, or gated `s * sigmoid(sharp * (x·g - margin))`.
    var eff_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eff_s);
    {
        var p = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(p);
        try mlx.check(mlx.mlx_slice(&p, a.params, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ a.slots, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var pr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(pr);
        try mlx.check(mlx.mlx_reshape(&pr, p, &[_]c_int{ a.slots, 1, 1 }, 3, s));
        if (a.gate) |g| {
            var g3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(g3);
            try mlx.check(mlx.mlx_reshape(&g3, g, &[_]c_int{ a.slots, 1, a.hidden }, 3, s));
            var xg = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xg);
            try mlx.check(mlx.mlx_multiply(&xg, xf, g3, s));
            var gdot = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gdot);
            try mlx.check(mlx.mlx_sum_axis(&gdot, xg, -1, true, s));
            var margin = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(margin);
            try mlx.check(mlx.mlx_slice(&margin, a.params, &[_]c_int{ 0, 1 }, 2, &[_]c_int{ a.slots, 2 }, 2, &[_]c_int{ 1, 1 }, 2, s));
            var margin3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(margin3);
            try mlx.check(mlx.mlx_reshape(&margin3, margin, &[_]c_int{ a.slots, 1, 1 }, 3, s));
            var shifted = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(shifted);
            try mlx.check(mlx.mlx_subtract(&shifted, gdot, margin3, s));
            var sharp = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sharp);
            try mlx.check(mlx.mlx_slice(&sharp, a.params, &[_]c_int{ 0, 2 }, 2, &[_]c_int{ a.slots, 3 }, 2, &[_]c_int{ 1, 1 }, 2, s));
            var sharp3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sharp3);
            try mlx.check(mlx.mlx_reshape(&sharp3, sharp, &[_]c_int{ a.slots, 1, 1 }, 3, s));
            var scaled = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scaled);
            try mlx.check(mlx.mlx_multiply(&scaled, shifted, sharp3, s));
            var sig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sig);
            try mlx.check(mlx.mlx_sigmoid(&sig, scaled, s));
            try mlx.check(mlx.mlx_multiply(&eff_s, pr, sig, s));
        } else {
            try mlx.check(mlx.mlx_array_set(&eff_s, pr));
        }
    }
    // `r` `[slots * rank, hidden]` -> `[slots, rank, hidden]`; project each rank row out.
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_array_set(&y, xf));
    var r3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r3);
    try mlx.check(mlx.mlx_reshape(&r3, a.r, &[_]c_int{ a.slots, rc, a.hidden }, 3, s));
    for (0..a.rank) |j| {
        const jc: c_int = @intCast(j);
        var rj = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rj);
        try mlx.check(mlx.mlx_slice(&rj, r3, &[_]c_int{ 0, jc, 0 }, 3, &[_]c_int{ a.slots, jc + 1, a.hidden }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        var proj = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(proj);
        try mlx.check(mlx.mlx_sum_axis(&proj, try productTmp(y, rj, s), -1, true, s));
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        try mlx.check(mlx.mlx_multiply(&sc, eff_s, proj, s));
        var delta = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(delta);
        try mlx.check(mlx.mlx_multiply(&delta, sc, rj, s));
        var next = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_subtract(&next, y, delta, s));
        _ = mlx.mlx_array_free(y);
        y = next;
    }
    if (a.inject) |inj| {
        var inj3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inj3);
        try mlx.check(mlx.mlx_reshape(&inj3, inj, &[_]c_int{ a.slots, 1, a.hidden }, 3, s));
        var term = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(term);
        try mlx.check(mlx.mlx_multiply(&term, eff_s, inj3, s));
        var next = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_add(&next, y, term, s));
        _ = mlx.mlx_array_free(y);
        y = next;
    }
    if (orig_dt == .float32) return y;
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, y, orig_dt, s));
    _ = mlx.mlx_array_free(y);
    return out;
}

fn productTmp(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&out, a, b, s));
    return out;
}

// ── tests ──

const testing = std.testing;

test "ablate: band predicates follow target_layer, layer_lo/hi semantics" {
    var a: Armed = .{ .r = .{}, .params = .{}, .rank = 1, .slots = 1, .hidden = 4 };
    defer a.deinit();
    // All layers, embedding included.
    try testing.expect(allLayers(&a) and hitsEmbedding(&a));
    try testing.expect(hitsLayer(&a, 0) and hitsLayer(&a, 63));
    try testing.expect(!bandEntryAt(&a, 0));
    // Band [4, 8]: no embedding, entry at 4, hits 4..8 only.
    a.layer_lo = 4;
    a.layer_hi = 8;
    try testing.expect(!hitsEmbedding(&a));
    try testing.expect(!hitsLayer(&a, 3));
    try testing.expect(hitsLayer(&a, 4) and hitsLayer(&a, 8));
    try testing.expect(!hitsLayer(&a, 9));
    try testing.expect(bandEntryAt(&a, 4));
    try testing.expect(!bandEntryAt(&a, 3) and !bandEntryAt(&a, 5));
    // Open-ended band [2, -1] hits to the end, entry at 2.
    a.layer_lo = 2;
    a.layer_hi = -1;
    try testing.expect(hitsLayer(&a, 2) and hitsLayer(&a, 100));
    try testing.expect(bandEntryAt(&a, 2));
    // Single layer 7: no band entry, no embedding, only 7.
    a.target_layer = 7;
    a.layer_lo = 2;
    try testing.expect(!allLayers(&a) and !hitsEmbedding(&a));
    try testing.expect(hitsLayer(&a, 7));
    try testing.expect(!hitsLayer(&a, 6) and !hitsLayer(&a, 8));
    try testing.expect(!bandEntryAt(&a, 7));
}

test "ablate: armFromForward validates strengths, rank, and directions" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var dirs = [_]f32{ 1, 0, 0, 1, 0, 1, 1, 1 }; // [2, 4]: two rows for slots * rank == 2
    const strengths = [_]f32{1.0};
    const d = mlx.mlx_array_new_data(&dirs, &[_]c_int{ 2, 4 }, 2, .float32);
    defer _ = mlx.mlx_array_free(d);
    const ab: abi.Ablation = .{
        .directions = .{ .ctx = d.ctx },
        .strengths = .of(&strengths),
        .rank = 2,
    };
    // Rank 2 with 2 rows means slots == 1.
    var a1 = (try armFromForward(testing.allocator, s, &ab, 1)).?;
    defer a1.deinit();
    try testing.expectEqual(@as(u32, 2), a1.rank);
    try testing.expectEqual(@as(c_int, 4), a1.hidden);
    // Wrong slot count: refused.
    try testing.expectError(error.AblationSlots, armFromForward(testing.allocator, s, &ab, 2));
    // Out-of-range strength: refused.
    const bad_strengths = [_]f32{1.5};
    var ab_bad = ab;
    ab_bad.strengths = .of(&bad_strengths);
    try testing.expectError(error.AblationStrength, armFromForward(testing.allocator, s, &ab_bad, 1));
    // Rank out of envelope: refused.
    const bad_rank: u32 = 9;
    var ab_rank = ab;
    ab_rank.rank = bad_rank;
    try testing.expectError(error.AblationRank, armFromForward(testing.allocator, s, &ab_rank, 1));
}

test "ablate: apply matches the per-rank composed projection on f32 and bf16" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var seeded = std.Random.DefaultPrng.init(7);
    const rand = seeded.random();
    // [1, 5, 6] f32 input, rank-3 subspace with strength 0.7.
    const b: c_int = 1;
    const seq: c_int = 5;
    const d: c_int = 6;
    const rank: u32 = 3;
    var rbuf: [rank_max * 6]f32 = undefined;
    orthonormal(&rbuf, 1, rank, 6, rand);
    var xbuf: [5 * 6]f32 = undefined;
    for (&xbuf) |*v| v.* = rand.float(f32) * 2 - 1;
    const x = mlx.mlx_array_new_data(&xbuf, &[_]c_int{ b, seq, d }, 3, .float32);
    defer _ = mlx.mlx_array_free(x);
    const r = mlx.mlx_array_new_data(&rbuf, &[_]c_int{ @as(c_int, @intCast(rank)), d }, 2, .float32);
    defer _ = mlx.mlx_array_free(r);
    const strengths = [_]f32{0.7};
    const ab: abi.Ablation = .{
        .directions = .{ .ctx = r.ctx },
        .strengths = .of(&strengths),
        .rank = rank,
    };
    var armed = (try armFromForward(testing.allocator, s, &ab, 1)).?;
    defer armed.deinit();
    const got = try apply(x, &armed, s);
    defer _ = mlx.mlx_array_free(got);
    // Reference: composed subtraction per rank row.
    var want = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(mlx.mlx_array_set(&want, x));
    const acc = try unitRows(1, rank, d, &rbuf);
    defer _ = mlx.mlx_array_free(acc);
    var wf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wf);
    try mlx.check(mlx.mlx_astype(&wf, want, .float32, s));
    for (0..rank) |j| {
        var rj = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rj);
        try mlx.check(mlx.mlx_slice(&rj, acc, &[_]c_int{ 0, @intCast(j), 0 }, 3, &[_]c_int{ 1, @as(c_int, @intCast(j)) + 1, d }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        var prod = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(prod);
        try mlx.check(mlx.mlx_multiply(&prod, wf, rj, s));
        var dot = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dot);
        try mlx.check(mlx.mlx_sum_axis(&dot, prod, -1, true, s));
        const sc = mlx.mlx_array_new_float(0.7);
        defer _ = mlx.mlx_array_free(sc);
        var scaled = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_multiply(&scaled, sc, dot, s));
        var delta = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(delta);
        try mlx.check(mlx.mlx_multiply(&delta, scaled, rj, s));
        var next = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_subtract(&next, wf, delta, s));
        _ = mlx.mlx_array_free(wf);
        wf = next;
    }
    const got_f = try toF32(got, s);
    defer _ = mlx.mlx_array_free(got_f);
    const max_diff = try maxAbsDiff(got_f, wf, s);
    try testing.expect(max_diff < 1e-5);
}

const rank_max = 8;

fn orthonormal(buf: []f32, slots: usize, rank: u32, d: usize, rand: std.Random) void {
    const r: usize = rank;
    for (0..slots) |sl| {
        for (0..r) |k| {
            const row = buf[(sl * r + k) * d ..][0..d];
            for (row) |*v| v.* = rand.float(f32) * 2 - 1;
            for (0..k) |prev| {
                const prow = buf[(sl * r + prev) * d ..][0..d];
                var dot: f64 = 0;
                for (row, prow) |rv, pv| dot += @as(f64, rv) * @as(f64, pv);
                const d32: f32 = @floatCast(dot);
                for (row, prow) |*rv, pv| rv.* -= d32 * pv;
            }
            var sq: f64 = 0;
            for (row) |rv| sq += @as(f64, rv) * @as(f64, rv);
            const inv: f32 = @floatCast(1.0 / @sqrt(sq));
            for (row) |*rv| rv.* *= inv;
        }
    }
}

fn unitRows(slots: c_int, rank: u32, d: c_int, buf: []const f32) !mlx.mlx_array {
    return mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ slots, @intCast(rank), d }, 3, .float32);
}

fn toF32(x: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, x, .float32, s));
    return out;
}

fn maxAbsDiff(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !f32 {
    var diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(diff);
    try mlx.check(mlx.mlx_subtract(&diff, a, b, s));
    var ad = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ad);
    try mlx.check(mlx.mlx_abs(&ad, diff, s));
    var mx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mx);
    try mlx.check(mlx.mlx_max(&mx, ad, false, s));
    try mlx.check(mlx.mlx_array_eval(mx));
    var val: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&val, mx));
    return val;
}
