//! Fused single-dispatch Metal kernels for directional / adaptive multi-rank subspace ablation:
//!   - `ablateProj`: `y = x - eff_s * sum_{j=0}^{rank-1} (x · r_j) * r_j (+ eff_s * inject)` in one dispatch.
//!   - `addNormAblate`: fuses rank-k ablation with residual add + next block's RMSNorm in one dispatch
//!     (either `ablate(delta) + h` for all-layer/band ablation, or `ablate(h + delta)` for single-layer/band-entry).
//! Supports rank 1..8, bf16/f16/f32, static and adaptive+inject modes, single-slot and batched rows.
const std = @import("std");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const add_norm = @import("add_norm.zig");

pub const ABLATE_PROJ_SOURCE = kernelSource("kernels/norms/ablate_proj.metal");
pub const ADD_NORM_ABLATE_SOURCE = kernelSource("kernels/norms/add_norm_ablate.metal");

pub const MAX_RANK: u32 = 8;

/// Per-slot ablation parameters passed to the fused kernels:
/// `r` is `[B * rank, D]` f32 (orthonormal basis rows per slot); `gate`, `inject` are `[B, D]` f32;
/// `params` is `[B, 3]` f32 (`{strength, margin, sharp}`).
pub const Spec = struct {
    r: mlx.mlx_array,
    params: mlx.mlx_array,
    gate: ?mlx.mlx_array = null,
    inject: ?mlx.mlx_array = null,
    rank: u32 = 1,
};

const ProjCfgKey = struct {
    b: c_int,
    s: c_int,
    d: c_int,
    tn: c_int,
    dt: mlx.mlx_dtype,
    rank: u32,
    has_gate: bool,
    has_inj: bool,
};

const AddNormCfgKey = struct {
    b: c_int,
    s: c_int,
    d: c_int,
    tn: c_int,
    dt: mlx.mlx_dtype,
    rank: u32,
    has_gate: bool,
    has_inj: bool,
    ablate_sum: bool,
};

var proj_kernel: ?mlx.mlx_fast_metal_kernel = null;
var proj_keys: [4]?ProjCfgKey = @splat(null);
var proj_cfgs: [4]mlx.mlx_fast_metal_kernel_config = @splat(.{ .ctx = null });
var proj_next: usize = 0;

var an_kernel: ?mlx.mlx_fast_metal_kernel = null;
var an_keys: [4]?AddNormCfgKey = @splat(null);
var an_cfgs: [4]mlx.mlx_fast_metal_kernel_config = @splat(.{ .ctx = null });
var an_next: usize = 0;

var looped_ok: ?bool = null;

const Params1Key = struct { s: u32, m: u32, sh: u32 };
var params1_keys: [4]?Params1Key = @splat(null);
var memo_params1: [4]mlx.mlx_array = @splat(.{ .ctx = null });
var params1_next: usize = 0;

/// Cached `[1, 3]` f32 `{ strength, margin, sharp }` for single-slot forwards (zero per-token upload).
/// Borrowed from the cache: callers must not free the returned handle.
pub fn cachedParams1(s: f32, margin: f32, sharp: f32) !mlx.mlx_array {
    const key: Params1Key = .{
        .s = @bitCast(s),
        .m = @bitCast(margin),
        .sh = @bitCast(sharp),
    };
    for (params1_keys, memo_params1) |k, a| {
        if (k != null and std.meta.eql(k.?, key)) return a;
    }
    const vals = [_]f32{ s, margin, sharp };
    const arr = mlx.mlx_array_new_data(&vals, &[_]c_int{ 1, 3 }, 2, .float32);
    if (arr.ctx == null) return error.OutOfMemory;
    const slot = params1_next % memo_params1.len;
    params1_next +%= 1;
    if (memo_params1[slot].ctx != null) _ = mlx.mlx_array_free(memo_params1[slot]);
    params1_keys[slot] = key;
    memo_params1[slot] = arr;
    return arr;
}

/// Multiple of 32 in `[32, 1024]` so every simdgroup in the threadgroup has all 32 lanes active.
fn threadsFor(d: c_int) ?c_int {
    if (d <= 0 or d > 16384) return null;
    if (d <= 4096) {
        const raw = @divTrunc(d + 3, 4);
        return @min(@as(c_int, 1024), @max(@as(c_int, 32), @divTrunc(raw + 31, 32) * 32));
    }
    return if (looped_ok == false) null else 1024;
}

pub fn eligible(d: c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) bool {
    if (!mlx.streamIsGpu(s)) return false;
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return false;
    return threadsFor(d) != null;
}

fn validateSpec(b: c_int, d: c_int, spec: Spec) bool {
    if (spec.r.ctx == null or spec.params.ctx == null) return false;
    if (spec.rank < 1 or spec.rank > MAX_RANK) return false;
    if (mlx.mlx_array_dtype(spec.r) != .float32 or mlx.mlx_array_dtype(spec.params) != .float32) return false;
    const rsh = mlx.getShape(spec.r);
    if (rsh.len != 2 or rsh[0] != b * @as(c_int, @intCast(spec.rank)) or rsh[1] != d) return false;
    const psh = mlx.getShape(spec.params);
    if (psh.len != 2 or psh[0] != b or psh[1] != 3) return false;
    if (spec.gate) |g| {
        const gsh = mlx.getShape(g);
        if (mlx.mlx_array_dtype(g) != .float32 or gsh.len != 2 or gsh[0] != b or gsh[1] != d) return false;
    }
    if (spec.inject) |inj| {
        const ish = mlx.getShape(inj);
        if (mlx.mlx_array_dtype(inj) != .float32 or ish.len != 2 or ish[0] != b or ish[1] != d) return false;
    }
    return true;
}

fn makeKernel(name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, src, "", true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn getProjConfig(key: ProjCfgKey, shape: []const c_int) !mlx.mlx_fast_metal_kernel_config {
    for (proj_keys, proj_cfgs) |k, c| {
        if (k != null and std.meta.eql(k.?, key)) return c;
    }
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, shape.ptr, shape.len, key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, key.tn * key.b * key.s, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, key.tn, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "D", key.d));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TN", key.tn));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "RANK", @intCast(key.rank)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HAS_GATE", @intFromBool(key.has_gate)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HAS_INJ", @intFromBool(key.has_inj)));
    const slot = proj_next % proj_cfgs.len;
    proj_next +%= 1;
    if (proj_cfgs[slot].ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(proj_cfgs[slot]);
    proj_keys[slot] = key;
    proj_cfgs[slot] = c;
    return c;
}

fn getAddNormConfig(key: AddNormCfgKey, shape: []const c_int) !mlx.mlx_fast_metal_kernel_config {
    for (an_keys, an_cfgs) |k, c| {
        if (k != null and std.meta.eql(k.?, key)) return c;
    }
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, shape.ptr, shape.len, key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, shape.ptr, shape.len, key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, key.tn * key.b * key.s, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, key.tn, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", key.dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "D", key.d));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TN", key.tn));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "RANK", @intCast(key.rank)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HAS_GATE", @intFromBool(key.has_gate)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "HAS_INJ", @intFromBool(key.has_inj)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ABLATE_SUM", @intFromBool(key.ablate_sum)));
    const slot = an_next % an_cfgs.len;
    an_next +%= 1;
    if (an_cfgs[slot].ctx != null) _ = mlx.mlx_fast_metal_kernel_config_free(an_cfgs[slot]);
    an_keys[slot] = key;
    an_cfgs[slot] = c;
    return c;
}

/// Fused directional/adaptive ablation on `x` `[B, S, D]` -> `[B, S, D]` in `x`'s dtype.
/// Returns null outside the Metal envelope (CPU stream, unsupported dtype/shape/width).
pub fn ablateProj(x: mlx.mlx_array, spec: Spec, s: mlx.mlx_stream) !?mlx.mlx_array {
    const sh = mlx.getShape(x);
    if (sh.len != 3 or sh[0] <= 0 or sh[1] <= 0) return null;
    const dt = mlx.mlx_array_dtype(x);
    if (!eligible(sh[2], dt, s)) return null;
    if (!validateSpec(sh[0], sh[2], spec)) return null;
    if (proj_kernel == null) {
        proj_kernel = try makeKernel(
            "msv_ablate_proj",
            &[_][*:0]const u8{ "X", "R", "P", "G", "INJ" },
            &[_][*:0]const u8{"Y"},
            ABLATE_PROJ_SOURCE,
        );
    }
    const tn = threadsFor(sh[2]).?;
    const key: ProjCfgKey = .{
        .b = sh[0],
        .s = sh[1],
        .d = sh[2],
        .tn = tn,
        .dt = dt,
        .rank = spec.rank,
        .has_gate = spec.gate != null,
        .has_inj = spec.inject != null,
    };
    const cfg = try getProjConfig(key, sh);
    const arrs = [_]mlx.mlx_array{ x, spec.r, spec.params, spec.gate orelse spec.r, spec.inject orelse spec.r };
    const v = mlx.mlx_vector_array_new_data(&arrs, arrs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, proj_kernel.?, v, cfg, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, o, 0));
    if (tn > 256 and looped_ok == null and !mlx.errorPending()) {
        _ = mlx.mlx_eval(o);
        if (mlx.takeErrorIf("maximum allowed threads per threadgroup")) {
            looped_ok = false;
            _ = mlx.mlx_array_free(out);
            return null;
        }
        if (!mlx.errorPending()) looped_ok = true;
    }
    return out;
}

/// Fused ablation + residual add + RMSNorm in ONE dispatch:
///   `ablate_sum == false`: `h_new = h + ablate(x); hn = rmsnorm(h_new) * w`
///   `ablate_sum == true`:  `h_new = ablate(h + x); hn = rmsnorm(h_new) * w`
/// `h`, `x`: `[B, S, D]` in `bf16`/`f16`/`f32`; `w`: `[D]` in the same dtype; `eps`: 0-d f32.
/// Returns null outside the Metal envelope.
pub fn addNormAblate(
    h: mlx.mlx_array,
    x: mlx.mlx_array,
    w: mlx.mlx_array,
    eps: mlx.mlx_array,
    spec: Spec,
    ablate_sum: bool,
    s: mlx.mlx_stream,
) !?add_norm.Out {
    const sh = mlx.getShape(h);
    if (sh.len != 3 or sh[0] <= 0 or sh[1] <= 0) return null;
    const dt = mlx.mlx_array_dtype(h);
    if (!eligible(sh[2], dt, s)) return null;
    if (mlx.mlx_array_dtype(x) != dt or mlx.mlx_array_dtype(w) != dt) return null;
    const xsh = mlx.getShape(x);
    if (!std.mem.eql(c_int, sh, xsh)) return null;
    const wsh = mlx.getShape(w);
    if (wsh.len != 1 or wsh[0] != sh[2]) return null;
    if (!validateSpec(sh[0], sh[2], spec)) return null;
    if (an_kernel == null) {
        an_kernel = try makeKernel(
            "msv_add_norm_ablate",
            &[_][*:0]const u8{ "H", "X", "W", "eps", "R", "P", "G", "INJ" },
            &[_][*:0]const u8{ "H_NEW", "HN" },
            ADD_NORM_ABLATE_SOURCE,
        );
    }
    const tn = threadsFor(sh[2]).?;
    const key: AddNormCfgKey = .{
        .b = sh[0],
        .s = sh[1],
        .d = sh[2],
        .tn = tn,
        .dt = dt,
        .rank = spec.rank,
        .has_gate = spec.gate != null,
        .has_inj = spec.inject != null,
        .ablate_sum = ablate_sum,
    };
    const cfg = try getAddNormConfig(key, sh);
    const arrs = [_]mlx.mlx_array{ h, x, w, eps, spec.r, spec.params, spec.gate orelse spec.r, spec.inject orelse spec.r };
    const v = mlx.mlx_vector_array_new_data(&arrs, arrs.len);
    defer _ = mlx.mlx_vector_array_free(v);
    var o = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(o);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&o, an_kernel.?, v, cfg, s));
    var out: add_norm.Out = .{ .h = mlx.mlx_array_new(), .normed = mlx.mlx_array_new() };
    errdefer {
        _ = mlx.mlx_array_free(out.h);
        _ = mlx.mlx_array_free(out.normed);
    }
    try mlx.check(mlx.mlx_vector_array_get(&out.h, o, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.normed, o, 1));
    if (tn > 256 and looped_ok == null and !mlx.errorPending()) {
        _ = mlx.mlx_eval(o);
        if (mlx.takeErrorIf("maximum allowed threads per threadgroup")) {
            looped_ok = false;
            _ = mlx.mlx_array_free(out.h);
            _ = mlx.mlx_array_free(out.normed);
            return null;
        }
        if (!mlx.errorPending()) looped_ok = true;
    }
    return out;
}

// ── Tests ──

const ops = @import("../../../mlx/ops.zig");
const testing = std.testing;

fn refAblate(
    g: *ops.Graph,
    x: mlx.mlx_array,
    r: mlx.mlx_array,
    rank: u32,
    strengths: []const f32,
    gate: ?mlx.mlx_array,
    inject: ?mlx.mlx_array,
    margins: []const f32,
    sharps: []const f32,
) !mlx.mlx_array {
    const sh = mlx.getShape(x);
    const slots = sh[0];
    const hidden = sh[2];
    const orig_dt = ops.dtype(x);
    const xf = if (orig_dt == .float32) x else try g.astype(x, .float32);
    const s3 = try g.fromSlice(f32, strengths, &.{ slots, 1, 1 });
    const eff_s = if (gate) |gv| blk: {
        const g3 = try g.reshape(gv, &.{ slots, 1, hidden });
        const m3 = try g.fromSlice(f32, margins, &.{ slots, 1, 1 });
        const sh3 = try g.fromSlice(f32, sharps, &.{ slots, 1, 1 });
        const gdot = try g.sum(try g.mul(xf, g3), -1, true);
        break :blk try g.mul(s3, try g.sigmoid(try g.mul(try g.sub(gdot, m3), sh3)));
    } else s3;
    var y = xf;
    const r_all = try g.reshape(r, &.{ slots, @intCast(rank), hidden });
    for (0..rank) |j| {
        const jc: c_int = @intCast(j);
        const rj = try g.slice(r_all, &.{ 0, jc, 0 }, &.{ slots, jc + 1, hidden });
        const proj = try g.sum(try g.mul(xf, rj), -1, true);
        y = try g.sub(y, try g.mul(try g.mul(eff_s, proj), rj));
    }
    if (inject) |iv| {
        const inj3 = try g.reshape(iv, &.{ slots, 1, hidden });
        y = try g.add(y, try g.mul(eff_s, inj3));
    }
    return if (orig_dt == .float32) y else g.astype(y, orig_dt);
}

fn maxAbsDiff(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !f32 {
    var af = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(af);
    var bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bf);
    try mlx.check(mlx.mlx_astype(&af, a, .float32, s));
    try mlx.check(mlx.mlx_astype(&bf, b, .float32, s));
    var diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(diff);
    try mlx.check(mlx.mlx_subtract(&diff, af, bf, s));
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

fn makeOrthonormalSubspaces(g: *ops.Graph, slots: c_int, rank: u32, d: c_int, seed: u64) !mlx.mlx_array {
    const r_u: usize = @intCast(rank);
    const d_u: usize = @intCast(d);
    const s_u: usize = @intCast(slots);
    const buf = try testing.allocator.alloc(f32, s_u * r_u * d_u);
    defer testing.allocator.free(buf);
    for (0..s_u) |sl| {
        for (0..r_u) |k| {
            const row = buf[(sl * r_u + k) * d_u ..][0..d_u];
            for (0..d_u) |j| {
                row[j] = @floatCast(@sin(@as(f64, @floatFromInt((j + 1) * (sl + 1) + (k + 1) * 31 + seed)) * 0.137 + @as(f64, @floatFromInt(k * k)) * 0.71));
            }
            for (0..k) |prev| {
                const prow = buf[(sl * r_u + prev) * d_u ..][0..d_u];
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
    return g.fromSlice(f32, buf, &.{ slots * @as(c_int, @intCast(rank)), d });
}

fn makeUnitRows(g: *ops.Graph, slots: c_int, d: c_int, seed: u64) !mlx.mlx_array {
    return makeOrthonormalSubspaces(g, slots, 1, d, seed);
}

fn makeRand(g: *ops.Graph, shape: []const c_int, dt: mlx.mlx_dtype, seed: u64, scale: f32) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_random_normal(&f, shape.ptr, shape.len, .float32, 0.0, scale, key, g.s));
    if (dt == .float32) {
        var out = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&out, f));
        return g.adopt(out);
    }
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&out, f, dt, g.s));
    return g.adopt(out);
}

test "ablateProj matches unfused reference across dtypes, widths, modes, and batched shapes" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const cases = [_]struct { b: c_int, seq: c_int, d: c_int, dt: mlx.mlx_dtype, tol: f32 }{
        .{ .b = 1, .seq = 1, .d = 4, .dt = .float32, .tol = 1e-5 },
        .{ .b = 1, .seq = 1, .d = 2048, .dt = .bfloat16, .tol = 1e-4 },
        .{ .b = 1, .seq = 16, .d = 5120, .dt = .bfloat16, .tol = 1e-4 },
        .{ .b = 1, .seq = 4, .d = 2048, .dt = .float16, .tol = 1e-4 },
        .{ .b = 1, .seq = 4, .d = 5120, .dt = .float32, .tol = 1e-4 },
        .{ .b = 4, .seq = 1, .d = 2048, .dt = .bfloat16, .tol = 1e-4 },
        .{ .b = 2, .seq = 3, .d = 256, .dt = .float32, .tol = 1e-5 },
    };
    for (cases, 0..) |tc, ci| {
        var g = ops.Graph.init(testing.allocator, s);
        defer g.deinit();
        const x = try makeRand(&g, &.{ tc.b, tc.seq, tc.d }, tc.dt, 100 + ci, 2.0);
        const r = try makeUnitRows(&g, tc.b, tc.d, 200 + ci);
        const gate = try makeUnitRows(&g, tc.b, tc.d, 300 + ci);
        const inj = try makeUnitRows(&g, tc.b, tc.d, 400 + ci);

        var strengths_buf: [4]f32 = .{ 1.0, 0.5, 0.0, 0.8 };
        var margins_buf: [4]f32 = .{ 0.2, -0.5, 0.0, -100.0 };
        var sharps_buf: [4]f32 = .{ 16.0, 8.0, 16.0, 16.0 };
        const ub: usize = @intCast(tc.b);
        var pbuf: [12]f32 = undefined;
        for (0..ub) |k| {
            pbuf[k * 3 + 0] = strengths_buf[k];
            pbuf[k * 3 + 1] = margins_buf[k];
            pbuf[k * 3 + 2] = sharps_buf[k];
        }
        const params = try g.fromSlice(f32, pbuf[0 .. ub * 3], &.{ tc.b, 3 });

        // 1. Static ablation (including strength < 1 and 0 in multi-slot)
        const ref_static = try refAblate(&g, x, r, 1, strengths_buf[0..ub], null, null, margins_buf[0..ub], sharps_buf[0..ub]);
        const got_static = (try ablateProj(x, .{ .r = r, .params = params }, s)) orelse return error.Declined;
        defer _ = mlx.mlx_array_free(got_static);
        const d_static = try maxAbsDiff(ref_static, got_static, s);
        if (d_static > tc.tol) {
            std.debug.print("ablateProj static diff={d} (tol={d}) at b={d} s={d} d={d}\n", .{ d_static, tc.tol, tc.b, tc.seq, tc.d });
        }
        try testing.expect(d_static <= tc.tol);

        // 2. Adaptive + inject
        const ref_adapt = try refAblate(&g, x, r, 1, strengths_buf[0..ub], gate, inj, margins_buf[0..ub], sharps_buf[0..ub]);
        const got_adapt = (try ablateProj(x, .{ .r = r, .params = params, .gate = gate, .inject = inj }, s)) orelse return error.Declined;
        defer _ = mlx.mlx_array_free(got_adapt);
        const d_adapt = try maxAbsDiff(ref_adapt, got_adapt, s);
        if (d_adapt > tc.tol) {
            std.debug.print("ablateProj adapt diff={d} (tol={d}) at b={d} s={d} d={d}\n", .{ d_adapt, tc.tol, tc.b, tc.seq, tc.d });
        }
        try testing.expect(d_adapt <= tc.tol);
    }
}

test "ablateProj and addNormAblate multi-rank 1..8 orthonormal subspace parity across dtypes and modes" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const eps = mlx.mlx_array_new_float(1e-6);
    defer _ = mlx.mlx_array_free(eps);
    const ranks = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const shapes = [_]struct { b: c_int, seq: c_int, d: c_int, dt: mlx.mlx_dtype }{
        .{ .b = 1, .seq = 1, .d = 2048, .dt = .bfloat16 },
        .{ .b = 1, .seq = 4, .d = 5120, .dt = .bfloat16 },
        .{ .b = 2, .seq = 2, .d = 256, .dt = .float32 },
        .{ .b = 1, .seq = 2, .d = 1024, .dt = .float16 },
    };
    for (ranks) |rank| {
        for (shapes, 0..) |tc, si| {
            var g = ops.Graph.init(testing.allocator, s);
            defer g.deinit();
            const h = try makeRand(&g, &.{ tc.b, tc.seq, tc.d }, tc.dt, 1100 + rank * 17 + si, 1.5);
            const x = try makeRand(&g, &.{ tc.b, tc.seq, tc.d }, tc.dt, 1200 + rank * 17 + si, 2.0);
            const w = try makeRand(&g, &.{tc.d}, tc.dt, 1300 + si, 1.0);
            const r = try makeOrthonormalSubspaces(&g, tc.b, rank, tc.d, 1400 + rank * 31 + si);
            const gate = try makeUnitRows(&g, tc.b, tc.d, 1500 + si);
            const inj = try makeUnitRows(&g, tc.b, tc.d, 1600 + si);
            var strengths_buf: [2]f32 = .{ 1.0, 0.6 };
            var margins_buf: [2]f32 = .{ 0.1, -0.4 };
            var sharps_buf: [2]f32 = .{ 16.0, 10.0 };
            const ub: usize = @intCast(tc.b);
            var pbuf: [6]f32 = undefined;
            for (0..ub) |k| {
                pbuf[k * 3 + 0] = strengths_buf[k];
                pbuf[k * 3 + 1] = margins_buf[k];
                pbuf[k * 3 + 2] = sharps_buf[k];
            }
            const params = try g.fromSlice(f32, pbuf[0 .. ub * 3], &.{ tc.b, 3 });

            const proj_tol: f32 = if (tc.dt == .bfloat16) 0.04 else if (tc.dt == .float16) 0.005 else 1e-4;
            // Static ablateProj
            const ref_p = try refAblate(&g, x, r, rank, strengths_buf[0..ub], null, null, margins_buf[0..ub], sharps_buf[0..ub]);
            const got_p = (try ablateProj(x, .{ .r = r, .params = params, .rank = rank }, s)) orelse return error.Declined;
            defer _ = mlx.mlx_array_free(got_p);
            try testing.expect((try maxAbsDiff(ref_p, got_p, s)) <= proj_tol);

            // Adaptive + inject addNormAblate (both ablate_delta and ablate_sum)
            for ([_]bool{ false, true }) |ablate_sum| {
                const ref_h = if (ablate_sum)
                    try refAblate(&g, try g.add(h, x), r, rank, strengths_buf[0..ub], gate, inj, margins_buf[0..ub], sharps_buf[0..ub])
                else
                    try g.add(h, try refAblate(&g, x, r, rank, strengths_buf[0..ub], gate, inj, margins_buf[0..ub], sharps_buf[0..ub]));
                const ref_n = try g.rmsNorm(ref_h, w, 1e-6);
                const got = (try addNormAblate(h, x, w, eps, .{ .r = r, .params = params, .gate = gate, .inject = inj, .rank = rank }, ablate_sum, s)) orelse return error.Declined;
                defer _ = mlx.mlx_array_free(got.h);
                defer _ = mlx.mlx_array_free(got.normed);
                try testing.expect((try maxAbsDiff(ref_h, got.h, s)) <= proj_tol);
                try testing.expect((try maxAbsDiff(ref_n, got.normed, s)) <= proj_tol);
            }
        }
    }
}

test "addNormAblate matches unfused reference for both ablate_delta and ablate_sum modes" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const eps = mlx.mlx_array_new_float(1e-6);
    defer _ = mlx.mlx_array_free(eps);
    const cases = [_]struct { b: c_int, seq: c_int, d: c_int, dt: mlx.mlx_dtype, tol: f32 }{
        .{ .b = 1, .seq = 1, .d = 2048, .dt = .bfloat16, .tol = 1e-4 },
        .{ .b = 1, .seq = 16, .d = 5120, .dt = .bfloat16, .tol = 1e-4 },
        .{ .b = 1, .seq = 1, .d = 5120, .dt = .float16, .tol = 1e-4 },
        .{ .b = 1, .seq = 4, .d = 512, .dt = .float32, .tol = 1e-5 },
        .{ .b = 4, .seq = 1, .d = 2048, .dt = .bfloat16, .tol = 1e-4 },
    };
    for (cases, 0..) |tc, ci| {
        var g = ops.Graph.init(testing.allocator, s);
        defer g.deinit();
        const h = try makeRand(&g, &.{ tc.b, tc.seq, tc.d }, tc.dt, 500 + ci, 2.0);
        const x = try makeRand(&g, &.{ tc.b, tc.seq, tc.d }, tc.dt, 600 + ci, 1.5);
        const w = try makeRand(&g, &.{tc.d}, tc.dt, 700 + ci, 1.0);
        const r = try makeUnitRows(&g, tc.b, tc.d, 800 + ci);
        const gate = try makeUnitRows(&g, tc.b, tc.d, 900 + ci);
        const inj = try makeUnitRows(&g, tc.b, tc.d, 1000 + ci);

        var strengths_buf: [4]f32 = .{ 0.75, 1.0, 0.0, 0.4 };
        var margins_buf: [4]f32 = .{ 0.1, -0.3, 0.0, 0.5 };
        var sharps_buf: [4]f32 = .{ 16.0, 12.0, 16.0, 16.0 };
        const ub: usize = @intCast(tc.b);
        var pbuf: [12]f32 = undefined;
        for (0..ub) |k| {
            pbuf[k * 3 + 0] = strengths_buf[k];
            pbuf[k * 3 + 1] = margins_buf[k];
            pbuf[k * 3 + 2] = sharps_buf[k];
        }
        const params = try g.fromSlice(f32, pbuf[0 .. ub * 3], &.{ tc.b, 3 });

        for ([_]bool{ false, true }) |ablate_sum| {
            for ([_]bool{ false, true }) |adaptive| {
                const ga: ?mlx.mlx_array = if (adaptive) gate else null;
                const ia: ?mlx.mlx_array = if (adaptive) inj else null;
                const ref_h = if (ablate_sum)
                    try refAblate(&g, try g.add(h, x), r, 1, strengths_buf[0..ub], ga, ia, margins_buf[0..ub], sharps_buf[0..ub])
                else
                    try g.add(h, try refAblate(&g, x, r, 1, strengths_buf[0..ub], ga, ia, margins_buf[0..ub], sharps_buf[0..ub]));
                const ref_n = try g.rmsNorm(ref_h, w, 1e-6);

                const got = (try addNormAblate(h, x, w, eps, .{ .r = r, .params = params, .gate = ga, .inject = ia }, ablate_sum, s)) orelse return error.Declined;
                defer _ = mlx.mlx_array_free(got.h);
                defer _ = mlx.mlx_array_free(got.normed);

                const dh = try maxAbsDiff(ref_h, got.h, s);
                const dn = try maxAbsDiff(ref_n, got.normed, s);
                // bf16 ULP at magnitude ~3 is ~0.0156; exact-bit parity holds except when dot-product
                // FP32 reduction order flips a bf16 tie boundary, so allow 1 ULP for bf16/f16.
                const tol: f32 = if (tc.dt == .bfloat16) 0.04 else if (tc.dt == .float16) 0.005 else tc.tol;
                if (dh > tol or dn > tol) {
                    std.debug.print("addNormAblate diff h={d} n={d} (tol={d}) b={d} s={d} d={d} sum={} adapt={}\n", .{ dh, dn, tol, tc.b, tc.seq, tc.d, ablate_sum, adaptive });
                }
                try testing.expect(dh <= tol);
                try testing.expect(dn <= tol);
            }
        }
    }
}
