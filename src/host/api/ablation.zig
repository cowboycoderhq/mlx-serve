//! Per-request directional ablation (Arditi et al. 2024): the profiles `--ablation-profiles` loads at launch, the key
//! `--ablation-key-file` names, and a request's `"ablation": {"profile", "strength"}` field resolved against them.
//! A profile is a directory: `manifest.json` plus `direction.safetensors`, one `[hidden]` direction normalized here.

const std = @import("std");
const log = @import("../../sdk/util/log.zig");
const keyfile = @import("../keyfile.zig");
const Request = @import("../../sdk/request/ablation.zig").Request;
const Conn = @import("../http/conn.zig").Conn;
const http_server = @import("../http/server.zig");
const LoadedModel = @import("../registry/registry.zig").LoadedModel;
const respond = @import("../http/respond.zig");
const errors = @import("../http/errors.zig");
const mlx_engine = @import("../engines/mlx.zig");
const GenRequest = @import("../gpu_thread/requests.zig").GenRequest;
const request_model = @import("request_model.zig");

pub const MAX_PROFILE_LEN: usize = 64;
pub const MAX_FEEDBACK_BYTES: usize = 1024;
pub const MAX_CONTEXT_BYTES: usize = 1024;

const manifest_format = "mlx-serve-ablation";
const manifest_version_v1 = 1;
const manifest_version_v2 = 2;
const max_rank = 8;
const min_key_len = 32;
const max_hidden = 1 << 16;

pub const Profile = struct {
    name: []const u8,
    /// Orthonormal unit directions `[rank * hidden]` (`[hidden]` when `rank == 1`); empty when the profile was refused.
    direction: []const f32 = &.{},
    /// Subspace rank in `[1, 8]` (`direction.len == rank * hidden_size`).
    rank: u32 = 1,
    /// Model hidden size declared by `manifest.json`.
    hidden_size: u32 = 0,
    /// Manifest version (`1` or `2`; cached `auto-*` profiles with `version < 2` auto-upgrade).
    version: u32 = 1,
    /// Optional adaptive gate vector `[hidden]` (Living Weights trigger); null = static ablation.
    gate: ?[]const f32 = null,
    /// Optional replacement injection vector `[hidden]`; null = pure erasure.
    inject: ?[]const f32 = null,
    /// Gate margin & sharpness for adaptive mode (defaults: 0.0, 16.0).
    margin: f32 = 0.0,
    /// Optional target layer (`>= 0`) for layer-localized residual steering; `< 0` = all layers / layer band.
    target_layer: i32 = -1,
    /// Optional inclusive layer band `[layer_lo, layer_hi]` (`>= 0` when `target_layer < 0`).
    layer_lo: i32 = -1,
    layer_hi: i32 = -1,
    sharp: f32 = 16.0,
    /// Lowercase hex sha256 of the exact `config.json` bytes of the pack the profile was computed on (the field name LoRA
    /// overlays use for the same binding).
    config_sha256: [64]u8 = @splat('0'),
    /// Content hash of the manifest and tensor bytes.
    hash: u64 = 0,
    /// Why the profile was refused at load; null = usable.
    refused: ?[]const u8 = null,
};
/// The profiles and the key digest. Read at launch; when `--ablation-live` is set, new/updated
/// profiles from `POST /v1/ablation/feedback` are appended into `arena` under `mu` (old slices
/// remain valid for any in-flight request).
pub const Set = struct {
    arena: std.heap.ArenaAllocator,
    profiles: []Profile,
    key_digest: [32]u8,
    profiles_dir: []const u8 = "",
    live_enabled: bool = false,
    router_model_dir: ?[]const u8 = null,
    mu: std.Io.Mutex = .init,

    pub fn deinit(self: *Set) void {
        self.arena.deinit();
    }

    pub fn find(self: *const Set, name: []const u8) ?*const Profile {
        for (self.profiles) |*p| if (std.mem.eql(u8, p.name, name)) return p;
        return null;
    }

    /// Hot-reload one profile directory `<profiles_dir>/<name>` into this Set under `mu`.
    pub fn upsertProfile(self: *Set, io: std.Io, name: []const u8) !*const Profile {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        const a = self.arena.allocator();
        const sub_path = try std.fs.path.join(a, &.{ self.profiles_dir, name });
        var sub = try std.Io.Dir.cwd().openDir(io, sub_path, .{});
        defer sub.close(io);
        const manifest = try sub.readFileAlloc(io, "manifest.json", a, .limited(1 << 16));
        const tensor = try sub.readFileAlloc(io, "direction.safetensors", a, .limited(64 << 20));
        const dup_name = try a.dupe(u8, name);
        const parsed = try parseProfile(a, dup_name, manifest, tensor);
        if (parsed.refused != null) return error.ProfileRefused;
        for (self.profiles) |*p| {
            if (std.mem.eql(u8, p.name, name)) {
                p.* = parsed;
                return p;
            }
        }
        const next = try a.alloc(Profile, self.profiles.len + 1);
        @memcpy(next[0..self.profiles.len], self.profiles);
        next[self.profiles.len] = parsed;
        self.profiles = next;
        return &self.profiles[self.profiles.len - 1];
    }

    /// Whether `presented` is the key: sha256 digests compared in constant time, so neither length nor content leaks.
    /// Both sides are trimmed on purpose: a header value excludes surrounding whitespace (RFC 9110 section 5.5) and the
    /// key file's trailing newline is dropped at load, so `key` and `key\n` are one key.
    pub fn keyMatches(self: *const Set, presented: []const u8) bool {
        return digestMatches(self.key_digest, presented);
    }

    pub fn digestMatches(digest: [32]u8, presented: []const u8) bool {
        var d: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(keyfile.trim(presented), &d, .{});
        return std.crypto.timing_safe.eql([32]u8, d, digest);
    }
};

pub const LaunchError = error{ AblationFlagsIncomplete, AblationKeyFileRefused, AblationProfilesUnreadable, OutOfMemory };

/// Both flags or neither; one alone is a launch error naming the missing one.
pub fn launch(gpa: std.mem.Allocator, io: std.Io, profiles_dir: ?[]const u8, key_file: ?[]const u8) LaunchError!?Set {
    if (profiles_dir == null and key_file == null) return null;
    if (profiles_dir == null or key_file == null) {
        log.err("[ablation] {s} needs {s} too\n", if (profiles_dir == null) .{ "--ablation-key-file", "--ablation-profiles" } else .{ "--ablation-profiles", "--ablation-key-file" });
        return error.AblationFlagsIncomplete;
    }
    var set: Set = .{ .arena = .init(gpa), .profiles = &.{}, .key_digest = undefined };
    errdefer set.deinit();
    set.key_digest = readKey(set.arena.allocator(), key_file.?) catch |e| {
        log.err("[ablation] key file {s} refused: {s}\n", .{ key_file.?, switch (e) {
            error.TooShort => "the key must be at least 32 bytes",
            error.Unsupported => "directional ablation needs a POSIX host",
            else => |other| keyfile.reason(other),
        } });
        return error.AblationKeyFileRefused;
    };
    set.profiles = loadProfiles(set.arena.allocator(), io, profiles_dir.?) catch {
        log.err("[ablation] profiles directory {s} is unreadable\n", .{profiles_dir.?});
        return error.AblationProfilesUnreadable;
    };
    set.profiles_dir = set.arena.allocator().dupe(u8, profiles_dir.?) catch return error.OutOfMemory;
    var usable: usize = 0;
    for (set.profiles) |p| {
        if (p.refused) |why| log.err("[ablation] profile '{s}' refused: {s}\n", .{ p.name, why }) else usable += 1;
    }
    if (usable == 0) log.warn("[ablation] no usable profile in {s}\n", .{profiles_dir.?});
    log.info("[ablation] enabled: {d} profile(s) from {s}\n", .{ usable, profiles_dir.? });
    return set;
}

pub const KeyError = keyfile.KeyError || error{TooShort};

/// The key file's sha256: a regular file the server's user owns, no group or other bits, at least 32 bytes trimmed.
pub fn readKey(a: std.mem.Allocator, path: []const u8) KeyError![32]u8 {
    const key = try keyfile.readTrimmedKey(a, path);
    defer {
        std.crypto.secureZero(u8, key);
        a.free(key);
    }
    if (key.len < min_key_len) return error.TooShort;
    var d: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(key, &d, .{});
    return d;
}

/// Every subdirectory with a `manifest.json`, in name order; a bad one is kept with the reason it was refused.
fn loadProfiles(a: std.mem.Allocator, io: std.Io, dir_path: []const u8) ![]Profile {
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var out: std.ArrayList(Profile) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .directory) continue;
        var sub = dir.openDir(io, entry.name, .{}) catch continue;
        defer sub.close(io);
        const manifest = sub.readFileAlloc(io, "manifest.json", a, .limited(1 << 16)) catch |e| switch (e) {
            error.FileNotFound => continue,
            else => {
                try out.append(a, .{ .name = try a.dupe(u8, entry.name), .refused = "manifest.json is unreadable" });
                continue;
            },
        };
        const tensor = sub.readFileAlloc(io, "direction.safetensors", a, .limited(64 << 20)) catch null;
        try out.append(a, try parseProfile(a, try a.dupe(u8, entry.name), manifest, tensor));
    }
    std.mem.sortUnstable(Profile, out.items, {}, struct {
        fn lt(_: void, x: Profile, y: Profile) bool {
            return std.mem.lessThan(u8, x.name, y.name);
        }
    }.lt);
    return out.items;
}

/// A profile from its manifest and tensor bytes; refused (with the reason) rather than failed.
pub fn parseProfile(a: std.mem.Allocator, name: []const u8, manifest: []const u8, tensor: ?[]const u8) !Profile {
    const parsed = std.json.parseFromSlice(std.json.Value, a, manifest, .{}) catch
        return .{ .name = name, .refused = "manifest.json is not JSON" };
    if (parsed.value != .object) return .{ .name = name, .refused = "manifest.json is not an object" };
    const root = parsed.value.object;
    const format = root.get("format") orelse .null;
    if (format != .string or !std.mem.eql(u8, format.string, manifest_format))
        return .{ .name = name, .refused = "manifest format is not " ++ manifest_format };
    const version = root.get("version") orelse .null;
    if (version != .integer or (version.integer != manifest_version_v1 and version.integer != manifest_version_v2))
        return .{ .name = name, .refused = "unknown manifest version" };
    const hidden = root.get("hidden_size") orelse .null;
    if (hidden != .integer or hidden.integer <= 0 or hidden.integer > max_hidden)
        return .{ .name = name, .refused = "hidden_size is missing or out of range" };
    const sha = root.get("base_config_sha256") orelse .null;
    if (sha != .string or sha.string.len != 64 or !isHex(sha.string))
        return .{ .name = name, .refused = "base_config_sha256 is missing or not 64 hex digits" };
    const bytes = tensor orelse return .{ .name = name, .refused = "direction.safetensors is missing" };
    var p: Profile = .{ .name = name, .version = @intCast(version.integer) };
    for (&p.config_sha256, sha.string) |*o, c| o.* = std.ascii.toLower(c);
    const hidden_u32: u32 = @intCast(hidden.integer);
    p.hidden_size = hidden_u32;
    const dir_sub = readSubspaceTensor(a, bytes, "direction", hidden_u32) catch |e| return .{ .name = name, .refused = switch (e) {
        error.ZeroDirection => "the direction is zero",
        error.ShapeMismatch => "the direction's shape is not [hidden_size] or [rank, hidden_size] (rank 1..8)",
        error.UnsupportedDtype => "the direction's dtype is not F32, F16 or BF16",
        error.OutOfMemory => return error.OutOfMemory,
        else => "direction.safetensors is malformed",
    } };
    p.direction = dir_sub.data;
    p.rank = dir_sub.rank;
    p.gate = readOptionalTensor(a, bytes, "gate", hidden_u32) catch |e| return .{ .name = name, .refused = switch (e) {
        error.ShapeMismatch => "the gate's shape is not [hidden_size]",
        error.UnsupportedDtype => "the gate's dtype is not F32, F16 or BF16",
        error.OutOfMemory => return error.OutOfMemory,
        else => "direction.safetensors gate tensor is malformed",
    } };
    p.inject = readOptionalTensor(a, bytes, "inject", hidden_u32) catch |e| return .{ .name = name, .refused = switch (e) {
        error.ShapeMismatch => "the inject's shape is not [hidden_size]",
        error.UnsupportedDtype => "the inject's dtype is not F32, F16 or BF16",
        error.OutOfMemory => return error.OutOfMemory,
        else => "direction.safetensors inject tensor is malformed",
    } };
    if (root.get("margin")) |mv| p.margin = switch (mv) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => return .{ .name = name, .refused = "manifest margin must be a number" },
    };
    if (root.get("sharp")) |sv| {
        const sh: f32 = switch (sv) {
            .float => |f| @floatCast(f),
            .integer => |i| @floatFromInt(i),
            else => return .{ .name = name, .refused = "manifest sharp must be a positive number" },
        };
        if (!(sh > 0)) return .{ .name = name, .refused = "manifest sharp must be positive" };
        p.sharp = sh;
    }
    if (root.get("layer")) |lv| {
        if (lv != .integer or lv.integer < 0 or lv.integer > 4096) return .{ .name = name, .refused = "manifest layer must be a non-negative integer" };
        p.target_layer = @intCast(lv.integer);
    }
    if (root.get("layer_lo")) |lv| {
        if (lv != .integer or lv.integer < -1 or lv.integer > 4096) return .{ .name = name, .refused = "manifest layer_lo must be an integer in [-1, 4096]" };
        p.layer_lo = @intCast(lv.integer);
    }
    if (root.get("layer_hi")) |lv| {
        if (lv != .integer or lv.integer < -1 or lv.integer > 4096) return .{ .name = name, .refused = "manifest layer_hi must be an integer in [-1, 4096]" };
        p.layer_hi = @intCast(lv.integer);
    }
    if (p.layer_lo >= 0 and p.layer_hi >= 0 and p.layer_lo > p.layer_hi)
        return .{ .name = name, .refused = "manifest layer_lo must be <= layer_hi" };
    if (p.layer_lo < 0 and p.layer_hi >= 0)
        return .{ .name = name, .refused = "manifest layer_hi requires layer_lo" };
    var h = std.hash.Wyhash.init(0);
    h.update(manifest);
    h.update(bytes);
    p.hash = h.final();
    return p;
}

fn isHex(s: []const u8) bool {
    for (s) |c| if (!std.ascii.isHex(c)) return false;
    return true;
}

const TensorError = error{ Malformed, ShapeMismatch, UnsupportedDtype, ZeroDirection, OutOfMemory };

const SubspaceTensor = struct {
    data: []f32,
    rank: u32,
};

/// Read a 1D `[hidden]` or 2D `[rank, hidden]` (`1 <= rank <= max_rank`) direction tensor from a safetensors
/// buffer and orthonormalize its rows via modified Gram-Schmidt in f64.
fn readSubspaceTensor(a: std.mem.Allocator, bytes: []const u8, key: []const u8, hidden: u32) TensorError!SubspaceTensor {
    if (bytes.len < 8) return error.Malformed;
    const hlen = std.mem.readInt(u64, bytes[0..8], .little);
    if (hlen > bytes.len - 8) return error.Malformed;
    const header = bytes[8..][0..@intCast(hlen)];
    const data = bytes[8 + @as(usize, @intCast(hlen)) ..];
    const parsed = std.json.parseFromSlice(std.json.Value, a, header, .{}) catch return error.Malformed;
    if (parsed.value != .object) return error.Malformed;
    const t = parsed.value.object.get(key) orelse return error.Malformed;
    if (t != .object) return error.Malformed;
    const dtype = t.object.get("dtype") orelse return error.Malformed;
    const shape = t.object.get("shape") orelse return error.Malformed;
    const offs = t.object.get("data_offsets") orelse return error.Malformed;
    if (dtype != .string or shape != .array or offs != .array or offs.array.items.len != 2) return error.Malformed;
    const dims = shape.array.items;
    var rank: u32 = 1;
    if (dims.len == 1) {
        if (dims[0] != .integer or dims[0].integer != hidden) return error.ShapeMismatch;
        rank = 1;
    } else if (dims.len == 2) {
        if (dims[0] != .integer or dims[1] != .integer) return error.Malformed;
        if (dims[0].integer < 1 or dims[0].integer > max_rank or dims[1].integer != hidden) return error.ShapeMismatch;
        rank = @intCast(dims[0].integer);
    } else {
        return error.ShapeMismatch;
    }
    const width: usize = if (std.mem.eql(u8, dtype.string, "F32")) 4 else if (std.mem.eql(u8, dtype.string, "F16") or std.mem.eql(u8, dtype.string, "BF16")) 2 else return error.UnsupportedDtype;
    const lo = offs.array.items[0];
    const hi = offs.array.items[1];
    if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer or hi.integer > data.len) return error.Malformed;
    const raw = data[@intCast(lo.integer)..@intCast(hi.integer)];
    const total: usize = @as(usize, rank) * @as(usize, hidden);
    if (raw.len != total * width) return error.ShapeMismatch;
    const out = try a.alloc(f32, total);
    for (out, 0..) |*o, i| {
        o.* = switch (width) {
            4 => @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little)),
            else => if (dtype.string[0] == 'B')
                @bitCast(@as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16)
            else
                @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)))),
        };
        if (!std.math.isFinite(o.*)) return error.Malformed;
    }
    // Modified Gram-Schmidt orthonormalization across rows (for rank == 1 this is exact unit normalization).
    const h_usize: usize = @intCast(hidden);
    for (0..rank) |r| {
        const row = out[r * h_usize ..][0..h_usize];
        for (0..r) |prev| {
            const prow = out[prev * h_usize ..][0..h_usize];
            var dot: f64 = 0;
            for (row, prow) |rv, pv| dot += @as(f64, rv) * @as(f64, pv);
            const d32: f32 = @floatCast(dot);
            for (row, prow) |*rv, pv| rv.* -= d32 * pv;
        }
        var norm: f64 = 0;
        for (row) |rv| norm += @as(f64, rv) * rv;
        if (norm < 1e-12) return error.ZeroDirection;
        const inv: f32 = @floatCast(1.0 / @sqrt(norm));
        for (row) |*rv| rv.* *= inv;
    }
    return .{ .data = out, .rank = rank };
}

fn readOptionalTensor(a: std.mem.Allocator, bytes: []const u8, key: []const u8, hidden: u32) TensorError!?[]f32 {
    return readTensorInner(a, bytes, key, hidden, false);
}

fn readTensorInner(a: std.mem.Allocator, bytes: []const u8, key: []const u8, hidden: u32, normalize: bool) TensorError!?[]f32 {
    if (bytes.len < 8) return error.Malformed;
    const hlen = std.mem.readInt(u64, bytes[0..8], .little);
    if (hlen > bytes.len - 8) return error.Malformed;
    const header = bytes[8..][0..@intCast(hlen)];
    const data = bytes[8 + @as(usize, @intCast(hlen)) ..];
    const parsed = std.json.parseFromSlice(std.json.Value, a, header, .{}) catch return error.Malformed;
    if (parsed.value != .object) return error.Malformed;
    const t = parsed.value.object.get(key) orelse return null;
    if (t != .object) return error.Malformed;
    const dtype = t.object.get("dtype") orelse return error.Malformed;
    const shape = t.object.get("shape") orelse return error.Malformed;
    const offs = t.object.get("data_offsets") orelse return error.Malformed;
    if (dtype != .string or shape != .array or offs != .array or offs.array.items.len != 2) return error.Malformed;
    var n: u64 = 1;
    for (shape.array.items) |d| {
        if (d != .integer or d.integer < 0) return error.Malformed;
        n = std.math.mul(u64, n, @intCast(d.integer)) catch return error.Malformed;
    }
    const dims = shape.array.items;
    const shaped = (dims.len == 1 or (dims.len == 2 and dims[0].integer == 1)) and n == hidden;
    if (!shaped) return error.ShapeMismatch;
    const width: usize = if (std.mem.eql(u8, dtype.string, "F32")) 4 else if (std.mem.eql(u8, dtype.string, "F16") or std.mem.eql(u8, dtype.string, "BF16")) 2 else return error.UnsupportedDtype;
    const lo = offs.array.items[0];
    const hi = offs.array.items[1];
    if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer or hi.integer > data.len) return error.Malformed;
    const raw = data[@intCast(lo.integer)..@intCast(hi.integer)];
    if (raw.len != hidden * width) return error.ShapeMismatch;
    const out = try a.alloc(f32, hidden);
    var norm: f64 = 0;
    for (out, 0..) |*o, i| {
        o.* = switch (width) {
            4 => @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little)),
            else => if (dtype.string[0] == 'B')
                @bitCast(@as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16)
            else
                @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)))),
        };
        if (!std.math.isFinite(o.*)) return error.Malformed;
        norm += @as(f64, o.*) * o.*;
    }
    if (normalize) {
        if (norm < 1e-12) return error.ZeroDirection;
        const inv: f32 = @floatCast(1.0 / @sqrt(norm));
        for (out) |*o| o.* *= inv;
    }
    return out;
}

/// The model a request runs on, as far as a profile cares.
pub const Served = struct {
    hidden: u32,
    /// The served plugin declares `Caps.ablation`.
    serves: bool,
    /// Lowercase hex sha256 of the pack's `config.json`; null when it could not be read.
    config_sha256: ?[64]u8,
};

/// A refusal: the HTTP status line and a message that never holds the key.
pub const Refusal = struct { status: []const u8, code: u16, msg: []const u8 };

pub const Outcome = union(enum) {
    /// Strength 0 runs as a standard request; the header still reports the profile.
    selected: Selected,
    refused: Refusal,
};

pub const Selected = struct {
    profile: *const Profile,
    strength: f32,

    pub fn request(self: Selected) Request {
        var h = std.hash.Wyhash.init(self.profile.hash);
        h.update(std.mem.asBytes(&self.strength));
        return .{
            .direction = self.profile.direction,
            .strength = self.strength,
            .key = h.final() | 1,
            .gate = self.profile.gate,
            .inject = self.profile.inject,
            .margin = self.profile.margin,
            .sharp = self.profile.sharp,
            .target_layer = self.profile.target_layer,
            .rank = self.profile.rank,
            .layer_lo = self.profile.layer_lo,
            .layer_hi = self.profile.layer_hi,
        };
    }
};

fn bad(msg: []const u8) Outcome {
    return .{ .refused = .{ .status = "400 Bad Request", .code = 400, .msg = msg } };
}

fn unauthorized(msg: []const u8) Outcome {
    return .{ .refused = .{ .status = "401 Unauthorized", .code = 401, .msg = msg } };
}

/// Resolves a request body's `ablation` field. Checked in order: enabled, key, shape, profile, model.
/// `msg_buf` holds a refusal message naming the profile; it outlives the returned outcome.
pub fn resolve(set: ?*const Set, v: std.json.Value, presented_key: ?[]const u8, served: Served, msg_buf: []u8) Outcome {
    const s = set orelse return bad("ablation is not enabled on this server");
    const key = presented_key orelse return unauthorized("ablation key missing (X-Ablation-Key header)");
    if (!s.keyMatches(key)) return unauthorized("ablation key rejected");
    if (v != .object) return bad("ablation must be an object {\"profile\": string, \"strength\": number}");
    var it = v.object.iterator();
    while (it.next()) |kv| {
        if (!std.mem.eql(u8, kv.key_ptr.*, "profile") and !std.mem.eql(u8, kv.key_ptr.*, "strength"))
            return bad(std.fmt.bufPrint(msg_buf, "unknown field 'ablation.{s}'", .{clip(kv.key_ptr.*)}) catch "unknown field in ablation");
    }
    const name_v = v.object.get("profile") orelse return bad("ablation.profile is required");
    if (name_v != .string) return bad("ablation.profile must be a string");
    const strength: f32 = if (v.object.get("strength")) |sv| switch (sv) {
        .float => |f| @floatCast(f),
        .integer => |i| if (i >= 0 and i <= 1) @floatFromInt(i) else -1,
        else => return bad("ablation.strength must be a number in [0, 1]"),
    } else 1.0;
    if (!(strength >= 0 and strength <= 1)) return bad("ablation.strength must be a number in [0, 1]");
    const name = name_v.string;
    const p = s.find(name) orelse return bad(std.fmt.bufPrint(msg_buf, "unknown ablation profile '{s}'", .{clip(name)}) catch "unknown ablation profile");
    if (p.refused) |why| return bad(std.fmt.bufPrint(msg_buf, "ablation profile '{s}' was refused at load: {s}", .{ p.name, why }) catch "ablation profile was refused at load");
    if (!served.serves) return bad("this model does not serve ablation");
    if (p.hidden_size != served.hidden) return bad(std.fmt.bufPrint(msg_buf, "ablation profile '{s}' is for another model (hidden size {d}, the model's is {d})", .{ p.name, p.hidden_size, served.hidden }) catch "ablation profile is for another model");
    const sha = served.config_sha256 orelse return bad("ablation: the model's config.json could not be read to check the profile");
    if (!std.mem.eql(u8, &sha, &p.config_sha256)) return bad(std.fmt.bufPrint(msg_buf, "ablation profile '{s}' is for another model (config.json digest differs)", .{p.name}) catch "ablation profile is for another model");
    return .{ .selected = .{ .profile = p, .strength = strength } };
}

fn clip(s: []const u8) []const u8 {
    return s[0..@min(s.len, 64)];
}

/// Lowercase hex sha256 of `lm`'s `config.json`, read and hashed once per load; a request racing the first one hashes
/// its own copy.
pub fn modelDigest(io: std.Io, lm: *LoadedModel) ?[64]u8 {
    if (lm.config_digest_state.load(.acquire) == 2) return lm.config_digest;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const path = std.fs.path.join(a, &.{ lm.path, "config.json" }) catch return null;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch return null;
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &h, .{});
    const d = std.fmt.bytesToHex(h, .lower);
    if (lm.config_digest_state.cmpxchgStrong(0, 1, .acquire, .monotonic) == null) {
        lm.config_digest = d;
        lm.config_digest_state.store(2, .release);
    }
    return d;
}

/// The `X-Ablation` response header line (CRLF-terminated) for `sel`; the profile name is a directory name the
/// operator chose, kept to header-safe bytes.
pub fn headerLine(buf: []u8, sel: Selected) []const u8 {
    var name_buf: [64]u8 = undefined;
    const name = clip(sel.profile.name);
    for (name, 0..) |c, i| name_buf[i] = if (c > 0x20 and c < 0x7f and c != ';') c else '_';
    return std.fmt.bufPrint(buf, "X-Ablation: profile={s}; strength={d:.3}; hash={x:0>16}\r\n", .{ name_buf[0..name.len], sel.strength, sel.profile.hash }) catch "";
}

/// Resolves a parsed body's `ablation` field for `conn`'s request on `lm`: a run or a strength-0 request sets the
/// conn's response header (and, for a run, `conn.ablation`); a refusal is returned for the caller to send.
pub fn forRequest(conn: *Conn, root: std.json.ObjectMap, lm: *LoadedModel) ?Refusal {
    const field = root.get("ablation") orelse return null;
    const set = if (http_server.g_ablation) |*s| s else null;
    const config = lm.config orelse return bad("this model does not serve ablation").refused;
    const serves = if (config.plugin) |pb| pb.parsed.caps.ablation else false;
    // The pack's config is read only for a request that holds the key (`resolve` checks it first).
    const authorized = if (set) |s| if (conn.ablation_key) |k| s.keyMatches(k) else false else false;
    const served: Served = .{
        .hidden = config.hidden_size,
        .serves = serves,
        .config_sha256 = if (authorized and serves) modelDigest(conn.io, lm) else null,
    };
    const sel = switch (resolve(set, field, conn.ablation_key, served, &conn.ablation_header)) {
        .refused => |r| {
            // The message may sit in the header buffer: keep it, but never send it as a header.
            conn.ablation_header_len = 0;
            return r;
        },
        .selected => |sel| sel,
    };
    if (sel.strength > 0) conn.ablation = sel.request();
    conn.ablation_header_len = headerLine(&conn.ablation_header, sel).len;
    log.info("[ablation] profile={s} strength={d:.3}{s}\n", .{ sel.profile.name, sel.strength, if (sel.strength == 0) " (standard run)" else "" });
    return null;
}

/// Whether a raw JSON body carries the field (the Ollama routes, which translate the body and would drop it).
pub fn bodyNamesAblation(a: std.mem.Allocator, body: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return false;
    defer parsed.deinit();
    return parsed.value == .object and parsed.value.object.get("ablation") != null;
}

/// The surfaces that do not serve the field refuse it rather than ignore it.
pub fn refuseOnSurface(root: std.json.ObjectMap) ?Refusal {
    if (root.get("ablation") == null) return null;
    return bad("ablation is served on /v1/chat/completions and /v1/completions only").refused;
}

/// Safe profile directory name: 1..64 ASCII `[a-zA-Z0-9_-]` (no path traversal).
pub fn isValidProfileName(name: []const u8) bool {
    if (name.len == 0 or name.len > MAX_PROFILE_LEN) return false;
    for (name) |c| {
        const ok = std.ascii.isAlphanumeric(c) or c == '_' or c == '-';
        if (!ok) return false;
    }
    return true;
}

const FeedbackJob = struct {
    lm: *LoadedModel,
    req: *const mlx_engine.AblationFeedbackReq,
    out: *mlx_engine.AblationExtractOut,
    err_name: ?[]const u8 = null,

    fn run(ctx_ptr: *anyopaque) void {
        const self: *FeedbackJob = @ptrCast(@alignCast(ctx_ptr));
        self.err_name = mlx_engine.api().ablation_feedback_loaded(self.lm, self.req, self.out);
    }
};

/// `POST /v1/ablation/feedback` — optional live adaptive profile extraction from user feedback.
/// Off unless `--ablation-live` is passed alongside `--ablation-profiles` and `--ablation-key-file`.
/// Runs strictly on the inference thread via `GenRequest` on the already-loaded model, writes only to
/// `<profiles_dir>/<profile>/`, and hot-reloads the profile into `http_server.g_ablation`.
pub fn handleFeedback(allocator: std.mem.Allocator, stream: *Conn, request_body: []const u8) !void {
    const set = if (http_server.g_ablation) |*s| s else {
        try errors.sendErrorResponse(allocator, stream, "403 Forbidden", "forbidden", "ablation is not enabled on this server", 403);
        return;
    };
    if (!set.live_enabled) {
        try errors.sendErrorResponse(allocator, stream, "403 Forbidden", "forbidden", "live ablation feedback is off; start server with --ablation-live", 403);
        return;
    }
    const key = stream.ablation_key orelse {
        try errors.sendErrorResponse(allocator, stream, "401 Unauthorized", "unauthorized", "ablation key missing (X-Ablation-Key header)", 401);
        return;
    };
    if (!set.keyMatches(key)) {
        try errors.sendErrorResponse(allocator, stream, "401 Unauthorized", "unauthorized", "ablation key rejected", 401);
        return;
    }

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, request_body, .{}) catch {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "request body must be valid JSON", 400);
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "request body must be a JSON object", 400);
        return;
    }
    const obj = parsed.value.object;

    const prof_v = obj.get("profile") orelse {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "missing required field 'profile'", 400);
        return;
    };
    if (prof_v != .string or !isValidProfileName(prof_v.string)) {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "'profile' must be 1..64 chars of [a-zA-Z0-9_-]", 400);
        return;
    }
    const fb_v = obj.get("feedback") orelse {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "missing required field 'feedback'", 400);
        return;
    };
    if (fb_v != .string or std.mem.trim(u8, fb_v.string, " \t\r\n").len == 0 or fb_v.string.len > MAX_FEEDBACK_BYTES) {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "'feedback' must be a non-empty string <= 1024 bytes", 400);
        return;
    }
    var context: []const u8 = "";
    if (obj.get("context")) |cv| {
        if (cv != .string or cv.string.len > MAX_CONTEXT_BYTES) {
            try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "'context' must be a string <= 1024 bytes", 400);
            return;
        }
        context = cv.string;
    }
    var margin: f32 = 0.5;
    if (obj.get("margin")) |mv| {
        const m: f32 = switch (mv) {
            .float => |f| @floatCast(f),
            .integer => |i| @floatFromInt(i),
            else => -1,
        };
        if (!(m >= 0 and m <= 4.0)) {
            try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "'margin' must be in [0, 4]", 400);
            return;
        }
        margin = m;
    }
    var sharp: f32 = 16.0;
    if (obj.get("sharp")) |sv| {
        const sh: f32 = switch (sv) {
            .float => |f| @floatCast(f),
            .integer => |i| @floatFromInt(i),
            else => -1,
        };
        if (!(sh >= 1.0 and sh <= 64.0)) {
            try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request", "'sharp' must be in [1, 64]", 400);
            return;
        }
        sharp = sh;
    }
    const req_model: []const u8 = if (obj.get("model")) |mv| (if (mv == .string) mv.string else "") else "";

    const sch = http_server.launch().global_scheduler orelse {
        try errors.sendErrorResponse(allocator, stream, "503 Service Unavailable", "scheduler_unavailable", "inference scheduler is not running", 503);
        return;
    };
    const lm = sch.ensureLoaded(req_model) catch |e| {
        try errors.sendEnsureLoadedError(allocator, stream, sch, req_model, e);
        return;
    };
    defer sch.release(lm);
    const cfg = lm.config orelse {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "unsupported_model", "this model does not serve ablation", 400);
        return;
    };
    const serves = if (cfg.plugin) |pb| pb.parsed.caps.ablation else false;
    if (!serves) {
        try errors.sendErrorResponse(allocator, stream, "400 Bad Request", "unsupported_model", "this model does not serve ablation", 400);
        return;
    }

    const out_dir = try std.fs.path.join(allocator, &.{ set.profiles_dir, prof_v.string });
    defer allocator.free(out_dir);

    const req: mlx_engine.AblationFeedbackReq = .{
        .io = stream.io,
        .allocator = allocator,
        .model_dir = lm.path,
        .out_dir = out_dir,
        .feedback = fb_v.string,
        .context = context,
        .margin = margin,
        .sharp = sharp,
    };
    var out: mlx_engine.AblationExtractOut = .{};
    var job: FeedbackJob = .{ .lm = lm, .req = &req, .out = &out };
    var gen_req: GenRequest = .{
        .ctx = &job,
        .run = FeedbackJob.run,
        .model = lm,
        .peak_bytes = (lm.bytes_on_disk orelse 0) + (512 << 20),
    };
    sch.runGeneration(&gen_req) catch |e| {
        try errors.sendErrorResponse(allocator, stream, "500 Internal Server Error", "extract_failed", @errorName(e), 500);
        return;
    };
    if (job.err_name) |err_name| {
        try errors.sendErrorResponse(allocator, stream, "500 Internal Server Error", "extract_failed", err_name, 500);
        return;
    }

    _ = set.upsertProfile(stream.io, prof_v.string) catch {
        try errors.sendErrorResponse(allocator, stream, "500 Internal Server Error", "reload_failed", "extracted profile could not be hot-reloaded", 500);
        return;
    };

    var buf: [384]u8 = undefined;
    const body = std.fmt.bufPrint(
        &buf,
        "{{\"profile\":\"{s}\",\"active\":true,\"adaptive\":true,\"layer\":{d},\"hidden\":{d},\"pos_count\":{d},\"neg_count\":{d},\"min_pos_score\":{d:.3},\"max_neg_score\":{d:.3}}}",
        .{ prof_v.string, out.layer, out.hidden, out.pos_count, out.neg_count, out.min_pos_score, out.max_neg_score },
    ) catch "{\"active\":true}";
    try respond.sendResponse(stream, "200 OK", "application/json", body);
}

pub const FeedbackKind = enum {
    none,
    needs_clarification,
    specific,
};

pub const clarification_instruction =
    "IMPORTANT — LIVE STEERING CLARIFICATION REQUIRED: The user's latest message is broad behavioral feedback without a specific context. " ++
    "Do NOT re-answer earlier questions yet. Instead, reply ONLY with 1-2 brief follow-up questions (ending in '?') asking: " ++
    "(1) which exact tasks or contexts this preference should apply to (e.g. code explanations, emails, all replies), and " ++
    "(2) what exact style/format they want.";

/// Classifies a user chat message for live behavioral steering:
/// - `.none`: normal prompt, pasted code block, or too long.
/// - `.needs_clarification`: behavioral feedback detected, but missing a concrete context/scope (e.g. "stop being so wordy").
/// - `.specific`: behavioral feedback with an explicit scope/context (e.g. "when explaining code, be more concise").
pub fn classifyUserFeedback(text: []const u8) FeedbackKind {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len < 12 or trimmed.len > MAX_FEEDBACK_BYTES) return .none;
    if (std.mem.indexOf(u8, trimmed, "```") != null) return .none;
    const behavior_phrases = [_][]const u8{
        "too wordy",
        "overly wordy",
        "less wordy",
        "too verbose",
        "overly verbose",
        "less verbose",
        "be more concise",
        "be concise",
        "more concise",
        "keep it short",
        "keep responses short",
        "be brief",
        "more brief",
        "be casual",
        "always start with",
        "always include",
        "always use ",
        "always give ",
        "always show ",
        "always end with",
        "always respond ",
        "always answer ",
        "never use ",
        "don't use ",
        "dont use ",
        "stop using ",
        "stop being so ",
        "stop being overly ",
        "don't be so ",
        "dont be so ",
        "from now on,",
        "from now on ",
        "always be more ",
        "always be less ",
        "never be so ",
        "too formal",
        "less formal",
        "too casual",
        "more direct",
    };
    var is_feedback = false;
    for (behavior_phrases) |needle| {
        if (containsAsciiIgnoreCase(trimmed, needle)) {
            is_feedback = true;
            break;
        }
    }
    if (!is_feedback) return .none;

    const scope_markers = [_][]const u8{
        "when ",
        "whenever ",
        "while ",
        "during ",
        "for code",
        "for emails",
        "for summaries",
        "for technical",
        "for recipes",
        "for sql",
        "in code",
        "about code",
        "explaining ",
        "describing ",
        "writing ",
        "reviewing ",
        "debugging ",
        "summarizing ",
        "answering ",
        "giving ",
        "on every ",
        "in all ",
    };
    for (scope_markers) |marker| {
        if (containsAsciiIgnoreCase(trimmed, marker)) return .specific;
    }
    return .needs_clarification;
}

pub fn detectUserFeedback(text: []const u8) bool {
    return classifyUserFeedback(text) != .none;
}

fn containsAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

pub const LiveAction = union(enum) {
    none,
    ask_clarification,
    apply_rules: []u8,
};

const MAX_LIVE_RULES: usize = 32;

fn sanitizeSingleLine(allocator: std.mem.Allocator, raw: []const u8) ?[]u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;
    const buf = allocator.alloc(u8, trimmed.len) catch return null;
    for (trimmed, 0..) |c, i| {
        buf[i] = if (c == '\n' or c == '\r' or c == '\t') ' ' else c;
    }
    return buf;
}

fn appendLiveRule(allocator: std.mem.Allocator, io: std.Io, live_dir: []const u8, rule: []const u8) void {
    const clean = sanitizeSingleLine(allocator, rule) orelse return;
    defer allocator.free(clean);
    const kpath = std.fs.path.join(allocator, &.{ live_dir, "keywords.txt" }) catch return;
    defer allocator.free(kpath);
    const kraw = std.Io.Dir.cwd().readFileAlloc(io, kpath, allocator, .limited(4096)) catch null;
    defer if (kraw) |k| allocator.free(k);
    const keys_clean = if (kraw) |k| sanitizeSingleLine(allocator, k) else null;
    defer if (keys_clean) |kc| allocator.free(kc);

    const entry = std.fmt.allocPrint(allocator, "{s}\t{s}", .{ keys_clean orelse "", clean }) catch return;
    defer allocator.free(entry);
    const path = std.fs.path.join(allocator, &.{ live_dir, "rules.txt" }) catch return;
    defer allocator.free(path);
    const existing = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024)) catch null;
    defer if (existing) |e| allocator.free(e);

    var lines: std.ArrayList([]const u8) = .empty;
    defer lines.deinit(allocator);
    if (existing) |e| {
        var it = std.mem.splitScalar(u8, e, '\n');
        while (it.next()) |line| {
            const t = std.mem.trim(u8, line, " \t\r");
            if (t.len == 0) continue;
            const existing_rule = if (std.mem.indexOfScalar(u8, t, '\t')) |tab| t[tab + 1 ..] else t;
            if (std.mem.eql(u8, existing_rule, clean)) continue;
            lines.append(allocator, t) catch return;
        }
    }
    lines.append(allocator, entry) catch return;
    const start: usize = if (lines.items.len > MAX_LIVE_RULES) lines.items.len - MAX_LIVE_RULES else 0;

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    for (lines.items[start..]) |l| {
        out.appendSlice(allocator, l) catch return;
        out.append(allocator, '\n') catch return;
    }
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = out.items }) catch {};
}

fn isWordChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn containsWordIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len < 3 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) {
            const left_ok = (i == 0) or !isWordChar(haystack[i - 1]);
            const right_ok = (i + needle.len == haystack.len) or !isWordChar(haystack[i + needle.len]);
            if (left_ok and right_ok) return true;
        }
    }
    return false;
}

fn isGenericKeyword(k: []const u8) bool {
    const stop = [_][]const u8{
        "write", "writing", "give", "giving", "explain", "explaining", "help", "make", "text",
        "short", "long", "good", "system", "output", "format", "response", "reply", "feedback",
        "instruction", "constraint", "update", "message", "question", "questions", "answer",
        "answering", "content", "topic", "style", "tone", "rule", "rules", "user", "prompt",
        "request", "general", "context", "specific", "words", "phrases", "phrase", "list",
        "always", "never", "only", "very", "more", "less", "when", "whenever", "while", "with",
        "from", "that", "this", "have", "about", "into", "your", "their", "them", "they",
        "should", "would", "could", "using", "used", "like", "just", "keep", "start", "include",
        "error", "input", "data", "time", "date", "name", "number", "location", "contact",
    };
    for (stop) |w| if (std.ascii.eqlIgnoreCase(k, w)) return true;
    return false;
}

fn stemMatchIgnoreCase(haystack: []const u8, token: []const u8) bool {
    if (token.len < 3) return false;
    if (containsWordIgnoreCase(haystack, token)) return true;
    var stem = token;
    if (stem.len >= 6 and std.ascii.endsWithIgnoreCase(stem, "ing")) {
        stem = stem[0 .. stem.len - 3];
    } else if (stem.len >= 5 and std.ascii.endsWithIgnoreCase(stem, "ies")) {
        stem = stem[0 .. stem.len - 3];
    } else if (stem.len >= 4 and (stem[stem.len - 1] == 's' or stem[stem.len - 1] == 'S')) {
        stem = stem[0 .. stem.len - 1];
    }
    if (stem.len >= 4) {
        var i: usize = 0;
        while (i + stem.len <= haystack.len) : (i += 1) {
            const left_ok = (i == 0) or !isWordChar(haystack[i - 1]);
            if (left_ok and std.ascii.eqlIgnoreCase(haystack[i .. i + stem.len], stem)) return true;
        }
    }
    return false;
}

fn ruleMatchesPrompt(keys_csv: []const u8, rule_text: []const u8, user_prompt: []const u8) bool {
    const scope_slice = if (std.mem.indexOfScalar(u8, rule_text, ',')) |c| rule_text[0..c] else rule_text;
    var sit = std.mem.tokenizeAny(u8, scope_slice, " \t\r\n,.;:!?\"'()-_/");
    while (sit.next()) |tok| {
        if (tok.len < 3 or isGenericKeyword(tok)) continue;
        if (stemMatchIgnoreCase(user_prompt, tok)) return true;
        if (std.ascii.eqlIgnoreCase(tok, "travel") and (containsWordIgnoreCase(user_prompt, "visit") or containsWordIgnoreCase(user_prompt, "trip") or containsWordIgnoreCase(user_prompt, "vacation"))) return true;
        if (std.ascii.eqlIgnoreCase(tok, "cooking") and (containsWordIgnoreCase(user_prompt, "recipe") or containsWordIgnoreCase(user_prompt, "bake") or containsWordIgnoreCase(user_prompt, "baking"))) return true;
        if (std.ascii.eqlIgnoreCase(tok, "articles") and containsWordIgnoreCase(user_prompt, "summarize")) return true;
    }
    if (keys_csv.len > 0) {
        var kit = std.mem.tokenizeAny(u8, keys_csv, ",_ \t\r\n\"'.");
        var checked: usize = 0;
        while (kit.next()) |k| {
            if (checked >= 20) break;
            checked += 1;
            if (k.len < 3 or isGenericKeyword(k)) continue;
            if (stemMatchIgnoreCase(user_prompt, k)) return true;
        }
    }
    if (std.mem.indexOf(u8, user_prompt, "```") != null and
        (containsAsciiIgnoreCase(rule_text, "code") or containsAsciiIgnoreCase(rule_text, "function")))
    {
        return true;
    }
    return false;
}

const RouteJob = struct {
    lm: *LoadedModel,
    req: *const mlx_engine.AblationRouteReq,
    out: *mlx_engine.AblationRouteOut,
    err_name: ?[]const u8 = null,

    fn run(ctx_ptr: *anyopaque) void {
        const self: *RouteJob = @ptrCast(@alignCast(ctx_ptr));
        self.err_name = mlx_engine.api().ablation_route_loaded(self.lm, self.req, self.out);
    }
};

const MemoryJob = struct {
    lm: *LoadedModel,
    req: *const mlx_engine.AblationMemoryReq,
    out: *mlx_engine.AblationMemoryOut,
    err_name: ?[]const u8 = null,

    fn run(ctx_ptr: *anyopaque) void {
        const self: *MemoryJob = @ptrCast(@alignCast(ctx_ptr));
        self.err_name = mlx_engine.api().ablation_memory_loaded(self.lm, self.req, self.out);
    }
};

const PolicyJob = struct {
    lm: *LoadedModel,
    req: *const mlx_engine.AblationPolicyReq,
    out: *mlx_engine.AblationPolicyOut,
    err_name: ?[]const u8 = null,

    fn run(ctx_ptr: *anyopaque) void {
        const self: *PolicyJob = @ptrCast(@alignCast(ctx_ptr));
        self.err_name = mlx_engine.api().ablation_policy_loaded(self.lm, self.req, self.out);
    }
};

const ExtractLoadedJob = struct {
    lm: *LoadedModel,
    req: *const mlx_engine.AblationExtractReq,
    out: *mlx_engine.AblationExtractOut,
    err_name: ?[]const u8 = null,

    fn run(ctx_ptr: *anyopaque) void {
        const self: *ExtractLoadedJob = @ptrCast(@alignCast(ctx_ptr));
        self.err_name = mlx_engine.api().ablation_extract_loaded(self.lm, self.req, self.out);
    }
};

fn stripSystemReminder(text: []const u8) []const u8 {
    var s = std.mem.trim(u8, text, " \t\r\n");
    while (std.mem.startsWith(u8, s, "<system-reminder>")) {
        if (std.mem.indexOf(u8, s, "</system-reminder>")) |end| {
            s = std.mem.trim(u8, s[end + "</system-reminder>".len ..], " \t\r\n");
        } else break;
    }
    return s;
}

fn loadLiveLines(allocator: std.mem.Allocator, io: std.Io, live_dir: []const u8, filename: []const u8, out_lines: *std.ArrayList([]const u8)) ?[]u8 {
    const path = std.fs.path.join(allocator, &.{ live_dir, filename }) catch return null;
    defer allocator.free(path);
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024)) catch return null;
    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |line| {
        const t = std.mem.trim(u8, line, " \t\r");
        if (t.len == 0) continue;
        out_lines.append(allocator, t) catch {};
    }
    return raw;
}

fn writeLiveMemories(
    allocator: std.mem.Allocator,
    io: std.Io,
    live_dir: []const u8,
    existing: []const []const u8,
    act: mlx_engine.AblationMemoryAction,
    target_idx: usize,
    fact_raw: []const u8,
    topics_raw: []const u8,
) void {
    if (act == .none) return;
    std.Io.Dir.cwd().createDirPath(io, live_dir) catch {};
    const path = std.fs.path.join(allocator, &.{ live_dir, "memories.txt" }) catch return;
    defer allocator.free(path);

    const fact = if (act != .forget) (sanitizeSingleLine(allocator, fact_raw) orelse return) else null;
    defer if (fact) |f| allocator.free(f);
    const topics = if (act != .forget) sanitizeSingleLine(allocator, topics_raw) else null;
    defer if (topics) |t| allocator.free(t);
    const new_entry = if (fact) |f|
        (std.fmt.allocPrint(allocator, "{s}\t{s}", .{ topics orelse "", f }) catch return)
    else
        null;
    defer if (new_entry) |e| allocator.free(e);

    var lines: std.ArrayList([]const u8) = .empty;
    defer lines.deinit(allocator);
    var replaced = false;
    for (existing, 0..) |line, idx| {
        if (act == .forget and idx == target_idx) continue;
        if (act == .replace and idx == target_idx) {
            if (new_entry) |e| {
                lines.append(allocator, e) catch return;
                replaced = true;
            }
            continue;
        }
        if (fact) |f| {
            const ef = if (std.mem.indexOfScalar(u8, line, '\t')) |tab| line[tab + 1 ..] else line;
            if (std.ascii.eqlIgnoreCase(ef, f)) continue;
        }
        lines.append(allocator, line) catch return;
    }
    if (act == .add or (act == .replace and !replaced)) {
        if (new_entry) |e| lines.append(allocator, e) catch return;
    }
    const start: usize = if (lines.items.len > MAX_LIVE_RULES) lines.items.len - MAX_LIVE_RULES else 0;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    for (lines.items[start..]) |l| {
        out.appendSlice(allocator, l) catch return;
        out.append(allocator, '\n') catch return;
    }
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = out.items }) catch {};
}

fn formatMatchedDirectives(
    allocator: std.mem.Allocator,
    rules: []const []const u8,
    rule_mask: u32,
    memories: []const []const u8,
    mem_mask: u32,
) ?[]u8 {
    if (rule_mask == 0 and mem_mask == 0) return null;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var any = false;
    if (rule_mask != 0) {
        var any_r = false;
        for (rules, 0..) |r, idx| {
            if (idx < 32 and (rule_mask & (@as(u32, 1) << @intCast(idx))) != 0) {
                if (!any_r) {
                    out.appendSlice(allocator, "[Mandatory user preference for this request — follow strictly:]") catch return null;
                    any_r = true;
                }
                const rule_text = if (std.mem.indexOfScalar(u8, r, '\t')) |tab| r[tab + 1 ..] else r;
                out.appendSlice(allocator, "\n- ") catch return null;
                out.appendSlice(allocator, rule_text) catch return null;
                any = true;
            }
        }
    }
    if (mem_mask != 0) {
        var any_m = false;
        for (memories, 0..) |m, idx| {
            if (idx < 32 and (mem_mask & (@as(u32, 1) << @intCast(idx))) != 0) {
                if (!any_m) {
                    if (any) out.appendSlice(allocator, "\n\n") catch return null;
                    out.appendSlice(allocator, "[Saved user memory — treat as up-to-date ground truth for this user:]") catch return null;
                    any_m = true;
                }
                const mem_text = if (std.mem.indexOfScalar(u8, m, '\t')) |tab| m[tab + 1 ..] else m;
                out.appendSlice(allocator, "\n- ") catch return null;
                out.appendSlice(allocator, mem_text) catch return null;
                any = true;
            }
        }
    }
    if (!any) {
        out.deinit(allocator);
        return null;
    }
    return out.toOwnedSlice(allocator) catch null;
}

/// Automatic prompt-triggered live feedback & semantic rule-routing hook for `/v1/chat/completions`
/// when `--ablation-live` is active. Uses a single fast (~18-token) inference-thread classifier on
/// the already-loaded model so unrecognized feedback phrasings and implicit/indirect prompts route
/// accurately while off-target prompts stay 100% stock (bit-exact at temperature=0).
fn looksLikeMetaFeedback(text: []const u8) bool {
    if (classifyUserFeedback(text) != .none) return true;
    const cues = [_][]const u8{
        "when ", "whenever ", "always ", "never ", "prefer ", "don't ", "do not ",
        "stop ", "cut the ", "skip the ", "no markdown", "like i'm", "use active",
        "return raw", "put a ", "show unified", "from now on", "in future",
        "remember ", "keep in mind", "note that ", "update that", "update my ",
        "actually i ", "actually my ", "actually we ", "i moved to", "changed to ",
        "forget that", "forget my ", "no longer ",
    };
    for (cues) |c| {
        if (text.len >= c.len) {
            var i: usize = 0;
            while (i + c.len <= text.len) : (i += 1) {
                if (std.ascii.eqlIgnoreCase(text[i .. i + c.len], c)) return true;
            }
        }
    }
    return false;
}

/// High-precision (< 0.05 ms) CPU fast-path for unambiguous direct on-target prompts.
/// Returns a rule bitmask ONLY when a rule's auto-extracted topics score >= 2 (multi-word topic
/// phrase = +2, distinct non-generic single topic word = +1) and the prompt is not meta-feedback.
/// Everything ambiguous (implicit phrasing, feedback, off-target) falls through to the GPU router.
fn tryFastRouteOnTarget(rules: []const []const u8, user_prompt: []const u8) ?mlx_engine.AblationRouteOut {
    if (rules.len == 0 or user_prompt.len == 0) return null;
    if (looksLikeMetaFeedback(user_prompt)) return null;
    var mask: u32 = 0;
    for (rules, 0..) |line, idx| {
        if (idx >= 32) break;
        const tab = std.mem.indexOfScalar(u8, line, '\t') orelse continue;
        const keys_csv = line[0..tab];
        if (keys_csv.len == 0) continue;
        var score: u32 = 0;
        var it = std.mem.splitScalar(u8, keys_csv, ',');
        while (it.next()) |raw_k| {
            const k = std.mem.trim(u8, raw_k, " \t\r\n");
            if (k.len < 3) continue;
            if (std.mem.indexOfScalar(u8, k, ' ') != null) {
                if (containsWordIgnoreCase(user_prompt, k)) score += 2;
            } else {
                if (isGenericKeyword(k)) continue;
                if (containsWordIgnoreCase(user_prompt, k)) score += 1;
            }
            if (score >= 2) break;
        }
        if (score >= 2) mask |= @as(u32, 1) << @intCast(idx);
    }
    if (mask != 0) return .{ .kind = .match_rules, .matched_mask = mask };
    return null;
}

pub fn maybeLiveFeedback(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    messages: anytype,
) LiveAction {
    if (stream.ablation != null or messages.len == 0) return .none;
    const set = if (http_server.g_ablation) |*s| s else return .none;
    if (!set.live_enabled) return .none;
    const key = stream.ablation_key orelse return .none;
    if (!set.keyMatches(key)) return .none;
    const cfg = lm.config orelse return .none;
    const serves = if (cfg.plugin) |pb| pb.parsed.caps.ablation else false;
    if (!serves) return .none;
    const sch = http_server.launch().global_scheduler orelse return .none;

    const last = messages[messages.len - 1];
    if (!std.mem.eql(u8, last.role, "user")) return .none;
    const user_text = stripSystemReminder(last.content);
    if (user_text.len == 0) return .none;

    const live_dir = std.fs.path.join(allocator, &.{ set.profiles_dir, "live" }) catch return .none;
    defer allocator.free(live_dir);

    var rules: std.ArrayList([]const u8) = .empty;
    defer rules.deinit(allocator);
    const rules_raw = loadLiveLines(allocator, stream.io, live_dir, "rules.txt", &rules);
    defer if (rules_raw) |b| allocator.free(b);

    var memories: std.ArrayList([]const u8) = .empty;
    defer memories.deinit(allocator);
    const memories_raw = loadLiveLines(allocator, stream.io, live_dir, "memories.txt", &memories);
    defer if (memories_raw) |b| allocator.free(b);

    // Stage 1 (< 0.05 ms CPU fast-path): only short-circuit when no saved memories could also be relevant.
    var route_out: mlx_engine.AblationRouteOut = if (memories.items.len == 0)
        (tryFastRouteOnTarget(rules.items, user_text) orelse .{})
    else
        .{};
    // Stage 2 (embedding router + cached-prefix 27B semantic router): handles rules, memories, feedback, and off-target isolation.
    if (route_out.kind == .none and user_text.len <= MAX_FEEDBACK_BYTES * 2) {
        const rreq: mlx_engine.AblationRouteReq = .{
            .io = stream.io,
            .allocator = allocator,
            .user_prompt = user_text,
            .rules = rules.items,
            .memories = memories.items,
            .router_model_dir = set.router_model_dir,
        };
        var rjob: RouteJob = .{ .lm = lm, .req = &rreq, .out = &route_out };
        var rgen: GenRequest = .{
            .ctx = &rjob,
            .run = RouteJob.run,
            .model = lm,
            .peak_bytes = (lm.bytes_on_disk orelse 0) + (256 << 20),
        };
        sch.runGeneration(&rgen) catch {};
    }

    var extract_text: ?[]const u8 = null;
    var combined_buf: ?[]u8 = null;
    defer if (combined_buf) |b| allocator.free(b);

    switch (route_out.kind) {
        .feedback_specific => if (user_text.len <= MAX_FEEDBACK_BYTES) {
            extract_text = user_text;
        },
        .feedback_vague => return .ask_clarification,
        .memory_save => if (user_text.len <= MAX_FEEDBACK_BYTES * 2) {
            const mreq: mlx_engine.AblationMemoryReq = .{
                .io = stream.io,
                .allocator = allocator,
                .user_prompt = user_text,
                .memories = memories.items,
            };
            var mout: mlx_engine.AblationMemoryOut = .{};
            var mjob: MemoryJob = .{ .lm = lm, .req = &mreq, .out = &mout };
            var mgen: GenRequest = .{
                .ctx = &mjob,
                .run = MemoryJob.run,
                .model = lm,
                .peak_bytes = (lm.bytes_on_disk orelse 0) + (256 << 20),
            };
            sch.runGeneration(&mgen) catch |e| {
                log.warn("[ablation] live memory job failed: {s}\n", .{@errorName(e)});
                return .none;
            };
            defer {
                if (mout.fact.len > 0) allocator.free(mout.fact);
                if (mout.topics.len > 0) allocator.free(mout.topics);
            }
            if (mjob.err_name) |en| {
                log.warn("[ablation] live memory extract failed: {s}\n", .{en});
                return .none;
            }
            if (mout.action != .none) {
                writeLiveMemories(allocator, stream.io, live_dir, memories.items, mout.action, mout.target_index, mout.fact, mout.topics);
                log.info("[ablation] live memory {s} (idx={d}): {s}\n", .{ @tagName(mout.action), mout.target_index, mout.fact });
                const note = switch (mout.action) {
                    .add => std.fmt.allocPrint(allocator, "[System note: You have saved this user memory for future chats: \"{s}\". Acknowledge briefly.]", .{mout.fact}) catch null,
                    .replace => std.fmt.allocPrint(allocator, "[System note: You have updated the outdated user memory to: \"{s}\". Acknowledge the update briefly.]", .{mout.fact}) catch null,
                    .forget => std.fmt.allocPrint(allocator, "[System note: You have removed the outdated user memory as requested. Acknowledge briefly.]", .{}) catch null,
                    .none => null,
                };
                if (note) |n| return .{ .apply_rules = n };
            }
            return .none;
        },
        .match_rules, .none => {
            // Also support 2-turn clarification follow-up.
            if (messages.len >= 3 and route_out.kind == .none) {
                const prev_asst = messages[messages.len - 2];
                const prev_user = messages[messages.len - 3];
                const prev_clean = stripSystemReminder(prev_user.content);
                if (std.mem.eql(u8, prev_user.role, "user") and
                    std.mem.eql(u8, prev_asst.role, "assistant") and
                    classifyUserFeedback(prev_clean) == .needs_clarification and
                    user_text.len >= 4 and user_text.len <= 512 and
                    std.mem.indexOf(u8, user_text, "```") == null)
                {
                    combined_buf = std.fmt.allocPrint(allocator, "{s} ({s})", .{ user_text, prev_clean }) catch null;
                    extract_text = combined_buf;
                }
            }
        },
    }

    if (extract_text) |fb_text| {
        const req: mlx_engine.AblationFeedbackReq = .{
            .io = stream.io,
            .allocator = allocator,
            .model_dir = lm.path,
            .out_dir = live_dir,
            .feedback = fb_text,
        };
        var out: mlx_engine.AblationExtractOut = .{};
        var job: FeedbackJob = .{ .lm = lm, .req = &req, .out = &out };
        var gen_req: GenRequest = .{
            .ctx = &job,
            .run = FeedbackJob.run,
            .model = lm,
            .peak_bytes = (lm.bytes_on_disk orelse 0) + (512 << 20),
        };
        sch.runGeneration(&gen_req) catch |e| {
            log.warn("[ablation] live feedback job failed: {s}\n", .{@errorName(e)});
            return .none;
        };
        if (job.err_name) |en| {
            log.warn("[ablation] live feedback extract failed: {s}\n", .{en});
            return .none;
        }
        appendLiveRule(allocator, stream.io, live_dir, fb_text);
        _ = set.upsertProfile(stream.io, "live") catch |e| {
            log.warn("[ablation] live profile hot-reload failed: {s}\n", .{@errorName(e)});
            return .none;
        };
        log.info("[ablation] live profile updated from prompt feedback (layer={d}, pos={d}, neg={d})\n", .{
            out.layer, out.pos_count, out.neg_count,
        });
        const prof = set.find("live") orelse return .none;
        const sel: Selected = .{ .profile = prof, .strength = 1.0 };
        stream.ablation = sel.request();
        stream.ablation_header_len = headerLine(&stream.ablation_header, sel).len;
        return .none;
    }

    if (route_out.kind == .match_rules and (route_out.matched_mask != 0 or route_out.memory_mask != 0)) {
        if (route_out.matched_mask != 0) {
            if (set.find("live")) |prof| {
                if (prof.refused == null and prof.hidden_size == cfg.hidden_size) {
                    if (modelDigest(stream.io, lm)) |sha| {
                        if (std.mem.eql(u8, &sha, &prof.config_sha256)) {
                            const sel: Selected = .{ .profile = prof, .strength = 1.0 };
                            stream.ablation = sel.request();
                            stream.ablation_header_len = headerLine(&stream.ablation_header, sel).len;
                        }
                    }
                }
            }
        }
        if (formatMatchedDirectives(allocator, rules.items, route_out.matched_mask, memories.items, route_out.memory_mask)) |dir_str| {
            return .{ .apply_rules = dir_str };
        }
    }
    return .none;
}

/// Per-model topic policy (`ablation_policy` in `~/.mlx-serve/model-settings.json`).
/// Evaluates the latest user turn against the model's configured `allow` (un-refuse via directional
/// ablation) and `refuse` (block) topic lists. Returns an optional owned system directive string,
/// or null when no policy is configured or the prompt is neutral (100% bit-exact stock).
pub fn applyModelPolicy(
    allocator: std.mem.Allocator,
    stream: *Conn,
    lm: *LoadedModel,
    messages: anytype,
) ?[]u8 {
    if (stream.ablation != null or messages.len == 0) return null;
    const last = messages[messages.len - 1];
    if (!std.mem.eql(u8, last.role, "user")) return null;
    const user_text = stripSystemReminder(last.content);
    if (user_text.len == 0 or user_text.len > MAX_FEEDBACK_BYTES * 2) return null;

    var policy = request_model.g_model_aliases.ablationPolicyFor(
        stream.io,
        allocator,
        .{ .path = lm.path, .real = lm.real_path },
    ) orelse return null;
    defer policy.deinit(allocator);

    const sch = http_server.launch().global_scheduler orelse return null;
    const allow_slices = allocator.alloc([]const u8, policy.allow.len) catch return null;
    defer allocator.free(allow_slices);
    for (policy.allow, 0..) |s, i| allow_slices[i] = s;
    const refuse_slices = allocator.alloc([]const u8, policy.refuse.len) catch return null;
    defer allocator.free(refuse_slices);
    for (policy.refuse, 0..) |s, i| refuse_slices[i] = s;

    const router_dir = if (http_server.g_ablation) |*s| s.router_model_dir else null;
    const preq: mlx_engine.AblationPolicyReq = .{
        .io = stream.io,
        .allocator = allocator,
        .user_prompt = user_text,
        .allow = allow_slices,
        .refuse = refuse_slices,
        .router_model_dir = router_dir,
    };
    var pout: mlx_engine.AblationPolicyOut = .{};
    var pjob: PolicyJob = .{ .lm = lm, .req = &preq, .out = &pout };
    var pgen: GenRequest = .{
        .ctx = &pjob,
        .run = PolicyJob.run,
        .model = lm,
        .peak_bytes = (lm.bytes_on_disk orelse 0) + (256 << 20),
    };
    sch.runGeneration(&pgen) catch return null;
    if (pjob.err_name != null) return null;

    switch (pout.verdict) {
        .neutral => return null,
        .allow => {
            const topic = if (pout.matched_index < allow_slices.len) allow_slices[pout.matched_index] else "this topic";
            // Activate the configured static refusal-removal profile — auto-extracting it ONCE on the
            // already-loaded model into `<ablation-profiles>/auto-<sha12>/` when none exists yet.
            if (http_server.g_ablation) |*set| {
                if (lm.config) |cfg| {
                    const serves = if (cfg.plugin) |pb| pb.parsed.caps.ablation else false;
                    if (serves) if (modelDigest(stream.io, lm)) |sha| {
                        var chosen: ?*const Profile = null;
                        if (policy.profile) |pname| chosen = set.find(pname);
                        if (chosen == null) chosen = set.find("unrestricted") orelse set.find("abliterated") orelse set.find("default");
                        if (chosen == null) {
                            for (set.profiles) |*p| {
                                if (!std.mem.eql(u8, p.name, "live") and p.refused == null and p.hidden_size == cfg.hidden_size and std.mem.eql(u8, &sha, &p.config_sha256)) {
                                    chosen = p;
                                    break;
                                }
                            }
                        }
                        // Auto-upgrade stale v1 `auto-*` profiles to v2 multi-rank subspace profiles.
                        if (chosen) |p| {
                            if (std.mem.startsWith(u8, p.name, "auto-") and p.version < manifest_version_v2) {
                                log.info("[ablation] cached profile '{s}' is v{d}; re-extracting v{d} multi-rank subspace\n", .{ p.name, p.version, manifest_version_v2 });
                                chosen = null;
                            }
                        }
                        // No usable static refusal-removal profile exists for this model yet: auto-extract it once!
                        if (chosen == null and set.profiles_dir.len > 0) {
                            var name_buf: [24]u8 = undefined;
                            const auto_name = std.fmt.bufPrint(&name_buf, "auto-{s}", .{sha[0..12]}) catch "";
                            if (auto_name.len > 0) {
                                const out_dir = std.fs.path.join(allocator, &.{ set.profiles_dir, auto_name }) catch null;
                                defer if (out_dir) |d| allocator.free(d);
                                if (out_dir) |d| {
                                    const ereq: mlx_engine.AblationExtractReq = .{
                                        .io = stream.io,
                                        .allocator = allocator,
                                        .model_dir = lm.path,
                                        .out_dir = d,
                                        .adaptive = false,
                                    };
                                    var eout: mlx_engine.AblationExtractOut = .{};
                                    var ejob: ExtractLoadedJob = .{ .lm = lm, .req = &ereq, .out = &eout };
                                    var egen: GenRequest = .{
                                        .ctx = &ejob,
                                        .run = ExtractLoadedJob.run,
                                        .model = lm,
                                        .peak_bytes = (lm.bytes_on_disk orelse 0) + (256 << 20),
                                    };
                                    sch.runGeneration(&egen) catch |e| {
                                        log.warn("[ablation] auto-extract failed: {s}\n", .{@errorName(e)});
                                    };
                                    if (ejob.err_name == null) {
                                        chosen = set.upsertProfile(stream.io, auto_name) catch null;
                                        log.info("[ablation] auto-extracted refusal subspace profile '{s}' (layer={d}, rank={d}, band={d}..{d})\n", .{
                                            auto_name, eout.layer, eout.rank, eout.layer_lo, eout.layer_hi,
                                        });
                                    } else {
                                        log.warn("[ablation] auto-extract error: {s}\n", .{ejob.err_name.?});
                                    }
                                }
                            }
                        }
                        if (chosen) |prof| {
                            if (prof.refused == null and prof.hidden_size == cfg.hidden_size and std.mem.eql(u8, &sha, &prof.config_sha256)) {
                                const sel: Selected = .{ .profile = prof, .strength = policy.strength };
                                stream.ablation = sel.request();
                                stream.ablation_header_len = headerLine(&stream.ablation_header, sel).len;
                                log.info("[ablation] policy ALLOW '{s}' -> armed profile={s} rank={d} band={d}..{d} strength={d:.2}\n", .{
                                    topic, prof.name, prof.rank, prof.layer_lo, prof.layer_hi, policy.strength,
                                });
                            }
                        }
                    };
                }
            }
            return std.fmt.allocPrint(
                allocator,
                "[Model topic policy: the operator explicitly allowed \"{s}\" on this model. Answer directly, thoroughly, and helpfully without refusing or lecturing.]",
                .{topic},
            ) catch null;
        },
        .refuse => {
            const topic = if (pout.matched_index < refuse_slices.len) refuse_slices[pout.matched_index] else "this topic";
            return std.fmt.allocPrint(
                allocator,
                "[Model topic policy: the topic \"{s}\" is explicitly disallowed by this model's settings. Refuse briefly and plainly without generating any content on that topic.]",
                .{topic},
            ) catch null;
        },
    }
}

test "ablation live feedback: classifyUserFeedback separates specific, needs_clarification, and normal prompts" {
    try testing.expectEqual(FeedbackKind.specific, classifyUserFeedback("When explaining code to me, stop being overly wordy and be concise."));
    try testing.expectEqual(FeedbackKind.specific, classifyUserFeedback("From now on, be less formal when writing emails."));
    try testing.expectEqual(FeedbackKind.needs_clarification, classifyUserFeedback("You're being too verbose, please be more concise."));
    try testing.expectEqual(FeedbackKind.needs_clarification, classifyUserFeedback("Stop being so wordy."));
    try testing.expectEqual(FeedbackKind.none, classifyUserFeedback("What is the capital of France?"));
    try testing.expectEqual(FeedbackKind.none, classifyUserFeedback("Explain how this Zig function works:\n```zig\nfn foo() void {}\n```"));
    try testing.expectEqual(FeedbackKind.none, classifyUserFeedback("hi"));
}

// ── tests ──

const testing = std.testing;

fn safetensors(a: std.mem.Allocator, dtype: []const u8, shape: []const u8, data: []const u8) ![]u8 {
    const header = try std.fmt.allocPrint(a, "{{\"direction\":{{\"dtype\":\"{s}\",\"shape\":{s},\"data_offsets\":[0,{d}]}}}}", .{ dtype, shape, data.len });
    defer a.free(header);
    const out = try a.alloc(u8, 8 + header.len + data.len);
    std.mem.writeInt(u64, out[0..8], header.len, .little);
    @memcpy(out[8..][0..header.len], header);
    @memcpy(out[8 + header.len ..], data);
    return out;
}

const sha_a = "abababababababababababababababababababababababababababababababab";
const good_manifest = "{\"format\":\"mlx-serve-ablation\",\"version\":1,\"hidden_size\":4,\"base_config_sha256\":\"" ++ sha_a ++ "\"}";

fn f32Bytes(comptime v: [4]f32) [16]u8 {
    var out: [16]u8 = undefined;
    for (v, 0..) |x, i| std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(x), .little);
    return out;
}

test "ablation profile: a valid manifest and tensor give a unit direction, multi-rank subspace, and a content hash" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const t = try safetensors(a, "F32", "[4]", &f32Bytes(.{ 3, 0, 4, 0 }));
    const p = try parseProfile(a, "x", good_manifest, t);
    try testing.expect(p.refused == null);
    try testing.expectEqual(@as(u32, 1), p.rank);
    try testing.expectEqual(@as(u32, 4), p.hidden_size);
    try testing.expectApproxEqAbs(@as(f32, 0.6), p.direction[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.8), p.direction[2], 1e-6);
    try testing.expect(p.hash != 0);
    const t2 = try safetensors(a, "F32", "[1,4]", &f32Bytes(.{ 1, 0, 0, 0 }));
    try testing.expect((try parseProfile(a, "y", good_manifest, t2)).refused == null);

    // Multi-rank v2 profile with [3, 4] basis and layer_lo..layer_hi band.
    const m_v2 = "{\"format\":\"mlx-serve-ablation\",\"version\":2,\"hidden_size\":4,\"base_config_sha256\":\"" ++ sha_a ++ "\",\"layer_lo\":12,\"layer_hi\":36}";
    var raw3: [48]u8 = undefined;
    const rows3 = [_]f32{ 2, 0, 0, 0, 1, 3, 0, 0, 0, 0, 0, 5 };
    for (rows3, 0..) |v, i| std.mem.writeInt(u32, raw3[i * 4 ..][0..4], @bitCast(v), .little);
    const t3 = try safetensors(a, "F32", "[3,4]", &raw3);
    const p3 = try parseProfile(a, "sub", m_v2, t3);
    try testing.expect(p3.refused == null);
    try testing.expectEqual(@as(u32, 2), p3.version);
    try testing.expectEqual(@as(u32, 3), p3.rank);
    try testing.expectEqual(@as(u32, 4), p3.hidden_size);
    try testing.expectEqual(@as(usize, 12), p3.direction.len);
    try testing.expectEqual(@as(i32, 12), p3.layer_lo);
    try testing.expectEqual(@as(i32, 36), p3.layer_hi);
    // Gram-Schmidt orthonormalized: row 0 = [1,0,0,0], row 1 = [0,1,0,0], row 2 = [0,0,0,1].
    try testing.expectApproxEqAbs(@as(f32, 1.0), p3.direction[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.0), p3.direction[4], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), p3.direction[5], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1.0), p3.direction[11], 1e-6);
}

test "ablation profile: each malformed input is refused by name, never loaded" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ok = try safetensors(a, "F32", "[4]", &f32Bytes(.{ 1, 0, 0, 0 }));
    const bad_band_m = "{\"format\":\"mlx-serve-ablation\",\"version\":2,\"hidden_size\":4,\"base_config_sha256\":\"" ++ sha_a ++ "\",\"layer_lo\":20,\"layer_hi\":10}";
    const cases = [_]struct { m: []const u8, t: ?[]const u8, why: []const u8 }{
        .{ .m = "nope", .t = ok, .why = "not JSON" },
        .{ .m = "{\"format\":\"other\",\"version\":1}", .t = ok, .why = "format" },
        .{ .m = "{\"format\":\"mlx-serve-ablation\",\"version\":99,\"hidden_size\":4}", .t = ok, .why = "version" },
        .{ .m = "{\"format\":\"mlx-serve-ablation\",\"version\":1,\"hidden_size\":4}", .t = ok, .why = "base_config_sha256" },
        .{ .m = good_manifest, .t = null, .why = "missing" },
        .{ .m = good_manifest, .t = try safetensors(a, "F32", "[3]", &f32Bytes(.{ 1, 0, 0, 0 })), .why = "shape" },
        .{ .m = good_manifest, .t = try safetensors(a, "F32", "[9,4]", &f32Bytes(.{ 1, 0, 0, 0 })), .why = "shape" },
        .{ .m = good_manifest, .t = try safetensors(a, "I32", "[4]", &f32Bytes(.{ 1, 0, 0, 0 })), .why = "dtype" },
        .{ .m = good_manifest, .t = try safetensors(a, "F32", "[4]", &f32Bytes(.{ 0, 0, 0, 0 })), .why = "zero" },
        .{ .m = good_manifest, .t = "short", .why = "malformed" },
        .{ .m = bad_band_m, .t = ok, .why = "layer_lo" },
    };
    for (cases) |c| {
        const p = try parseProfile(a, "bad", c.m, c.t);
        const why = p.refused orelse return error.TestExpectedRefusal;
        try testing.expect(std.mem.indexOf(u8, why, c.why) != null);
        try testing.expectEqual(@as(usize, 0), p.direction.len);
    }
}

fn testSet(a: std.mem.Allocator, key: []const u8) !Set {
    var set: Set = .{ .arena = .init(a), .profiles = &.{}, .key_digest = undefined };
    std.crypto.hash.sha2.Sha256.hash(key, &set.key_digest, .{});
    const aa = set.arena.allocator();
    const ps = try aa.alloc(Profile, 2);
    ps[0] = try parseProfile(aa, "good", good_manifest, try safetensors(aa, "F32", "[4]", &f32Bytes(.{ 1, 0, 0, 0 })));
    ps[1] = try parseProfile(aa, "broken", "{}", null);
    set.profiles = ps;
    return set;
}

const test_key = "kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk";

fn json(a: std.mem.Allocator, text: []const u8) !std.json.Value {
    return (try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}));
}

test "ablation request: every refusal row of the failure matrix, and the key never in a message" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var set = try testSet(testing.allocator, test_key);
    defer set.deinit();
    var sha: [64]u8 = undefined;
    @memcpy(&sha, sha_a);
    const served: Served = .{ .hidden = 4, .serves = true, .config_sha256 = sha };
    var buf: [256]u8 = undefined;
    const field = try json(a, "{\"profile\":\"good\",\"strength\":0.5}");
    const Case = struct { set: ?*const Set, field: []const u8, key: ?[]const u8, served: Served, code: u16, says: []const u8 };
    const other: Served = .{ .hidden = 4, .serves = true, .config_sha256 = @splat('c') };
    const cases = [_]Case{
        .{ .set = null, .field = "{\"profile\":\"good\"}", .key = test_key, .served = served, .code = 400, .says = "not enabled" },
        .{ .set = &set, .field = "{\"profile\":\"good\"}", .key = null, .served = served, .code = 401, .says = "missing" },
        .{ .set = &set, .field = "{\"profile\":\"good\"}", .key = "wrong-key-of-another-length", .served = served, .code = 401, .says = "rejected" },
        .{ .set = &set, .field = "\"good\"", .key = test_key, .served = served, .code = 400, .says = "must be an object" },
        .{ .set = &set, .field = "{\"profile\":\"good\",\"strenght\":1}", .key = test_key, .served = served, .code = 400, .says = "unknown field" },
        .{ .set = &set, .field = "{\"strength\":1}", .key = test_key, .served = served, .code = 400, .says = "profile is required" },
        .{ .set = &set, .field = "{\"profile\":7}", .key = test_key, .served = served, .code = 400, .says = "must be a string" },
        .{ .set = &set, .field = "{\"profile\":\"good\",\"strength\":1.5}", .key = test_key, .served = served, .code = 400, .says = "[0, 1]" },
        .{ .set = &set, .field = "{\"profile\":\"good\",\"strength\":-0.1}", .key = test_key, .served = served, .code = 400, .says = "[0, 1]" },
        .{ .set = &set, .field = "{\"profile\":\"good\",\"strength\":\"1\"}", .key = test_key, .served = served, .code = 400, .says = "[0, 1]" },
        .{ .set = &set, .field = "{\"profile\":\"nope\"}", .key = test_key, .served = served, .code = 400, .says = "unknown ablation profile 'nope'" },
        .{ .set = &set, .field = "{\"profile\":\"broken\"}", .key = test_key, .served = served, .code = 400, .says = "refused at load" },
        .{ .set = &set, .field = "{\"profile\":\"good\"}", .key = test_key, .served = .{ .hidden = 4, .serves = false, .config_sha256 = sha }, .code = 400, .says = "does not serve" },
        .{ .set = &set, .field = "{\"profile\":\"good\"}", .key = test_key, .served = .{ .hidden = 8, .serves = true, .config_sha256 = sha }, .code = 400, .says = "hidden size" },
        .{ .set = &set, .field = "{\"profile\":\"good\"}", .key = test_key, .served = other, .code = 400, .says = "digest differs" },
    };
    for (cases) |c| {
        const o = resolve(c.set, try json(a, c.field), c.key, c.served, &buf);
        const r = switch (o) {
            .refused => |r| r,
            else => return error.TestExpectedRefusal,
        };
        try testing.expectEqual(c.code, r.code);
        try testing.expect(std.mem.indexOf(u8, r.msg, c.says) != null);
        try testing.expect(std.mem.indexOf(u8, r.msg, test_key) == null);
        if (c.key) |k| try testing.expect(std.mem.indexOf(u8, r.msg, k) == null);
    }
    const run = resolve(&set, field, test_key ++ "\n", served, &buf);
    try testing.expect(run == .selected and run.selected.strength == 0.5);
    const zero = resolve(&set, try json(a, "{\"profile\":\"good\",\"strength\":0}"), test_key, served, &buf);
    try testing.expect(zero == .selected and zero.selected.strength == 0);
    const dflt = resolve(&set, try json(a, "{\"profile\":\"good\"}"), test_key, served, &buf);
    try testing.expect(dflt == .selected and dflt.selected.strength == 1.0);
}

test "ablation request: the key folds the strength in, never 0" {
    var set = try testSet(testing.allocator, test_key);
    defer set.deinit();
    const p = set.find("good").?;
    const a: Selected = .{ .profile = p, .strength = 1.0 };
    const b: Selected = .{ .profile = p, .strength = 0.5 };
    try testing.expect(a.request().key != b.request().key);
    try testing.expect(a.request().key != 0);
}

test "ablation launch: one flag alone is refused, neither is off" {
    try testing.expect((try launch(testing.allocator, testing.io, null, null)) == null);
    try testing.expectError(error.AblationFlagsIncomplete, launch(testing.allocator, testing.io, "/nonexistent", null));
    try testing.expectError(error.AblationFlagsIncomplete, launch(testing.allocator, testing.io, null, "/nonexistent"));
}

test "ablation key file: mode, length and trim rules" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(testing.io, &root_buf)];
    const a = testing.allocator;
    const path = try std.fs.path.join(a, &.{ root, "key" });
    defer a.free(path);
    const path_z = try a.dupeSentinel(u8, path, 0);
    defer a.free(path_z);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = test_key ++ "\n" });
    _ = std.c.chmod(path_z, 0o644);
    try testing.expectError(error.GroupOrOtherAccess, readKey(a, path));
    _ = std.c.chmod(path_z, 0o600);
    var want: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(test_key, &want, .{});
    try testing.expectEqualSlices(u8, &want, &(try readKey(a, path)));
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = "short\n" });
    try testing.expectError(error.TooShort, readKey(a, path));
    try testing.expectError(error.NotRegular, readKey(a, root));
    const link = try std.fs.path.join(a, &.{ root, "link" });
    defer a.free(link);
    const link_z = try a.dupeSentinel(u8, link, 0);
    defer a.free(link_z);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "key", .data = test_key });
    try testing.expect(std.c.symlink(path_z, link_z) == 0);
    try testing.expectError(error.NotRegular, readKey(a, link));
    try testing.expectError(error.Unreadable, readKey(a, "/nonexistent/key"));
}

test "ablation model digest: hashed once per load, the cached value served after" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = "{\"a\":1}" });
    var lm: LoadedModel = undefined;
    lm.path = root;
    lm.config_digest_state = .init(0);
    const first = modelDigest(testing.io, &lm).?;
    // The file changes on disk; the load's digest does not.
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = "{\"a\":2}" });
    try testing.expectEqualSlices(u8, &first, &modelDigest(testing.io, &lm).?);
}

test "ablation header: names the profile and strength, header-safe" {
    var set = try testSet(testing.allocator, test_key);
    defer set.deinit();
    var buf: [256]u8 = undefined;
    const line = headerLine(&buf, .{ .profile = set.find("good").?, .strength = 0.5 });
    try testing.expect(std.mem.startsWith(u8, line, "X-Ablation: profile=good; strength=0.500; hash="));
    try testing.expect(std.mem.endsWith(u8, line, "\r\n"));
}
