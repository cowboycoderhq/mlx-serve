//! Live NVMe-paged active KV block pager (`MFlashKvPager`).
//!
//! Unites `IoPool` (4 KiB direct `F_NOCACHE` multi-queue NVMe I/O), global cross-layer
//! exact-LRU `CachePlanner`, and a persistent unified-memory GPU block slab (`GpuBlockSlab`)
//! with zero-copy `sparse_block/decode.attendSplitTail` for BOTH:
//!   1. Native block-sparse Qwen 4 QSA (`ctx.qsa_blocks`, `ratio = 4`, exact 8 KiB = 2 pages/block)
//!      with optional non-blocking speculative async prefetch across intervening GDN layers.
//!   2. Universal training-free MSA2 (`--msa2-budget`, `block = 16`) keeping `msa2_k_bar` + hot LRU
//!      slab in unified RAM while cold historical KV blocks reside on NVMe SSD.
//!
//! Two fast paths eliminate the CPU staging copy and GPU->CPU pipeline drains:
//!   - Zero-sync GPU-LUT path: when all spilled blocks of `(history_id, layer)` fit in `GpuBlockSlab`
//!     (`evictions == 0` / resident), remaps `blocks` -> `slot_ids` asynchronously on GPU via a
//!     cached `int32` LUT and calls `attendSplitTail` directly — zero `mlx_array_eval(blocks)` and
//!     zero KV bytes copied.
//!   - Zero-copy miss-delta path: once capacity fills and LRU evictions begin, fetches ONLY the
//!     cold NVMe miss delta into `GpuBlockSlab` and passes the tiny `[1, 1, kb]` `int32` `slot_ids`
//!     table straight into `attendSplitTail` — zero bytes copied on RAM slab hits.
//!
//! Arbitrary dense `(h_kv, block_tokens, head_dim, v_head_dim, bf16/f16/f32)` geometries are
//! supported by striping each logical KV block across `ceil((k_bytes + v_bytes) / 4096)` contiguous
//! 4 KiB NVMe pages, falling back cleanly to compact gather + SDPA outside the fused kernel set.
//! When disabled (`--mflash-kv-ram 0` / off), zero allocations and zero SSD files occur.

const std = @import("std");
const builtin = @import("builtin");
const env = @import("../../env.zig");
const mlx = @import("../../mlx/ffi.zig");
const crt = @import("../util/crt.zig");
const log = @import("../util/log.zig");
const Shared = @import("../util/shared.zig").Shared;
const mflash_io = @import("mflash_io.zig");
const mflash_planner = @import("mflash_planner.zig");
const sparse_decode = @import("../blocks/attention/sparse_block/decode.zig");

pub const BLOCK_BYTES: u32 = mflash_io.BLOCK_BYTES;
pub const BlockKey = mflash_planner.BlockKey;
pub const BlockAsk = mflash_planner.BlockAsk;

/// Test seam overriding the configured active-KV RAM slab budget in bytes (null reads env).
pub var configured_ram_override: ?u64 = null;

/// Parse a byte-size string (`0`, `off`, bare integer bytes, or `<n>{B,KB,MB,GB}`).
pub fn parseSizeBytes(s: []const u8) !u64 {
    if (s.len == 0 or std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "0")) return 0;
    var end: usize = s.len;
    var mult: u64 = 1;
    if (std.mem.endsWith(u8, s, "GB") or std.mem.endsWith(u8, s, "gb")) {
        end -= 2;
        mult = 1024 * 1024 * 1024;
    } else if (std.mem.endsWith(u8, s, "MB") or std.mem.endsWith(u8, s, "mb")) {
        end -= 2;
        mult = 1024 * 1024;
    } else if (std.mem.endsWith(u8, s, "KB") or std.mem.endsWith(u8, s, "kb")) {
        end -= 2;
        mult = 1024;
    } else if (std.mem.endsWith(u8, s, "B") or std.mem.endsWith(u8, s, "b")) {
        end -= 1;
    }
    if (end == 0) return error.InvalidSize;
    const n = std.fmt.parseInt(u64, s[0..end], 10) catch return error.InvalidSize;
    return std.math.mul(u64, n, mult) catch return error.InvalidSize;
}

/// Configured RAM slab budget in bytes (`0` = disabled; zero allocations when off).
pub fn configuredRamBytes() u64 {
    if (configured_ram_override) |v| return v;
    const raw = env.span(.MLX_SERVE_MFLASH_KV_RAM) orelse return 0;
    return parseSizeBytes(raw) catch 0;
}

/// Resolve and ensure the backing directory for active-KV NVMe swap files.
pub fn configuredBackingDir(allocator: std.mem.Allocator) ![]u8 {
    if (env.span(.MLX_SERVE_MFLASH_KV_DIR)) |dir| {
        if (dir.len > 0) {
            try ensureDirExists(allocator, dir);
            return allocator.dupe(u8, dir);
        }
    }
    if (env.span(.HOME)) |home| {
        if (home.len > 0) {
            const parent = try std.fmt.allocPrint(allocator, "{s}/.mlx-serve", .{home});
            defer allocator.free(parent);
            try ensureDirExists(allocator, parent);
            const sub = try std.fmt.allocPrint(allocator, "{s}/.mlx-serve/mflash-kv", .{home});
            errdefer allocator.free(sub);
            try ensureDirExists(allocator, sub);
            return sub;
        }
    }
    const base_tmp = env.span(.TMPDIR) orelse "/tmp";
    const trimmed = std.mem.trimEnd(u8, base_tmp, "/");
    const fallback = try std.fmt.allocPrint(allocator, "{s}/mlx-serve-mflash-kv", .{if (trimmed.len > 0) trimmed else "/tmp"});
    errdefer allocator.free(fallback);
    try ensureDirExists(allocator, fallback);
    return fallback;
}

fn ensureDirExists(allocator: std.mem.Allocator, path: []const u8) !void {
    const z = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(z);
    @memcpy(z, path);
    crt.mkdir(z.ptr);
}

fn currentPid() u32 {
    return switch (builtin.os.tag) {
        .windows => 0,
        else => @intCast(std.c.getpid()),
    };
}

/// Dense KV block geometry for multi-page striping onto 4 KiB `MFlashStore` pages.
pub const BlockGeometry = struct {
    h_kv: u32,
    block_tokens: u32,
    head_dim: u32,
    v_head_dim: u32,
    dtype: mlx.mlx_dtype,

    pub fn elemBytes(self: BlockGeometry) !usize {
        return switch (self.dtype) {
            .bfloat16, .float16 => 2,
            .float32 => 4,
            else => error.UnsupportedDtype,
        };
    }

    pub fn kHeadBytes(self: BlockGeometry) !usize {
        const eb = try self.elemBytes();
        return @as(usize, self.block_tokens) * @as(usize, self.head_dim) * eb;
    }

    pub fn vHeadBytes(self: BlockGeometry) !usize {
        const eb = try self.elemBytes();
        return @as(usize, self.block_tokens) * @as(usize, self.v_head_dim) * eb;
    }

    pub fn kBytes(self: BlockGeometry) !usize {
        return @as(usize, self.h_kv) * try self.kHeadBytes();
    }

    pub fn vBytes(self: BlockGeometry) !usize {
        return @as(usize, self.h_kv) * try self.vHeadBytes();
    }

    pub fn totalBytes(self: BlockGeometry) !usize {
        if (self.h_kv == 0 or self.block_tokens == 0 or self.head_dim == 0 or self.v_head_dim == 0) {
            return error.InvalidGeometry;
        }
        return (try self.kBytes()) + (try self.vBytes());
    }

    pub fn pagesPerBlock(self: BlockGeometry) !u32 {
        const total = try self.totalBytes();
        const pages = (total + BLOCK_BYTES - 1) / BLOCK_BYTES;
        if (pages == 0 or pages > std.math.maxInt(u32)) return error.InvalidGeometry;
        return @intCast(pages);
    }
};

pub const PagerStats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    ssd_reads: u64 = 0,
    evictions: u64 = 0,
    spec_prefetch_hits: u64 = 0,
    spec_prefetch_submitted: u64 = 0,
    blocks_spilled: u64 = 0,
    pages_spilled: u64 = 0,
    gpu_lut_steps: u64 = 0,

    pub fn hitRate(self: PagerStats) f64 {
        const denom = self.hits + self.misses;
        if (denom == 0) return 0.0;
        return @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(denom));
    }
};

pub const GatheredKV = struct {
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    selected_blocks: usize,
    tail_len: usize,

    pub fn deinit(self: *GatheredKV) void {
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
        self.k = .{ .ctx = null };
        self.v = .{ .ctx = null };
    }
};

const LayerKey = struct {
    history_id: u32,
    layer: u16,
};

const LayerMeta = struct {
    spilled_blocks: u32 = 0,
    pages_per_block: u32 = 0,
    block_tokens: u32 = 0,
    h_kv: u32 = 0,
    head_dim: u32 = 0,
    v_head_dim: u32 = 0,
    dtype: mlx.mlx_dtype = .bfloat16,
    last_selected: std.ArrayList(i32) = .empty,
    /// True iff every spilled logical block `[0 .. spilled_blocks)` is currently resident
    /// in `gpu_slab` at the slot index recorded in `host_lut[bid]`.
    all_resident: bool = true,
    /// Host mirror of `logical_bid -> gpu_slab slot_idx` while `all_resident`.
    host_lut: std.ArrayList(i32) = .empty,
    /// Cached GPU-resident `[spilled_blocks]` `int32` LUT array (rebuilt lazily only when `lut_dirty`).
    gpu_lut: mlx.mlx_array = .{ .ctx = null },
    lut_dirty: bool = true,

    fn freeGpuLut(self: *LayerMeta) void {
        if (self.gpu_lut.ctx != null) {
            _ = mlx.mlx_array_free(self.gpu_lut);
            self.gpu_lut = .{ .ctx = null };
        }
        self.lut_dirty = true;
    }

    fn ensureGpuLut(self: *LayerMeta, nb: u32) !mlx.mlx_array {
        if (!self.lut_dirty and self.gpu_lut.ctx != null and mlx.getShape(self.gpu_lut)[0] == @as(c_int, @intCast(nb))) {
            return self.gpu_lut;
        }
        self.freeGpuLut();
        const shape = [_]c_int{@intCast(nb)};
        self.gpu_lut = mlx.mlx_array_new_data(self.host_lut.items.ptr, &shape, 1, .int32);
        self.lut_dirty = false;
        return self.gpu_lut;
    }

    fn deinit(self: *LayerMeta, allocator: std.mem.Allocator) void {
        self.freeGpuLut();
        self.host_lut.deinit(allocator);
        self.last_selected.deinit(allocator);
    }
};

/// Persistent unified-memory GPU block slab paired 1:1 with a global logical-block `CachePlanner`.
/// Slot `s` (`0 .. block_cap - 1`) occupies token rows `[s * block_tokens .. (s + 1) * block_tokens)`
/// in `k` and `v`. Read-only during attention (zero copy on hits; miss-delta-only updates on misses).
const GpuBlockSlab = struct {
    geom: BlockGeometry,
    elem_bytes: usize,
    k_row_bytes: usize,
    v_row_bytes: usize,
    k_head_bytes: usize,
    v_head_bytes: usize,
    k_blk_bytes: usize,
    v_blk_bytes: usize,
    ppb: u32,
    disk_blk_bytes: usize,
    block_cap: u32,
    total_tokens: usize,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    k_ptr: [*]u8,
    v_ptr: [*]u8,
    planner: mflash_planner.CachePlanner,
    /// Maps logical `(history_id, layer, logical_bid, gen)` -> starting 4 KiB SSD LBA.
    lba_map: std.AutoHashMapUnmanaged(BlockKey, u64) = .{},
    next_lba: u64 = 0,
    free_lbas: std.ArrayList(u64) = .empty,
    /// Reusable page-aligned DMA scratch buffer for NVMe cold-miss reads (sized to max miss wave).
    io_scratch: []align(BLOCK_BYTES) u8 = &.{},
    last_seen_evictions: u64 = 0,

    fn init(
        allocator: std.mem.Allocator,
        geom: BlockGeometry,
        ram_budget_bytes: u64,
        s: mlx.mlx_stream,
    ) !GpuBlockSlab {
        const elem_bytes = try geom.elemBytes();
        const k_head_bytes = try geom.kHeadBytes();
        const v_head_bytes = try geom.vHeadBytes();
        const k_blk_bytes = try geom.kBytes();
        const v_blk_bytes = try geom.vBytes();
        const ppb = try geom.pagesPerBlock();
        const disk_blk_bytes: usize = @as(usize, ppb) * BLOCK_BYTES;
        const raw_cap = ram_budget_bytes / disk_blk_bytes;
        if (raw_cap == 0) return error.SlabTooSmallForBlock;
        const block_cap: u32 = @intCast(@min(raw_cap, @as(u64, std.math.maxInt(u32))));
        const total_tokens: usize = @as(usize, block_cap) * @as(usize, geom.block_tokens);

        var planner = try mflash_planner.CachePlanner.init(allocator, block_cap);
        errdefer planner.deinit();

        const k_shape = [_]c_int{ 1, @intCast(geom.h_kv), @intCast(total_tokens), @intCast(geom.head_dim) };
        const v_shape = [_]c_int{ 1, @intCast(geom.h_kv), @intCast(total_tokens), @intCast(geom.v_head_dim) };
        var k_arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(k_arr);
        var v_arr = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(v_arr);
        try mlx.check(mlx.mlx_zeros(&k_arr, &k_shape, 4, geom.dtype, s));
        try mlx.check(mlx.mlx_zeros(&v_arr, &v_shape, 4, geom.dtype, s));
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        _ = mlx.mlx_vector_array_append_value(ev, k_arr);
        _ = mlx.mlx_vector_array_append_value(ev, v_arr);
        try mlx.check(mlx.mlx_eval(ev));

        const k_const = mlx.mlx_array_data_uint8(k_arr) orelse return error.UnreadableArray;
        const v_const = mlx.mlx_array_data_uint8(v_arr) orelse return error.UnreadableArray;

        return .{
            .geom = geom,
            .elem_bytes = elem_bytes,
            .k_row_bytes = @as(usize, geom.head_dim) * elem_bytes,
            .v_row_bytes = @as(usize, geom.v_head_dim) * elem_bytes,
            .k_head_bytes = k_head_bytes,
            .v_head_bytes = v_head_bytes,
            .k_blk_bytes = k_blk_bytes,
            .v_blk_bytes = v_blk_bytes,
            .ppb = ppb,
            .disk_blk_bytes = disk_blk_bytes,
            .block_cap = block_cap,
            .total_tokens = total_tokens,
            .k = k_arr,
            .v = v_arr,
            .k_ptr = @constCast(k_const),
            .v_ptr = @constCast(v_const),
            .planner = planner,
        };
    }

    fn deinit(self: *GpuBlockSlab, allocator: std.mem.Allocator) void {
        if (self.k.ctx != null) _ = mlx.mlx_array_free(self.k);
        if (self.v.ctx != null) _ = mlx.mlx_array_free(self.v);
        self.k = .{ .ctx = null };
        self.v = .{ .ctx = null };
        self.planner.deinit();
        self.lba_map.deinit(allocator);
        self.free_lbas.deinit(allocator);
        if (self.io_scratch.len > 0) allocator.free(self.io_scratch);
        self.io_scratch = &.{};
    }

    fn matchesGeom(self: *const GpuBlockSlab, geom: BlockGeometry) bool {
        return std.meta.eql(self.geom, geom);
    }

    fn ensureScratch(self: *GpuBlockSlab, allocator: std.mem.Allocator, need_bytes: usize) ![]align(BLOCK_BYTES) u8 {
        if (need_bytes == 0) return self.io_scratch[0..0];
        if (self.io_scratch.len < need_bytes) {
            const next_len = ((need_bytes + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES;
            const fresh = try allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), next_len);
            if (self.io_scratch.len > 0) allocator.free(self.io_scratch);
            self.io_scratch = fresh;
        }
        return self.io_scratch[0..need_bytes];
    }

    fn writeSlotFromHostSpan(
        self: *GpuBlockSlab,
        slot_idx: u32,
        k_raw: [*]const u8,
        v_raw: [*]const u8,
        span_tokens: usize,
        b_rel: usize,
    ) void {
        const bt: usize = self.geom.block_tokens;
        const slot_tok: usize = @as(usize, slot_idx) * bt;
        for (0..self.geom.h_kv) |h| {
            const k_src_off = (h * span_tokens + b_rel * bt) * self.k_row_bytes;
            const k_dst_off = (h * self.total_tokens + slot_tok) * self.k_row_bytes;
            @memcpy(self.k_ptr[k_dst_off .. k_dst_off + self.k_head_bytes], k_raw[k_src_off .. k_src_off + self.k_head_bytes]);

            const v_src_off = (h * span_tokens + b_rel * bt) * self.v_row_bytes;
            const v_dst_off = (h * self.total_tokens + slot_tok) * self.v_row_bytes;
            @memcpy(self.v_ptr[v_dst_off .. v_dst_off + self.v_head_bytes], v_raw[v_src_off .. v_src_off + self.v_head_bytes]);
        }
    }

    fn unpackDiskBlockIntoSlot(self: *GpuBlockSlab, slot_idx: u32, blk_flat: []const u8) void {
        const bt: usize = self.geom.block_tokens;
        const slot_tok: usize = @as(usize, slot_idx) * bt;
        for (0..self.geom.h_kv) |h| {
            const k_src_off = h * self.k_head_bytes;
            const k_dst_off = (h * self.total_tokens + slot_tok) * self.k_row_bytes;
            @memcpy(self.k_ptr[k_dst_off .. k_dst_off + self.k_head_bytes], blk_flat[k_src_off .. k_src_off + self.k_head_bytes]);

            const v_src_off = self.k_blk_bytes + h * self.v_head_bytes;
            const v_dst_off = (h * self.total_tokens + slot_tok) * self.v_row_bytes;
            @memcpy(self.v_ptr[v_dst_off .. v_dst_off + self.v_head_bytes], blk_flat[v_src_off .. v_src_off + self.v_head_bytes]);
        }
    }

    fn copySlotToHostGather(
        self: *const GpuBlockSlab,
        slot_idx: u32,
        k_out: []u8,
        v_out: []u8,
        sel_tokens: usize,
        dst_blk_idx: usize,
    ) void {
        const bt: usize = self.geom.block_tokens;
        const slot_tok: usize = @as(usize, slot_idx) * bt;
        for (0..self.geom.h_kv) |h| {
            const k_src_off = (h * self.total_tokens + slot_tok) * self.k_row_bytes;
            const k_dst_off = (h * sel_tokens + dst_blk_idx * bt) * self.k_row_bytes;
            @memcpy(k_out[k_dst_off .. k_dst_off + self.k_head_bytes], self.k_ptr[k_src_off .. k_src_off + self.k_head_bytes]);

            const v_src_off = (h * self.total_tokens + slot_tok) * self.v_row_bytes;
            const v_dst_off = (h * sel_tokens + dst_blk_idx * bt) * self.v_row_bytes;
            @memcpy(v_out[v_dst_off .. v_dst_off + self.v_head_bytes], self.v_ptr[v_src_off .. v_src_off + self.v_head_bytes]);
        }
    }

    fn lookupLba(self: *const GpuBlockSlab, key: BlockKey) ?u64 {
        var k = key;
        if (k.generation == 0) k.generation = self.planner.currentGeneration(k.history_id);
        return self.lba_map.get(k);
    }

    fn getOrAllocLba(self: *GpuBlockSlab, allocator: std.mem.Allocator, key: BlockKey) !u64 {
        var k = key;
        if (k.generation == 0) k.generation = self.planner.currentGeneration(k.history_id);
        if (self.lba_map.get(k)) |lba| return lba;
        const lba = if (self.free_lbas.items.len > 0) self.free_lbas.pop().? else blk: {
            const v = self.next_lba;
            self.next_lba += self.ppb;
            break :blk v;
        };
        try self.lba_map.put(allocator, k, lba);
        return lba;
    }

    fn releaseHistory(self: *GpuBlockSlab, allocator: std.mem.Allocator, history_id: u32) !void {
        _ = try self.planner.invalidateHistory(history_id);
        var to_remove: std.ArrayList(BlockKey) = .empty;
        defer to_remove.deinit(allocator);
        var it = self.lba_map.iterator();
        while (it.next()) |e| {
            if (e.key_ptr.history_id == history_id) {
                try to_remove.append(allocator, e.key_ptr.*);
                try self.free_lbas.append(allocator, e.value_ptr.*);
            }
        }
        for (to_remove.items) |k| _ = self.lba_map.remove(k);
    }
};

const PendingWrite = struct {
    wave: mflash_io.IoPool.StripedWave,
    buf: []align(BLOCK_BYTES) u8,
    requests: []mflash_io.IoRequest,
    results: []mflash_io.IoStatus,

    fn finishAndDeinit(self: *PendingWrite, allocator: std.mem.Allocator) void {
        self.wave.finish(self.results);
        allocator.free(self.buf);
        allocator.free(self.requests);
        allocator.free(self.results);
    }
};

const PendingSpec = struct {
    history_id: u32,
    layer: u16,
    plan: mflash_planner.LayerPlan,
    wave: ?mflash_io.IoPool.StripedWave = null,
    requests: []mflash_io.IoRequest = &.{},
    results: []mflash_io.IoStatus = &.{},
    scratch: []align(BLOCK_BYTES) u8 = &.{},

    fn deinit(self: *PendingSpec, allocator: std.mem.Allocator) void {
        if (self.wave) |*w| w.deinit();
        self.wave = null;
        if (self.requests.len > 0) allocator.free(self.requests);
        if (self.results.len > 0) allocator.free(self.results);
        if (self.scratch.len > 0) allocator.free(self.scratch);
        self.plan.deinit(allocator);
    }
};

pub const MFlashKvPager = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    backing_path: [:0]u8,
    ram_budget_bytes: u64,
    pool: mflash_io.IoPool,
    gpu_slab: ?GpuBlockSlab = null,
    last_gpu_stream: ?mlx.mlx_stream = null,
    next_history_id: u32 = 1,
    layers: std.AutoHashMapUnmanaged(LayerKey, LayerMeta) = .{},
    pending_write: ?PendingWrite = null,
    pending_spec: ?PendingSpec = null,
    /// Cold logical blocks warmed by speculative prefetch and awaiting consumption.
    warm_spec_blocks: std.AutoHashMapUnmanaged(BlockKey, void) = .{},
    counters: PagerStats = .{},

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        backing_dir: []const u8,
        ram_budget_bytes: u64,
        queue_count: usize,
    ) !MFlashKvPager {
        if (ram_budget_bytes < BLOCK_BYTES) return error.InvalidCapacity;

        try ensureDirExists(allocator, backing_dir);
        const trimmed_dir = std.mem.trimEnd(u8, backing_dir, "/");
        const seq = shared_state.get().next_backing_seq.fetchAdd(1, .monotonic);
        const path = try std.fmt.allocPrintSentinel(
            allocator,
            "{s}/mflash-kv-{d}-{d}.bin",
            .{ if (trimmed_dir.len > 0) trimmed_dir else "/tmp", currentPid(), seq },
            0,
        );
        errdefer {
            crt.unlink(path.ptr);
            allocator.free(path);
        }

        const queues = if (queue_count == 0) mflash_io.configuredQueues() else queue_count;
        var pool = try mflash_io.IoPool.initSingleFile(allocator, io, path, queues);
        errdefer pool.deinit();

        return .{
            .allocator = allocator,
            .io = io,
            .backing_path = path,
            .ram_budget_bytes = ram_budget_bytes,
            .pool = pool,
        };
    }

    pub fn deinit(self: *MFlashKvPager) void {
        self.finishPendingPrefetchLocked(null);
        self.finishPendingWriteLocked();
        if (self.gpu_slab) |*slab| slab.deinit(self.allocator);
        self.gpu_slab = null;
        self.pool.deinit();
        crt.unlink(self.backing_path.ptr);
        self.allocator.free(self.backing_path);

        var it = self.layers.valueIterator();
        while (it.next()) |meta| meta.deinit(self.allocator);
        self.layers.deinit(self.allocator);
        self.warm_spec_blocks.deinit(self.allocator);
    }
    pub fn allocHistory(self: *MFlashKvPager) u32 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const id = self.next_history_id;
        self.next_history_id +%= 1;
        if (self.next_history_id == 0) self.next_history_id = 1;
        return id;
    }

    pub fn invalidateHistory(self: *MFlashKvPager, history_id: u32) void {
        if (history_id == 0) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        self.finishPendingPrefetchLocked(null);
        self.finishPendingWriteLocked();
        if (self.gpu_slab) |*slab| {
            slab.releaseHistory(self.allocator, history_id) catch {};
        }

        var drop_layers: std.ArrayList(LayerKey) = .empty;
        defer drop_layers.deinit(self.allocator);
        var lit = self.layers.iterator();
        while (lit.next()) |e| {
            if (e.key_ptr.history_id == history_id) {
                drop_layers.append(self.allocator, e.key_ptr.*) catch {};
            }
        }
        for (drop_layers.items) |k| {
            if (self.layers.fetchRemove(k)) |removed| {
                var m = removed.value;
                m.deinit(self.allocator);
            }
        }

        var drop_warm: std.ArrayList(BlockKey) = .empty;
        defer drop_warm.deinit(self.allocator);
        var wit = self.warm_spec_blocks.keyIterator();
        while (wit.next()) |k| {
            if (k.history_id == history_id) drop_warm.append(self.allocator, k.*) catch {};
        }
        for (drop_warm.items) |k| _ = self.warm_spec_blocks.remove(k);
    }

    pub fn rewindLayer(self: *MFlashKvPager, history_id: u32, layer: u16, spilled_blocks: u32) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.finishPendingPrefetchLocked(null);
        self.finishPendingWriteLocked();
        if (self.layers.getPtr(.{ .history_id = history_id, .layer = layer })) |meta| {
            if (spilled_blocks < meta.spilled_blocks) {
                meta.spilled_blocks = spilled_blocks;
                meta.last_selected.clearRetainingCapacity();
                if (meta.host_lut.items.len > spilled_blocks) {
                    meta.host_lut.shrinkRetainingCapacity(spilled_blocks);
                }
                meta.freeGpuLut();
            }
        }
    }

    pub fn spilledBlocks(self: *MFlashKvPager, history_id: u32, layer: u16) u32 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const meta = self.layers.get(.{ .history_id = history_id, .layer = layer }) orelse return 0;
        return meta.spilled_blocks;
    }

    /// True when `n_blocks` new logical blocks of `geom` can be installed hot in `gpu_slab`
    /// without evicting any live resident block from any active history/layer.
    pub fn canInstallWithoutEviction(self: *MFlashKvPager, n_blocks: u32, geom: BlockGeometry) bool {
        const ppb = geom.pagesPerBlock() catch return false;
        const disk_blk_bytes: u64 = @as(u64, ppb) * BLOCK_BYTES;
        const cap_u64 = self.ram_budget_bytes / disk_blk_bytes;
        if (cap_u64 == 0) return false;
        const cap: u32 = @intCast(@min(cap_u64, @as(u64, std.math.maxInt(u32))));

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.gpu_slab) |*slab| {
            if (!slab.matchesGeom(geom)) return false;
            if (slab.planner.free_list.items.len >= n_blocks) return true;
            var live_slots: u64 = 0;
            for (slab.planner.meta) |m| {
                if (m.occupied and m.key.generation == slab.planner.currentGeneration(m.key.history_id)) {
                    live_slots += 1;
                }
            }
            const avail: u64 = @as(u64, slab.block_cap) -| live_slots;
            return @as(u64, n_blocks) <= avail;
        }
        return @as(u64, n_blocks) <= cap;
    }

    fn ensureSlabLocked(self: *MFlashKvPager, geom: BlockGeometry, s: mlx.mlx_stream) !*GpuBlockSlab {
        if (mlx.streamIsGpu(s)) self.last_gpu_stream = s;
        if (self.gpu_slab) |*slab| {
            if (!slab.matchesGeom(geom)) return error.GeometryMismatch;
            return slab;
        }
        self.gpu_slab = try GpuBlockSlab.init(self.allocator, geom, self.ram_budget_bytes, s);
        return &self.gpu_slab.?;
    }

    fn finishPendingWriteLocked(self: *MFlashKvPager) void {
        if (self.pending_write) |*pw| {
            pw.finishAndDeinit(self.allocator);
            self.pending_write = null;
        }
    }

    fn reconcileResidencyAfterEvictionsLocked(self: *MFlashKvPager, slab: *GpuBlockSlab) void {
        if (slab.planner.stats.evictions == slab.last_seen_evictions) return;
        slab.last_seen_evictions = slab.planner.stats.evictions;

        var it = self.layers.iterator();
        while (it.next()) |e| {
            const meta = e.value_ptr;
            if (!meta.all_resident) continue;
            const lk = e.key_ptr.*;
            const cur_gen = slab.planner.currentGeneration(lk.history_id);
            if (meta.host_lut.items.len < meta.spilled_blocks) {
                meta.all_resident = false;
                meta.freeGpuLut();
                continue;
            }
            var still_all = true;
            for (meta.host_lut.items[0..meta.spilled_blocks], 0..) |slot_i32, bid| {
                if (slot_i32 < 0) {
                    still_all = false;
                    break;
                }
                const slot_u32: u32 = @intCast(slot_i32);
                if (slot_u32 >= slab.block_cap) {
                    still_all = false;
                    break;
                }
                const m = &slab.planner.meta[slot_u32];
                if (!m.occupied or
                    m.key.history_id != lk.history_id or
                    m.key.layer != lk.layer or
                    m.key.block_id != @as(u32, @intCast(bid)) or
                    m.key.generation != cur_gen)
                {
                    still_all = false;
                    break;
                }
            }
            if (!still_all) {
                meta.all_resident = false;
                meta.freeGpuLut();
            }
        }
    }
    /// Pack completed historical KV blocks `[first_block .. end_block)` into 4 KiB pages and persist
    /// them to NVMe via `MFlashStore`. `k` and `v` hold rows starting at absolute token `kv_base_tokens`.
    pub fn spillCompletedBlocks(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        k: mlx.mlx_array,
        v: mlx.mlx_array,
        block_tokens: u32,
        first_block: u32,
        end_block: u32,
        kv_base_tokens: usize,
        install_hot: bool,
        s: mlx.mlx_stream,
    ) !u32 {
        if (end_block <= first_block or block_tokens == 0) return 0;
        if (k.ctx == null or v.ctx == null) return error.InvalidInput;
        if (mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(v) != 4) return error.InvalidRank;

        const ks = mlx.getShape(k);
        const vs = mlx.getShape(v);
        if (ks[0] != 1 or vs[0] != 1 or ks[1] != vs[1] or ks[2] != vs[2]) return error.ShapeMismatch;
        const dt = mlx.mlx_array_dtype(k);
        if (mlx.mlx_array_dtype(v) != dt) return error.DtypeMismatch;

        const geom: BlockGeometry = .{
            .h_kv = @intCast(ks[1]),
            .block_tokens = block_tokens,
            .head_dim = @intCast(ks[3]),
            .v_head_dim = @intCast(vs[3]),
            .dtype = dt,
        };
        const elem_bytes = try geom.elemBytes();
        const k_head_bytes = try geom.kHeadBytes();
        const v_head_bytes = try geom.vHeadBytes();
        const k_blk_bytes = try geom.kBytes();
        const ppb = try geom.pagesPerBlock();

        const start_abs: usize = @as(usize, first_block) * @as(usize, block_tokens);
        const end_abs: usize = @as(usize, end_block) * @as(usize, block_tokens);
        const local_len: usize = @intCast(ks[2]);
        if (start_abs < kv_base_tokens or end_abs - kv_base_tokens > local_len) return error.RangeOutOfBounds;
        const rel_start: c_int = @intCast(start_abs - kv_base_tokens);
        const rel_end: c_int = @intCast(end_abs - kv_base_tokens);
        const span_tokens: usize = @intCast(rel_end - rel_start);

        // Slice ONLY the newly completed blocks before materializing to host bytes.
        const strides = [_]c_int{ 1, 1, 1, 1 };
        var k_span = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_span);
        var v_span = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_span);
        if (rel_start == 0 and rel_end == ks[2]) {
            try mlx.check(mlx.mlx_contiguous(&k_span, k, false, s));
            try mlx.check(mlx.mlx_contiguous(&v_span, v, false, s));
        } else {
            var k_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_sl);
            var v_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_sl);
            try mlx.check(mlx.mlx_slice(&k_sl, k, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, ks[1], rel_end, ks[3] }, 4, &strides, 4, s));
            try mlx.check(mlx.mlx_slice(&v_sl, v, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, vs[1], rel_end, vs[3] }, 4, &strides, 4, s));
            try mlx.check(mlx.mlx_contiguous(&k_span, k_sl, false, s));
            try mlx.check(mlx.mlx_contiguous(&v_span, v_sl, false, s));
        }

        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        _ = mlx.mlx_vector_array_append_value(ev, k_span);
        _ = mlx.mlx_vector_array_append_value(ev, v_span);
        try mlx.check(mlx.mlx_eval(ev));

        const k_raw = mlx.mlx_array_data_uint8(k_span) orelse return error.UnreadableArray;
        const v_raw = mlx.mlx_array_data_uint8(v_span) orelse return error.UnreadableArray;

        const n_blocks: usize = end_block - first_block;
        const total_pages: usize = n_blocks * ppb;
        const disk_blk_bytes: usize = @as(usize, ppb) * BLOCK_BYTES;
        const total_bytes: usize = n_blocks * disk_blk_bytes;

        const buf = try self.allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), total_bytes);
        var buf_owned = true;
        defer if (buf_owned) self.allocator.free(buf);
        const reqs = try self.allocator.alloc(mflash_io.IoRequest, n_blocks);
        var reqs_owned = true;
        defer if (reqs_owned) self.allocator.free(reqs);
        const results = try self.allocator.alloc(mflash_io.IoStatus, n_blocks);
        var results_owned = true;
        defer if (results_owned) self.allocator.free(results);

        const k_row_bytes: usize = @as(usize, geom.head_dim) * elem_bytes;
        const v_row_bytes: usize = @as(usize, geom.v_head_dim) * elem_bytes;

        for (0..n_blocks) |b_rel| {
            const blk_flat = buf[b_rel * disk_blk_bytes .. (b_rel + 1) * disk_blk_bytes];
            @memset(blk_flat, 0);
            for (0..geom.h_kv) |h| {
                const k_src_off = (h * span_tokens + b_rel * block_tokens) * k_row_bytes;
                const k_dst_off = h * k_head_bytes;
                @memcpy(blk_flat[k_dst_off .. k_dst_off + k_head_bytes], k_raw[k_src_off .. k_src_off + k_head_bytes]);

                const v_src_off = (h * span_tokens + b_rel * block_tokens) * v_row_bytes;
                const v_dst_off = k_blk_bytes + h * v_head_bytes;
                @memcpy(blk_flat[v_dst_off .. v_dst_off + v_head_bytes], v_raw[v_src_off .. v_src_off + v_head_bytes]);
            }
        }

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        self.finishPendingPrefetchLocked(s);
        self.finishPendingWriteLocked();

        const slab = try self.ensureSlabLocked(geom, s);
        const lk: LayerKey = .{ .history_id = history_id, .layer = layer };
        const gop = try self.layers.getOrPut(self.allocator, lk);
        if (!gop.found_existing) gop.value_ptr.* = .{};
        const meta = gop.value_ptr;

        const cur_gen = slab.planner.currentGeneration(history_id);
        const hot_start_rel: usize = if (!install_hot)
            n_blocks
        else if (n_blocks <= slab.block_cap)
            0
        else
            n_blocks - slab.block_cap;

        if (hot_start_rel > 0) {
            meta.all_resident = false;
            meta.freeGpuLut();
        } else if (meta.all_resident) {
            if (meta.host_lut.items.len < end_block) {
                const old_len = meta.host_lut.items.len;
                try meta.host_lut.resize(self.allocator, end_block);
                @memset(meta.host_lut.items[old_len..end_block], -1);
            }
        }

        // Advance planner sequence so hot-install never collides with the previous layer's plan_seq.
        if (hot_start_rel < n_blocks) slab.planner.plan_seq += 1;
        var synced_gpu = false;
        for (0..n_blocks) |b_rel| {
            const logical_bid: u32 = first_block + @as(u32, @intCast(b_rel));
            const key: BlockKey = .{
                .history_id = history_id,
                .layer = layer,
                .block_id = logical_bid,
                .generation = cur_gen,
            };
            const lba = try slab.getOrAllocLba(self.allocator, key);
            reqs[b_rel] = .{
                .block_id = lba,
                .address = buf[b_rel * disk_blk_bytes ..].ptr,
                .len = @intCast(disk_blk_bytes),
            };
            if (b_rel >= hot_start_rel) {
                const may_reuse_slot = slab.planner.free_list.items.len == 0;
                const inst = try slab.planner.installWarmupBlock(key);
                if (may_reuse_slot and !synced_gpu and mlx.streamIsGpu(s)) {
                    _ = mlx.mlx_synchronize(s);
                    synced_gpu = true;
                }
                slab.writeSlotFromHostSpan(inst.slot_idx, k_raw, v_raw, span_tokens, b_rel);
                if (meta.all_resident) {
                    meta.host_lut.items[logical_bid] = @intCast(inst.slot_idx);
                    meta.lut_dirty = true;
                }
            } else if (slab.planner.map.get(key)) |existing_slot| {
                const m = &slab.planner.meta[existing_slot];
                if (m.occupied and std.meta.eql(m.key, key)) {
                    if (!synced_gpu and mlx.streamIsGpu(s)) {
                        _ = mlx.mlx_synchronize(s);
                        synced_gpu = true;
                    }
                    slab.writeSlotFromHostSpan(existing_slot, k_raw, v_raw, span_tokens, b_rel);
                }
            }
        }

        meta.spilled_blocks = @max(meta.spilled_blocks, end_block);
        meta.pages_per_block = ppb;
        meta.block_tokens = block_tokens;
        meta.h_kv = geom.h_kv;
        meta.head_dim = geom.head_dim;
        meta.v_head_dim = geom.v_head_dim;
        meta.dtype = geom.dtype;

        self.reconcileResidencyAfterEvictionsLocked(slab);

        // Small decode-time hot spills (1-4 blocks) overlap NVMe writeback asynchronously with GPU compute.
        var wave = try self.pool.submitStriped(reqs, .write);
        if (install_hot and n_blocks <= 4) {
            self.pending_write = .{
                .wave = wave,
                .buf = buf,
                .requests = reqs,
                .results = results,
            };
            buf_owned = false;
            reqs_owned = false;
            results_owned = false;
        } else {
            wave.finish(results);
            for (results) |st| {
                if (st.code != .success) return error.WriteFailed;
            }
        }

        self.counters.blocks_spilled += n_blocks;
        self.counters.pages_spilled += total_pages;
        return @intCast(n_blocks);
    }

    /// Submit non-blocking speculative async NVMe prefetch for `predicted_block_ids` on `(history_id, layer)`.
    /// Never mutates exact block selection: any wrong prediction is harmlessly ignored at gather time.
    pub fn submitSpeculativePrefetch(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        predicted_block_ids: []const i32,
    ) !bool {
        if (predicted_block_ids.len == 0) return false;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.submitSpeculativePrefetchLocked(history_id, layer, predicted_block_ids);
    }

    /// Submit speculative async prefetch for `target_layer` using that layer's previous-step selected blocks.
    pub fn submitSpeculativePrefetchFromHistory(
        self: *MFlashKvPager,
        history_id: u32,
        target_layer: u16,
    ) !bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const meta = self.layers.get(.{ .history_id = history_id, .layer = target_layer }) orelse return false;
        if (meta.last_selected.items.len == 0 or meta.spilled_blocks == 0) return false;
        const copy = try self.allocator.dupe(i32, meta.last_selected.items);
        defer self.allocator.free(copy);
        return self.submitSpeculativePrefetchLocked(history_id, target_layer, copy);
    }

    fn submitSpeculativePrefetchLocked(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        predicted_block_ids: []const i32,
    ) !bool {
        self.finishPendingPrefetchLocked(null);
        self.finishPendingWriteLocked();

        const slab = if (self.gpu_slab) |*sl| sl else return false;
        const meta = self.layers.get(.{ .history_id = history_id, .layer = layer }) orelse return false;
        if (meta.all_resident or meta.spilled_blocks == 0 or slab.block_cap == 0) return false;

        var valid_ids: std.ArrayList(u32) = .empty;
        defer valid_ids.deinit(self.allocator);
        for (predicted_block_ids) |raw_bid| {
            if (raw_bid < 0) continue;
            const bid: u32 = @intCast(raw_bid);
            if (bid >= meta.spilled_blocks) continue;
            if (valid_ids.items.len >= slab.block_cap) break;
            const probe_key: BlockKey = .{ .history_id = history_id, .layer = layer, .block_id = bid };
            if (slab.lookupLba(probe_key) == null) continue;
            try valid_ids.append(self.allocator, bid);
        }
        if (valid_ids.items.len == 0) return false;

        const asks = try self.allocator.alloc(BlockAsk, valid_ids.items.len);
        defer self.allocator.free(asks);
        for (valid_ids.items, 0..) |bid, bi| {
            const key: BlockKey = .{ .history_id = history_id, .layer = layer, .block_id = bid };
            const lba = slab.lookupLba(key) orelse return false;
            asks[bi] = .{ .key = key, .ssd_block_id = lba };
        }

        var plan = try slab.planner.planLayer(asks);
        errdefer plan.deinit(self.allocator);
        self.reconcileResidencyAfterEvictionsLocked(slab);

        if (plan.misses.len == 0) {
            self.pending_spec = .{
                .history_id = history_id,
                .layer = layer,
                .plan = plan,
            };
            self.counters.spec_prefetch_submitted += 1;
            return true;
        }

        const scratch = try self.allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), plan.misses.len * slab.disk_blk_bytes);
        errdefer self.allocator.free(scratch);
        const reqs = try self.allocator.alloc(mflash_io.IoRequest, plan.misses.len);
        errdefer self.allocator.free(reqs);
        const results = try self.allocator.alloc(mflash_io.IoStatus, plan.misses.len);
        errdefer self.allocator.free(results);

        for (plan.misses, 0..) |miss, i| {
            reqs[i] = .{
                .block_id = miss.ssd_block_id,
                .address = scratch[i * slab.disk_blk_bytes ..].ptr,
                .len = @intCast(slab.disk_blk_bytes),
            };
        }

        const wave = try self.pool.submitStriped(reqs, .read);
        self.pending_spec = .{
            .history_id = history_id,
            .layer = layer,
            .plan = plan,
            .wave = wave,
            .requests = reqs,
            .results = results,
            .scratch = scratch,
        };
        self.counters.spec_prefetch_submitted += 1;
        return true;
    }

    /// Await and settle any in-flight speculative NVMe prefetch wave safely.
    pub fn cancelOrFinishPrefetch(self: *MFlashKvPager) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.finishPendingPrefetchLocked(null);
    }

    fn finishPendingPrefetchLocked(self: *MFlashKvPager, s_opt: ?mlx.mlx_stream) void {
        if (self.pending_spec) |*spec| {
            var io_errors: u32 = 0;
            if (spec.wave) |*w| {
                w.finish(spec.results);
                spec.wave = null;
                for (spec.results) |st| {
                    if (st.code != .success) io_errors += 1;
                }
            }
            if (self.gpu_slab) |*slab| {
                const miss_cnt = spec.plan.misses.len;
                self.counters.ssd_reads += @as(u64, miss_cnt) * @as(u64, slab.ppb);
                if (io_errors == 0 and miss_cnt > 0) {
                    const sync_s = s_opt orelse self.last_gpu_stream;
                    if (sync_s) |s| {
                        if (mlx.streamIsGpu(s)) _ = mlx.mlx_synchronize(s);
                    }
                    const gen = slab.planner.currentGeneration(spec.history_id);
                    for (spec.plan.misses, 0..) |miss, i| {
                        const blk_slice = spec.scratch[i * slab.disk_blk_bytes .. (i + 1) * slab.disk_blk_bytes];
                        slab.unpackDiskBlockIntoSlot(miss.slot_idx, blk_slice);
                        const lk: BlockKey = .{
                            .history_id = spec.history_id,
                            .layer = spec.layer,
                            .block_id = miss.key.block_id,
                            .generation = gen,
                        };
                        self.warm_spec_blocks.put(self.allocator, lk, {}) catch {};
                    }
                }
            }
            spec.deinit(self.allocator);
            self.pending_spec = null;
        }
    }

    /// Resolve `block_ids` through `CachePlanner` (RAM slab hits + NVMe cold-miss fetches),
    /// assemble compact `[1, h_kv, sel_tokens + tail_len, head_dim]` K/V arrays directly from
    /// the ready RAM slab plus optional in-RAM incomplete tail, and return them for exact SDPA.
    pub fn gatherSelectedBlocks(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        block_ids: []const i32,
        block_tokens: u32,
        h_kv: u32,
        head_dim: u32,
        v_head_dim: u32,
        dtype: mlx.mlx_dtype,
        tail_k: ?mlx.mlx_array,
        tail_v: ?mlx.mlx_array,
        s: mlx.mlx_stream,
    ) !GatheredKV {
        const geom: BlockGeometry = .{
            .h_kv = h_kv,
            .block_tokens = block_tokens,
            .head_dim = head_dim,
            .v_head_dim = v_head_dim,
            .dtype = dtype,
        };
        const elem_bytes = try geom.elemBytes();
        const tail_len: usize = if (tail_k) |tk| (if (tk.ctx != null) @intCast(mlx.getShape(tk)[2]) else 0) else 0;

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        self.finishPendingPrefetchLocked(s);
        self.finishPendingWriteLocked();

        const slab = if (self.gpu_slab) |*sl| sl else return error.LayerNotSpilled;
        if (!slab.matchesGeom(geom)) return error.GeometryMismatch;
        const meta = self.layers.getPtr(.{ .history_id = history_id, .layer = layer }) orelse return error.LayerNotSpilled;
        const max_blocks_per_wave: usize = slab.block_cap;
        if (max_blocks_per_wave == 0) return error.SlabTooSmallForBlock;

        var valid_ids: std.ArrayList(u32) = .empty;
        defer valid_ids.deinit(self.allocator);
        try valid_ids.ensureTotalCapacity(self.allocator, block_ids.len);
        for (block_ids) |raw_bid| {
            if (raw_bid < 0) continue;
            const bid: u32 = @intCast(raw_bid);
            if (bid >= meta.spilled_blocks) continue;
            valid_ids.appendAssumeCapacity(bid);
        }

        meta.last_selected.clearRetainingCapacity();
        try meta.last_selected.ensureTotalCapacity(self.allocator, valid_ids.items.len);
        for (valid_ids.items) |bid| meta.last_selected.appendAssumeCapacity(@intCast(bid));

        const n_sel = valid_ids.items.len;
        if (n_sel == 0) {
            self.clearWarmSpecForLayerLocked(history_id, layer);
            if (tail_len > 0) {
                var k_out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(k_out);
                var v_out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(v_out);
                try mlx.check(mlx.mlx_array_set(&k_out, tail_k.?));
                try mlx.check(mlx.mlx_array_set(&v_out, tail_v.?));
                return .{ .k = k_out, .v = v_out, .selected_blocks = 0, .tail_len = tail_len };
            }
            const k_shape = [_]c_int{ 1, @intCast(h_kv), 0, @intCast(head_dim) };
            const v_shape = [_]c_int{ 1, @intCast(h_kv), 0, @intCast(v_head_dim) };
            var k_empty = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(k_empty);
            var v_empty = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(v_empty);
            try mlx.check(mlx.mlx_zeros(&k_empty, &k_shape, 4, dtype, s));
            try mlx.check(mlx.mlx_zeros(&v_empty, &v_shape, 4, dtype, s));
            return .{ .k = k_empty, .v = v_empty, .selected_blocks = 0, .tail_len = 0 };
        }

        const sel_tokens = n_sel * @as(usize, block_tokens);
        const k_row_bytes: usize = @as(usize, head_dim) * elem_bytes;
        const v_row_bytes: usize = @as(usize, v_head_dim) * elem_bytes;
        const k_out_buf = try self.allocator.alloc(u8, @as(usize, h_kv) * sel_tokens * k_row_bytes);
        defer self.allocator.free(k_out_buf);
        const v_out_buf = try self.allocator.alloc(u8, @as(usize, h_kv) * sel_tokens * v_row_bytes);
        defer self.allocator.free(v_out_buf);

        const cur_gen = slab.planner.currentGeneration(history_id);
        var miss_blocks: std.AutoHashMapUnmanaged(u32, void) = .{};
        defer miss_blocks.deinit(self.allocator);
        var counted_blocks: std.AutoHashMapUnmanaged(u32, void) = .{};
        defer counted_blocks.deinit(self.allocator);

        var w_start: usize = 0;
        while (w_start < n_sel) {
            const w_end = @min(n_sel, w_start + max_blocks_per_wave);
            const chunk = valid_ids.items[w_start..w_end];
            const asks = try self.allocator.alloc(BlockAsk, chunk.len);
            defer self.allocator.free(asks);
            for (chunk, 0..) |bid, bi| {
                const key: BlockKey = .{ .history_id = history_id, .layer = layer, .block_id = bid };
                const lba = slab.lookupLba(key) orelse return error.BlockNotSpilled;
                asks[bi] = .{ .key = key, .ssd_block_id = lba };
            }

            var plan = try slab.planner.planLayer(asks);
            defer plan.deinit(self.allocator);
            self.reconcileResidencyAfterEvictionsLocked(slab);
            try self.fetchPlanMissesIntoSlabLocked(slab, plan.misses, s);

            miss_blocks.clearRetainingCapacity();
            for (plan.misses) |miss| try miss_blocks.put(self.allocator, miss.key.block_id, {});

            for (chunk, 0..) |bid, bi| {
                const seen_gop = try counted_blocks.getOrPut(self.allocator, bid);
                if (!seen_gop.found_existing) {
                    if (miss_blocks.contains(bid)) {
                        self.counters.misses += 1;
                    } else {
                        self.counters.hits += 1;
                        const spec_key: BlockKey = .{
                            .history_id = history_id,
                            .layer = layer,
                            .block_id = bid,
                            .generation = cur_gen,
                        };
                        if (self.warm_spec_blocks.fetchRemove(spec_key) != null) {
                            self.counters.spec_prefetch_hits += 1;
                        }
                    }
                }
                slab.copySlotToHostGather(plan.slots[bi], k_out_buf, v_out_buf, sel_tokens, w_start + bi);
            }
            w_start = w_end;
        }

        self.clearWarmSpecForLayerLocked(history_id, layer);

        const k_shape = [_]c_int{ 1, @intCast(h_kv), @intCast(sel_tokens), @intCast(head_dim) };
        const v_shape = [_]c_int{ 1, @intCast(h_kv), @intCast(sel_tokens), @intCast(v_head_dim) };
        const k_sel = mlx.mlx_array_new_data(k_out_buf.ptr, &k_shape, 4, dtype);
        errdefer _ = mlx.mlx_array_free(k_sel);
        const v_sel = mlx.mlx_array_new_data(v_out_buf.ptr, &v_shape, 4, dtype);
        errdefer _ = mlx.mlx_array_free(v_sel);

        if (tail_len > 0) {
            const k_parts = [_]mlx.mlx_array{ k_sel, tail_k.? };
            const k_vec = mlx.mlx_vector_array_new_data(&k_parts, 2);
            defer _ = mlx.mlx_vector_array_free(k_vec);
            var k_final = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(k_final);
            try mlx.check(mlx.mlx_concatenate_axis(&k_final, k_vec, 2, s));

            const v_parts = [_]mlx.mlx_array{ v_sel, tail_v.? };
            const v_vec = mlx.mlx_vector_array_new_data(&v_parts, 2);
            defer _ = mlx.mlx_vector_array_free(v_vec);
            var v_final = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(v_final);
            try mlx.check(mlx.mlx_concatenate_axis(&v_final, v_vec, 2, s));

            _ = mlx.mlx_array_free(k_sel);
            _ = mlx.mlx_array_free(v_sel);
            return .{ .k = k_final, .v = v_final, .selected_blocks = n_sel, .tail_len = tail_len };
        }

        return .{ .k = k_sel, .v = v_sel, .selected_blocks = n_sel, .tail_len = 0 };
    }

    /// Fetch ONLY `misses` from NVMe via `IoPool` and unpack ONLY those blocks straight into `slab`.
    /// Zero bytes copied and zero GPU syncs when `misses.len == 0` (warm RAM slab hit).
    fn fetchPlanMissesIntoSlabLocked(
        self: *MFlashKvPager,
        slab: *GpuBlockSlab,
        misses: []const mflash_planner.Miss,
        s: mlx.mlx_stream,
    ) !void {
        if (misses.len == 0) return;
        const scratch = try slab.ensureScratch(self.allocator, misses.len * slab.disk_blk_bytes);
        const reqs = try self.allocator.alloc(mflash_io.IoRequest, misses.len);
        defer self.allocator.free(reqs);
        const results = try self.allocator.alloc(mflash_io.IoStatus, misses.len);
        defer self.allocator.free(results);

        for (misses, 0..) |miss, i| {
            reqs[i] = .{
                .block_id = miss.ssd_block_id,
                .address = scratch[i * slab.disk_blk_bytes ..].ptr,
                .len = @intCast(slab.disk_blk_bytes),
            };
        }

        var wave = try self.pool.submitStriped(reqs, .read);
        wave.finish(results);
        self.counters.ssd_reads += @as(u64, misses.len) * @as(u64, slab.ppb);
        for (results) |st| {
            if (st.code != .success) return error.NvmeReadFailed;
        }

        // Guarantee any prior GPU reader of evicted slots finished before overwriting unified memory.
        if (mlx.streamIsGpu(s)) _ = mlx.mlx_synchronize(s);
        for (misses, 0..) |miss, i| {
            const blk_slice = scratch[i * slab.disk_blk_bytes .. (i + 1) * slab.disk_blk_bytes];
            slab.unpackDiskBlockIntoSlot(miss.slot_idx, blk_slice);
        }
    }

    /// Optimization #2: Zero-sync GPU-LUT fast path when all spilled blocks of `(history_id, layer)`
    /// reside in `gpu_slab`. Remaps `blocks` -> `slot_ids` asynchronously on GPU and dispatches
    /// `sparse_decode.attendSplitTail` directly — zero `mlx_array_eval(blocks)` and zero KV copies!
    fn tryAttendResidentGpuLut(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        q: mlx.mlx_array,
        blocks: mlx.mlx_array,
        tail_k: ?mlx.mlx_array,
        tail_v: ?mlx.mlx_array,
        nb: u32,
        kb: usize,
        ratio: c_int,
        attn_scale: f32,
        s: mlx.mlx_stream,
    ) !?mlx.mlx_array {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const slab = if (self.gpu_slab) |*sl| sl else return null;
        if (nb < kb or !canUseDirectSlabKernel(q, slab.geom, kb, s)) return null;
        const meta = self.layers.getPtr(.{ .history_id = history_id, .layer = layer }) orelse return null;
        if (!meta.all_resident or meta.spilled_blocks < nb or meta.host_lut.items.len < nb) return null;

        const gpu_lut = try meta.ensureGpuLut(nb);
        const lo = mlx.mlx_array_new_int(0);
        defer _ = mlx.mlx_array_free(lo);
        const hi = mlx.mlx_array_new_int(@intCast(nb - 1));
        defer _ = mlx.mlx_array_free(hi);
        var safe_b = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(safe_b);
        try mlx.check(mlx.mlx_clip(&safe_b, blocks, lo, hi, s));
        var slot_ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slot_ids);
        try mlx.check(mlx.mlx_take_axis(&slot_ids, gpu_lut, safe_b, 0, s));

        const out = (try sparse_decode.attendSplitTail(s, q, slab.k, slab.v, slot_ids, tail_k, tail_v, ratio, attn_scale)) orelse return null;
        self.counters.hits += kb;
        self.counters.gpu_lut_steps += 1;
        return out;
    }

    /// Optimization #1: Zero-copy `gpu_slab` + CPU `CachePlanner` miss-delta path.
    /// Resolves `block_ids` through global LRU, reads ONLY cold NVMe misses into `gpu_slab`,
    /// and feeds the tiny `[1, 1, n_sel]` `int32` `slot_ids` table straight to `attendSplitTail`.
    fn tryAttendDirectSlab(
        self: *MFlashKvPager,
        history_id: u32,
        layer: u16,
        next_prefetch_layer: ?u16,
        q: mlx.mlx_array,
        block_ids: []const i32,
        geom: BlockGeometry,
        tail_k: ?mlx.mlx_array,
        tail_v: ?mlx.mlx_array,
        ratio: c_int,
        attn_scale: f32,
        s: mlx.mlx_stream,
    ) !?mlx.mlx_array {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const slab = if (self.gpu_slab) |*sl| sl else return null;
        if (!slab.matchesGeom(geom)) return null;
        const meta = self.layers.getPtr(.{ .history_id = history_id, .layer = layer }) orelse return null;

        // Count valid blocks first to confirm eligibility before mutating planner state.
        var valid_ids: std.ArrayList(u32) = .empty;
        defer valid_ids.deinit(self.allocator);
        try valid_ids.ensureTotalCapacity(self.allocator, block_ids.len);
        for (block_ids) |raw_bid| {
            if (raw_bid < 0) continue;
            const bid: u32 = @intCast(raw_bid);
            if (bid >= meta.spilled_blocks) continue;
            valid_ids.appendAssumeCapacity(bid);
        }
        const n_sel = valid_ids.items.len;
        if (n_sel > slab.block_cap or !canUseDirectSlabKernel(q, slab.geom, n_sel, s)) return null;

        // Drain any in-flight speculative prefetch & pending NVMe write before demand planning.
        self.finishPendingPrefetchLocked(s);
        self.finishPendingWriteLocked();

        meta.last_selected.clearRetainingCapacity();
        try meta.last_selected.ensureTotalCapacity(self.allocator, n_sel);
        for (valid_ids.items) |bid| meta.last_selected.appendAssumeCapacity(@intCast(bid));

        const asks = try self.allocator.alloc(BlockAsk, n_sel);
        defer self.allocator.free(asks);
        for (valid_ids.items, 0..) |bid, bi| {
            const key: BlockKey = .{ .history_id = history_id, .layer = layer, .block_id = bid };
            const lba = slab.lookupLba(key) orelse return error.BlockNotSpilled;
            asks[bi] = .{ .key = key, .ssd_block_id = lba };
        }

        var plan = try slab.planner.planLayer(asks);
        defer plan.deinit(self.allocator);
        self.reconcileResidencyAfterEvictionsLocked(slab);
        try self.fetchPlanMissesIntoSlabLocked(slab, plan.misses, s);

        // Tally hits / misses / speculative prefetch hits cleanly (exact parity with gatherSelectedBlocks).
        const cur_gen = slab.planner.currentGeneration(history_id);
        var miss_set: std.AutoHashMapUnmanaged(u32, void) = .{};
        defer miss_set.deinit(self.allocator);
        for (plan.misses) |miss| try miss_set.put(self.allocator, miss.key.block_id, {});
        var counted: std.AutoHashMapUnmanaged(u32, void) = .{};
        defer counted.deinit(self.allocator);
        for (valid_ids.items) |bid| {
            const seen_gop = try counted.getOrPut(self.allocator, bid);
            if (!seen_gop.found_existing) {
                if (miss_set.contains(bid)) {
                    self.counters.misses += 1;
                } else {
                    self.counters.hits += 1;
                    const spec_key: BlockKey = .{
                        .history_id = history_id,
                        .layer = layer,
                        .block_id = bid,
                        .generation = cur_gen,
                    };
                    if (self.warm_spec_blocks.fetchRemove(spec_key) != null) {
                        self.counters.spec_prefetch_hits += 1;
                    }
                }
            }
        }
        self.clearWarmSpecForLayerLocked(history_id, layer);

        var stack_slots: [2048]i32 = undefined;
        const slot_buf: []i32 = if (n_sel <= stack_slots.len)
            stack_slots[0..n_sel]
        else
            try self.allocator.alloc(i32, n_sel);
        defer if (n_sel > stack_slots.len) self.allocator.free(slot_buf);
        for (plan.slots[0..n_sel], 0..) |sl, i| slot_buf[i] = @intCast(sl);

        const b_shape = [_]c_int{ 1, 1, @intCast(n_sel) };
        const slot_ids = mlx.mlx_array_new_data(slot_buf.ptr, &b_shape, 3, .int32);
        defer _ = mlx.mlx_array_free(slot_ids);

        const out = (try sparse_decode.attendSplitTail(s, q, slab.k, slab.v, slot_ids, tail_k, tail_v, ratio, attn_scale)) orelse return null;

        // Kick off non-blocking speculative NVMe prefetch for next full-attention layer.
        if (next_prefetch_layer) |next_l| {
            if (self.layers.get(.{ .history_id = history_id, .layer = next_l })) |next_meta| {
                if (!next_meta.all_resident and next_meta.last_selected.items.len > 0 and next_meta.spilled_blocks > 0) {
                    const copy = self.allocator.dupe(i32, next_meta.last_selected.items) catch null;
                    if (copy) |c| {
                        defer self.allocator.free(c);
                        _ = self.submitSpeculativePrefetchLocked(history_id, next_l, c) catch false;
                    }
                }
            }
        }
        return out;
    }

    fn clearWarmSpecForLayerLocked(self: *MFlashKvPager, history_id: u32, layer: u16) void {
        if (self.warm_spec_blocks.count() == 0) return;
        var drop: std.ArrayList(BlockKey) = .empty;
        defer drop.deinit(self.allocator);
        var it = self.warm_spec_blocks.keyIterator();
        while (it.next()) |k| {
            if (k.history_id == history_id and k.layer == layer) {
                drop.append(self.allocator, k.*) catch {};
            }
        }
        for (drop.items) |k| _ = self.warm_spec_blocks.remove(k);
    }

    pub fn stats(self: *MFlashKvPager) PagerStats {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var st = self.counters;
        st.evictions = if (self.gpu_slab) |*slab| slab.planner.stats.evictions else 0;
        return st;
    }
};

fn canUseDirectSlabKernel(q: mlx.mlx_array, geom: BlockGeometry, kb: usize, s: mlx.mlx_stream) bool {
    const qs = mlx.getShape(q);
    return mlx.streamIsGpu(s) and
        geom.dtype == .bfloat16 and
        mlx.mlx_array_dtype(q) == .bfloat16 and
        geom.head_dim == 256 and
        geom.v_head_dim == 256 and
        qs[3] == 256 and
        kb >= 8 and
        geom.block_tokens > 0 and
        @rem(32, geom.block_tokens) == 0 and
        geom.h_kv > 0 and
        @rem(@as(u32, @intCast(qs[1])), geom.h_kv) == 0 and
        @divTrunc(@as(u32, @intCast(qs[1])), geom.h_kv) <= 32;
}
/// Attend `q [1, H_q, 1, D]` over compact gathered `k`/`v [1, H_kv, sel * block_tokens + tail_len, D]`.
/// Uses `sparse_decode.attend` with ascending identity picks `[0..sel-1]` when eligible so output
/// is 100% bit-exact to full in-RAM `sparse_decode.attend`, falling back cleanly to exact MLX SDPA.
pub fn attendCompact(
    s: mlx.mlx_stream,
    allocator: std.mem.Allocator,
    q: mlx.mlx_array,
    gathered: *const GatheredKV,
    block_tokens: c_int,
    attn_scale: f32,
) !mlx.mlx_array {
    const ks = mlx.getShape(gathered.k);
    const vs = mlx.getShape(gathered.v);
    if (gathered.selected_blocks >= 8 and
        gathered.tail_len < @as(usize, @intCast(block_tokens)) and
        ks[3] == 256 and vs[3] == 256 and
        mlx.mlx_array_dtype(q) == .bfloat16 and
        mlx.mlx_array_dtype(gathered.k) == .bfloat16 and
        mlx.mlx_array_dtype(gathered.v) == .bfloat16 and
        block_tokens > 0 and @rem(32, block_tokens) == 0)
    {
        var stack_ids: [2048]i32 = undefined;
        const ids: []i32 = if (gathered.selected_blocks <= stack_ids.len)
            stack_ids[0..gathered.selected_blocks]
        else
            try allocator.alloc(i32, gathered.selected_blocks);
        defer if (gathered.selected_blocks > stack_ids.len) allocator.free(ids);
        for (ids, 0..) |*slot, i| slot.* = @intCast(i);

        const b_shape = [_]c_int{ 1, 1, @intCast(gathered.selected_blocks) };
        const id_blocks = mlx.mlx_array_new_data(ids.ptr, &b_shape, 3, .int32);
        defer _ = mlx.mlx_array_free(id_blocks);
        if (try sparse_decode.attend(s, q, gathered.k, gathered.v, id_blocks, block_tokens, attn_scale)) |out| {
            return out;
        }
    }

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);
    try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&out, q, gathered.k, gathered.v, attn_scale, "", none_mask, .{ .ctx = null }, false, s));
    return out;
}

/// Live NVMe-paged native QSA decode arm (`seq_len == 1`, dense KV, exact `qsa_blocks` from Qwen 4's
/// native QSA indexer). Returns `null` when unsupported (caller keeps stock in-RAM arm).
pub fn qsaPagedDecode(
    pager: *MFlashKvPager,
    history_id: u32,
    layer: u16,
    next_prefetch_layer: ?u16,
    q: mlx.mlx_array,
    k: mlx.mlx_array,
    v: mlx.mlx_array,
    blocks: mlx.mlx_array,
    ratio: c_int,
    attn_scale: f32,
    kv_base_tokens: usize,
    spilled_blocks_out: *u32,
    block_tokens_out: *u32,
    s: mlx.mlx_stream,
) !?mlx.mlx_array {
    if (ratio <= 0 or q.ctx == null or k.ctx == null or v.ctx == null or blocks.ctx == null) return null;
    if (mlx.mlx_array_ndim(q) != 4 or mlx.mlx_array_ndim(k) != 4 or mlx.mlx_array_ndim(blocks) != 3) return null;
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const bs = mlx.getShape(blocks);
    if (qs[0] != 1 or qs[2] != 1 or ks[0] != 1 or bs[0] != 1 or bs[1] != 1) return null;
    const dt = mlx.mlx_array_dtype(k);
    if (mlx.mlx_array_dtype(v) != dt) return null;
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return null;
    if (mlx.mlx_array_dtype(blocks) != .int32) return null;

    const ratio_u: u32 = @intCast(ratio);
    const local_kv: usize = @intCast(ks[2]);
    const total_kv: usize = kv_base_tokens + local_kv;
    const nb: u32 = @intCast(total_kv / ratio_u);
    if (nb == 0) return null;

    const geom: BlockGeometry = .{
        .h_kv = @intCast(ks[1]),
        .block_tokens = ratio_u,
        .head_dim = @intCast(ks[3]),
        .v_head_dim = @intCast(vs[3]),
        .dtype = dt,
    };

    const prev_spilled = @min(spilled_blocks_out.*, pager.spilledBlocks(history_id, layer));
    if (nb > prev_spilled) {
        const delta = nb - prev_spilled;
        const install_hot = delta <= 2 or pager.canInstallWithoutEviction(delta, geom);
        _ = pager.spillCompletedBlocks(
            history_id,
            layer,
            k,
            v,
            ratio_u,
            prev_spilled,
            nb,
            kv_base_tokens,
            install_hot,
            s,
        ) catch return null;
        spilled_blocks_out.* = nb;
        block_tokens_out.* = ratio_u;
    }

    const full_tok_abs: usize = @as(usize, nb) * @as(usize, ratio_u);
    const tail_len: usize = total_kv - full_tok_abs;
    var tail_k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail_k);
    var tail_v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tail_v);
    if (tail_len > 0) {
        const rel_start: c_int = @intCast(full_tok_abs - kv_base_tokens);
        const rel_end: c_int = @intCast(local_kv);
        const st = [_]c_int{ 1, 1, 1, 1 };
        try mlx.check(mlx.mlx_slice(&tail_k, k, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, ks[1], rel_end, ks[3] }, 4, &st, 4, s));
        try mlx.check(mlx.mlx_slice(&tail_v, v, &[_]c_int{ 0, 0, rel_start, 0 }, 4, &[_]c_int{ 1, vs[1], rel_end, vs[3] }, 4, &st, 4, s));
    }
    const tk_opt: ?mlx.mlx_array = if (tail_len > 0) tail_k else null;
    const tv_opt: ?mlx.mlx_array = if (tail_len > 0) tail_v else null;
    const kb: usize = @intCast(bs[2]);

    // Fast path #2 (Zero-Sync GPU-LUT): all spilled blocks resident in gpu_slab ->
    // ZERO mlx_array_eval(blocks), ZERO CPU copies, 100% async GPU pipeline!
    if (try pager.tryAttendResidentGpuLut(history_id, layer, q, blocks, tk_opt, tv_opt, nb, kb, ratio, attn_scale, s)) |out| {
        return out;
    }

    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    try mlx.check(mlx.mlx_contiguous(&b_c, blocks, false, s));
    try mlx.check(mlx.mlx_array_eval(b_c));
    const b_ptr = mlx.mlx_array_data_int32(b_c) orelse return null;
    const block_ids = b_ptr[0..kb];

    // Fast path #1 (Zero-Copy Persistent GPU Slab + Miss-Delta NVMe Fetch):
    // Fetches ONLY cold NVMe misses into gpu_slab and passes 2 KiB slot_ids straight to attendSplitTail!
    if (pager.tryAttendDirectSlab(history_id, layer, next_prefetch_layer, q, block_ids, geom, tk_opt, tv_opt, ratio, attn_scale, s) catch null) |out| {
        return out;
    }

    // General fallback (non-bf16, head_dim != 256, n_sel < 8, or slab < 1 wave): compact gather + SDPA.
    var gathered = pager.gatherSelectedBlocks(
        history_id,
        layer,
        block_ids,
        ratio_u,
        @intCast(ks[1]),
        @intCast(ks[3]),
        @intCast(vs[3]),
        dt,
        tk_opt,
        tv_opt,
        s,
    ) catch return null;
    defer gathered.deinit();

    if (next_prefetch_layer) |next_l| {
        _ = pager.submitSpeculativePrefetchFromHistory(history_id, next_l) catch false;
    }

    return try attendCompact(s, pager.allocator, q, &gathered, ratio, attn_scale);
}

// ── Process-global lazy shared pager (only allocated when --mflash-kv-ram > 0) ──

const GlobalState = struct {
    mutex: std.Io.Mutex = .init,
    pager: ?*MFlashKvPager = null,
    init_failed_logged: bool = false,
    next_backing_seq: std.atomic.Value(u64) = .init(0),
};

pub const shared_state = Shared(GlobalState, "mflash_kv_pager", .{}, @This());

/// Return the process-global active-KV pager when `--mflash-kv-ram` is enabled (> 0),
/// lazily initializing it once on first use. Returns `null` with zero allocations when off.
pub fn globalPager() ?*MFlashKvPager {
    const budget = configuredRamBytes();
    if (budget == 0) return null;

    const st = shared_state.get();
    const io = std.Io.Threaded.global_single_threaded.io();
    st.mutex.lockUncancelable(io);
    defer st.mutex.unlock(io);
    if (st.pager) |p| return p;

    const gpa = std.heap.page_allocator;
    const dir = configuredBackingDir(gpa) catch |err| {
        if (!st.init_failed_logged) {
            st.init_failed_logged = true;
            log.warn("[mflash-kv] backing dir unavailable ({s}); keeping active KV in RAM\n", .{@errorName(err)});
        }
        return null;
    };
    defer gpa.free(dir);

    const p = gpa.create(MFlashKvPager) catch return null;
    p.* = MFlashKvPager.init(gpa, io, dir, budget, mflash_io.configuredQueues()) catch |err| {
        gpa.destroy(p);
        if (!st.init_failed_logged) {
            st.init_failed_logged = true;
            log.warn("[mflash-kv] pager init failed ({s}); keeping active KV in RAM\n", .{@errorName(err)});
        }
        return null;
    };
    log.info("[mflash-kv] active KV NVMe pager enabled: ram_slab={d} MiB queues={d} dir={s}\n", .{
        budget / (1024 * 1024),
        p.pool.links.len,
        dir,
    });
    st.pager = p;
    return p;
}

/// Tear down the process-global pager (if initialized) and unlink its backing file.
pub fn shutdownGlobal() void {
    const st = shared_state.get();
    const io = std.Io.Threaded.global_single_threaded.io();
    st.mutex.lockUncancelable(io);
    defer st.mutex.unlock(io);
    if (st.pager) |p| {
        p.deinit();
        std.heap.page_allocator.destroy(p);
        st.pager = null;
    }
    st.init_failed_logged = false;
}

// ── Tests ──

const testing = std.testing;
const ops = @import("../../mlx/ops.zig");
const parity = @import("../testing/parity.zig");
const KVCache = @import("cache.zig").KVCache;

fn fillDeterministic(rnd: std.Random, out: []f32) void {
    for (out) |*x| {
        x.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -32, 32))) / 32.0;
    }
}

fn readF32Host(allocator: std.mem.Allocator, s: mlx.mlx_stream, arr: mlx.mlx_array) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    if (mlx.mlx_array_dtype(arr) == .float32) {
        try mlx.check(mlx.mlx_contiguous(&c, arr, false, s));
    } else {
        try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
        try mlx.check(mlx.mlx_contiguous(&c, f, false, s));
    }
    try mlx.check(mlx.mlx_array_eval(c));
    const ptr = mlx.mlx_array_data_float32(c) orelse return error.UnreadableArray;
    return allocator.dupe(f32, ptr[0..mlx.mlx_array_size(c)]);
}

test "MFlashKvPager: Qwen 4 QSA native geometry (H_q=16, H_kv=2, D=256, ratio=4, bf16) exact parity + real NVMe evictions & LRU hits" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_total: usize = 64; // 64 blocks = 256 complete tokens
    const tail_len: usize = 3; // incomplete tail -> total kv = 259
    const kv_len: usize = nb_total * ratio + tail_len;
    const kb: usize = 16; // 16 selected blocks = 64 + 3 = 67 attended tokens
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    // Verify exact Qwen 4 QSA 2-page block geometry: 2 * 2 * 4 * 256 * 2 B = 8,192 B = 2 * 4 KiB.
    const geom: BlockGeometry = .{ .h_kv = h_kv, .block_tokens = ratio, .head_dim = d, .v_head_dim = d, .dtype = .bfloat16 };
    try testing.expectEqual(@as(usize, 8192), try geom.totalBytes());
    try testing.expectEqual(@as(u32, 2), try geom.pagesPerBlock());

    // Tight 20-block RAM slab (40 x 4 KiB = 160 KiB) backing 64 blocks across 2 full-attn layers
    // (128 blocks total -> forces real NVMe evictions, cold misses, and LRU reuse!).
    var backing_copy: []u8 = &.{};
    defer if (backing_copy.len > 0) a.free(backing_copy);

    {
        var pager = try MFlashKvPager.init(a, testing.io, dir, 40 * BLOCK_BYTES, 4);
        backing_copy = try a.dupe(u8, pager.backing_path);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0x94A0_F1A5);
        const rnd = rng.random();

        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_arr = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);
        const v_arr = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);

        const hist = pager.allocHistory();
        var spilled_l3: u32 = 0;
        var spilled_l7: u32 = 0;
        var bt: u32 = 0;

        // Different active block sets across steps to force evictions and then repeat for LRU hits.
        const step_sets = [_][kb]i32{
            .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
            .{ 0, 1, 2, 3, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 },
            .{ 0, 1, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 },
            // Repeat set 2 on layer 3 after cross-layer eviction: step 3 re-warms, steps 4 & 5 hit 100%!
            .{ 0, 1, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 },
            .{ 0, 1, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 },
            .{ 0, 1, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51 },
        };

        var max_diff_all: f32 = 0;
        for (step_sets, 0..) |sel, step_idx| {
            const misses_before_step = pager.stats().misses;
            const b_arr = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(b_arr);

            // Reference: full in-RAM native QSA decode kernel (`sparse_decode.attend`).
            const ref_raw = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_arr, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(ref_raw);

            // Paged Qwen 4 QSA decode on layer 3 (with speculative prefetch for layer 7 on steps > 0).
            const got_l3 = (try qsaPagedDecode(
                &pager,
                hist,
                3,
                if (step_idx == 1) 7 else null,
                q_arr,
                k_arr,
                v_arr,
                b_arr,
                @intCast(ratio),
                scale,
                0,
                &spilled_l3,
                &bt,
                s,
            )) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(got_l3);

            const ref_f = try readF32Host(a, s, ref_raw);
            defer a.free(ref_f);
            const got_f = try readF32Host(a, s, got_l3);
            defer a.free(got_f);
            for (ref_f, got_f) |rv, gv| {
                const diff = @abs(rv - gv);
                if (diff > max_diff_all) max_diff_all = diff;
                try testing.expectApproxEqAbs(rv, gv, 1e-5);
            }
            if (step_idx >= 4) {
                try testing.expectEqual(misses_before_step, pager.stats().misses);
            }

            // Exercise layer 7 on steps 0..2 to increase cross-layer pressure & evictions.
            if (step_idx <= 2) {
                const got_l7 = (try qsaPagedDecode(
                    &pager,
                    hist,
                    7,
                    null,
                    q_arr,
                    k_arr,
                    v_arr,
                    b_arr,
                    @intCast(ratio),
                    scale,
                    0,
                    &spilled_l7,
                    &bt,
                    s,
                )) orelse return error.PagedDecodeDeclined;
                defer _ = mlx.mlx_array_free(got_l7);
                const got7_f = try readF32Host(a, s, got_l7);
                defer a.free(got7_f);
                for (ref_f, got7_f) |rv, gv| try testing.expectApproxEqAbs(rv, gv, 1e-5);
            }
        }

        const st = pager.stats();
        std.debug.print("[mflash-pager qwen4] max_diff={e:.3} hits={d} misses={d} hit_rate={d:.2}% ssd_reads={d} evictions={d} spilled={d}\n", .{
            max_diff_all, st.hits, st.misses, st.hitRate() * 100.0, st.ssd_reads, st.evictions, st.blocks_spilled,
        });
        try testing.expectEqual(@as(f32, 0.0), max_diff_all);
        try testing.expect(st.evictions > 0);
        try testing.expect(st.ssd_reads > 0);
        try testing.expect(st.hits >= 32); // 2 repeated full 16-block hits + sink hits
        try testing.expectEqual(@as(u64, nb_total * 2), st.blocks_spilled);
        pager.invalidateHistory(hist);
    }

    // Confirm backing temp file was unlinked cleanly on deinit.
    const pz = try a.allocSentinel(u8, backing_copy.len, 0);
    defer a.free(pz);
    @memcpy(pz, backing_copy);
    try testing.expect(crt.openRead(pz.ptr) < 0);
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: speculative prefetch turns cold misses into hits and wrong hints stay 100% bit-exact" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_total: usize = 48;
    const kv_len: usize = nb_total * ratio + 2;
    const kb: usize = 8;
    const scale: f32 = 1.0 / 16.0;

    {
        var pager = try MFlashKvPager.init(a, testing.io, dir, 32 * BLOCK_BYTES, 4); // 16-block RAM slab
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0x5BEC_9EEF);
        const rnd = rng.random();
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * kv_len * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_arr = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);
        const v_arr = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, kv_len, d }), .bfloat16);

        const hist = pager.allocHistory();
        _ = try pager.spillCompletedBlocks(hist, 7, k_arr, v_arr, ratio, 0, nb_total, 0, false, s);

        // 1. WRONG speculative hint: prefetch blocks [0..7], then native QSA selects [20..27].
        const wrong_hint = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        const actual_a = [_]i32{ 20, 21, 22, 23, 24, 25, 26, 27 };
        try testing.expect(try pager.submitSpeculativePrefetch(hist, 7, &wrong_hint));

        const b_a = mlx.mlx_array_new_data(&actual_a, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_a);
        const ref_a = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_a, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref_a);

        var spilled_l7: u32 = nb_total;
        var bt: u32 = ratio;
        const got_a = (try qsaPagedDecode(&pager, hist, 7, null, q_arr, k_arr, v_arr, b_a, @intCast(ratio), scale, 0, &spilled_l7, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got_a);

        const ref_af = try readF32Host(a, s, ref_a);
        defer a.free(ref_af);
        const got_af = try readF32Host(a, s, got_a);
        defer a.free(got_af);
        for (ref_af, got_af) |rv, gv| try testing.expectEqual(rv, gv);
        // Wrong hint produced 0 speculative hits.
        try testing.expectEqual(@as(u64, 0), pager.stats().spec_prefetch_hits);

        // 2. ACCURATE speculative hint for cold blocks [32..39]: turns all 8 cold misses into RAM hits!
        const actual_b = [_]i32{ 32, 33, 34, 35, 36, 37, 38, 39 };
        const misses_before = pager.stats().misses;
        try testing.expect(try pager.submitSpeculativePrefetch(hist, 7, &actual_b));

        const b_b = mlx.mlx_array_new_data(&actual_b, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_b);
        const ref_b = (try sparse_decode.attend(s, q_arr, k_arr, v_arr, b_b, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref_b);

        const got_b = (try qsaPagedDecode(&pager, hist, 7, null, q_arr, k_arr, v_arr, b_b, @intCast(ratio), scale, 0, &spilled_l7, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got_b);

        const ref_bf = try readF32Host(a, s, ref_b);
        defer a.free(ref_bf);
        const got_bf = try readF32Host(a, s, got_b);
        defer a.free(got_bf);
        for (ref_bf, got_bf) |rv, gv| try testing.expectEqual(rv, gv);

        const st = pager.stats();
        try testing.expectEqual(misses_before, st.misses); // 0 demand misses!
        try testing.expectEqual(@as(u64, kb), st.spec_prefetch_hits); // all 8 cold blocks became spec hits!
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: zero-overhead off path allocates no pager and leaves KVCache untouched" {
    const prev_ov = configured_ram_override;
    defer configured_ram_override = prev_ov;
    configured_ram_override = 0;

    try testing.expectEqual(@as(u64, 0), configuredRamBytes());
    try testing.expect(globalPager() == null);
    try testing.expectEqual(@as(u64, 0), try parseSizeBytes("0"));
    try testing.expectEqual(@as(u64, 0), try parseSizeBytes("off"));
    try testing.expectEqual(@as(u64, 512 * 1024 * 1024), try parseSizeBytes("512MB"));
    try testing.expectEqual(@as(u64, 2 * 1024 * 1024 * 1024), try parseSizeBytes("2GB"));

    var cache = try KVCache.init(testing.allocator, 2);
    defer cache.deinit();
    try testing.expect(cache.activeMFlashPager() == null);
    try testing.expect(cache.mflash_pager == null);
    try testing.expectEqual(@as(u32, 0), cache.mflash_history_id);
}

test "MFlashKvPager: universal MSA2 geometry (H_q=24, H_kv=4, D=256, block=16, bf16) exact parity + shed + truncate + invalidateHistory" {
    if (!parity.mlxDeviceUsable()) return;
    const msa2 = @import("../blocks/attention/msa2.zig");
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 24;
    const h_kv: usize = 4;
    const d: usize = 256;
    const block_size: u32 = 16;
    const l_max: usize = 640; // 40 blocks * 16 tokens; 1 block = 4*16*256*2*2 = 64 KiB = 16 pages
    const budget: u32 = 256; // kb = 16 blocks
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    var backing_copy: []u8 = &.{};
    defer if (backing_copy.len > 0) a.free(backing_copy);

    {
        // 18-block RAM slab (18 * 16 = 288 pages = 1.125 MiB) backing 40 blocks -> forces NVMe evictions!
        var pager = try MFlashKvPager.init(a, testing.io, dir, 288 * BLOCK_BYTES, 4);
        backing_copy = try a.dupe(u8, pager.backing_path);
        defer pager.deinit();

        var kv_cache = try KVCache.init(a, 1);
        defer kv_cache.deinit();
        kv_cache.attachMFlashPager(&pager);

        var rng = std.Random.DefaultPrng.init(0xA5A2_9A6E);
        const rnd = rng.random();
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k_buf = try a.alloc(f32, h_kv * l_max * d);
        defer a.free(k_buf);
        const v_buf = try a.alloc(f32, h_kv * l_max * d);
        defer a.free(v_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k_buf);
        fillDeterministic(rnd, v_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k_full = try g.astype(try g.fromSlice(f32, k_buf, &.{ 1, h_kv, l_max, d }), .bfloat16);
        const v_full = try g.astype(try g.fromSlice(f32, v_buf, &.{ 1, h_kv, l_max, d }), .bfloat16);

        var ref_bar = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_bar);
        var ref_toks: usize = 0;
        const ref_slot: msa2.Msa2KeyIndexSlot = .{ .k_bar = &ref_bar, .pooled_tokens = &ref_toks };

        // Walk through prefill (512), decode with incomplete tail (515), incremental grow (576), and 640.
        var cur_pos: c_int = 0;
        var max_diff_all: f32 = 0;
        for ([_]c_int{ 512, 515, 576, 640 }) |target_len| {
            const k_add = try g.sliceAxis(k_full, 2, cur_pos, target_len);
            const v_add = try g.sliceAxis(v_full, 2, cur_pos, target_len);
            var view = try kv_cache.update(0, k_add, v_add, s, 0);
            defer view.deinit();
            cur_pos = target_len;

            const k_ref = try g.sliceAxis(k_full, 2, 0, target_len);
            const v_ref = try g.sliceAxis(v_full, 2, 0, target_len);
            const ref_out = try msa2.gqaSparseAttentionWithCache(&g, q_arr, k_ref, v_ref, scale, budget, block_size, 4, 2, 4, ref_slot);

            const e = &kv_cache.entries[0];
            const paged_slot: msa2.Msa2KeyIndexSlot = .{
                .k_bar = &e.msa2_k_bar,
                .pooled_tokens = &e.msa2_pooled_tokens,
                .pager = &pager,
                .history_id = kv_cache.mflash_history_id,
                .layer = 0,
                .spilled_blocks = &e.mflash_spilled_blocks,
                .block_tokens_out = &e.mflash_block_tokens,
                .kv_base_tokens = e.base,
                .total_kv_tokens = e.offset,
            };
            const paged_out = try msa2.gqaSparseAttentionWithCache(&g, q_arr, view.k, view.v, scale, budget, block_size, 4, 2, 4, paged_slot);

            const ref_f = try readF32Host(a, s, ref_out);
            defer a.free(ref_f);
            const got_f = try readF32Host(a, s, paged_out);
            defer a.free(got_f);
            for (ref_f, got_f) |rv, gv| {
                const diff = @abs(rv - gv);
                if (diff > max_diff_all) max_diff_all = diff;
                try testing.expectApproxEqAbs(rv, gv, 1e-5);
            }

            // After 576 tokens are spilled, verify KVCache can shed cold rows and STILL match bit-for-bit!
            if (target_len == 576) {
                const bytes_before = kv_cache.residentBytes();
                const dropped = try kv_cache.shedColdRows(0, 64, s);
                try testing.expect(dropped >= 512);
                try testing.expect(kv_cache.residentBytes() < bytes_before);
            }
        }

        // Verify repeated decode with a different query forces LRU eviction & exact refetch from NVMe!
        const q2_buf = try a.alloc(f32, h_q * d);
        defer a.free(q2_buf);
        fillDeterministic(rnd, q2_buf);
        const q2_arr = try g.astype(try g.fromSlice(f32, q2_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const ref_out2 = try msa2.gqaSparseAttentionWithCache(&g, q2_arr, k_full, v_full, scale, budget, block_size, 4, 2, 4, ref_slot);
        var dv2 = try kv_cache.denseView(0, s);
        defer dv2.deinit();
        const e2 = &kv_cache.entries[0];
        const paged_slot2: msa2.Msa2KeyIndexSlot = .{
            .k_bar = &e2.msa2_k_bar,
            .pooled_tokens = &e2.msa2_pooled_tokens,
            .pager = &pager,
            .history_id = kv_cache.mflash_history_id,
            .layer = 0,
            .spilled_blocks = &e2.mflash_spilled_blocks,
            .block_tokens_out = &e2.mflash_block_tokens,
            .kv_base_tokens = e2.base,
            .total_kv_tokens = e2.offset,
        };
        const paged_out2 = try msa2.gqaSparseAttentionWithCache(&g, q2_arr, dv2.k, dv2.v, scale, budget, block_size, 4, 2, 4, paged_slot2);
        const ref_f2 = try readF32Host(a, s, ref_out2);
        defer a.free(ref_f2);
        const got_f2 = try readF32Host(a, s, paged_out2);
        defer a.free(got_f2);
        for (ref_f2, got_f2) |rv, gv| try testing.expectEqual(rv, gv);

        const st = pager.stats();
        std.debug.print("[mflash-pager msa2] max_diff={e:.3} hits={d} misses={d} hit_rate={d:.2}% ssd_reads={d} evictions={d} spilled={d}\n", .{
            max_diff_all, st.hits, st.misses, st.hitRate() * 100.0, st.ssd_reads, st.evictions, st.blocks_spilled,
        });
        try testing.expectEqual(@as(f32, 0.0), max_diff_all);
        try testing.expect(st.ssd_reads > 0);
        try testing.expect(st.evictions > 0);
        try testing.expect(st.hits > 0);

        // Rollback via truncate(0) cleanly invalidates pager history and resets spilled blocks.
        try kv_cache.truncate(0, s);
        try testing.expectEqual(@as(u32, 0), kv_cache.entries[0].mflash_spilled_blocks);
        try testing.expectEqual(@as(u32, 0), pager.spilledBlocks(kv_cache.mflash_history_id, 0));
    }

    // Confirm backing temp file was unlinked cleanly on deinit.
    const pz = try a.allocSentinel(u8, backing_copy.len, 0);
    defer a.free(pz);
    @memcpy(pz, backing_copy);
    try testing.expect(crt.openRead(pz.ptr) < 0);
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: zero-sync GPU-LUT resident fast path + seamless eviction transition into miss-delta GPU slab" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const nb_l3: usize = 32; // 32 blocks = 128 tokens
    const nb_l7: usize = 32; // 32 blocks -> combined 64 > 48 cap forces evictions!
    const kb: usize = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    var backing_copy: []u8 = &.{};
    defer if (backing_copy.len > 0) a.free(backing_copy);

    {
        // 48-block GPU slab (96 x 4 KiB = 384 KiB): fits layer 3 (32 blocks + incremental decode growth)
        // 100% resident with ZERO evictions, then flips seamlessly when layer 7 + layer 11 overflow 48 blocks!
        var pager = try MFlashKvPager.init(a, testing.io, dir, 96 * BLOCK_BYTES, 4);
        backing_copy = try a.dupe(u8, pager.backing_path);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0x9012_A5F1);
        const rnd = rng.random();

        const max_kv: usize = (nb_l3 + 2) * ratio + 3;
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        const k3_buf = try a.alloc(f32, h_kv * max_kv * d);
        defer a.free(k3_buf);
        const v3_buf = try a.alloc(f32, h_kv * max_kv * d);
        defer a.free(v3_buf);
        const k7_buf = try a.alloc(f32, h_kv * (nb_l7 * ratio + 2) * d);
        defer a.free(k7_buf);
        const v7_buf = try a.alloc(f32, h_kv * (nb_l7 * ratio + 2) * d);
        defer a.free(v7_buf);
        fillDeterministic(rnd, q_buf);
        fillDeterministic(rnd, k3_buf);
        fillDeterministic(rnd, v3_buf);
        fillDeterministic(rnd, k7_buf);
        fillDeterministic(rnd, v7_buf);

        var g = ops.Graph.init(a, s);
        defer g.deinit();
        const q_arr = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);
        const k3_full = try g.astype(try g.fromSlice(f32, k3_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
        const v3_full = try g.astype(try g.fromSlice(f32, v3_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
        const k7_arr = try g.astype(try g.fromSlice(f32, k7_buf, &.{ 1, h_kv, nb_l7 * ratio + 2, d }), .bfloat16);
        const v7_arr = try g.astype(try g.fromSlice(f32, v7_buf, &.{ 1, h_kv, nb_l7 * ratio + 2, d }), .bfloat16);

        const hist = pager.allocHistory();
        var spilled_l3: u32 = 0;
        var spilled_l7: u32 = 0;
        var bt: u32 = 0;

        // Phase 1: Resident Zero-Sync GPU-LUT path across zero tail, non-zero tails, and incremental 1-block spill!
        const resident_lens = [_]c_int{
            @intCast(nb_l3 * ratio), // 128 (tail = 0, bulk hot install)
            @intCast(nb_l3 * ratio + 1), // 129 (tail = 1, 0 spills)
            @intCast(nb_l3 * ratio + 2), // 130 (tail = 2, 0 spills)
            @intCast(nb_l3 * ratio + 3), // 131 (tail = 3, 0 spills)
            @intCast((nb_l3 + 1) * ratio), // 132 (tail = 0, +1 decode block async spill!)
            @intCast((nb_l3 + 1) * ratio + 2), // 134 (tail = 2, 0 spills)
        };
        const sel_resident = [_]i32{ 0, 1, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25, 29, 31 };
        const b_res = mlx.mlx_array_new_data(&sel_resident, &[_]c_int{ 1, 1, kb }, 3, .int32);
        defer _ = mlx.mlx_array_free(b_res);

        for (resident_lens) |cur_len| {
            const k_cur = try g.sliceAxis(k3_full, 2, 0, cur_len);
            const v_cur = try g.sliceAxis(v3_full, 2, 0, cur_len);
            const ref = (try sparse_decode.attend(s, q_arr, k_cur, v_cur, b_res, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(ref);

            const got = (try qsaPagedDecode(&pager, hist, 3, null, q_arr, k_cur, v_cur, b_res, @intCast(ratio), scale, 0, &spilled_l3, &bt, s)) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(got);

            const ref_f = try readF32Host(a, s, ref);
            defer a.free(ref_f);
            const got_f = try readF32Host(a, s, got);
            defer a.free(got_f);
            for (ref_f, got_f) |rv, gv| try testing.expectEqual(rv, gv);
        }

        const st_res = pager.stats();
        try testing.expectEqual(@as(u64, resident_lens.len), st_res.gpu_lut_steps);
        try testing.expectEqual(@as(u64, 0), st_res.evictions);
        try testing.expectEqual(@as(u64, 0), st_res.ssd_reads);
        try testing.expectEqual(@as(u64, 0), st_res.misses);

        // Phase 2: Overflow the 48-block GPU slab via layer 7 (32 blocks -> total 65 > 48)
        // forcing real LRU evictions out of layer 3 and verifying seamless flip to miss-delta GPU slab!
        const sel_l7_a = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        const sel_l7_b = [_]i32{ 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
        for ([_][kb]i32{ sel_l7_a, sel_l7_b }) |sel7| {
            const b7 = mlx.mlx_array_new_data(&sel7, &[_]c_int{ 1, 1, kb }, 3, .int32);
            defer _ = mlx.mlx_array_free(b7);
            const ref7 = (try sparse_decode.attend(s, q_arr, k7_arr, v7_arr, b7, @intCast(ratio), scale)) orelse return error.KernelDeclined;
            defer _ = mlx.mlx_array_free(ref7);
            const got7 = (try qsaPagedDecode(&pager, hist, 7, null, q_arr, k7_arr, v7_arr, b7, @intCast(ratio), scale, 0, &spilled_l7, &bt, s)) orelse return error.PagedDecodeDeclined;
            defer _ = mlx.mlx_array_free(got7);
            const ref7_f = try readF32Host(a, s, ref7);
            defer a.free(ref7_f);
            const got7_f = try readF32Host(a, s, got7);
            defer a.free(got7_f);
            for (ref7_f, got7_f) |rv, gv| try testing.expectEqual(rv, gv);
        }

        // Re-query layer 3 after its cold blocks were evicted by layer 7: must seamlessly refetch
        // ONLY the evicted misses from NVMe into gpu_slab and match bit-for-bit!
        const k3_cur = try g.sliceAxis(k3_full, 2, 0, @intCast((nb_l3 + 1) * ratio + 2));
        const v3_cur = try g.sliceAxis(v3_full, 2, 0, @intCast((nb_l3 + 1) * ratio + 2));
        const ref3_post = (try sparse_decode.attend(s, q_arr, k3_cur, v3_cur, b_res, @intCast(ratio), scale)) orelse return error.KernelDeclined;
        defer _ = mlx.mlx_array_free(ref3_post);
        const got3_post = (try qsaPagedDecode(&pager, hist, 3, null, q_arr, k3_cur, v3_cur, b_res, @intCast(ratio), scale, 0, &spilled_l3, &bt, s)) orelse return error.PagedDecodeDeclined;
        defer _ = mlx.mlx_array_free(got3_post);
        const ref3_f = try readF32Host(a, s, ref3_post);
        defer a.free(ref3_f);
        const got3_f = try readF32Host(a, s, got3_post);
        defer a.free(got3_f);
        for (ref3_f, got3_f) |rv, gv| try testing.expectEqual(rv, gv);

        const st_post = pager.stats();
        std.debug.print("[mflash-pager gpu-lut+evict] lut_steps={d} evictions={d} hits={d} misses={d} ssd_reads={d}\n", .{
            st_post.gpu_lut_steps, st_post.evictions, st_post.hits, st_post.misses, st_post.ssd_reads,
        });
        try testing.expect(st_post.evictions > 0);
        try testing.expect(st_post.ssd_reads > 0);
        try testing.expect(st_post.misses > 0);
        try testing.expectEqual(@as(u64, resident_lens.len), st_post.gpu_lut_steps);
        pager.invalidateHistory(hist);
    }

    const pz = try a.allocSentinel(u8, backing_copy.len, 0);
    defer a.free(pz);
    @memcpy(pz, backing_copy);
    try testing.expect(crt.openRead(pz.ptr) < 0);
    try testing.expectEqual(live_before, ops.liveForTest());
}

test "MFlashKvPager: 10-layer lazy decode pipeline under 64MB-ratio pressure (evictions + spec prefetch + async 4-tok spills) matches full attend bit-for-bit" {
    if (!parity.mlxDeviceUsable()) return;
    const live_before = ops.liveForTest();

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const dir = path_buf[0..dir_len];

    const a = testing.allocator;
    const s = mlx.gpuStream();
    const n_layers: usize = 10;
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const d: usize = 256;
    const ratio: u32 = 4;
    const init_nb: usize = 64; // 64 blocks/layer * 10 = 640 total blocks
    const n_steps: usize = 16; // 4 full ratio cycles (4 decode spills/layer)
    const max_kv: usize = init_nb * ratio + n_steps + 2;
    const kb: usize = 16; // 16 * 10 = 160 active blocks
    const scale: f32 = 1.0 / 16.0;

    // 90-block slab (180 * 4 KiB < 160 active blocks across 10 layers): forces heavy cross-layer
    // evictions, cold speculative prefetch reads (spec_hits > 0), and async 4-tok decode spills!
    {
        var pager = try MFlashKvPager.init(a, testing.io, dir, 180 * BLOCK_BYTES, 8);
        defer pager.deinit();

        var rng = std.Random.DefaultPrng.init(0x64BB_1A2E);
        const rnd = rng.random();

        var g = ops.Graph.init(a, s);
        defer g.deinit();

        var k_full: [n_layers]mlx.mlx_array = undefined;
        var v_full: [n_layers]mlx.mlx_array = undefined;
        const kv_buf = try a.alloc(f32, h_kv * max_kv * d);
        defer a.free(kv_buf);
        for (0..n_layers) |l| {
            fillDeterministic(rnd, kv_buf);
            k_full[l] = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
            fillDeterministic(rnd, kv_buf);
            v_full[l] = try g.astype(try g.fromSlice(f32, kv_buf, &.{ 1, h_kv, max_kv, d }), .bfloat16);
        }
        const q_buf = try a.alloc(f32, h_q * d);
        defer a.free(q_buf);
        fillDeterministic(rnd, q_buf);
        const q_base = try g.astype(try g.fromSlice(f32, q_buf, &.{ 1, h_q, 1, d }), .bfloat16);

        const hist = pager.allocHistory();
        var spilled: [n_layers]u32 = @splat(0);
        var bt: [n_layers]u32 = @splat(0);

        for (0..n_steps) |step| {
            const cur_len: c_int = @intCast(init_nb * ratio + step);
            const cur_nb: usize = @intCast(@divTrunc(cur_len, @as(c_int, @intCast(ratio))));
            var paged_outs: [n_layers]mlx.mlx_array = undefined;
            var ref_outs: [n_layers]mlx.mlx_array = undefined;
            var prev_q_paged = q_base;
            var prev_q_ref = q_base;

            // Run all 10 layers lazily (mimicking live transformer forward pass, NO eval between layers!)
            for (0..n_layers) |l| {
                var sel: [kb]i32 = undefined;
                // Shift 25% of blocks each step so speculative prefetch has both hits and misses!
                const base_off = (step * 4 + l * 7) % (cur_nb - kb);
                for (0..kb) |i| sel[i] = @intCast(base_off + i);
                const b_const = mlx.mlx_array_new_data(&sel, &[_]c_int{ 1, 1, kb }, 3, .int32);
                defer _ = mlx.mlx_array_free(b_const);

                // Make b_dep depend lazily on prev_q_paged (just like Qwen4 indexer depends on previous layer!)
                var zero_dep = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(zero_dep);
                var q_sum = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_sum);
                var q_i32 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(q_i32);
                const z_s = mlx.mlx_array_new_int(0);
                defer _ = mlx.mlx_array_free(z_s);
                try mlx.check(mlx.mlx_sum(&q_sum, prev_q_paged, false, s));
                try mlx.check(mlx.mlx_astype(&q_i32, q_sum, .int32, s));
                try mlx.check(mlx.mlx_multiply(&zero_dep, q_i32, z_s, s));
                var b_dep = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(b_dep);
                try mlx.check(mlx.mlx_add(&b_dep, b_const, zero_dep, s));

                const k_cur = try g.sliceAxis(k_full[l], 2, 0, cur_len);
                const v_cur = try g.sliceAxis(v_full[l], 2, 0, cur_len);
                ref_outs[l] = (try sparse_decode.attend(s, prev_q_ref, k_cur, v_cur, b_const, @intCast(ratio), scale)) orelse return error.KernelDeclined;
                const next_l: ?u16 = if (l + 1 < n_layers) @intCast(l + 1) else null;
                paged_outs[l] = (try qsaPagedDecode(&pager, hist, @intCast(l), next_l, prev_q_paged, k_cur, v_cur, b_dep, @intCast(ratio), scale, 0, &spilled[l], &bt[l], s)) orelse return error.PagedDecodeDeclined;
                prev_q_paged = paged_outs[l];
                prev_q_ref = ref_outs[l];
            }

            // Evaluate ONLY at the end of the 10-layer token!
            defer for (0..n_layers) |l| {
                _ = mlx.mlx_array_free(paged_outs[l]);
                _ = mlx.mlx_array_free(ref_outs[l]);
            };
            for (0..n_layers) |l| {
                const rf = try readF32Host(a, s, ref_outs[l]);
                defer a.free(rf);
                const pf = try readF32Host(a, s, paged_outs[l]);
                defer a.free(pf);
                for (rf, pf) |rv, pv| {
                    try testing.expectApproxEqAbs(rv, pv, 1e-5);
                }
            }
        }

        const st = pager.stats();
        std.debug.print("[mflash-pager 10L-lazy] hits={d} misses={d} ssd_reads={d} evictions={d} spec_sub={d} spec_hits={d}\n", .{
            st.hits, st.misses, st.ssd_reads, st.evictions, st.spec_prefetch_submitted, st.spec_prefetch_hits,
        });
        try testing.expect(st.evictions > 0);
        try testing.expect(st.ssd_reads > 0);
        try testing.expect(st.spec_prefetch_hits > 0);
        pager.invalidateHistory(hist);
    }
    try testing.expectEqual(live_before, ops.liveForTest());
}
