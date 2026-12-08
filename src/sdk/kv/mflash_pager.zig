//! Live NVMe-paged active KV block pager (`MFlashKvPager`).
//!
//! Unites `MFlashStore` (4 KiB direct `F_NOCACHE` multi-queue NVMe I/O + global cross-layer
//! exact-LRU `CachePlanner` + page-aligned RAM slab) with active sparse decode for BOTH:
//!   1. Native block-sparse Qwen 4 QSA (`ctx.qsa_blocks`, `ratio = 4`, exact 8 KiB = 2 pages/block)
//!      with optional non-blocking speculative async prefetch across intervening GDN layers.
//!   2. Universal training-free MSA2 (`--msa2-budget`, `block = 16`) keeping `msa2_k_bar` + hot LRU
//!      slab in unified RAM while cold historical KV blocks reside on NVMe SSD.
//!
//! Arbitrary dense `(h_kv, block_tokens, head_dim, v_head_dim, bf16/f16/f32)` geometries are
//! supported by striping each logical KV block across `ceil((k_bytes + v_bytes) / 4096)` contiguous
//! 4 KiB `MFlashStore` pages. When disabled (`--mflash-kv-ram 0` / off), zero allocations and zero
//! SSD files occur.

const std = @import("std");
const builtin = @import("builtin");
const env = @import("../../env.zig");
const mlx = @import("../../mlx/ffi.zig");
const crt = @import("../util/crt.zig");
const log = @import("../util/log.zig");
const Shared = @import("../util/shared.zig").Shared;
const mflash_io = @import("mflash_io.zig");
const mflash_planner = @import("mflash_planner.zig");
const mflash_store = @import("mflash_store.zig");
const sparse_decode = @import("../blocks/attention/sparse_block/decode.zig");

pub const BLOCK_BYTES: u32 = mflash_store.BLOCK_BYTES;
pub const BlockKey = mflash_store.BlockKey;
pub const BlockAsk = mflash_store.BlockAsk;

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

    fn deinit(self: *LayerMeta, allocator: std.mem.Allocator) void {
        self.last_selected.deinit(allocator);
    }
};

const PendingSpec = struct {
    history_id: u32,
    layer: u16,
    pages_per_block: u32,
    pending: mflash_store.PendingPrefetch,
    /// Logical block IDs that were cold misses when this speculative wave was submitted.
    cold_blocks: std.ArrayList(u32) = .empty,

    fn deinit(self: *PendingSpec, allocator: std.mem.Allocator) void {
        self.pending.deinit(allocator);
        self.cold_blocks.deinit(allocator);
    }
};

pub const MFlashKvPager = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    backing_path: [:0]u8,
    store: mflash_store.MFlashStore,
    next_history_id: u32 = 1,
    layers: std.AutoHashMapUnmanaged(LayerKey, LayerMeta) = .{},
    pending_spec: ?PendingSpec = null,
    /// Cold logical blocks warmed by speculative prefetch and awaiting consumption by `gatherSelectedBlocks`.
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
        const raw_slots = ram_budget_bytes / BLOCK_BYTES;
        const hbm_slots: u32 = @intCast(@min(raw_slots, @as(u64, std.math.maxInt(u32))));
        if (hbm_slots == 0) return error.InvalidCapacity;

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
        var store = try mflash_store.MFlashStore.init(allocator, io, path, hbm_slots, queues);
        errdefer store.deinit();

        return .{
            .allocator = allocator,
            .io = io,
            .backing_path = path,
            .store = store,
        };
    }

    pub fn deinit(self: *MFlashKvPager) void {
        self.finishPendingPrefetchLocked();
        self.store.deinit();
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

        self.finishPendingPrefetchLocked();
        self.store.releaseHistory(history_id) catch {};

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
        self.finishPendingPrefetchLocked();
        if (self.layers.getPtr(.{ .history_id = history_id, .layer = layer })) |meta| {
            if (spilled_blocks < meta.spilled_blocks) {
                meta.spilled_blocks = spilled_blocks;
                meta.last_selected.clearRetainingCapacity();
            }
        }
    }

    pub fn spilledBlocks(self: *MFlashKvPager, history_id: u32, layer: u16) u32 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const meta = self.layers.get(.{ .history_id = history_id, .layer = layer }) orelse return 0;
        return meta.spilled_blocks;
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
        const pages = try self.allocator.alignedAlloc([BLOCK_BYTES]u8, .fromByteUnits(BLOCK_BYTES), total_pages);
        defer self.allocator.free(pages);
        const page_ptrs = try self.allocator.alloc(*const [BLOCK_BYTES]u8, total_pages);
        defer self.allocator.free(page_ptrs);
        const keys = try self.allocator.alloc(BlockKey, total_pages);
        defer self.allocator.free(keys);

        const k_row_bytes: usize = @as(usize, geom.head_dim) * elem_bytes;
        const v_row_bytes: usize = @as(usize, geom.v_head_dim) * elem_bytes;
        const blk_page_bytes: usize = @as(usize, ppb) * BLOCK_BYTES;

        for (0..n_blocks) |b_rel| {
            const logical_bid: u32 = first_block + @as(u32, @intCast(b_rel));
            const base_page = b_rel * ppb;
            const blk_flat: []u8 = @as([*]u8, @ptrCast(&pages[base_page]))[0..blk_page_bytes];
            @memset(blk_flat, 0);

            for (0..geom.h_kv) |h| {
                const k_src_off = (h * span_tokens + b_rel * block_tokens) * k_row_bytes;
                const k_dst_off = h * k_head_bytes;
                @memcpy(blk_flat[k_dst_off .. k_dst_off + k_head_bytes], k_raw[k_src_off .. k_src_off + k_head_bytes]);

                const v_src_off = (h * span_tokens + b_rel * block_tokens) * v_row_bytes;
                const v_dst_off = k_blk_bytes + h * v_head_bytes;
                @memcpy(blk_flat[v_dst_off .. v_dst_off + v_head_bytes], v_raw[v_src_off .. v_src_off + v_head_bytes]);
            }

            for (0..ppb) |p| {
                const idx = base_page + p;
                keys[idx] = .{
                    .history_id = history_id,
                    .layer = layer,
                    .block_id = logical_bid * ppb + @as(u32, @intCast(p)),
                };
                page_ptrs[idx] = &pages[idx];
            }
        }

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        self.finishPendingPrefetchLocked();

        if (!install_hot or total_pages <= self.store.planner.capacity) {
            try self.store.writeBlocks(keys, page_ptrs, install_hot);
        } else {
            // Keep only the newest capacity-fitting subset hot in the slab; spill older blocks cold.
            const max_hot_blocks = self.store.planner.capacity / ppb;
            const hot_pages = max_hot_blocks * ppb;
            const cold_pages = total_pages - hot_pages;
            if (cold_pages > 0) try self.store.writeBlocks(keys[0..cold_pages], page_ptrs[0..cold_pages], false);
            if (hot_pages > 0) try self.store.writeBlocks(keys[cold_pages..total_pages], page_ptrs[cold_pages..total_pages], true);
        }

        const lk: LayerKey = .{ .history_id = history_id, .layer = layer };
        const gop = try self.layers.getOrPut(self.allocator, lk);
        if (!gop.found_existing) gop.value_ptr.* = .{};
        gop.value_ptr.spilled_blocks = @max(gop.value_ptr.spilled_blocks, end_block);
        gop.value_ptr.pages_per_block = ppb;
        gop.value_ptr.block_tokens = block_tokens;
        gop.value_ptr.h_kv = geom.h_kv;
        gop.value_ptr.head_dim = geom.head_dim;
        gop.value_ptr.v_head_dim = geom.v_head_dim;
        gop.value_ptr.dtype = geom.dtype;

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
        self.finishPendingPrefetchLocked();

        const meta = self.layers.get(.{ .history_id = history_id, .layer = layer }) orelse return false;
        const ppb = meta.pages_per_block;
        if (ppb == 0 or meta.spilled_blocks == 0) return false;
        const max_blocks = self.store.planner.capacity / ppb;
        if (max_blocks == 0) return false;

        var valid_ids: std.ArrayList(u32) = .empty;
        defer valid_ids.deinit(self.allocator);
        for (predicted_block_ids) |raw_bid| {
            if (raw_bid < 0) continue;
            const bid: u32 = @intCast(raw_bid);
            if (bid >= meta.spilled_blocks) continue;
            if (valid_ids.items.len >= max_blocks) break;
            // Verify first page LBA exists before asking.
            const probe_key: BlockKey = .{ .history_id = history_id, .layer = layer, .block_id = bid * ppb };
            if (self.store.lookupLba(probe_key) == null) continue;
            try valid_ids.append(self.allocator, bid);
        }
        if (valid_ids.items.len == 0) return false;

        const asks = try self.allocator.alloc(BlockAsk, valid_ids.items.len * ppb);
        defer self.allocator.free(asks);
        for (valid_ids.items, 0..) |bid, bi| {
            for (0..ppb) |p| {
                const key: BlockKey = .{
                    .history_id = history_id,
                    .layer = layer,
                    .block_id = bid * ppb + @as(u32, @intCast(p)),
                };
                const lba = self.store.lookupLba(key) orelse return false;
                asks[bi * ppb + p] = .{ .key = key, .ssd_block_id = lba };
            }
        }

        var pend = try self.store.submitLayerPrefetch(asks);
        errdefer pend.deinit(self.allocator);

        // Record which distinct logical blocks were cold misses (genuinely fetched from NVMe).
        var cold_blocks: std.ArrayList(u32) = .empty;
        errdefer cold_blocks.deinit(self.allocator);
        var seen_cold: std.AutoHashMapUnmanaged(u32, void) = .{};
        defer seen_cold.deinit(self.allocator);
        for (pend.plan.misses) |miss| {
            const logical_bid = miss.key.block_id / ppb;
            const gop = try seen_cold.getOrPut(self.allocator, logical_bid);
            if (!gop.found_existing) try cold_blocks.append(self.allocator, logical_bid);
        }

        self.pending_spec = .{
            .history_id = history_id,
            .layer = layer,
            .pages_per_block = ppb,
            .pending = pend,
            .cold_blocks = cold_blocks,
        };
        self.counters.spec_prefetch_submitted += 1;
        return true;
    }

    /// Await and settle any in-flight speculative NVMe prefetch wave safely.
    pub fn cancelOrFinishPrefetch(self: *MFlashKvPager) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.finishPendingPrefetchLocked();
    }

    fn finishPendingPrefetchLocked(self: *MFlashKvPager) void {
        if (self.pending_spec) |*spec| {
            var out = self.store.finishLayerPrefetch(&spec.pending);
            defer out.deinit(self.allocator);
            self.counters.ssd_reads += out.ssd_reads;
            if (out.io_errors == 0) {
                const gen = self.store.planner.currentGeneration(spec.history_id);
                for (spec.cold_blocks.items) |logical_bid| {
                    const lk: BlockKey = .{
                        .history_id = spec.history_id,
                        .layer = spec.layer,
                        .block_id = logical_bid,
                        .generation = gen,
                    };
                    self.warm_spec_blocks.put(self.allocator, lk, {}) catch {};
                }
            }
            spec.cold_blocks.deinit(self.allocator);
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
        const k_head_bytes = try geom.kHeadBytes();
        const v_head_bytes = try geom.vHeadBytes();
        const k_blk_bytes = try geom.kBytes();
        const ppb = try geom.pagesPerBlock();

        const tail_len: usize = if (tail_k) |tk| (if (tk.ctx != null) @intCast(mlx.getShape(tk)[2]) else 0) else 0;

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        // Drain any in-flight speculative prefetch before planning demand reads.
        self.finishPendingPrefetchLocked();

        const meta = self.layers.getPtr(.{ .history_id = history_id, .layer = layer }) orelse return error.LayerNotSpilled;
        const max_blocks_per_wave: usize = self.store.planner.capacity / ppb;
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

        // Record exact native selection for next-step speculative prefetch.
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

        const cur_gen = self.store.planner.currentGeneration(history_id);
        var miss_blocks: std.AutoHashMapUnmanaged(u32, void) = .{};
        defer miss_blocks.deinit(self.allocator);
        var counted_blocks: std.AutoHashMapUnmanaged(u32, void) = .{};
        defer counted_blocks.deinit(self.allocator);

        var w_start: usize = 0;
        while (w_start < n_sel) {
            const w_end = @min(n_sel, w_start + max_blocks_per_wave);
            const chunk = valid_ids.items[w_start..w_end];
            const asks = try self.allocator.alloc(BlockAsk, chunk.len * ppb);
            defer self.allocator.free(asks);

            for (chunk, 0..) |bid, bi| {
                for (0..ppb) |p| {
                    const key: BlockKey = .{
                        .history_id = history_id,
                        .layer = layer,
                        .block_id = bid * ppb + @as(u32, @intCast(p)),
                    };
                    const lba = self.store.lookupLba(key) orelse return error.BlockNotSpilled;
                    asks[bi * ppb + p] = .{ .key = key, .ssd_block_id = lba };
                }
            }

            var pend = try self.store.submitLayerPrefetch(asks);
            var out = self.store.finishLayerPrefetch(&pend);
            defer out.deinit(self.allocator);
            if (out.io_errors > 0) return error.NvmeReadFailed;
            self.counters.ssd_reads += out.ssd_reads;

            miss_blocks.clearRetainingCapacity();
            for (out.plan.misses) |miss| {
                try miss_blocks.put(self.allocator, miss.key.block_id / ppb, {});
            }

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

                const page_slots = out.plan.slots[bi * ppb .. (bi + 1) * ppb];
                const dst_blk_idx = w_start + bi;
                for (0..h_kv) |h| {
                    const k_dst_off = (h * sel_tokens + dst_blk_idx * block_tokens) * k_row_bytes;
                    copyFromSlabPages(k_out_buf[k_dst_off .. k_dst_off + k_head_bytes], &self.store, page_slots, h * k_head_bytes);

                    const v_dst_off = (h * sel_tokens + dst_blk_idx * block_tokens) * v_row_bytes;
                    copyFromSlabPages(v_out_buf[v_dst_off .. v_dst_off + v_head_bytes], &self.store, page_slots, k_blk_bytes + h * v_head_bytes);
                }
            }

            w_start = w_end;
        }

        // Clear any unused speculative marks for this layer so future steps never miscount stale hints.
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
        st.evictions = self.store.planner.stats.evictions;
        return st;
    }
};

fn copyFromSlabPages(
    dst: []u8,
    store: *const mflash_store.MFlashStore,
    page_slots: []const u32,
    block_byte_off: usize,
) void {
    var rem = dst.len;
    var dst_off: usize = 0;
    var cur_off = block_byte_off;
    while (rem > 0) {
        const page_idx = cur_off / BLOCK_BYTES;
        const in_page = cur_off % BLOCK_BYTES;
        const take = @min(rem, BLOCK_BYTES - in_page);
        const page = store.slotBytesConst(page_slots[page_idx]);
        @memcpy(dst[dst_off .. dst_off + take], page[in_page .. in_page + take]);
        dst_off += take;
        cur_off += take;
        rem -= take;
    }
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

    const prev_spilled = @min(spilled_blocks_out.*, pager.spilledBlocks(history_id, layer));
    if (nb > prev_spilled) {
        const install_hot = (nb - prev_spilled) <= 2;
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

    var b_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b_c);
    try mlx.check(mlx.mlx_contiguous(&b_c, blocks, false, s));
    try mlx.check(mlx.mlx_array_eval(b_c));
    const b_ptr = mlx.mlx_array_data_int32(b_c) orelse return null;
    const kb: usize = @intCast(bs[2]);
    const block_ids = b_ptr[0..kb];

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

    var gathered = pager.gatherSelectedBlocks(
        history_id,
        layer,
        block_ids,
        ratio_u,
        @intCast(ks[1]),
        @intCast(ks[3]),
        @intCast(vs[3]),
        dt,
        if (tail_len > 0) tail_k else null,
        if (tail_len > 0) tail_v else null,
        s,
    ) catch return null;
    defer gathered.deinit();

    // Kick off non-blocking speculative prefetch for the next full-attention layer
    // while GPU runs attention + MLP + intervening GDN layers.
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
        p.store.pool.links.len,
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
