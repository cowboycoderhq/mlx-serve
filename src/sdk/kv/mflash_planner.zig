//! MFlashKV global cross-layer, cross-request exact-LRU block cache planner (Paper Section 6).
//!
//! Manages one shared pool of fixed-size (4 KiB) KV block slots across ALL offloaded layers
//! and ALL active requests — avoiding the worst-layer miss valleys of isolated per-layer or
//! per-request partitions.
//!
//! Design highlights (MFlashKV Section 6.2–6.3):
//!   - 256-slot cold-to-hot descriptor chain (`DESCRIPTOR_SLOTS = 256`) with lazy compaction
//!     for O(1) exact-LRU promotion and eviction without per-slot pointer chasing.
//!   - O(1) history invalidation via per-history generation counters (`invalidateHistory`):
//!     freed sessions' slots become immediately reclaimable without scanning the pool.
//!   - Three-stage `planLayer` (`resolve` -> `access` -> `emit`): deduplicates block IDs across
//!     speculative query tokens and shared prefixes, promotes hits, reserves cold slots for
//!     distinct misses, and emits the attention block table + deduplicated SSD miss list.
//!   - Best-effort prefill tail warm-up (`PrefillWarmup`): tracks each block's latest selecting
//!     token within the last `min(L_ext, 512)` prompt tokens and preloads up to `quota` blocks
//!     before decode step 1.

const std = @import("std");

pub const DESCRIPTOR_SLOTS: usize = 256;
pub const INVALID_SLOT: u32 = std.math.maxInt(u32);
pub const DEFAULT_WARMUP_TAIL_TOKENS: usize = 512;

/// Unique identity of one 4 KiB KV block in the global pool.
pub const BlockKey = struct {
    history_id: u32,
    layer: u16,
    block_id: u32,
    generation: u32 = 0,
};

/// One request's block selection fed into `planLayer` (multiple query tokens or requests may
/// name the same `(history_id, layer, block_id)` — `resolve` deduplicates them).
pub const BlockAsk = struct {
    key: BlockKey,
    /// Backing SSD 4 KiB LBA for this block (used only on cache miss).
    ssd_block_id: u64,
    /// True for pinned sink/local/tail blocks that never reside in the evictable LRU pool.
    pinned: bool = false,
};

/// One deduplicated SSD miss emitted by `planLayer`.
pub const Miss = struct {
    key: BlockKey,
    ssd_block_id: u64,
    slot_idx: u32,
    /// Previous live block evicted from `slot_idx` (null if claimed from free list or stale-gen).
    evicted_key: ?BlockKey = null,
    /// True if `slot_idx` was previously occupied (GPU readers may still be in flight).
    reused_slot: bool = false,
};

pub const InstallResult = struct {
    slot_idx: u32,
    already_resident: bool,
    evicted_key: ?BlockKey = null,
    reused_slot: bool = false,
};

const ClaimResult = struct {
    slot_idx: u32,
    evicted_key: ?BlockKey,
    reused_slot: bool,
};

const PendingMiss = struct {
    key: BlockKey,
    ssd_block_id: u64,
    resolved_slot: u32 = INVALID_SLOT,
};

const MISS_TAG: u32 = 0x8000_0000;

/// Output of `planLayer`: resolved HBM slot indices (1:1 with input `asks`, `INVALID_SLOT` for
/// pinned asks) plus the deduplicated list of SSD reads required before attention executes.
pub const LayerPlan = struct {
    /// Length == `asks.len`. For every non-pinned ask, the reserved HBM slot index.
    slots: []u32,
    /// Distinct misses that must be fetched from SSD into their reserved `slot_idx`.
    misses: []Miss,
    /// Number of non-pinned distinct blocks requested in this plan.
    distinct_blocks: u32,
    /// Number of distinct blocks served directly from HBM (hits).
    distinct_hits: u32,

    pub fn deinit(self: *LayerPlan, allocator: std.mem.Allocator) void {
        allocator.free(self.slots);
        allocator.free(self.misses);
        self.* = .{ .slots = &.{}, .misses = &.{}, .distinct_blocks = 0, .distinct_hits = 0 };
    }
};

pub const PlannerStats = struct {
    total_asks: u64 = 0,
    deduped_asks: u64 = 0,
    distinct_hits: u64 = 0,
    distinct_misses: u64 = 0,
    evictions: u64 = 0,
    invalidated_reclaims: u64 = 0,
    compactions: u64 = 0,
    warmup_installed: u64 = 0,

    pub fn hitRate(self: PlannerStats) f64 {
        const denom = self.distinct_hits + self.distinct_misses;
        if (denom == 0) return 0.0;
        return @as(f64, @floatFromInt(self.distinct_hits)) / @as(f64, @floatFromInt(denom));
    }
};

const SlotMeta = struct {
    key: BlockKey = .{ .history_id = 0, .layer = 0, .block_id = 0, .generation = 0 },
    occupied: bool = false,
    /// Index into `descriptors` where this slot currently sits (`INVALID_SLOT` if free).
    desc_idx: u32 = INVALID_SLOT,
    /// Position within `descriptors[desc_idx].slots` (`0..DESCRIPTOR_SLOTS-1`).
    desc_pos: u16 = 0,
    /// Monotonic plan sequence number when last touched (guards in-flight lookahead slots).
    last_plan_seq: u64 = 0,
};

const Descriptor = struct {
    slots: [DESCRIPTOR_SLOTS]u32 = @splat(INVALID_SLOT),
    len: u16 = 0,
    live: u16 = 0,
};

pub const CachePlanner = struct {
    allocator: std.mem.Allocator,
    capacity: u32,
    /// Slots metadata table `[capacity]`.
    meta: []SlotMeta,
    /// Free slot stack (unoccupied slots claimed first before LRU eviction).
    free_list: std.ArrayList(u32) = .empty,
    /// Lookup map from live `BlockKey` -> slot index.
    map: std.AutoHashMapUnmanaged(BlockKey, u32) = .{},
    /// Cold-to-hot descriptor chain (`descriptors.items[0]` = coldest, last = hottest).
    descriptors: std.ArrayList(Descriptor) = .empty,
    /// Per-history generation counter for O(1) invalidation on session release.
    history_gen: std.AutoHashMapUnmanaged(u32, u32) = .{},
    /// Monotonic plan counter incremented once per `planLayer` call.
    plan_seq: u64 = 0,
    /// Minimum age (in plan calls) before an occupied live slot may be evicted (protects 2-layer
    /// lookahead in-flight fetches without per-slot pinning).
    inflight_window_plans: u64 = 2,
    stats: PlannerStats = .{},
    /// Optional per-history bitmask of `all_resident` layers (layer < 128) protected against
    /// premature eviction while non-resident layers have cold slots older than `non_resident_cold_age`.
    resident_mask: std.AutoHashMapUnmanaged(u32, u128) = .{},
    non_resident_cold_age: u64 = 0,
    cold_paged_cursor: usize = 0,
    /// Reusable scratch containers for `planLayer` (zero per-call scratch allocs on steady decode).
    scratch_seen: std.AutoHashMapUnmanaged(BlockKey, u32) = .{},
    scratch_pending: std.ArrayList(PendingMiss) = .empty,

    pub fn init(allocator: std.mem.Allocator, capacity: u32) !CachePlanner {
        if (capacity == 0) return error.InvalidCapacity;
        const meta = try allocator.alloc(SlotMeta, capacity);
        errdefer allocator.free(meta);
        for (meta) |*m| m.* = .{};

        var free_list: std.ArrayList(u32) = .empty;
        errdefer free_list.deinit(allocator);
        try free_list.ensureTotalCapacity(allocator, capacity);
        // Push descending so slot 0 is handed out first.
        var i: u32 = capacity;
        while (i > 0) {
            i -= 1;
            free_list.appendAssumeCapacity(i);
        }

        var descriptors: std.ArrayList(Descriptor) = .empty;
        errdefer descriptors.deinit(allocator);
        try descriptors.append(allocator, .{});

        return .{
            .allocator = allocator,
            .capacity = capacity,
            .meta = meta,
            .free_list = free_list,
            .descriptors = descriptors,
        };
    }

    pub fn deinit(self: *CachePlanner) void {
        self.allocator.free(self.meta);
        self.free_list.deinit(self.allocator);
        self.map.deinit(self.allocator);
        self.descriptors.deinit(self.allocator);
        self.history_gen.deinit(self.allocator);
        self.resident_mask.deinit(self.allocator);
        self.scratch_seen.deinit(self.allocator);
        self.scratch_pending.deinit(self.allocator);
    }

    /// Mark `(history_id, layer)` as `all_resident` (zero-sync GPU-LUT eligible) or paged.
    pub fn setLayerResident(self: *CachePlanner, history_id: u32, layer: u16, is_resident: bool) !void {
        if (layer >= 128) return;
        const bit: u128 = @as(u128, 1) << @intCast(layer);
        if (is_resident) {
            const gop = try self.resident_mask.getOrPut(self.allocator, history_id);
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* |= bit;
        } else if (self.resident_mask.getPtr(history_id)) |mask| {
            mask.* &= ~bit;
            if (mask.* == 0) _ = self.resident_mask.remove(history_id);
            self.cold_paged_cursor = 0;
        }
    }

    fn isLayerResident(self: *const CachePlanner, history_id: u32, layer: u16) bool {
        if (layer >= 128) return false;
        const mask = self.resident_mask.get(history_id) orelse return false;
        return (mask & (@as(u128, 1) << @intCast(layer))) != 0;
    }

    /// Current valid generation for `history_id` (0 if never invalidated).
    pub fn currentGeneration(self: *const CachePlanner, history_id: u32) u32 {
        return self.history_gen.get(history_id) orelse 0;
    }

    /// O(1) history invalidation: increments the history's generation so all previously cached
    /// blocks for `history_id` immediately read as stale and are reclaimed ahead of live LRU slots.
    pub fn invalidateHistory(self: *CachePlanner, history_id: u32) !u32 {
        const gop = try self.history_gen.getOrPut(self.allocator, history_id);
        const next_gen: u32 = if (gop.found_existing) gop.value_ptr.* +% 1 else 1;
        gop.value_ptr.* = next_gen;
        _ = self.resident_mask.remove(history_id);
        self.cold_paged_cursor = 0;
        return next_gen;
    }

    /// Three-stage planning for one layer (`resolve` -> `access` -> `emit`).
    /// Two-pass execution promotes all hits in `asks` BEFORE claiming miss slots so no hit
    /// requested in the same layer plan can ever be self-evicted by a miss in that plan.
    pub fn planLayer(self: *CachePlanner, asks: []const BlockAsk) !LayerPlan {
        self.plan_seq += 1;
        const seq = self.plan_seq;

        const out_slots = try self.allocator.alloc(u32, asks.len);
        errdefer self.allocator.free(out_slots);
        @memset(out_slots, INVALID_SLOT);

        self.scratch_seen.clearRetainingCapacity();
        self.scratch_pending.clearRetainingCapacity();
        try self.scratch_seen.ensureTotalCapacity(self.allocator, @intCast(asks.len));

        var distinct_blocks: u32 = 0;
        var distinct_hits: u32 = 0;

        // Pass 1: deduplicate asks and promote ALL hits first.
        for (asks, 0..) |ask, i| {
            self.stats.total_asks += 1;
            if (ask.pinned) {
                out_slots[i] = INVALID_SLOT;
                continue;
            }
            var norm_key = ask.key;
            if (norm_key.generation == 0) {
                norm_key.generation = self.currentGeneration(norm_key.history_id);
            }

            if (self.scratch_seen.get(norm_key)) |existing_tag| {
                out_slots[i] = existing_tag;
                self.stats.deduped_asks += 1;
                continue;
            }

            distinct_blocks += 1;
            if (self.map.get(norm_key)) |slot_idx| {
                const m = &self.meta[slot_idx];
                if (m.occupied and std.meta.eql(m.key, norm_key) and
                    m.key.generation == self.currentGeneration(norm_key.history_id))
                {
                    try self.promoteHot(slot_idx, seq);
                    out_slots[i] = slot_idx;
                    try self.scratch_seen.put(self.allocator, norm_key, slot_idx);
                    distinct_hits += 1;
                    self.stats.distinct_hits += 1;
                    continue;
                }
                _ = self.map.remove(norm_key);
            }

            const p_idx: u32 = @intCast(self.scratch_pending.items.len);
            try self.scratch_pending.append(self.allocator, .{
                .key = norm_key,
                .ssd_block_id = ask.ssd_block_id,
            });
            const tag = MISS_TAG | p_idx;
            out_slots[i] = tag;
            try self.scratch_seen.put(self.allocator, norm_key, tag);
        }

        // Pass 2: claim slots for distinct misses (skipped completely on 100% RAM hits).
        var misses: []Miss = &.{};
        if (self.scratch_pending.items.len > 0) {
            misses = try self.allocator.alloc(Miss, self.scratch_pending.items.len);
            errdefer self.allocator.free(misses);
            for (self.scratch_pending.items, 0..) |*pm, mi| {
                const claimed = try self.claimSlot(seq);
                const m = &self.meta[claimed.slot_idx];
                m.key = pm.key;
                m.occupied = true;
                m.last_plan_seq = seq;
                try self.appendHot(claimed.slot_idx);
                try self.map.put(self.allocator, pm.key, claimed.slot_idx);
                pm.resolved_slot = claimed.slot_idx;
                misses[mi] = .{
                    .key = pm.key,
                    .ssd_block_id = pm.ssd_block_id,
                    .slot_idx = claimed.slot_idx,
                    .evicted_key = claimed.evicted_key,
                    .reused_slot = claimed.reused_slot,
                };
                self.stats.distinct_misses += 1;
            }
            for (out_slots) |*sl| {
                if (sl.* != INVALID_SLOT and (sl.* & MISS_TAG) != 0) {
                    sl.* = self.scratch_pending.items[sl.* & ~MISS_TAG].resolved_slot;
                }
            }
        }

        try self.maybeCompactDescriptors();

        return .{
            .slots = out_slots,
            .misses = misses,
            .distinct_blocks = distinct_blocks,
            .distinct_hits = distinct_hits,
        };
    }

    /// Install blocks preloaded from prefill warm-up directly at the hot end of the global pool.
    /// Returns the claimed slot index (or existing slot index if already resident).
    pub fn installWarmupBlock(self: *CachePlanner, key: BlockKey) !InstallResult {
        var norm_key = key;
        if (norm_key.generation == 0) norm_key.generation = self.currentGeneration(norm_key.history_id);
        if (self.map.get(norm_key)) |existing| {
            try self.promoteHot(existing, self.plan_seq);
            return .{ .slot_idx = existing, .already_resident = true, .reused_slot = true };
        }
        const claimed = try self.claimSlot(self.plan_seq);
        const m = &self.meta[claimed.slot_idx];
        m.key = norm_key;
        m.occupied = true;
        m.last_plan_seq = self.plan_seq;
        try self.appendHot(claimed.slot_idx);
        try self.map.put(self.allocator, norm_key, claimed.slot_idx);
        self.stats.warmup_installed += 1;
        return .{
            .slot_idx = claimed.slot_idx,
            .already_resident = false,
            .evicted_key = claimed.evicted_key,
            .reused_slot = claimed.reused_slot,
        };
    }

    /// Number of currently occupied slots in the pool.
    pub fn liveCount(self: *const CachePlanner) usize {
        return self.capacity - self.free_list.items.len;
    }

    fn appendHot(self: *CachePlanner, slot_idx: u32) !void {
        if (self.descriptors.items.len == 0 or
            self.descriptors.items[self.descriptors.items.len - 1].len >= DESCRIPTOR_SLOTS)
        {
            try self.descriptors.append(self.allocator, .{});
        }
        const d_idx: u32 = @intCast(self.descriptors.items.len - 1);
        const d = &self.descriptors.items[d_idx];
        const pos = d.len;
        d.slots[pos] = slot_idx;
        d.len += 1;
        d.live += 1;
        self.meta[slot_idx].desc_idx = d_idx;
        self.meta[slot_idx].desc_pos = pos;
    }

    fn detachFromDescriptor(self: *CachePlanner, slot_idx: u32) void {
        const m = &self.meta[slot_idx];
        if (m.desc_idx == INVALID_SLOT) return;
        const d = &self.descriptors.items[m.desc_idx];
        if (m.desc_pos < d.len and d.slots[m.desc_pos] == slot_idx) {
            d.slots[m.desc_pos] = INVALID_SLOT;
            d.live -|= 1;
        }
        m.desc_idx = INVALID_SLOT;
        m.desc_pos = 0;
    }

    fn promoteHot(self: *CachePlanner, slot_idx: u32, seq: u64) !void {
        self.detachFromDescriptor(slot_idx);
        self.meta[slot_idx].last_plan_seq = seq;
        try self.appendHot(slot_idx);
    }

    /// Claim one free or cold-end slot. Prefers (1) free list, (2) stale-generation invalidated
    /// slots from the cold end, (3) exact-LRU cold slots outside the current in-flight plan window.
    fn claimSlot(self: *CachePlanner, seq: u64) !ClaimResult {
        if (self.free_list.items.len > 0) {
            return .{
                .slot_idx = self.free_list.pop().?,
                .evicted_key = null,
                .reused_slot = false,
            };
        }

        // Two-tier fast path: when `all_resident` layers exist alongside paged layers, prefer
        // evicting genuinely cold slots from already-non-resident layers (age >= non_resident_cold_age)
        // before breaking a zero-sync GPU-LUT `all_resident` layer. `cold_paged_cursor` skips pure
        // resident prefix descriptors in O(1).
        if (self.non_resident_cold_age > 0 and self.resident_mask.count() > 0) {
            var d_idx: usize = @min(self.cold_paged_cursor, self.descriptors.items.len);
            while (d_idx < self.descriptors.items.len) : (d_idx += 1) {
                const d = &self.descriptors.items[d_idx];
                if (d.live == 0) {
                    if (d_idx == self.cold_paged_cursor and d.len == DESCRIPTOR_SLOTS) self.cold_paged_cursor = d_idx + 1;
                    continue;
                }
                var saw_non_res_or_stale = false;
                for (d.slots[0..d.len]) |s_idx| {
                    if (s_idx == INVALID_SLOT) continue;
                    const m = &self.meta[s_idx];
                    if (!m.occupied) {
                        self.detachFromDescriptor(s_idx);
                        return .{ .slot_idx = s_idx, .evicted_key = null, .reused_slot = true };
                    }
                    const cur_gen = self.currentGeneration(m.key.history_id);
                    if (m.key.generation != cur_gen) {
                        _ = self.map.remove(m.key);
                        self.detachFromDescriptor(s_idx);
                        m.occupied = false;
                        self.stats.invalidated_reclaims += 1;
                        return .{ .slot_idx = s_idx, .evicted_key = null, .reused_slot = true };
                    }
                    if (self.isLayerResident(m.key.history_id, m.key.layer)) continue;
                    saw_non_res_or_stale = true;
                    if (m.last_plan_seq == seq) continue;
                    if (seq >= self.non_resident_cold_age and m.last_plan_seq <= seq - self.non_resident_cold_age) {
                        const evicted = m.key;
                        _ = self.map.remove(evicted);
                        self.detachFromDescriptor(s_idx);
                        m.occupied = false;
                        self.stats.evictions += 1;
                        return .{ .slot_idx = s_idx, .evicted_key = evicted, .reused_slot = true };
                    }
                }
                if (!saw_non_res_or_stale and d_idx == self.cold_paged_cursor and d.len == DESCRIPTOR_SLOTS) {
                    self.cold_paged_cursor = d_idx + 1;
                }
            }
        }

        // Standard pass: reclaim stale-generation invalidated slots, OR exact-LRU cold slots
        // older than `inflight_window_plans` (including resident layers if non-resident working set needs space).
        var fallback_slot: ?u32 = null;
        for (self.descriptors.items) |*d| {
            if (d.live == 0) continue;
            for (d.slots[0..d.len]) |s_idx| {
                if (s_idx == INVALID_SLOT) continue;
                const m = &self.meta[s_idx];
                if (!m.occupied) {
                    self.detachFromDescriptor(s_idx);
                    return .{ .slot_idx = s_idx, .evicted_key = null, .reused_slot = true };
                }
                const cur_gen = self.currentGeneration(m.key.history_id);
                if (m.key.generation != cur_gen) {
                    _ = self.map.remove(m.key);
                    self.detachFromDescriptor(s_idx);
                    m.occupied = false;
                    self.stats.invalidated_reclaims += 1;
                    return .{ .slot_idx = s_idx, .evicted_key = null, .reused_slot = true };
                }
                // Protect slots reserved inside the current plan (`last_plan_seq == seq`).
                if (m.last_plan_seq == seq) continue;
                if (seq >= self.inflight_window_plans and m.last_plan_seq <= seq - self.inflight_window_plans) {
                    const evicted = m.key;
                    _ = self.map.remove(evicted);
                    self.detachFromDescriptor(s_idx);
                    m.occupied = false;
                    self.stats.evictions += 1;
                    return .{ .slot_idx = s_idx, .evicted_key = evicted, .reused_slot = true };
                }
                if (fallback_slot == null) fallback_slot = s_idx;
            }
        }

        // Pass 2: if the pool is tightly sized (< 2 layers), evict the coldest slot not in `seq`.
        if (fallback_slot) |s_idx| {
            const m = &self.meta[s_idx];
            const evicted = m.key;
            _ = self.map.remove(evicted);
            self.detachFromDescriptor(s_idx);
            m.occupied = false;
            self.stats.evictions += 1;
            return .{ .slot_idx = s_idx, .evicted_key = evicted, .reused_slot = true };
        }
        return error.PoolExhaustedForLayer;
    }

    /// Compact sparse cold descriptors into a dense cold-to-hot chain when fragmentation grows.
    fn maybeCompactDescriptors(self: *CachePlanner) !void {
        const n_desc = self.descriptors.items.len;
        if (n_desc <= 2) return;
        const max_desc = (self.capacity / DESCRIPTOR_SLOTS) * 2 + 4;
        if (n_desc <= max_desc) return;

        var next: std.ArrayList(Descriptor) = .empty;
        errdefer next.deinit(self.allocator);
        try next.append(self.allocator, .{});

        for (self.descriptors.items) |*d| {
            if (d.live == 0) continue;
            for (d.slots[0..d.len]) |s_idx| {
                if (s_idx == INVALID_SLOT) continue;
                if (next.items[next.items.len - 1].len >= DESCRIPTOR_SLOTS) {
                    try next.append(self.allocator, .{});
                }
                const d_idx: u32 = @intCast(next.items.len - 1);
                const dst = &next.items[d_idx];
                const pos = dst.len;
                dst.slots[pos] = s_idx;
                dst.len += 1;
                dst.live += 1;
                self.meta[s_idx].desc_idx = d_idx;
                self.meta[s_idx].desc_pos = pos;
            }
        }
        self.descriptors.deinit(self.allocator);
        self.descriptors = next;
        self.stats.compactions += 1;
        self.cold_paged_cursor = 0;
    }
};

/// Best-effort prefill tail warm-up tracker (MFlashKV Section 6.3).
/// Tracks the last token within the trailing `min(L_ext, 512)` prompt tokens that selected each
/// `(layer, block_id)`, then ranks blocks by recency so decode starts warm before step 1.
pub const PrefillWarmup = struct {
    allocator: std.mem.Allocator,
    tail_window: usize,
    last_touch: std.AutoHashMapUnmanaged(TouchKey, u32) = .{},

    const TouchKey = struct {
        layer: u16,
        block_id: u32,
    };

    pub const Candidate = struct {
        block_id: u32,
        last_token: u32,
    };

    pub fn init(allocator: std.mem.Allocator, tail_window: usize) PrefillWarmup {
        return .{
            .allocator = allocator,
            .tail_window = if (tail_window == 0) DEFAULT_WARMUP_TAIL_TOKENS else tail_window,
        };
    }

    pub fn deinit(self: *PrefillWarmup) void {
        self.last_touch.deinit(self.allocator);
    }

    pub fn reset(self: *PrefillWarmup) void {
        self.last_touch.clearRetainingCapacity();
    }

    /// Record that prefill token `token_pos` (within an extension of length `ext_len`) selected
    /// `block_id` at `layer`. Tokens outside the trailing `min(ext_len, tail_window)` are ignored.
    pub fn recordSelection(self: *PrefillWarmup, layer: u16, block_id: u32, token_pos: u32, ext_len: u32) !void {
        const win: u32 = @intCast(@min(ext_len, self.tail_window));
        if (ext_len > win and token_pos < ext_len - win) return;
        const k: TouchKey = .{ .layer = layer, .block_id = block_id };
        const gop = try self.last_touch.getOrPut(self.allocator, k);
        if (!gop.found_existing or token_pos > gop.value_ptr.*) {
            gop.value_ptr.* = token_pos;
        }
    }

    /// Collect up to `quota` most recently touched blocks for `layer`, sorted newest-first.
    pub fn topBlocksForLayer(self: *const PrefillWarmup, allocator: std.mem.Allocator, layer: u16, quota: usize) ![]u32 {
        var cands: std.ArrayList(Candidate) = .empty;
        defer cands.deinit(allocator);
        var it = self.last_touch.iterator();
        while (it.next()) |e| {
            if (e.key_ptr.layer == layer) {
                try cands.append(allocator, .{ .block_id = e.key_ptr.block_id, .last_token = e.value_ptr.* });
            }
        }
        std.mem.sort(Candidate, cands.items, {}, struct {
            fn desc(_: void, a: Candidate, b: Candidate) bool {
                if (a.last_token != b.last_token) return a.last_token > b.last_token;
                return a.block_id < b.block_id;
            }
        }.desc);
        const take = @min(quota, cands.items.len);
        const out = try allocator.alloc(u32, take);
        for (cands.items[0..take], out) |c, *dst| dst.* = c.block_id;
        return out;
    }
};

// ── Tests ──

const testing = std.testing;

test "mflash_planner: exact-LRU deduplication, cross-layer sharing, and O(1) generation invalidation" {
    var planner = try CachePlanner.init(testing.allocator, 4);
    defer planner.deinit();

    // Layer 0 asks for blocks {10, 20, 10 (dup speculative token), 99 (pinned sink)}.
    var p0 = try planner.planLayer(&.{
        .{ .key = .{ .history_id = 1, .layer = 0, .block_id = 10 }, .ssd_block_id = 100 },
        .{ .key = .{ .history_id = 1, .layer = 0, .block_id = 20 }, .ssd_block_id = 101 },
        .{ .key = .{ .history_id = 1, .layer = 0, .block_id = 10 }, .ssd_block_id = 100 },
        .{ .key = .{ .history_id = 1, .layer = 0, .block_id = 99 }, .ssd_block_id = 199, .pinned = true },
    });
    defer p0.deinit(testing.allocator);

    try testing.expectEqual(@as(u32, 2), p0.distinct_blocks);
    try testing.expectEqual(@as(u32, 0), p0.distinct_hits);
    try testing.expectEqual(@as(usize, 2), p0.misses.len);
    try testing.expectEqual(p0.slots[0], p0.slots[2]); // deduped onto identical slot
    try testing.expectEqual(INVALID_SLOT, p0.slots[3]); // pinned bypasses LRU pool

    // Layer 1 (different layer, different history 2) shares the global pool for blocks {30, 40}.
    var p1 = try planner.planLayer(&.{
        .{ .key = .{ .history_id = 2, .layer = 1, .block_id = 30 }, .ssd_block_id = 200 },
        .{ .key = .{ .history_id = 2, .layer = 1, .block_id = 40 }, .ssd_block_id = 201 },
    });
    defer p1.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 2), p1.misses.len);
    try testing.expectEqual(@as(usize, 4), planner.liveCount());

    // Touch block (h1, L0, 10) -> promotes to hot end; (h1, L0, 20) is now coldest.
    var p2 = try planner.planLayer(&.{
        .{ .key = .{ .history_id = 1, .layer = 0, .block_id = 10 }, .ssd_block_id = 100 },
    });
    defer p2.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 1), p2.distinct_hits);
    try testing.expectEqual(@as(usize, 0), p2.misses.len);

    // New block (h1, L2, 50) must evict coldest live slot (h1, L0, 20), NOT recently-used (h1, L0, 10)!
    var p3 = try planner.planLayer(&.{
        .{ .key = .{ .history_id = 1, .layer = 2, .block_id = 50 }, .ssd_block_id = 300 },
    });
    defer p3.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), p3.misses.len);
    try testing.expectEqual(p0.slots[1], p3.misses[0].slot_idx); // evicted block 20's slot

    // O(1) invalidation of history 2 -> next miss reclaims history 2's stale slot without evicting live history 1!
    _ = try planner.invalidateHistory(2);
    var p4 = try planner.planLayer(&.{
        .{ .key = .{ .history_id = 1, .layer = 3, .block_id = 60 }, .ssd_block_id = 400 },
    });
    defer p4.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 1), p4.misses.len);
    try testing.expect(p4.misses[0].slot_idx == p1.slots[0] or p4.misses[0].slot_idx == p1.slots[1]);
    try testing.expectEqual(@as(u64, 1), planner.stats.invalidated_reclaims);
}

test "mflash_planner: prefill tail warm-up picks trailing 512-token union newest-first within quota" {
    var wu = PrefillWarmup.init(testing.allocator, 4);
    defer wu.deinit();

    // ext_len = 10, tail window = 4 -> only token_pos in [6..9] count.
    try wu.recordSelection(0, 100, 2, 10); // outside tail -> ignored
    try wu.recordSelection(0, 101, 6, 10);
    try wu.recordSelection(0, 102, 8, 10);
    try wu.recordSelection(0, 101, 9, 10); // re-touched at newest token 9!
    try wu.recordSelection(0, 103, 7, 10);
    try wu.recordSelection(1, 200, 9, 10); // different layer

    const top2 = try wu.topBlocksForLayer(testing.allocator, 0, 2);
    defer testing.allocator.free(top2);
    try testing.expectEqualSlices(u32, &.{ 101, 102 }, top2);
}
