//! MFlashKV direct-NVMe multi-queue asynchronous block I/O engine (`IoLink` / `IoBatch`).
//!
//! Mirrors MiniMax's MFlashKV two-stage `submit_batches` -> `finish_batches` 4 KiB block I/O
//! architecture natively for macOS Apple Silicon (`F_NOCACHE` + `F_RDAHEAD=0` bypassing the
//! Unified Buffer Cache so KV traffic never steals unified GPU RAM) and POSIX/Linux (`pread`/`pwrite`).
//!
//! Key contracts:
//!   - `BLOCK_BYTES = 4096`: one 4 KiB NVMe page per block request (exact parity with `mflashkv::kBlockBytes`).
//!   - `IoStatus` is 64-byte aligned and sized (`align(64)`) to prevent cross-worker false sharing.
//!   - Each `IoLink` owns a dedicated worker thread and open `F_NOCACHE` file descriptor so concurrent
//!     batches execute lock-free across independent NVMe I/O queues.
//!   - Two-stage execution: `submitBatches` dispatches work immediately and returns so GPU compute
//!     overlaps NVMe reads; `finishBatches` awaits completion before attention consumes the buffers.
//!   - `readFilesParallel` / `writeFileDirect` accelerate `DiskTier` chunk persistence and restore
//!     using the same direct `F_NOCACHE` multi-queue discipline with zero page-cache bloat.

const std = @import("std");
const crt = @import("../util/crt.zig");
const env = @import("../../env.zig");

pub const BLOCK_BYTES: u32 = 4096;
pub const DEFAULT_QUEUES: usize = 8;
pub const MAX_QUEUES: usize = 32;

pub const Operation = enum(u32) { read, write };

pub const IoCode = enum(u32) {
    pending = 0,
    success = 1,
    nvme_error = 2,
    transport_error = 3,
    not_completed = 4,
};

/// Cache-line-isolated per-request completion status (64 bytes, 64-byte aligned, matching MFlashKV).
pub const IoStatus = extern struct {
    code: IoCode align(64) = .not_completed,
    errno_val: i32 = 0,
    _pad: [56]u8 = @splat(0),
};

comptime {
    if (@sizeOf(IoStatus) != 64 or @alignOf(IoStatus) != 64) {
        @compileError("IoStatus must be 64 bytes with 64-byte alignment");
    }
}

fn allocPathZ(allocator: std.mem.Allocator, path: []const u8) ![:0]u8 {
    const buf = try allocator.allocSentinel(u8, path.len, 0);
    @memcpy(buf, path);
    return buf;
}

/// One 4 KiB block (or contiguous aligned extent) transfer descriptor.
pub const IoRequest = struct {
    /// Zero-based 4 KiB block index within the link's backing file.
    block_id: u64,
    /// Caller-owned target/source memory (page-aligned recommended for direct NVMe DMA).
    address: [*]u8,
    /// Optional sub-extent byte length; defaults to one 4 KiB page (`BLOCK_BYTES`).
    len: u32 = BLOCK_BYTES,
};

/// One link's submitted wave: `results.len` must be >= `requests.len`.
pub const IoBatch = struct {
    link: *IoLink,
    requests: []const IoRequest,
    results: []IoStatus,
};

pub const LinkStats = struct {
    blocks_read: u64 = 0,
    blocks_written: u64 = 0,
    bytes_read: u64 = 0,
    bytes_written: u64 = 0,
    batches_completed: u64 = 0,
    errors: u64 = 0,
    total_io_ns: u64 = 0,
};

/// Dedicated NVMe I/O queue pair backed by one direct (`F_NOCACHE`) fd and one worker thread.
pub const IoLink = struct {
    io: std.Io,
    fd: c_int,
    owns_fd: bool,
    mutex: std.Io.Mutex = .init,
    work_cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    thread: ?std.Thread = null,
    running: bool = false,
    busy: bool = false,
    active_op: Operation = .read,
    active_requests: []const IoRequest = &.{},
    active_results: []IoStatus = &.{},
    stats: LinkStats = .{},

    /// Open a direct (`F_NOCACHE`) backing file and spawn the queue worker thread.
    pub fn initPath(allocator: std.mem.Allocator, io: std.Io, path: []const u8, create: bool) !*IoLink {
        const path_z = try allocPathZ(allocator, path);
        defer allocator.free(path_z);
        const fd = crt.openReadWrite(path_z.ptr, create);
        if (fd < 0) return error.OpenFailed;
        crt.setNoCache(fd, true);
        errdefer crt.close(fd);
        return initFd(allocator, io, fd, true);
    }

    pub fn initFd(allocator: std.mem.Allocator, io: std.Io, fd: c_int, owns_fd: bool) !*IoLink {
        const self = try allocator.create(IoLink);
        errdefer allocator.destroy(self);
        self.* = .{
            .io = io,
            .fd = fd,
            .owns_fd = owns_fd,
            .running = true,
        };
        self.thread = try std.Thread.spawn(.{}, workerLoop, .{self});
        return self;
    }

    pub fn deinit(self: *IoLink, allocator: std.mem.Allocator) void {
        self.mutex.lockUncancelable(self.io);
        while (self.busy) self.done_cond.waitUncancelable(self.io, &self.mutex);
        self.running = false;
        self.work_cond.broadcast(self.io);
        self.mutex.unlock(self.io);
        if (self.thread) |t| t.join();
        self.thread = null;
        if (self.owns_fd and self.fd >= 0) crt.close(self.fd);
        self.fd = -1;
        allocator.destroy(self);
    }

    /// Stage 1: publish batch to the worker thread and return immediately.
    pub fn submit(self: *IoLink, requests: []const IoRequest, results: []IoStatus, op: Operation) !void {
        if (results.len < requests.len) return error.ResultBufferTooSmall;
        if (requests.len == 0) return;
        for (results[0..requests.len]) |*st| st.* = .{ .code = .pending, .errno_val = 0 };

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.busy) self.done_cond.waitUncancelable(self.io, &self.mutex);
        if (!self.running) return error.LinkClosed;
        self.active_op = op;
        self.active_requests = requests;
        self.active_results = results;
        self.busy = true;
        self.work_cond.signal(self.io);
    }

    /// Stage 2: wait for the submitted batch on this link to complete.
    pub fn finish(self: *IoLink) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.busy) self.done_cond.waitUncancelable(self.io, &self.mutex);
    }

    pub fn snapshotStats(self: *IoLink) LinkStats {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.stats;
    }

    fn workerLoop(self: *IoLink) void {
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (self.running and !self.busy) self.work_cond.waitUncancelable(self.io, &self.mutex);
            if (!self.running and !self.busy) {
                self.mutex.unlock(self.io);
                return;
            }
            const op = self.active_op;
            const reqs = self.active_requests;
            const res = self.active_results;
            self.mutex.unlock(self.io);

            const t0 = crt.monotonicNs();
            var bytes_done: u64 = 0;
            var blocks_done: u64 = 0;
            var errs: u64 = 0;

            for (reqs, 0..) |req, i| {
                const off: i64 = @intCast(req.block_id * BLOCK_BYTES);
                const ok = switch (op) {
                    .read => preadExact(self.fd, req.address, req.len, off),
                    .write => pwriteExact(self.fd, req.address, req.len, off),
                };
                if (ok) {
                    res[i] = .{ .code = .success, .errno_val = 0 };
                    bytes_done += req.len;
                    blocks_done += (req.len + BLOCK_BYTES - 1) / BLOCK_BYTES;
                } else {
                    res[i] = .{ .code = .nvme_error, .errno_val = -1 };
                    errs += 1;
                }
            }
            const dt = crt.monotonicNs() -| t0;

            self.mutex.lockUncancelable(self.io);
            switch (op) {
                .read => {
                    self.stats.blocks_read += blocks_done;
                    self.stats.bytes_read += bytes_done;
                },
                .write => {
                    self.stats.blocks_written += blocks_done;
                    self.stats.bytes_written += bytes_done;
                },
            }
            self.stats.errors += errs;
            self.stats.batches_completed += 1;
            self.stats.total_io_ns += dt;
            self.busy = false;
            self.active_requests = &.{};
            self.active_results = &.{};
            self.done_cond.broadcast(self.io);
            self.mutex.unlock(self.io);
        }
    }
};

/// Two-stage async batch API mirroring `mflashkv::submit_batches` / `mflashkv::finish_batches`.
pub fn submitBatches(batches: []const IoBatch, op: Operation) !void {
    for (batches) |b| {
        if (b.requests.len == 0) continue;
        try b.link.submit(b.requests, b.results, op);
    }
}

pub fn finishBatches(batches: []const IoBatch) void {
    for (batches) |b| {
        if (b.requests.len == 0) continue;
        b.link.finish();
    }
}

/// Striped pool of `N` independent `IoLink` queue pairs backed by one direct-NVMe file (or shard set).
/// Blocks stripe round-robin (`block_id % links.len`) so scattered sparse-attention reads fan out across
/// all NVMe queues concurrently without per-I/O lock contention.
pub const IoPool = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    links: []*IoLink,
    shared_fd: c_int,

    pub fn initSingleFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8, queue_count: usize) !IoPool {
        const n = std.math.clamp(queue_count, 1, MAX_QUEUES);
        const path_z = try allocPathZ(allocator, path);
        defer allocator.free(path_z);
        const fd = crt.openReadWrite(path_z.ptr, true);
        if (fd < 0) return error.OpenFailed;
        crt.setNoCache(fd, true);
        errdefer crt.close(fd);

        const links = try allocator.alloc(*IoLink, n);
        var built: usize = 0;
        errdefer {
            for (links[0..built]) |l| l.deinit(allocator);
            allocator.free(links);
        }
        for (0..n) |i| {
            links[i] = try IoLink.initFd(allocator, io, fd, false);
            built = i + 1;
        }
        return .{
            .allocator = allocator,
            .io = io,
            .links = links,
            .shared_fd = fd,
        };
    }

    pub fn deinit(self: *IoPool) void {
        for (self.links) |l| l.deinit(self.allocator);
        self.allocator.free(self.links);
        if (self.shared_fd >= 0) crt.close(self.shared_fd);
        self.shared_fd = -1;
    }

    pub fn sync(self: *IoPool) void {
        if (self.shared_fd >= 0) _ = crt.fsync(self.shared_fd);
    }

    /// Aggregate stats across every queue in the pool.
    pub fn totalStats(self: *const IoPool) LinkStats {
        var out: LinkStats = .{};
        for (self.links) |l| {
            const s = l.snapshotStats();
            out.blocks_read += s.blocks_read;
            out.blocks_written += s.blocks_written;
            out.bytes_read += s.bytes_read;
            out.bytes_written += s.bytes_written;
            out.batches_completed += s.batches_completed;
            out.errors += s.errors;
            out.total_io_ns += s.total_io_ns;
        }
        return out;
    }

    /// Stripe a flat list of `IoRequest`s across all `IoLink` queues and execute stage-1 submit.
    /// Caller holds the returned `StripedWave` alive until `finishWave` completes.
    pub const StripedWave = struct {
        pool: *IoPool,
        per_link_reqs: [][]IoRequest,
        per_link_res: [][]IoStatus,
        per_link_orig: [][]usize,
        batches: []IoBatch,

        pub fn finish(self: *StripedWave, out_results: []IoStatus) void {
            finishBatches(self.batches);
            for (self.batches, 0..) |b, qi| {
                for (b.results, self.per_link_orig[qi]) |st, orig_idx| {
                    out_results[orig_idx] = st;
                }
            }
            self.deinit();
        }

        pub fn deinit(self: *StripedWave) void {
            const a = self.pool.allocator;
            for (self.per_link_reqs) |s| a.free(s);
            for (self.per_link_res) |s| a.free(s);
            for (self.per_link_orig) |s| a.free(s);
            a.free(self.per_link_reqs);
            a.free(self.per_link_res);
            a.free(self.per_link_orig);
            a.free(self.batches);
        }
    };

    pub fn submitStriped(self: *IoPool, requests: []const IoRequest, op: Operation) !StripedWave {
        const qn = self.links.len;
        const a = self.allocator;
        const counts = try a.alloc(usize, qn);
        defer a.free(counts);
        @memset(counts, 0);
        for (requests) |r| {
            const stripe_unit: u64 = @max(@as(u64, 1), @as(u64, r.len) / BLOCK_BYTES);
            counts[@intCast((r.block_id / stripe_unit) % qn)] += 1;
        }

        const per_reqs = try a.alloc([]IoRequest, qn);
        const per_res = try a.alloc([]IoStatus, qn);
        const per_orig = try a.alloc([]usize, qn);
        const batches = try a.alloc(IoBatch, qn);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| {
                a.free(per_reqs[i]);
                a.free(per_res[i]);
                a.free(per_orig[i]);
            }
            a.free(per_reqs);
            a.free(per_res);
            a.free(per_orig);
            a.free(batches);
        }
        for (0..qn) |i| {
            per_reqs[i] = try a.alloc(IoRequest, counts[i]);
            per_res[i] = try a.alloc(IoStatus, counts[i]);
            per_orig[i] = try a.alloc(usize, counts[i]);
            built = i + 1;
        }
        @memset(counts, 0);
        for (requests, 0..) |r, idx| {
            const stripe_unit: u64 = @max(@as(u64, 1), @as(u64, r.len) / BLOCK_BYTES);
            const qi: usize = @intCast((r.block_id / stripe_unit) % qn);
            const pos = counts[qi];
            per_reqs[qi][pos] = r;
            per_orig[qi][pos] = idx;
            counts[qi] = pos + 1;
        }
        for (0..qn) |i| {
            batches[i] = .{
                .link = self.links[i],
                .requests = per_reqs[i],
                .results = per_res[i],
            };
        }
        try submitBatches(batches, op);
        return .{
            .pool = self,
            .per_link_reqs = per_reqs,
            .per_link_res = per_res,
            .per_link_orig = per_orig,
            .batches = batches,
        };
    }

    /// Synchronous direct-NVMe striped read with zero heap allocations for waves <= 64 extents
    /// and an inline zero-wakeup fast path for single-extent reads.
    pub fn readSync(self: *IoPool, requests: []const IoRequest, out_results: []IoStatus) !void {
        if (requests.len == 0) return;
        if (out_results.len < requests.len) return error.ResultBufferTooSmall;
        if (requests.len == 1) {
            const req = requests[0];
            const off: i64 = @intCast(req.block_id * BLOCK_BYTES);
            if (preadExact(self.shared_fd, req.address, req.len, off)) {
                out_results[0] = .{ .code = .success, .errno_val = 0 };
            } else {
                out_results[0] = .{ .code = .nvme_error, .errno_val = -1 };
            }
            return;
        }
        const STACK_MAX: usize = 64;
        if (requests.len > STACK_MAX) {
            var wave = try self.submitStriped(requests, .read);
            wave.finish(out_results);
            return;
        }

        const qn = self.links.len;
        var counts: [MAX_QUEUES]usize = @splat(0);
        var offsets: [MAX_QUEUES]usize = @splat(0);
        for (requests, 0..) |_, idx| {
            counts[idx % qn] += 1;
        }
        var total: usize = 0;
        for (0..qn) |qi| {
            offsets[qi] = total;
            total += counts[qi];
        }

        var flat_reqs: [STACK_MAX]IoRequest = undefined;
        var flat_res: [STACK_MAX]IoStatus = undefined;
        var flat_orig: [STACK_MAX]usize = undefined;
        var write_pos: [MAX_QUEUES]usize = offsets;
        for (requests, 0..) |r, idx| {
            const qi = idx % qn;
            const pos = write_pos[qi];
            flat_reqs[pos] = r;
            flat_orig[pos] = idx;
            write_pos[qi] = pos + 1;
        }

        var batches: [MAX_QUEUES]IoBatch = undefined;
        for (0..qn) |qi| {
            const lo = offsets[qi];
            const hi = lo + counts[qi];
            batches[qi] = .{
                .link = self.links[qi],
                .requests = flat_reqs[lo..hi],
                .results = flat_res[lo..hi],
            };
        }
        try submitBatches(batches[0..qn], .read);
        finishBatches(batches[0..qn]);
        for (0..qn) |qi| {
            const lo = offsets[qi];
            const hi = lo + counts[qi];
            for (flat_res[lo..hi], flat_orig[lo..hi]) |st, orig_idx| {
                out_results[orig_idx] = st;
            }
        }
    }
};

/// Configured parallel queue count from `MLX_SERVE_MFLASH_QUEUES` (clamped 1..32, default 8).
pub fn configuredQueues() usize {
    const raw = env.span(.MLX_SERVE_MFLASH_QUEUES) orelse return DEFAULT_QUEUES;
    const parsed = std.fmt.parseInt(usize, raw, 10) catch return DEFAULT_QUEUES;
    return std.math.clamp(parsed, 1, MAX_QUEUES);
}

/// Kill switch `MLX_SERVE_MFLASH_IO=0` falls back to legacy single-stream safetensors restore.
pub fn enabled() bool {
    const raw = env.span(.MLX_SERVE_MFLASH_IO) orelse return true;
    return !std.mem.eql(u8, raw, "0");
}

/// Read an entire file directly via `F_NOCACHE` (zero Unified Buffer Cache pollution on macOS).
pub fn readFileDirect(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const path_z = try allocPathZ(allocator, path);
    defer allocator.free(path_z);
    const fd = crt.openRead(path_z.ptr);
    if (fd < 0) return error.OpenFailed;
    defer crt.close(fd);
    crt.setNoCache(fd, false);
    const sz = crt.seekEnd(fd);
    if (sz < 0) return error.SeekFailed;
    const len: usize = @intCast(sz);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);
    if (len == 0) return buf;
    if (!preadExact(fd, buf.ptr, len, 0)) return error.ReadFailed;
    return buf;
}

/// Read `paths.len` files in parallel across up to `max_workers` threads using direct `F_NOCACHE` I/O.
/// Each output slot `out_bufs[i]` receives an owned buffer allocated from `blob_allocator`.
/// On partial failure, frees every buffer allocated before returning the error.
pub fn readFilesParallel(
    allocator: std.mem.Allocator,
    blob_allocator: std.mem.Allocator,
    paths: []const []const u8,
    out_bufs: [][]u8,
    max_workers: usize,
) !void {
    std.debug.assert(paths.len == out_bufs.len);
    if (paths.len == 0) return;
    for (out_bufs) |*b| b.* = &.{};

    const n_workers = @min(paths.len, std.math.clamp(max_workers, 1, MAX_QUEUES));
    if (n_workers <= 1) {
        errdefer for (out_bufs) |b| if (b.len > 0) blob_allocator.free(b);
        for (paths, 0..) |p, i| {
            out_bufs[i] = try readFileDirect(blob_allocator, p);
        }
        return;
    }

    const Ctx = struct {
        blob_allocator: std.mem.Allocator,
        paths: []const []const u8,
        out_bufs: [][]u8,
        next_idx: std.atomic.Value(usize),
        failed: std.atomic.Value(bool),

        fn run(ctx: *@This()) void {
            while (!ctx.failed.load(.acquire)) {
                const idx = ctx.next_idx.fetchAdd(1, .acq_rel);
                if (idx >= ctx.paths.len) return;
                const data = readFileDirect(ctx.blob_allocator, ctx.paths[idx]) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
                ctx.out_bufs[idx] = data;
            }
        }
    };

    var ctx: Ctx = .{
        .blob_allocator = blob_allocator,
        .paths = paths,
        .out_bufs = out_bufs,
        .next_idx = std.atomic.Value(usize).init(0),
        .failed = std.atomic.Value(bool).init(false),
    };

    var threads: [MAX_QUEUES]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..n_workers) |w| {
        threads[w] = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch {
            // Drain remaining items inline if thread spawn fails.
            ctx.run();
            break;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |t| t.join();

    if (ctx.failed.load(.acquire)) {
        for (out_bufs) |*b| {
            if (b.len > 0) blob_allocator.free(b.*);
            b.* = &.{};
        }
        return error.ReadFailed;
    }
    _ = allocator;
}

fn preadExact(fd: c_int, ptr: [*]u8, len: usize, offset: i64) bool {
    var done: usize = 0;
    while (done < len) {
        const n = crt.pread(fd, ptr + done, len - done, offset + @as(i64, @intCast(done)));
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

fn pwriteExact(fd: c_int, ptr: [*]const u8, len: usize, offset: i64) bool {
    var done: usize = 0;
    while (done < len) {
        const n = crt.pwrite(fd, ptr + done, len - done, offset + @as(i64, @intCast(done)));
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

// ── Tests ──

const testing = std.testing;

test "mflash_io: two-stage submit/finish striped 4 KiB round-trip across 4 NVMe queues" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const file_path = try std.fmt.allocPrint(testing.allocator, "{s}/mflash_blocks.bin", .{path_buf[0..dir_len]});
    defer testing.allocator.free(file_path);

    var pool = try IoPool.initSingleFile(testing.allocator, testing.io, file_path, 4);
    defer pool.deinit();

    const n_blocks: usize = 32;
    const write_buf = try testing.allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), n_blocks * BLOCK_BYTES);
    defer testing.allocator.free(write_buf);
    const read_buf = try testing.allocator.alignedAlloc(u8, .fromByteUnits(BLOCK_BYTES), n_blocks * BLOCK_BYTES);
    defer testing.allocator.free(read_buf);
    @memset(read_buf, 0);

    var w_reqs: [n_blocks]IoRequest = undefined;
    var r_reqs: [n_blocks]IoRequest = undefined;
    var results: [n_blocks]IoStatus = undefined;

    for (0..n_blocks) |i| {
        const blk_slice = write_buf[i * BLOCK_BYTES ..][0..BLOCK_BYTES];
        const pattern: u8 = @truncate(0xA5 ^ (i * 17));
        @memset(blk_slice, pattern);
        std.mem.writeInt(u64, blk_slice[0..8], @as(u64, i) * 0x0102_0304_0506_0708, .little);
        // Scramble block IDs to exercise striped non-sequential offsets.
        const bid: u64 = @intCast((i * 7 + 3) % n_blocks);
        w_reqs[i] = .{ .block_id = bid, .address = blk_slice.ptr, .len = BLOCK_BYTES };
        r_reqs[i] = .{ .block_id = bid, .address = read_buf[i * BLOCK_BYTES ..].ptr, .len = BLOCK_BYTES };
    }

    // Two-stage async write
    var w_wave = try pool.submitStriped(&w_reqs, .write);
    w_wave.finish(&results);
    for (results) |st| try testing.expectEqual(IoCode.success, st.code);

    // Two-stage async read (overlaps arbitrary CPU work between submit and finish)
    var r_wave = try pool.submitStriped(&r_reqs, .read);
    var overlap_acc: u64 = 0;
    for (0..256) |k| overlap_acc +%= k * 13;
    std.mem.doNotOptimizeAway(overlap_acc);
    r_wave.finish(&results);
    for (results) |st| try testing.expectEqual(IoCode.success, st.code);

    try testing.expectEqualSlices(u8, write_buf, read_buf);
    const st = pool.totalStats();
    try testing.expectEqual(@as(u64, n_blocks), st.blocks_written);
    try testing.expectEqual(@as(u64, n_blocks), st.blocks_read);
    try testing.expectEqual(@as(u64, 0), st.errors);
}

test "mflash_io: readFilesParallel reads multiple chunk files bit-identically with F_NOCACHE" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const base = path_buf[0..dir_len];

    const n_files: usize = 6;
    var paths: [n_files][]u8 = undefined;
    var expected: [n_files][]u8 = undefined;
    var built: usize = 0;
    defer for (0..built) |i| {
        testing.allocator.free(paths[i]);
        testing.allocator.free(expected[i]);
    };

    for (0..n_files) |i| {
        paths[i] = try std.fmt.allocPrint(testing.allocator, "{s}/chunk_{d}.bin", .{ base, i });
        expected[i] = try testing.allocator.alloc(u8, 8192 + i * 137);
        for (expected[i], 0..) |*b, j| b.* = @truncate((i * 31 + j * 7) & 0xff);
        const pz = try allocPathZ(testing.allocator, paths[i]);
        defer testing.allocator.free(pz);
        const fd = crt.openWrite(pz.ptr, true);
        try testing.expect(fd >= 0);
        defer crt.close(fd);
        try testing.expect(pwriteExact(fd, expected[i].ptr, expected[i].len, 0));
        built = i + 1;
    }

    var const_paths: [n_files][]const u8 = undefined;
    for (0..n_files) |i| const_paths[i] = paths[i];
    var out_bufs: [n_files][]u8 = undefined;
    try readFilesParallel(testing.allocator, testing.allocator, &const_paths, &out_bufs, 4);
    defer for (out_bufs) |b| testing.allocator.free(b);

    for (0..n_files) |i| try testing.expectEqualSlices(u8, expected[i], out_bufs[i]);
}
