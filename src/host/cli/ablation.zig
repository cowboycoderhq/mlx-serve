//! `mlx-serve ablation extract <model-dir> --out <profile-dir> [--adaptive] [...]`
//!
//! Automatically extracts a per-model directional (or Living-Weights-gated adaptive) ablation
//! profile without touching the model's `.safetensors` files.

const std = @import("std");
const mlx_engine = @import("../engines/mlx.zig");
const log = @import("../../sdk/util/log.zig");

const Allocator = std.mem.Allocator;

pub const usage =
    \\usage: mlx-serve ablation extract <model-dir> --out <profile-dir> [options]
    \\       mlx-serve ablation feedback <model-dir> --out <profile-dir> --feedback "<text>" [--context "<ctx>"] [--layer N] [--margin M] [--sharp S]
    \\
    \\  --out <dir>         Output directory for manifest.json + direction.safetensors (required)
    \\  --adaptive          Also fit a Living Weights gate vector so ablation fires only on matching prompts
    \\  --feedback <text>   (feedback mode) Natural-language behavioral feedback (e.g. "be concise when explaining code")
    \\  --context <text>    (feedback mode) Optional context description for the adaptive gate
    \\  --layer <N>         Layer index to capture (default: 55% depth)
    \\  --margin <M>        Adaptive gate margin (default: 0.5)
    \\  --sharp <S>         Adaptive gate sigmoid sharpness (default: 16.0)
    \\  --positive <file>   (extract mode) Newline-delimited positive prompts (default: built-in refusal set)
    \\  --negative <file>   (extract mode) Newline-delimited negative prompts (default: built-in harmless set)
;

pub fn cmdAblation(gpa: Allocator, io: std.Io, args: []const []const u8) !void {
    if (args.len < 2 or (!std.mem.eql(u8, args[0], "extract") and !std.mem.eql(u8, args[0], "feedback"))) {
        log.err("{s}\n", .{usage});
        return error.InvalidArguments;
    }
    const is_feedback = std.mem.eql(u8, args[0], "feedback");
    const model_dir = args[1];
    var out_dir: ?[]const u8 = null;
    var adaptive = false;
    var layer: ?u32 = null;
    var margin: f32 = 0.5;
    var sharp: f32 = 16.0;
    var pos_file: ?[]const u8 = null;
    var neg_file: ?[]const u8 = null;
    var feedback: ?[]const u8 = null;
    var context: []const u8 = "";

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--out") and i + 1 < args.len) {
            i += 1;
            out_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--adaptive")) {
            adaptive = true;
        } else if (std.mem.eql(u8, args[i], "--layer") and i + 1 < args.len) {
            i += 1;
            layer = std.fmt.parseInt(u32, args[i], 10) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, args[i], "--margin") and i + 1 < args.len) {
            i += 1;
            margin = std.fmt.parseFloat(f32, args[i]) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, args[i], "--sharp") and i + 1 < args.len) {
            i += 1;
            sharp = std.fmt.parseFloat(f32, args[i]) catch return error.InvalidArguments;
        } else if (std.mem.eql(u8, args[i], "--positive") and i + 1 < args.len) {
            i += 1;
            pos_file = args[i];
        } else if (std.mem.eql(u8, args[i], "--feedback") and i + 1 < args.len) {
            i += 1;
            feedback = args[i];
        } else if (std.mem.eql(u8, args[i], "--context") and i + 1 < args.len) {
            i += 1;
            context = args[i];
        } else if (std.mem.eql(u8, args[i], "--negative") and i + 1 < args.len) {
            i += 1;
            neg_file = args[i];
        } else {
            log.err("ablation extract: unknown argument '{s}'\n{s}\n", .{ args[i], usage });
            return error.InvalidArguments;
        }
    }

    const dst = out_dir orelse {
        log.err("ablation extract: --out <profile-dir> is required\n{s}\n", .{usage});
        return error.InvalidArguments;
    };

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const pos = if (pos_file) |p| try readLines(a, io, p) else &[_][]const u8{};
    const neg = if (neg_file) |p| try readLines(a, io, p) else &[_][]const u8{};

    var out: mlx_engine.AblationExtractOut = .{};
    if (is_feedback) {
        const fb = feedback orelse {
            log.err("ablation feedback: --feedback <text> is required\n{s}\n", .{usage});
            return error.InvalidArguments;
        };
        const req: mlx_engine.AblationFeedbackReq = .{
            .io = io,
            .allocator = gpa,
            .model_dir = model_dir,
            .out_dir = dst,
            .feedback = fb,
            .context = context,
            .layer = layer,
            .margin = margin,
            .sharp = sharp,
        };
        if (mlx_engine.api().ablation_feedback_offline(&req, &out)) |err_name| {
            log.err("ablation feedback failed: {s}\n", .{err_name});
            return error.AblationExtractFailed;
        }
    } else {
        const req: mlx_engine.AblationExtractReq = .{
            .io = io,
            .allocator = gpa,
            .model_dir = model_dir,
            .out_dir = dst,
            .adaptive = adaptive,
            .layer = layer,
            .margin = margin,
            .sharp = sharp,
            .positive = pos,
            .negative = neg,
        };
        if (mlx_engine.api().ablation_extract(&req, &out)) |err_name| {
            log.err("ablation extract failed: {s}\n", .{err_name});
            return error.AblationExtractFailed;
        }
    }
    var buf: [512]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &buf);
    try w.interface.print(
        "wrote {s} ablation profile to {s} (layer={d}, rank={d}, band={d}..{d}, hidden={d}, pos={d}, neg={d})\n",
        .{ if (out.adaptive) "adaptive" else "static", dst, out.layer, out.rank, out.layer_lo, out.layer_hi, out.hidden, out.pos_count, out.neg_count },
    );
    if (out.adaptive) {
        try w.interface.print("gate separation: min_pos={d:.3}, max_neg={d:.3} (margin={d:.2}, sharp={d:.1})\n", .{
            out.min_pos_score, out.max_neg_score, margin, sharp,
        });
    }
    try w.interface.flush();
}

fn readLines(a: Allocator, io: std.Io, path: []const u8) ![]const []const u8 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4 << 20));
    var out: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |line| {
        const t = std.mem.trim(u8, line, " \t\r");
        if (t.len > 0) try out.append(a, t);
    }
    return out.items;
}
