//! A request's directional ablation (`abi.Ablation`), resolved by the host from a profile the server loaded at launch.

pub const Request = struct {
    /// The profile's orthonormal unit directions, `[rank * hidden]` f32 (`[hidden]` when `rank == 1`);
    /// owned by the server's profile set, which outlives every request.
    direction: []const f32,
    /// In (0, 1]: a strength of 0 never reaches the engine (the request runs as a standard one).
    strength: f32,
    /// The profile's content hash with the strength folded in (`abi.Ablation.key`).
    key: u64,
    /// Optional adaptive trigger vector `[hidden]` f32 (Living Weights gate); null = static ablation.
    gate: ?[]const f32 = null,
    /// Optional replacement vector `[hidden]` f32 added with the same effective gate; null = pure erasure.
    inject: ?[]const f32 = null,
    /// Gate margin and sharpness for adaptive mode (`sigmoid(sharp * (y · gate - margin))`).
    margin: f32 = 0.0,
    /// Optional target layer (`>= 0`) to apply residual steering to `h`; `< 0` = all residual writes.
    target_layer: i32 = -1,
    sharp: f32 = 16.0,
    /// Orthonormal subspace rank in `[1, 8]` (`direction.len == rank * hidden`).
    rank: u32 = 1,
    /// Optional inclusive layer band `[layer_lo, layer_hi]` (`layer_lo >= 0` when `target_layer < 0`).
    layer_lo: i32 = -1,
    layer_hi: i32 = -1,
};
