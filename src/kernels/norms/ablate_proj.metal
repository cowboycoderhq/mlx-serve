const uint t = thread_position_in_threadgroup.x;
const uint r = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint slot = (X_shape[0] == 1) ? 0u : (r / uint(X_shape[1]));
const size_t x_row = size_t(r) * D;
const size_t s_row = size_t(slot) * D;
constexpr int NC = (D + TN * 4 - 1) / (TN * 4);
threadgroup float local_proj[32];
threadgroup float local_gate[32];
float xv[NC * 4];
float rv[NC * 4];
float acc_p = 0.0f;
float acc_g = 0.0f;
for (int p = 0; p < NC; p++)
for (int i = 0; i < 4; i++) {
    const int c = p * TN * 4 + int(t) * 4 + i;
    if (c < D) {
        const float x = float(X[x_row + c]);
        const float rv_c = R[s_row + c];
        xv[p * 4 + i] = x;
        rv[p * 4 + i] = rv_c;
        acc_p += x * rv_c;
        if (HAS_GATE) acc_g += x * G[s_row + c];
    }
}
acc_p = simd_sum(acc_p);
if (HAS_GATE) acc_g = simd_sum(acc_g);
if (sg == 0) {
    local_proj[lane] = 0.0f;
    if (HAS_GATE) local_gate[lane] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0) {
    local_proj[sg] = acc_p;
    if (HAS_GATE) local_gate[sg] = acc_g;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float proj = simd_sum(local_proj[lane]);
float eff_s = P[slot * 3];
if (HAS_GATE) {
    const float gdot = simd_sum(local_gate[lane]);
    const float z = (gdot - P[slot * 3 + 1]) * P[slot * 3 + 2];
    const float ez = metal::exp(-metal::abs(z));
    const float sig = (z >= 0.0f) ? (1.0f / (1.0f + ez)) : (ez / (1.0f + ez));
    eff_s *= sig;
}
const float coef = eff_s * proj;
for (int p = 0; p < NC; p++)
for (int i = 0; i < 4; i++) {
    const int c = p * TN * 4 + int(t) * 4 + i;
    if (c < D) {
        float y = xv[p * 4 + i] - coef * rv[p * 4 + i];
        if (HAS_INJ) y += eff_s * INJ[s_row + c];
        Y[x_row + c] = T(y);
    }
}
