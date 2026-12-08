const uint t = thread_position_in_threadgroup.x;
const uint r = threadgroup_position_in_grid.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint slot = (H_shape[0] == 1) ? 0u : (r / uint(H_shape[1]));
const size_t x_row = size_t(r) * D;
const size_t s_row = size_t(slot) * D;
const size_t s_row_r = size_t(slot) * size_t(RANK) * D;
constexpr int NC = (D + TN * 4 - 1) / (TN * 4);
threadgroup float local_proj[RANK * 32];
threadgroup float local_gate[32];
threadgroup float local_sq[32];
float xv[NC * 4];
float acc_p[RANK];
for (int j = 0; j < RANK; j++) acc_p[j] = 0.0f;
float acc_g = 0.0f;
for (int p = 0; p < NC; p++)
for (int i = 0; i < 4; i++) {
    const int c = p * TN * 4 + int(t) * 4 + i;
    if (c < D) {
        const size_t at = x_row + c;
        const float v = ABLATE_SUM ? float(T(float(H[at]) + float(X[at]))) : float(X[at]);
        xv[p * 4 + i] = v;
        for (int j = 0; j < RANK; j++) {
            acc_p[j] += v * R[s_row_r + size_t(j) * D + c];
        }
        if (HAS_GATE) acc_g += v * G[s_row + c];
    }
}
for (int j = 0; j < RANK; j++) acc_p[j] = simd_sum(acc_p[j]);
if (HAS_GATE) acc_g = simd_sum(acc_g);
if (sg == 0) {
    for (int j = 0; j < RANK; j++) local_proj[j * 32 + lane] = 0.0f;
    local_sq[lane] = 0.0f;
    if (HAS_GATE) local_gate[lane] = 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0) {
    for (int j = 0; j < RANK; j++) local_proj[j * 32 + sg] = acc_p[j];
    if (HAS_GATE) local_gate[sg] = acc_g;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float eff_s = P[slot * 3];
if (HAS_GATE) {
    const float gdot = simd_sum(local_gate[lane]);
    const float z = (gdot - P[slot * 3 + 1]) * P[slot * 3 + 2];
    const float ez = metal::exp(-metal::abs(z));
    const float sig = (z >= 0.0f) ? (1.0f / (1.0f + ez)) : (ez / (1.0f + ez));
    eff_s *= sig;
}
float coef[RANK];
for (int j = 0; j < RANK; j++) {
    coef[j] = eff_s * simd_sum(local_proj[j * 32 + lane]);
}
float acc_sq = 0.0f;
for (int p = 0; p < NC; p++)
for (int i = 0; i < 4; i++) {
    const int c = p * TN * 4 + int(t) * 4 + i;
    float hv = 0.0f;
    if (c < D) {
        const size_t at = x_row + c;
        float y = xv[p * 4 + i];
        for (int j = 0; j < RANK; j++) {
            y -= coef[j] * R[s_row_r + size_t(j) * D + c];
        }
        if (HAS_INJ) y += eff_s * INJ[s_row + c];
        const T hn = ABLATE_SUM ? T(y) : T(float(H[at]) + float(T(y)));
        H_NEW[at] = hn;
        hv = float(hn);
    }
    xv[p * 4 + i] = hv;
    acc_sq += hv * hv;
}
acc_sq = simd_sum(acc_sq);
if (lane == 0) local_sq[sg] = acc_sq;
threadgroup_barrier(mem_flags::mem_threadgroup);
const float total = simd_sum(local_sq[lane]);
const float inv = metal::precise::rsqrt(total / float(D) + eps);
for (int p = 0; p < NC; p++)
for (int i = 0; i < 4; i++) {
    const int c = p * TN * 4 + int(t) * 4 + i;
    if (c < D) HN[x_row + c] = T(float(W[c]) * float(T(xv[p * 4 + i] * inv)));
}
