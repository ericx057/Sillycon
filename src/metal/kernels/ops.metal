struct NormDesc {
    device const float* x;
    device float* y;
    device const float* w;
};

struct NormArgs {
    uint n;
    float eps;
    uint n_desc;
    uint y_stride;
    NormDesc d[8];
};

kernel void k_rmsnorm(constant NormArgs& a [[buffer(0)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint2 nt2 [[threads_per_threadgroup]]) {
    const uint nt = nt2.x;
    threadgroup float scratch[32];
    constant NormDesc& d = a.d[tg.x];
    device const float* x = d.x + ulong(tg.y) * a.n;
    device float* y = d.y + ulong(tg.y) * (a.y_stride ? a.y_stride : a.n);
    float ss = 0.0f;
    for (uint i = tid; i < a.n; i += nt) ss += x[i] * x[i];
    const float scale = rsqrt(tg_sum(ss, scratch, tid, nt) / float(a.n) + a.eps);
    for (uint i = tid; i < a.n; i += nt) y[i] = x[i] * scale * (d.w ? d.w[i] : 1.0f);
}

enum HeadNormMode : uint {
    HN_L2_CLIP = 0,
    HN_RMS = 1,
    HN_NONE = 2,
};

enum RopeStyle : uint {
    ROPE_NONE = 0,
    ROPE_NORMAL = 1,
    ROPE_NEOX = 2,
};

struct HeadNormDesc {
    device float* x;
    device const float* elem_scale;
    device half* cache;
    uint head0;
    uint head_dim;
    uint mode;
    float param;
    float post_scale;
    uint pos;
    device const float* weight;
    device const float* rope_freqs;
    uint n_rot;
    float rope_base;
    uint rope_style;
    uint tq;
    device half* cache_scale;
    uint x_tok;
    uint cache_tok;
    uint scale_tok;
    uint ring;
    float tau_alpha;
    float tau_floor;
};

struct HeadNormArgs {
    uint n_desc;
    uint _pad[3];
    HeadNormDesc d[6];
};

kernel void k_head_norm(constant HeadNormArgs& a [[buffer(0)]],
                        uint2 tg2 [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint2 nt2 [[threads_per_threadgroup]]) {
    const uint nt = nt2.x;
    threadgroup float scratch[32];
    threadgroup float rot[KV_MAX_HEAD_DIM];
    const uint tg = tg2.x;
    uint di = 0;
    while (di + 1 < a.n_desc && tg >= a.d[di + 1].head0) ++di;
    constant HeadNormDesc& d = a.d[di];
    const uint head = tg - d.head0;
    const uint pos = d.pos + tg2.y;
    const ulong slot = d.ring ? pos % d.ring : pos;
    device float* xt = d.x + ulong(tg2.y) * d.x_tok;
    device half* cache = (device half*)((device uchar*)d.cache + slot * d.cache_tok);
    device half* cache_scale = (device half*)((device uchar*)d.cache_scale + slot * d.scale_tok);
    const ulong base = ulong(head) * d.head_dim;

    float factor = 1.0f;
    if (d.mode != HN_NONE) {
        float ss = 0.0f;
        for (uint i = tid; i < d.head_dim; i += nt) {
            float v = xt[base + i];
            if (d.elem_scale) v *= d.elem_scale[base + i];
            ss += v * v;
        }
        ss = tg_sum(ss, scratch, tid, nt);
        factor = d.mode == HN_RMS ? rsqrt(ss / float(d.head_dim) + d.param) : d.param / max(sqrt(ss), d.param);
    }
    factor *= d.post_scale;
    if (d.tau_floor > 0.0f) factor *= 1.0f + d.tau_alpha * log(max(1.0f, float(pos + 1) / d.tau_floor));
    const uint half_rot = d.n_rot / 2;
    for (uint p = tid; p < d.head_dim / 2; p += nt) {
        uint i0 = 2 * p, i1 = 2 * p + 1;
        bool rotate = d.rope_style != ROPE_NONE && p < half_rot;
        if (d.rope_style == ROPE_NEOX) {
            i0 = rotate ? p : d.n_rot + 2 * (p - half_rot);
            i1 = rotate ? p + half_rot : i0 + 1;
        }
        float v0 = xt[base + i0], v1 = xt[base + i1];
        if (d.elem_scale) {
            v0 *= d.elem_scale[base + i0];
            v1 *= d.elem_scale[base + i1];
        }
        v0 *= factor;
        v1 *= factor;
        if (d.weight) {
            v0 *= d.weight[i0];
            v1 *= d.weight[i1];
        }
        if (rotate) {
            float theta = float(pos) * precise::pow(d.rope_base, -float(2 * p) / float(d.n_rot));
            if (d.rope_freqs) theta /= d.rope_freqs[p];
            const float c = precise::cos(theta), sn = precise::sin(theta);
            const float r0 = v0 * c - v1 * sn;
            v1 = v0 * sn + v1 * c;
            v0 = r0;
        }
        if (d.tq != KVQ_ROTATE) {
            xt[base + i0] = v0;
            xt[base + i1] = v1;
        }
        if (d.tq != KVQ_NONE) {
            rot[i0] = v0 * tq_sign(i0);
            rot[i1] = v1 * tq_sign(i1);
        } else if (d.cache) {
            cache[base + i0] = half(v0);
            cache[base + i1] = half(v1);
        }
    }
    if (d.tq == KVQ_NONE) return;
    tg_fwht(rot, d.head_dim, tid, nt);
    const float rn = rsqrt(float(d.head_dim));
    if (d.tq == KVQ_ROTATE) {
        for (uint i = tid; i < d.head_dim; i += nt) xt[base + i] = rot[i] * rn;
        return;
    }
    float ss = 0.0f;
    for (uint i = tid; i < d.head_dim; i += nt) ss += rot[i] * rot[i];
    ss = tg_sum(ss, scratch, tid, nt);
    const float s = sqrt(ss) / float(d.head_dim);
    const float inv = s > 0.0f ? rn / s : 0.0f;
    device uchar* codes = (device uchar*)cache + ulong(head) * (d.head_dim / 2);
    for (uint p = tid; p < d.head_dim / 2; p += nt) {
        codes[p] = uchar(tq4_encode(rot[2 * p] * inv) | (tq4_encode(rot[2 * p + 1] * inv) << 4));
    }
    if (tid == 0) cache_scale[head] = half(s);
}

constant constexpr uint CONV_MAX_LEN = 8;

struct ConvDesc {
    device const float* x;
    device const float* w;
    device float* state;
    device const float* taps;
    device const float* residual;
    device float* out;
    uint channels;
    uint len;
    uint head_dim;
    float out_scale;
};

struct ConvArgs {
    uint n_desc;
    uint n_tok;
    uint _pad[2];
    ConvDesc d[4];
};

kernel void k_short_conv(constant ConvArgs& a [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    constant ConvDesc& d = a.d[gid.y];
    const uint c = gid.x;
    if (c >= d.channels) return;
    const uint L = d.len, n_tok = max(1u, a.n_tok);
    const uint taps_stride = d.channels / d.head_dim * L;
    device float* st = d.state + ulong(c) * (L - 1);
    float win[CONV_MAX_LEN], w[CONV_MAX_LEN];
    for (uint i = 0; i + 1 < L; ++i) win[i] = st[i];
    for (uint i = 0; i < L; ++i) w[i] = d.w[c * L + i];
    for (uint t = 0; t < n_tok; ++t) {
        const ulong o = ulong(t) * d.channels + c;
        const float cur = d.x[o];
        win[L - 1] = cur;
        float acc = 0.0f;
        for (uint i = 0; i < L; ++i) acc += win[i] * w[i];
        if (d.taps) {
            device const float* tp = d.taps + ulong(t) * taps_stride + (c / d.head_dim) * L;
            for (uint lag = 0; lag < L; ++lag) acc += win[L - 1 - lag] * tp[lag];
        }
        const float v = (cur + acc) * d.out_scale;
        d.out[o] = d.residual ? d.residual[o] + v : v;
        for (uint i = 0; i + 1 < L; ++i) win[i] = win[i + 1];
    }
    for (uint i = 0; i + 1 < L; ++i) st[i] = win[i];
}

constant constexpr uint MIX_MAX_STATES = 8;

struct MixArgs {
    device const float* pre[MIX_MAX_STATES - 1];
    device const float* raw;
    device const float* query;
    device float* out[4];
    uint n_pre;
    uint n;
    float eps;
    float score_scale;
};

kernel void k_state_mix(constant MixArgs& a [[buffer(0)]],
                        uint2 qt [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint2 nt2 [[threads_per_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint NV = MIX_MAX_STATES + 1;
    threadgroup float red[32][NV];
    threadgroup float tot[NV];
    const uint q = qt.x;
    const uint nt = nt2.x;
    const ulong off = ulong(qt.y) * a.n;
    device const float* query = a.query + ulong(q) * a.n;
    device const float* raw = a.raw + off;
    const uint np = a.n_pre;
    float part[NV] = {0.0f};
    for (uint i = tid; i < a.n; i += nt) {
        const float r = raw[i];
        const float qv = query[i];
        part[MIX_MAX_STATES] += r * r;
        part[np] += r * qv;
        #pragma unroll
        for (uint b = 0; b < MIX_MAX_STATES - 1; ++b) {
            if (b < np) part[b] += a.pre[b][off + i] * qv;
        }
    }
    #pragma unroll
    for (uint b = 0; b < NV; ++b) {
        const float v = simd_sum(part[b]);
        if (lane == 0) red[sg][b] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NV) {
        float v = 0.0f;
        for (uint k = 0; k < (nt + 31) / 32; ++k) v += red[k][tid];
        tot[tid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float raw_scale = rsqrt(tot[MIX_MAX_STATES] / float(a.n) + a.eps);
    float sc[MIX_MAX_STATES];
    float m = -INFINITY;
    for (uint b = 0; b <= np; ++b) {
        sc[b] = tot[b] * a.score_scale * (b == np ? raw_scale : 1.0f);
        m = max(m, sc[b]);
    }
    float l = 0.0f;
    for (uint b = 0; b <= np; ++b) {
        sc[b] = exp(sc[b] - m);
        l += sc[b];
    }
    const float inv_l = 1.0f / l;
    const float raw_w = sc[np] * raw_scale * inv_l;
    for (uint b = 0; b < np; ++b) sc[b] *= inv_l;
    device float* out = a.out[q] + off;
    for (uint i = tid; i < a.n; i += nt) {
        float v = raw_w * raw[i];
        #pragma unroll
        for (uint b = 0; b < MIX_MAX_STATES - 1; ++b) {
            if (b < np) v += sc[b] * a.pre[b][off + i];
        }
        out[i] = v;
    }
}

enum GatingMode : uint {
    GATE_SOFTMAX = 0,
    GATE_SIGMOID = 1,
};

struct RouterArgs {
    device const float* logits;
    device const float* sel_bias;
    device int* ids;
    device float* weights;
    uint n_expert;
    uint k;
    uint mode;
    uint normalize;
    float scale;
    float norm_eps;
};

kernel void k_router(constant RouterArgs& a [[buffer(0)]],
                     uint tok [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint nt [[threads_per_threadgroup]]) {
    device const float* logits = a.logits + ulong(tok) * a.n_expert;
    device int* ids = a.ids + ulong(tok) * a.k;
    device float* weights = a.weights + ulong(tok) * a.k;
    threadgroup float sel[1024];
    threadgroup float prob[1024];
    threadgroup float red_v[32];
    threadgroup uint red_i[32];
    threadgroup float chosen[64];
    threadgroup float scratch[32];

    const bool live = tid < a.n_expert;
    const float logit = live ? logits[tid] : -INFINITY;
    float p;
    if (a.mode == GATE_SOFTMAX) {
        float mx = simd_max(logit);
        if (tid % 32 == 0) red_v[tid / 32] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mx = red_v[0];
        for (uint i = 1; i < nt / 32; ++i) mx = max(mx, red_v[i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float e = live ? exp(logit - mx) : 0.0f;
        p = e / tg_sum(e, scratch, tid, nt);
    } else {
        p = live ? 1.0f / (1.0f + exp(-logit)) : 0.0f;
    }
    prob[tid] = p;
    sel[tid] = live ? p + (a.sel_bias ? a.sel_bias[tid] : 0.0f) : -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0; k < a.k; ++k) {
        float v = sel[tid];
        uint idx = tid;
        for (uint off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(v, off);
            const uint oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (tid % 32 == 0) {
            red_v[tid / 32] = v;
            red_i[tid / 32] = idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            for (uint s = 1; s < nt / 32; ++s) {
                if (red_v[s] > v || (red_v[s] == v && red_i[s] < idx)) {
                    v = red_v[s];
                    idx = red_i[s];
                }
            }
            ids[k] = int(idx);
            chosen[k] = prob[idx];
            sel[idx] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float sum = 0.0f;
        for (uint k = 0; k < a.k; ++k) sum += chosen[k];
        const float div = a.normalize ? sum + a.norm_eps : 1.0f;
        for (uint k = 0; k < a.k; ++k) weights[k] = chosen[k] / div * a.scale;
    }
}


struct GluArgs {
    device const float* gate;
    device const float* up;
    device float* out;
    uint n;
    uint in_stride;
    uint op;
    float alpha;
    float beta;
};

kernel void k_glu(constant GluArgs& a [[buffer(0)]],
                  uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x;
    if (i >= a.n) return;
    const ulong in = ulong(gid.y) * a.in_stride + i;
    a.out[ulong(gid.y) * a.n + i] = glu_apply(a.op, a.gate[in], a.up[in], a.alpha, a.beta);
}

struct WeightedSumArgs {
    device const float* y;
    device const float* weights;
    device float* out;
    uint n;
    uint n_mats;
    device const float* residual;
    float scale;
    uint _pad;
};

kernel void k_weighted_sum(constant WeightedSumArgs& a [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x;
    if (i >= a.n) return;
    const ulong tok = gid.y;
    device const float* y = a.y + tok * a.n_mats * a.n;
    device const float* w = a.weights + tok * a.n_mats;
    float acc = 0.0f;
    for (uint e = 0; e < a.n_mats; ++e) acc += w[e] * y[ulong(e) * a.n + i];
    if (a.scale != 0.0f) acc *= a.scale;
    const ulong o = tok * a.n + i;
    a.out[o] = a.residual ? a.residual[o] + acc : acc;
}

struct MoeGroupArgs {
    device const int* ids;
    device uint* offsets;
    device uint* row_map;
    uint n_slots;
    uint n_expert;
};

constant constexpr uint MOE_MAX_EXPERTS = 1024;

kernel void k_moe_group(constant MoeGroupArgs& a [[buffer(0)]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]]) {
    threadgroup atomic_uint cursor[MOE_MAX_EXPERTS];
    for (uint e = tid; e < a.n_expert; e += nt) atomic_store_explicit(&cursor[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < a.n_slots; s += nt) atomic_fetch_add_explicit(&cursor[a.ids[s]], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint acc = 0;
        for (uint e = 0; e < a.n_expert; ++e) {
            const uint c = atomic_load_explicit(&cursor[e], memory_order_relaxed);
            a.offsets[e] = acc;
            atomic_store_explicit(&cursor[e], acc, memory_order_relaxed);
            acc += c;
        }
        a.offsets[a.n_expert] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < a.n_slots; s += nt) {
        a.row_map[atomic_fetch_add_explicit(&cursor[a.ids[s]], 1, memory_order_relaxed)] = s;
    }
}

struct GatedUpdateDesc {
    device const float* cur;
    device const float* msg;
    device const float* gain;
    device const float* forget;
    device float* out;
};

struct GatedUpdateArgs {
    uint n;
    uint _pad[3];
    GatedUpdateDesc d[4];
};

kernel void k_gated_update(constant GatedUpdateArgs& a [[buffer(0)]],
                           uint3 gid [[thread_position_in_grid]]) {
    const uint i = gid.x;
    if (i >= a.n) return;
    constant GatedUpdateDesc& d = a.d[gid.y];
    const ulong o = ulong(gid.z) * a.n + i;
    const float c = d.cur[o];
    d.out[o] = c - precise::tanh(d.forget[o]) * c + precise::tanh(d.gain[o]) * d.msg[o];
}

struct ArgmaxArgs {
    device const float* x;
    device int* out;
    uint n;
};

kernel void k_argmax(constant ArgmaxArgs& a [[buffer(0)]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint nt [[threads_per_threadgroup]]) {
    threadgroup float bv[32];
    threadgroup uint bi[32];
    float v = -INFINITY;
    uint idx = 0;
    for (uint i = tid; i < a.n; i += nt) {
        if (a.x[i] > v) {
            v = a.x[i];
            idx = i;
        }
    }
    for (uint off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(v, off);
        const uint oi = simd_shuffle_down(idx, off);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
    if (tid % 32 == 0) {
        bv[tid / 32] = v;
        bi[tid / 32] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint s = 1; s < nt / 32; ++s) {
            if (bv[s] > v || (bv[s] == v && bi[s] < idx)) {
                v = bv[s];
                idx = bi[s];
            }
        }
        a.out[0] = int(idx);
    }
}

struct CopyArgs {
    device const float* x;
    device float* y;
    uint n;
};

kernel void k_copy(constant CopyArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < a.n) a.y[i] = a.x[i];
}
