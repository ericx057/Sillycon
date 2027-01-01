// Sillycon - Metal-native LLM inference engine for Apple Silicon.
// Copyright (C) 2026 Eric Xu
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as published
// by the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

struct NormDesc {
    device const float* x;
    device float* y;
    device const float* w;
    ulong y_half;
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
    const uint n4 = a.n >> 2;
    if ((a.n & 3u) == 0u) {
        device const float4* x4 = (device const float4*)x;
        device float4* y4 = (device float4*)y;
        device const float4* w4 = (device const float4*)d.w;
        float ss = 0.0f;
        for (uint i = tid; i < n4; i += nt) {
            const float4 v = x4[i];
            ss += dot(v, v);
        }
        const float scale = rsqrt(tg_sum(ss, scratch, tid, nt) / float(a.n) + a.eps);
        if (d.y_half) {
            device half4* yh = (device half4*)((device half*)d.y + ulong(tg.y) * (a.y_stride ? a.y_stride : a.n));
            for (uint i = tid; i < n4; i += nt) yh[i] = half4(x4[i] * scale * (w4 ? w4[i] : float4(1.0f)));
            return;
        }
        if (w4) {
            for (uint i = tid; i < n4; i += nt) y4[i] = x4[i] * scale * w4[i];
        } else {
            for (uint i = tid; i < n4; i += nt) y4[i] = x4[i] * scale;
        }
        return;
    }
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
    uint n_tok;
    uint tok_per_tg;
    uint _pad;
    HeadNormDesc d[6];
};

inline void head_norm_one(constant HeadNormDesc& d, uint head, uint tok, uint tid, uint nt,
                          threadgroup float* scratch, threadgroup float* rot) {
    const uint pos = d.pos + tok;
    const ulong slot = d.ring ? pos % d.ring : pos;
    device float* xt = d.x + ulong(tok) * d.x_tok;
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
    const float neg_log2_base_over_nrot =
        (d.rope_base > 0.0f && d.n_rot > 0u) ? (-log2(d.rope_base) * (2.0f / float(d.n_rot))) : 0.0f;
    float rot_ss = 0.0f;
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
            float theta;
            if (d.rope_base == 0.0f && d.rope_freqs) {
                theta = float(pos) * d.rope_freqs[p];
            } else {
                theta = float(pos) * precise::exp2(float(p) * neg_log2_base_over_nrot);
                if (d.rope_freqs) theta /= d.rope_freqs[p];
            }
            float c;
            const float sn = precise::sincos(theta, c);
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
            if (d.tq == KVQ_TQ4) rot_ss = fma(v0, v0, fma(v1, v1, rot_ss));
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
    // Parseval's Theorem: ||H_n(S * v)||_2^2 == n * ||v||_2^2, avoiding post-FWHT shared-memory scan
    const float pre_ss = tg_sum(rot_ss, scratch, tid, nt);
    const float s = sqrt(pre_ss) * rn;
    const float inv = pre_ss > 0.0f ? rsqrt(pre_ss) : 0.0f;
    device uchar* codes = (device uchar*)cache + ulong(head) * (d.head_dim / 2);
    for (uint p = tid; p < d.head_dim / 2; p += nt) {
        codes[p] = uchar(tq4_encode(rot[2 * p] * inv) | (tq4_encode(rot[2 * p + 1] * inv) << 4));
    }
    if (tid == 0) cache_scale[head] = half(s);
}

inline uint find_head_norm_desc(constant HeadNormArgs& a, uint tg) {
    uint lo = 0, hi = a.n_desc;
    while (lo + 1 < hi) {
        const uint mid = (lo + hi) >> 1;
        if (tg >= a.d[mid].head0) lo = mid;
        else hi = mid;
    }
    return lo;
}

kernel void k_head_norm(constant HeadNormArgs& a [[buffer(0)]],
                        uint2 tg2 [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint2 nt2 [[threads_per_threadgroup]]) {
    threadgroup float scratch[32];
    threadgroup float rot[KV_MAX_HEAD_DIM];
    const uint tg = tg2.x;
    const uint di = find_head_norm_desc(a, tg);
    constant HeadNormDesc& d = a.d[di];
    const uint per = max(a.tok_per_tg, 1u);
    const uint t0 = tg2.y * per;
    const uint t1 = a.tok_per_tg ? min(t0 + per, a.n_tok) : t0 + 1;
    for (uint t = t0; t < t1; ++t) {
        if (t != t0) threadgroup_barrier(mem_flags::mem_threadgroup);
        head_norm_one(d, tg - d.head0, t, tid, nt2.x, scratch, rot);
    }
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
    const uint taps_head_off = (c / d.head_dim) * L;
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
            device const float* tp = d.taps + ulong(t) * taps_stride + taps_head_off;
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
    const bool vec4 = (a.n & 3u) == 0u;
    float part[NV] = {0.0f};
    if (vec4) {
        const uint n4 = a.n >> 2;
        const ulong off4 = off >> 2;
        device const float4* raw4 = (device const float4*)raw;
        device const float4* q4 = (device const float4*)query;
        for (uint i = tid; i < n4; i += nt) {
            const float4 r = raw4[i];
            const float4 qv = q4[i];
            part[MIX_MAX_STATES] += dot(r, r);
            part[np] += dot(r, qv);
            #pragma unroll
            for (uint b = 0; b < MIX_MAX_STATES - 1; ++b) {
                if (b < np) part[b] += dot(((device const float4*)a.pre[b])[off4 + i], qv);
            }
        }
    } else {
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
    }
    #pragma unroll
    for (uint b = 0; b < NV; ++b) {
        const float v = simd_sum(part[b]);
        if (lane == 0) red[sg][b] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_sg = (nt + 31u) >> 5;
    for (uint b = sg; b < NV; b += n_sg) {
        float w = 0.0f;
        for (uint k = lane; k < n_sg; k += 32u) w += red[k][b];
        const float v = simd_sum(w);
        if (lane == 0u) tot[b] = v;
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
        sc[b] = exp2((sc[b] - m) * 1.4426950408889634f);
        l += sc[b];
    }
    const float inv_l = 1.0f / l;
    const float raw_w = sc[np] * raw_scale * inv_l;
    for (uint b = 0; b < np; ++b) sc[b] *= inv_l;
    device float* out = a.out[q] + off;
    if (vec4) {
        const uint n4 = a.n >> 2;
        const ulong off4 = off >> 2;
        device const float4* raw4 = (device const float4*)raw;
        device float4* out4 = (device float4*)out;
        for (uint i = tid; i < n4; i += nt) {
            float4 v = raw_w * raw4[i];
            #pragma unroll
            for (uint b = 0; b < MIX_MAX_STATES - 1; ++b) {
                if (b < np) v = fma(((device const float4*)a.pre[b])[off4 + i], sc[b], v);
            }
            out4[i] = v;
        }
    } else {
        for (uint i = tid; i < a.n; i += nt) {
            float v = raw_w * raw[i];
            #pragma unroll
            for (uint b = 0; b < MIX_MAX_STATES - 1; ++b) {
                if (b < np) v += sc[b] * a.pre[b][off + i];
            }
            out[i] = v;
        }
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

    if (nt <= 32) {
        const bool live = tid < a.n_expert;
        const float logit = live ? logits[tid] : -INFINITY;
        float p;
        if (a.mode == GATE_SOFTMAX) {
            const float mx = simd_max(logit);
            const float e = live ? exp2((logit - mx) * 1.4426950408889634f) : 0.0f;
            p = e / simd_sum(e);
        } else {
            p = live ? 1.0f / (1.0f + exp2(-logit * 1.4426950408889634f)) : 0.0f;
        }
        float my_sel = live ? p + (a.sel_bias ? a.sel_bias[tid] : 0.0f) : -INFINITY;
        // O(log^2 32) = 15-op in-register Bitonic Sort for full 32-lane warp when k >= 3.
        if (nt == 32u && a.k >= 3u && a.k <= 32u) {
            float bk = my_sel;
            float bp = p;
            uint bi = tid;
            #pragma unroll
            for (uint sz = 2u; sz <= 32u; sz <<= 1) {
                const bool block_asc = (tid & sz) != 0u;
                #pragma unroll
                for (uint j = sz >> 1; j > 0u; j >>= 1) {
                    const float ok = simd_shuffle_xor(bk, ushort(j));
                    const float op = simd_shuffle_xor(bp, ushort(j));
                    const uint oi = simd_shuffle_xor(bi, ushort(j));
                    const bool want_better = (block_asc == ((tid & j) != 0u));
                    const bool other_better = (ok > bk) || (ok == bk && oi < bi);
                    if (other_better == want_better) {
                        bk = ok;
                        bp = op;
                        bi = oi;
                    }
                }
            }
            const float sum = simd_sum(tid < a.k ? bp : 0.0f);
            const float div = a.normalize ? sum + a.norm_eps : 1.0f;
            if (tid < a.k) {
                ids[tid] = int(bi);
                weights[tid] = bp / div * a.scale;
            }
            return;
        }
        float my_chosen_p = 0.0f;
        uint my_chosen_id = 0u;
        for (uint k = 0; k < a.k; ++k) {
            float v = my_sel;
            uint idx = tid;
            for (uint off = 16; off > 0; off >>= 1) {
                const float ov = simd_shuffle_down(v, off);
                const uint oi = simd_shuffle_down(idx, off);
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            const uint win = simd_broadcast_first(idx);
            const float win_p = simd_shuffle(p, ushort(win));
            if (tid == win) my_sel = -INFINITY;
            if (tid == k) {
                my_chosen_id = win;
                my_chosen_p = win_p;
            }
        }
        const float sum = simd_sum(tid < a.k ? my_chosen_p : 0.0f);
        const float div = a.normalize ? sum + a.norm_eps : 1.0f;
        if (tid < a.k) {
            ids[tid] = int(my_chosen_id);
            weights[tid] = my_chosen_p / div * a.scale;
        }
        return;
    }

    threadgroup float red_v[32];
    threadgroup float red_p[32];
    threadgroup uint red_i[32];
    threadgroup float chosen[64];
    threadgroup float scratch[32];
    threadgroup uint win_idx;

    const uint n_sg = (nt + 31u) >> 5;
    const uint lane = tid & 31u;
    const bool live = tid < a.n_expert;
    const float logit = live ? logits[tid] : -INFINITY;
    float p;
    if (a.mode == GATE_SOFTMAX) {
        float mx = simd_max(logit);
        if (lane == 0u) red_v[tid >> 5] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float wmx = -INFINITY;
        for (uint i = lane; i < n_sg; i += 32u) wmx = max(wmx, red_v[i]);
        mx = simd_max(wmx);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float e = live ? exp2((logit - mx) * 1.4426950408889634f) : 0.0f;
        p = e / tg_sum(e, scratch, tid, nt);
    } else {
        p = live ? 1.0f / (1.0f + exp2(-logit * 1.4426950408889634f)) : 0.0f;
    }
    float my_sel = live ? p + (a.sel_bias ? a.sel_bias[tid] : 0.0f) : -INFINITY;

    for (uint k = 0; k < a.k; ++k) {
        float v = my_sel;
        float pv = p;
        uint idx = tid;
        for (uint off = 16; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(v, off);
            const float op = simd_shuffle_down(pv, off);
            const uint oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                pv = op;
                idx = oi;
            }
        }
        if (lane == 0u) {
            red_v[tid >> 5] = v;
            red_p[tid >> 5] = pv;
            red_i[tid >> 5] = idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            v = (tid < n_sg) ? red_v[tid] : -INFINITY;
            pv = (tid < n_sg) ? red_p[tid] : 0.0f;
            idx = (tid < n_sg) ? red_i[tid] : 0xFFFFFFFFu;
            for (uint off = 16u; off > 0u; off >>= 1) {
                const float ov = simd_shuffle_down(v, off);
                const float op = simd_shuffle_down(pv, off);
                const uint oi = simd_shuffle_down(idx, off);
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    pv = op;
                    idx = oi;
                }
            }
            if (tid == 0u) {
                ids[k] = int(idx);
                chosen[k] = pv;
                win_idx = idx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == win_idx) my_sel = -INFINITY;
    }
    if (tid < 32u) {
        float sum_part = 0.0f;
        for (uint k = tid; k < a.k; k += 32u) sum_part += chosen[k];
        const float sum = simd_sum(sum_part);
        const float div = a.normalize ? sum + a.norm_eps : 1.0f;
        for (uint k = tid; k < a.k; k += 32u) weights[k] = chosen[k] / div * a.scale;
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
    uint out_half;
    uint _pad;
};

kernel void k_glu(constant GluArgs& a [[buffer(0)]],
                  uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x;
    if ((a.n & 3u) == 0u && (a.in_stride & 3u) == 0u) {
        const uint n4 = a.n >> 2;
        if (i >= n4) return;
        const ulong in4 = ulong(gid.y) * (a.in_stride >> 2) + i;
        const float4 g = ((device const float4*)a.gate)[in4];
        const float4 u = ((device const float4*)a.up)[in4];
        float4 res;
        if (a.op == GLU_SWIGLU) {
            res = g / (1.0f + exp2(-g * 1.4426950408889634f)) * u;
        } else {
            res = float4(glu_apply(a.op, g.x, u.x, a.alpha, a.beta),
                         glu_apply(a.op, g.y, u.y, a.alpha, a.beta),
                         glu_apply(a.op, g.z, u.z, a.alpha, a.beta),
                         glu_apply(a.op, g.w, u.w, a.alpha, a.beta));
        }
        if (a.out_half) {
            ((device half4*)((device half*)a.out))[ulong(gid.y) * n4 + i] = half4(res);
        } else {
            ((device float4*)a.out)[ulong(gid.y) * n4 + i] = res;
        }
        return;
    }
    if (i >= a.n) return;
    const ulong in = ulong(gid.y) * a.in_stride + i;
    const float res = glu_apply(a.op, a.gate[in], a.up[in], a.alpha, a.beta);
    if (a.out_half) {
        ((device half*)a.out)[ulong(gid.y) * a.n + i] = half(res);
    } else {
        a.out[ulong(gid.y) * a.n + i] = res;
    }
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
    const ulong tok = gid.y;
    device const float* w = a.weights + tok * a.n_mats;
    if ((a.n & 3u) == 0u) {
        const uint n4 = a.n >> 2;
        if (i >= n4) return;
        device const float4* y4 = (device const float4*)(a.y + tok * a.n_mats * a.n);
        float4 acc = float4(0.0f);
        for (uint e = 0; e < a.n_mats; ++e) acc = fma(y4[ulong(e) * n4 + i], w[e], acc);
        if (a.scale != 0.0f) acc *= a.scale;
        const ulong o4 = tok * n4 + i;
        ((device float4*)a.out)[o4] = a.residual ? ((device const float4*)a.residual)[o4] + acc : acc;
        return;
    }
    if (i >= a.n) return;
    device const float* y = a.y + tok * a.n_mats * a.n;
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
    device uint* tiles;
    device uint* indirect;
    uint tile_bn;
    uint row_tiles0;
    uint row_tiles1;
    uint _pad;
};

constant constexpr uint MOE_MAX_EXPERTS = 1024;

kernel void k_moe_group(constant MoeGroupArgs& a [[buffer(0)]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint nt [[threads_per_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint cursor[MOE_MAX_EXPERTS];
    threadgroup uint sg_tot[32];
    threadgroup uint sg_off[32];
    threadgroup uint tsg_tot[32];
    threadgroup uint tsg_off[32];
    const uint n_sg = nt >> 5;
    for (uint e = tid; e < a.n_expert; e += nt) atomic_store_explicit(&cursor[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < a.n_slots; s += nt) atomic_fetch_add_explicit(&cursor[a.ids[s]], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base_off = 0;
    uint base_tile = 0;
    const uint bn = a.tile_bn ? a.tile_bn : 64u;
    for (uint blk = 0; blk < a.n_expert; blk += nt) {
        const uint e = blk + tid;
        const uint c = e < a.n_expert ? atomic_load_explicit(&cursor[e], memory_order_relaxed) : 0u;
        const uint tc = a.tiles && c > 0u ? (c + bn - 1u) / bn : 0u;
        const uint p = simd_prefix_exclusive_sum(c);
        const uint tp = simd_prefix_exclusive_sum(tc);
        if (lane == 31) {
            sg_tot[sg] = p + c;
            tsg_tot[sg] = tp + tc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const uint sv = lane < n_sg ? sg_tot[lane] : 0u;
            const uint tv = lane < n_sg ? tsg_tot[lane] : 0u;
            sg_off[lane] = simd_prefix_exclusive_sum(sv);
            tsg_off[lane] = simd_prefix_exclusive_sum(tv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (e < a.n_expert) {
            const uint off = base_off + sg_off[sg] + p;
            a.offsets[e] = off;
            atomic_store_explicit(&cursor[e], off, memory_order_relaxed);
            if (a.tiles && tc > 0u) {
                const uint toff = base_tile + tsg_off[sg] + tp;
                for (uint t = 0; t < tc; ++t) {
                    a.tiles[toff + t] = (e << 16) | (t * bn);
                }
            }
        }
        base_off += sg_off[n_sg - 1] + sg_tot[n_sg - 1];
        base_tile += tsg_off[n_sg - 1] + tsg_tot[n_sg - 1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        a.offsets[a.n_expert] = base_off;
        if (a.indirect) {
            a.indirect[0] = a.row_tiles0;
            a.indirect[1] = base_tile;
            a.indirect[2] = 1u;
            a.indirect[3] = a.row_tiles1;
            a.indirect[4] = base_tile;
            a.indirect[5] = 1u;
        }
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
    const uint n4 = a.n >> 2;
    device const float4* x4 = (device const float4*)a.x;
    for (uint i = tid; i < n4; i += nt) {
        const float4 f = x4[i];
        const uint b = i << 2;
        if (f.x > v) { v = f.x; idx = b; }
        if (f.y > v) { v = f.y; idx = b + 1; }
        if (f.z > v) { v = f.z; idx = b + 2; }
        if (f.w > v) { v = f.w; idx = b + 3; }
    }
    for (uint i = (n4 << 2) + tid; i < a.n; i += nt) {
        if (a.x[i] > v) { v = a.x[i]; idx = i; }
    }
    for (uint off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(v, off);
        const uint oi = simd_shuffle_down(idx, off);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
    if ((tid & 31u) == 0u) {
        bv[tid >> 5] = v;
        bi[tid >> 5] = idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const uint n_sg = (nt + 31u) >> 5;
        v = (tid < n_sg) ? bv[tid] : -INFINITY;
        idx = (tid < n_sg) ? bi[tid] : 0xFFFFFFFFu;
        for (uint off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_down(v, off);
            const uint oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (tid == 0u) a.out[0] = int(idx);
    }
}

struct CopyArgs {
    device const float* x;
    device float* y;
    uint n;
};

kernel void k_copy(constant CopyArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((a.n & 3u) == 0u) {
        if (i < (a.n >> 2)) ((device float4*)a.y)[i] = ((device const float4*)a.x)[i];
        return;
    }
    if (i < a.n) a.y[i] = a.x[i];
}
