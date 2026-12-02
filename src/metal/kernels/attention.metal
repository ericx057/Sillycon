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

struct AttnArgs {
    device const float* q;
    device const half* k_cache;
    device const half* v_cache;
    device float* partial;
    device const float* rel_table;
    device const float* rel_coef;
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint pos;
    uint start;
    uint ring;
    uint n_split;
    uint n_rel;
    uint rel_extent;
    float scale;
    device const half* k_scale;
    device const half* v_scale;
    uint kv_quant;
    uint window;
    uint n_tok;
    uint out_half;
    device const float* sink;
    device const float* gate;
    device float* out;
};

constant constexpr uint ATTN_SG = 4;
constant constexpr uint ATTN_MAX_D4 = 4;
constant constexpr float ATTN_LOG2E = 1.4426950408889634f;
constant constexpr float ATTN_LN2 = 0.6931471805599453f;

kernel void k_attn_decode(constant AttnArgs& a [[buffer(0)]],
                          uint3 tgp [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_m[ATTN_SG];
    threadgroup float sm_l[ATTN_SG];
    threadgroup float sm_c[ATTN_SG];
    threadgroup float sm_mt;
    threadgroup float sm_lt;
    threadgroup float4 sm_o[ATTN_SG][32 * ATTN_MAX_D4];

    const uint h = tgp.x;
    const uint split = tgp.y;
    const uint kvh = h / (a.n_head / a.n_head_kv);
    const uint d4 = a.head_dim >> 2;
    const uint d4_iters = (d4 + 31u) >> 5;
    const uint kv_stride = a.n_head_kv * a.head_dim;

    float4 q[ATTN_MAX_D4];
    const uint z = tgp.z;
    const uint pos = a.pos + z;
    const uint start = a.window && pos + 1 > a.window ? pos + 1 - a.window : a.start;
    device const float4* qp = (device const float4*)(a.q + (ulong(z) * a.n_head + h) * a.head_dim);
    for (uint i = 0; i < d4_iters; ++i) {
        const uint idx = lane + (i << 5);
        q[i] = idx < d4 ? qp[idx] : float4(0.0f);
    }
    device const float* coef = a.rel_coef ? a.rel_coef + (ulong(z) * a.n_head + h) * a.n_rel : nullptr;
    const float scale2 = a.scale * ATTN_LOG2E;

    const uint n_pos = pos - start + 1;
    const uint per = (n_pos + a.n_split - 1) / a.n_split;
    const uint p_begin = start + split * per;
    const uint p_end = min(pos + 1, p_begin + per);

    float m = -INFINITY, l = 0.0f;
    float4 o[ATTN_MAX_D4];
    for (uint i = 0; i < d4_iters; ++i) o[i] = float4(0.0f);

    if (a.kv_quant == 0) {
        for (uint p = p_begin + sg; p < p_end; p += ATTN_SG) {
            const ulong slot = ulong(a.ring ? p % a.ring : p);
            const ulong base = slot * kv_stride + kvh * a.head_dim;
            device const half4* kp = (device const half4*)(a.k_cache + base);
            float s = 0.0f;
            for (uint i = 0; i < d4_iters; ++i) {
                const uint idx = lane + (i << 5);
                if (idx < d4) s += dot(q[i], float4(kp[idx]));
            }
            s = simd_sum(s) * scale2;
            const uint dist = pos - p;
            if (coef && dist < a.rel_extent) {
                device const float* rt = a.rel_table + dist * a.n_rel;
                float b = 0.0f;
                for (uint i = 0; i < a.n_rel; ++i) b += rt[i] * coef[i];
                s += b * ATTN_LOG2E;
            }
            const float m_new = max(m, s);
            const float corr = exp2(m - m_new);
            const float pe = exp2(s - m_new);
            device const half4* vp = (device const half4*)(a.v_cache + base);
            for (uint i = 0; i < d4_iters; ++i) {
                const uint idx = lane + (i << 5);
                if (idx < d4) o[i] = fma(float4(vp[idx]), pe, o[i] * corr);
            }
            l = fma(l, corr, pe);
            m = m_new;
        }
    } else {
        for (uint p = p_begin + sg; p < p_end; p += ATTN_SG) {
            const ulong slot = ulong(a.ring ? p % a.ring : p);
            const ulong row = slot * a.n_head_kv + kvh;
            device const ushort* kq = (device const ushort*)((device const uchar*)a.k_cache + row * (a.head_dim >> 1));
            float s = 0.0f;
            for (uint i = 0; i < d4_iters; ++i) {
                const uint idx = lane + (i << 5);
                if (idx < d4) s += dot(q[i], tq4_decode4(kq[idx]));
            }
            s = simd_sum(s) * scale2 * float(a.k_scale[row]);
            const uint dist = pos - p;
            if (coef && dist < a.rel_extent) {
                device const float* rt = a.rel_table + dist * a.n_rel;
                float b = 0.0f;
                for (uint i = 0; i < a.n_rel; ++i) b += rt[i] * coef[i];
                s += b * ATTN_LOG2E;
            }
            const float m_new = max(m, s);
            const float corr = exp2(m - m_new);
            const float pe = exp2(s - m_new);
            device const ushort* vq = (device const ushort*)((device const uchar*)a.v_cache + row * (a.head_dim >> 1));
            const float pv = pe * float(a.v_scale[row]);
            for (uint i = 0; i < d4_iters; ++i) {
                const uint idx = lane + (i << 5);
                if (idx < d4) o[i] = fma(tq4_decode4(vq[idx]), pv, o[i] * corr);
            }
            l = fma(l, corr, pe);
            m = m_new;
        }
    }

    if (lane == 0) {
        sm_m[sg] = m;
        sm_l[sg] = l;
    }
    for (uint i = 0; i < d4_iters; ++i) {
        const uint idx = lane + (i << 5);
        if (idx < d4) sm_o[sg][idx] = o[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = sg * 32 + lane;
    if (sg == 0) {
        const float mv = lane < ATTN_SG ? sm_m[lane] : -INFINITY;
        const float mt = simd_max(mv);
        const float c = (lane < ATTN_SG && mv != -INFINITY) ? exp2(mv - mt) : 0.0f;
        if (lane < ATTN_SG) sm_c[lane] = c;
        const float lt = simd_sum(lane < ATTN_SG ? sm_l[lane] * c : 0.0f);
        if (lane == 0) {
            sm_mt = mt;
            sm_lt = lt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float c0 = sm_c[0], c1 = sm_c[1], c2 = sm_c[2], c3 = sm_c[3];
    if (a.out && a.n_split == 1 && a.kv_quant == 0) {
        const ulong row_idx = ulong(z) * a.n_head + h;
        float mt = sm_mt;
        float lt = sm_lt;
        float sc = 1.0f;
        if (a.sink) {
            const float sk = a.sink[a.n_head ? row_idx % a.n_head : row_idx] * ATTN_LOG2E;
            const float mf = max(mt, sk);
            sc = mt == -INFINITY ? 0.0f : exp2(mt - mf);
            lt = lt * sc + exp2(sk - mf);
        }
        const float inv = lt > 0.0f ? sc / lt : 0.0f;
        device float4* dst = (device float4*)(a.out + row_idx * a.head_dim);
        device const float4* gp = a.gate ? (device const float4*)(a.gate + row_idx * a.head_dim) : nullptr;
        for (uint idx = tid; idx < d4; idx += ATTN_SG * 32) {
            float4 ot = (sm_o[0][idx] * c0 + sm_o[1][idx] * c1) + (sm_o[2][idx] * c2 + sm_o[3][idx] * c3);
            ot *= inv;
            dst[idx] = gp ? ot / (1.0f + exp(-gp[idx])) : ot;
        }
        return;
    }

    const uint stride = a.head_dim + 4;
    device float* out = a.partial + ((ulong(z) * a.n_head + h) * a.n_split + split) * stride;
    device float4* out4 = (device float4*)out;
    for (uint idx = tid; idx < d4; idx += ATTN_SG * 32) {
        out4[idx] = (sm_o[0][idx] * c0 + sm_o[1][idx] * c1) + (sm_o[2][idx] * c2 + sm_o[3][idx] * c3);
    }
    if (tid == 0) {
        out[a.head_dim] = sm_mt == -INFINITY ? -INFINITY : sm_mt * ATTN_LN2;
        out[a.head_dim + 1] = sm_lt;
    }
}

constant constexpr uint GQA_MAX = 4;
constant constexpr uint GQA_MAX_STREAMS = 8;

kernel void k_attn_decode_gqa(constant AttnArgs& a [[buffer(0)]],
                              uint3 tgp [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_m[GQA_MAX][GQA_MAX_STREAMS];
    threadgroup float sm_l[GQA_MAX][GQA_MAX_STREAMS];
    threadgroup float sm_c[GQA_MAX][GQA_MAX_STREAMS];
    threadgroup float sm_mt[GQA_MAX];
    threadgroup float sm_lt[GQA_MAX];
    threadgroup float4 sm_o[GQA_MAX][128];

    const uint kvh = tgp.x;
    const uint split = tgp.y;
    const uint z = tgp.z;
    const uint gqa = a.n_head / a.n_head_kv;
    const uint h0 = kvh * gqa;
    const uint d4 = a.head_dim >> 2;
    const uint kv_stride = a.n_head_kv * a.head_dim;
    const bool half_warp = d4 <= 16u;
    const uint n_streams = half_warp ? 8u : 4u;
    const uint stream_stride = half_warp ? 16u : 32u;
    const uint stream_id = half_warp ? (sg * 2u + (lane >> 4)) : sg;
    const uint d_lane = half_warp ? (lane & 15u) : lane;
    const bool lane_ok = d_lane < d4;

    const uint pos = a.pos + z;
    const uint start = a.window && pos + 1 > a.window ? pos + 1 - a.window : a.start;
    const float scale2 = a.scale * ATTN_LOG2E;

    float4 q[GQA_MAX];
    float4 o[GQA_MAX];
    float m[GQA_MAX];
    float l[GQA_MAX];
    for (uint g = 0; g < gqa; ++g) {
        device const float4* qp = (device const float4*)(a.q + (ulong(z) * a.n_head + h0 + g) * a.head_dim);
        q[g] = lane_ok ? qp[d_lane] : float4(0.0f);
        o[g] = float4(0.0f);
        m[g] = -INFINITY;
        l[g] = 0.0f;
    }

    const uint n_pos = pos - start + 1;
    const uint per = (n_pos + a.n_split - 1) / a.n_split;
    const uint p_begin = start + split * per;
    const uint p_end = min(pos + 1, p_begin + per);

    if (a.kv_quant == 0) {
        for (uint p = p_begin + stream_id; p < p_end; p += n_streams) {
            const ulong slot = ulong(a.ring ? p % a.ring : p);
            const ulong base = slot * kv_stride + kvh * a.head_dim;
            device const half4* kp = (device const half4*)(a.k_cache + base);
            device const half4* vp = (device const half4*)(a.v_cache + base);
            const float4 kv = lane_ok ? float4(kp[d_lane]) : float4(0.0f);
            const float4 vv = lane_ok ? float4(vp[d_lane]) : float4(0.0f);
            const uint dist = pos - p;
            const bool has_rel = a.rel_coef && dist < a.rel_extent;
            device const float* rt = has_rel ? (a.rel_table + dist * a.n_rel) : nullptr;
            for (uint g = 0; g < gqa; ++g) {
                float s = dot(q[g], kv);
                if (half_warp) {
                    s += simd_shuffle_xor(s, 8);
                    s += simd_shuffle_xor(s, 4);
                    s += simd_shuffle_xor(s, 2);
                    s += simd_shuffle_xor(s, 1);
                } else {
                    s = simd_sum(s);
                }
                s *= scale2;
                if (has_rel) {
                    device const float* coef_g = a.rel_coef + (ulong(z) * a.n_head + h0 + g) * a.n_rel;
                    float b = 0.0f;
                    for (uint i = 0; i < a.n_rel; ++i) b += rt[i] * coef_g[i];
                    s += b * ATTN_LOG2E;
                }
                const float m_new = max(m[g], s);
                const float corr = exp2(m[g] - m_new);
                const float pe = exp2(s - m_new);
                o[g] = fma(vv, pe, o[g] * corr);
                l[g] = fma(l[g], corr, pe);
                m[g] = m_new;
            }
        }
    } else {
        for (uint p = p_begin + stream_id; p < p_end; p += n_streams) {
            const ulong slot = ulong(a.ring ? p % a.ring : p);
            const ulong row = slot * a.n_head_kv + kvh;
            device const ushort* kq = (device const ushort*)((device const uchar*)a.k_cache + row * (a.head_dim >> 1));
            device const ushort* vq = (device const ushort*)((device const uchar*)a.v_cache + row * (a.head_dim >> 1));
            const float4 kv = lane_ok ? tq4_decode4(kq[d_lane]) : float4(0.0f);
            const float4 vv = lane_ok ? tq4_decode4(vq[d_lane]) : float4(0.0f);
            const float k_sc = scale2 * float(a.k_scale[row]);
            const float v_sc = float(a.v_scale[row]);
            const uint dist = pos - p;
            const bool has_rel = a.rel_coef && dist < a.rel_extent;
            device const float* rt = has_rel ? (a.rel_table + dist * a.n_rel) : nullptr;
            for (uint g = 0; g < gqa; ++g) {
                float s = dot(q[g], kv);
                if (half_warp) {
                    s += simd_shuffle_xor(s, 8);
                    s += simd_shuffle_xor(s, 4);
                    s += simd_shuffle_xor(s, 2);
                    s += simd_shuffle_xor(s, 1);
                } else {
                    s = simd_sum(s);
                }
                s *= k_sc;
                if (has_rel) {
                    device const float* coef_g = a.rel_coef + (ulong(z) * a.n_head + h0 + g) * a.n_rel;
                    float b = 0.0f;
                    for (uint i = 0; i < a.n_rel; ++i) b += rt[i] * coef_g[i];
                    s += b * ATTN_LOG2E;
                }
                const float m_new = max(m[g], s);
                const float corr = exp2(m[g] - m_new);
                const float pe = exp2(s - m_new);
                o[g] = fma(vv, pe * v_sc, o[g] * corr);
                l[g] = fma(l[g], corr, pe);
                m[g] = m_new;
            }
        }
    }

    for (uint g = 0; g < gqa; ++g) {
        if (d_lane == 0) {
            sm_m[g][stream_id] = m[g];
            sm_l[g][stream_id] = l[g];
        }
        if (lane_ok) sm_o[g][stream_id * stream_stride + d_lane] = o[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < gqa) {
        const float mv = lane < n_streams ? sm_m[sg][lane] : -INFINITY;
        const float mt = simd_max(mv);
        const float c = (lane < n_streams && mv != -INFINITY) ? exp2(mv - mt) : 0.0f;
        if (lane < n_streams) sm_c[sg][lane] = c;
        const float lt = simd_sum(lane < n_streams ? sm_l[sg][lane] * c : 0.0f);
        if (lane == 0) {
            sm_mt[sg] = mt;
            sm_lt[sg] = lt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = sg * 32 + lane;
    const uint total_d = gqa * d4;
    if (a.out && a.n_split == 1 && a.kv_quant == 0) {
        for (uint idx = tid; idx < total_d; idx += ATTN_SG * 32) {
            const uint g = idx / d4;
            const uint d = idx - g * d4;
            float4 ot = float4(0.0f);
            for (uint s = 0; s < n_streams; ++s) ot = fma(sm_o[g][s * stream_stride + d], sm_c[g][s], ot);
            const float inv = sm_lt[g] > 0.0f ? (1.0f / sm_lt[g]) : 0.0f;
            const ulong row_idx = ulong(z) * a.n_head + h0 + g;
            device float4* dst = (device float4*)(a.out + row_idx * a.head_dim);
            dst[d] = ot * inv;
        }
        return;
    }

    const uint stride = a.head_dim + 4;
    for (uint idx = tid; idx < total_d; idx += ATTN_SG * 32) {
        const uint g = idx / d4;
        const uint d = idx - g * d4;
        float4 ot = float4(0.0f);
        for (uint s = 0; s < n_streams; ++s) ot = fma(sm_o[g][s * stream_stride + d], sm_c[g][s], ot);
        device float4* dst = (device float4*)(a.partial + ((ulong(z) * a.n_head + h0 + g) * a.n_split + split) * stride);
        dst[d] = ot;
    }
    if (tid < gqa) {
        device float* out = a.partial + ((ulong(z) * a.n_head + h0 + tid) * a.n_split + split) * stride;
        out[a.head_dim] = sm_mt[tid] == -INFINITY ? -INFINITY : sm_mt[tid] * ATTN_LN2;
        out[a.head_dim + 1] = sm_lt[tid];
    }
}

constant uint FC_HEAD_DIM [[function_constant(2)]];
constant constexpr uint FA_BQ = 64;
constant constexpr uint FA_BK = 64;
constant constexpr uint FA_MAX_D = 128;
constant constexpr uint FA_SG = FA_BQ / 8;
constant constexpr uint FA_THREADS = FA_SG * 32;
constant constexpr uint FA_MAX_KT = FA_MAX_D / 8;

inline float fa_rel_ptr(constant AttnArgs& a, uint dist, device const float* cf) {
    if (dist >= a.rel_extent) return 0.0f;
    device const float* rt = a.rel_table + ulong(dist) * a.n_rel;
    float b = 0.0f;
    for (uint i = 0; i < a.n_rel; ++i) b += rt[i] * cf[i];
    return b;
}

inline uint fa_lo(constant AttnArgs& a, uint pos) {
    return a.window && pos + 1 > a.window ? pos + 1 - a.window : a.start;
}

kernel void k_attn_prefill(constant AttnArgs& a [[buffer(0)]],
                           threadgroup float* tg_mem [[threadgroup(0)]],
                           uint2 tgp [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint hd = FC_HEAD_DIM;
    const uint hd4 = hd >> 2;
    const uint n_kt = hd >> 3;

    threadgroup half* sk = (threadgroup half*)tg_mem;
    threadgroup half* sv = sk + FA_BK * hd;

    const uint h = tgp.y, q0 = ((a.n_tok + FA_BQ - 1) / FA_BQ - 1 - tgp.x) * FA_BQ;
    const uint kvh = h / (a.n_head / a.n_head_kv);
    const uint nq = min(FA_BQ, a.n_tok - q0);
    const uint hi = a.pos + q0 + nq - 1;
    const uint lo = fa_lo(a, a.pos + q0);
    const float qscale = a.scale * ATTN_LOG2E;
    const bool rel = a.rel_coef != 0;

    for (uint e = tid; e < FA_BQ * hd4; e += FA_THREADS) {
        const uint r = e / hd4;
        const uint c4 = e - r * hd4;
        half4 v = half4(0.0h);
        if (r < nq) {
            device const float4* qp = (device const float4*)(a.q + (ulong(q0 + r) * a.n_head + h) * hd);
            v = half4(qp[c4] * qscale);
        }
        ((threadgroup half4*)sk)[e] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 mq[FA_MAX_KT];
    #pragma unroll
    for (uint k = 0; k < FA_MAX_KT; ++k) {
        if (k >= n_kt) break;
        simdgroup_load(mq[k], sk + (sg * 8) * hd + k * 8, hd);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qid = lane >> 2;
    const uint fm = (qid & 4) + ((lane >> 1) & 3);
    const uint fn = (qid & 2) * 2 + (lane & 1) * 2;
    const uint row = sg * 8 + fm;
    const uint qpos = a.pos + q0 + row;
    const uint qlo = fa_lo(a, qpos);
    const bool row_ok = row < nq;
    device const float* rel_cf = rel ? a.rel_coef + (ulong(q0 + row) * a.n_head + h) * a.n_rel : nullptr;

    simdgroup_float8x8 o[FA_MAX_KT];
    #pragma unroll
    for (uint k = 0; k < FA_MAX_KT; ++k) {
        if (k >= n_kt) break;
        o[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m = -INFINITY, l = 0.0f;

    for (uint kb = lo; kb <= hi; kb += FA_BK) {
        for (uint e = tid; e < FA_BK * hd4; e += FA_THREADS) {
            const uint r = e / hd4;
            const uint c4 = e - r * hd4;
            const uint p = kb + r;
            half4 kv = half4(0.0h), vv = half4(0.0h);
            if (p <= hi) {
                const ulong slot = a.ring ? (p % a.ring) : p;
                const ulong base = (slot * a.n_head_kv + kvh) * hd;
                kv = ((device const half4*)(a.k_cache + base))[c4];
                vv = ((device const half4*)(a.v_cache + base))[c4];
            }
            ((threadgroup half4*)sk)[e] = kv;
            ((threadgroup half4*)sv)[e] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc[FA_BK / 8];
        #pragma unroll
        for (uint kt = 0; kt < FA_BK / 8; ++kt) s_acc[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint k = 0; k < FA_MAX_KT; ++k) {
            if (k >= n_kt) break;
            #pragma unroll
            for (uint kt = 0; kt < FA_BK / 8; ++kt) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, sk + (kt * 8) * hd + k * 8, hd, 0, true);
                simdgroup_multiply_accumulate(s_acc[kt], mq[k], mk, s_acc[kt]);
            }
        }

        float sv8[FA_BK / 4];
        float mx = -INFINITY;
        const bool full = row_ok && kb + FA_BK - 1 <= qpos && kb >= qlo && !rel;
        #pragma unroll
        for (uint kt = 0; kt < FA_BK / 8; ++kt) {
            const float2 e = *(thread float2*)&s_acc[kt].thread_elements();
            #pragma unroll
            for (uint c = 0; c < 2; ++c) {
                float sc = e[c];
                if (!full) {
                    const uint p = kb + kt * 8 + fn + c;
                    const bool ok = row_ok && p <= qpos && p >= qlo;
                    sc = ok ? sc : -INFINITY;
                    if (rel && ok) sc += fa_rel_ptr(a, qpos - p, rel_cf) * ATTN_LOG2E;
                }
                sv8[kt * 2 + c] = sc;
                mx = max(mx, sc);
            }
        }
        mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
        const float m_new = max(m, mx);
        const bool empty = m_new == -INFINITY;
        const float corr = empty ? 1.0f : exp2(m - m_new);
        float sum = 0.0f;
        simdgroup_half8x8 mp[FA_BK / 8];
        #pragma unroll
        for (uint kt = 0; kt < FA_BK / 8; ++kt) {
            const float e0 = empty ? 0.0f : exp2(sv8[kt * 2] - m_new);
            const float e1 = empty ? 0.0f : exp2(sv8[kt * 2 + 1] - m_new);
            sum += e0 + e1;
            *(thread half2*)&mp[kt].thread_elements() = half2(e0, e1);
        }
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
        l = fma(l, corr, sum);
        m = m_new;
        #pragma unroll
        for (uint k = 0; k < FA_MAX_KT; ++k) {
            if (k >= n_kt) break;
            *(thread float2*)&o[k].thread_elements() *= corr;
        }
        #pragma unroll
        for (uint kk = 0; kk < FA_BK / 8; ++kk) {
            #pragma unroll
            for (uint k = 0; k < FA_MAX_KT; ++k) {
                if (k >= n_kt) break;
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sv + (kk * 8) * hd + k * 8, hd);
                simdgroup_multiply_accumulate(o[k], mp[kk], mv, o[k]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!row_ok) return;
    const ulong row_idx = ulong(q0 + row) * a.n_head + h;
    if (a.out) {
        float li = l, sc = 1.0f;
        if (a.sink) {
            const float sk_v = a.sink[row_idx] * ATTN_LOG2E;
            const float mf = max(m, sk_v);
            sc = m == -INFINITY ? 0.0f : exp2(m - mf);
            li = li * sc + exp2(sk_v - mf);
        }
        const float inv = li > 0.0f ? (sc / li) : 0.0f;
        device float* dst = a.out + row_idx * hd;
        device const float* gp = a.gate ? a.gate + row_idx * hd : nullptr;
        #pragma unroll
        for (uint k = 0; k < FA_MAX_KT; ++k) {
            if (k >= n_kt) break;
            const uint c = k * 8 + fn;
            float2 v = *(thread float2*)&o[k].thread_elements() * inv;
            if (gp) v /= 1.0f + exp(-*(device const float2*)(gp + c));
            if (a.out_half) {
                *(device half2*)((device half*)a.out + row_idx * hd + c) = half2(v);
            } else {
                *(device float2*)(dst + c) = v;
            }
        }
    } else {
        const uint stride = hd + 4;
        device float* dst = a.partial + row_idx * stride;
        #pragma unroll
        for (uint k = 0; k < FA_MAX_KT; ++k) {
            if (k >= n_kt) break;
            *(device float2*)(dst + k * 8 + fn) = *(thread float2*)&o[k].thread_elements();
        }
        if (fn == 0) {
            dst[hd] = m == -INFINITY ? -INFINITY : m * ATTN_LN2;
            dst[hd + 1] = l;
        }
    }
}

struct AttnReduceArgs {
    device const float* partial;
    device const float* sink;
    device const float* gate;
    device float* out;
    uint head_dim;
    uint n_split;
    uint kv_quant;
    uint n_head;
};

kernel void k_attn_reduce(constant AttnReduceArgs& a [[buffer(0)]],
                          uint h [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint nt [[threads_per_threadgroup]]) {
    const uint stride = a.head_dim + 4;
    device const float* base = a.partial + ulong(h) * a.n_split * stride;
    const float sink = a.sink ? a.sink[a.n_head ? h % a.n_head : h] : -INFINITY;
    float m = sink;
    for (uint s = 0; s < a.n_split; ++s) m = max(m, base[s * stride + a.head_dim]);
    float l = a.sink ? exp(sink - m) : 0.0f;
    for (uint s = 0; s < a.n_split; ++s) {
        const float ms = base[s * stride + a.head_dim];
        if (ms != -INFINITY) l += base[s * stride + a.head_dim + 1] * exp(ms - m);
    }
    threadgroup float rot[KV_MAX_HEAD_DIM];
    const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    for (uint d = tid; d < a.head_dim; d += nt) {
        float o = 0.0f;
        for (uint s = 0; s < a.n_split; ++s) {
            const float ms = base[s * stride + a.head_dim];
            if (ms != -INFINITY) o += base[s * stride + d] * exp(ms - m);
        }
        o *= inv_l;
        if (a.kv_quant) {
            rot[d] = o;
            continue;
        }
        const uint i = h * a.head_dim + d;
        a.out[i] = a.gate ? o / (1.0f + exp(-a.gate[i])) : o;
    }
    if (!a.kv_quant) return;
    tg_fwht(rot, a.head_dim, tid, nt);
    const float rn = rsqrt(float(a.head_dim));
    for (uint d = tid; d < a.head_dim; d += nt) {
        const uint i = h * a.head_dim + d;
        const float o = rot[d] * tq_sign(d) * rn;
        a.out[i] = a.gate ? o / (1.0f + exp(-a.gate[i])) : o;
    }
}
