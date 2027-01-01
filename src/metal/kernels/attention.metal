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
    const float scale2 = a.scale * ATTN_LOG2E;
    for (uint i = 0; i < d4_iters; ++i) {
        const uint idx = lane + (i << 5);
        q[i] = idx < d4 ? (qp[idx] * scale2) : float4(0.0f);
    }
    device const float* coef = a.rel_coef ? a.rel_coef + (ulong(z) * a.n_head + h) * a.n_rel : nullptr;
    const bool fast_rel = (coef != nullptr) && (a.n_rel <= 32u);
    const float rel_c = (fast_rel && lane < a.n_rel) ? (coef[lane] * ATTN_LOG2E) : 0.0f;

    const uint n_pos = pos - start + 1;
    const uint per = (n_pos + a.n_split - 1) / a.n_split;
    const uint p_begin = start + split * per;
    const uint p_end = min(pos + 1, p_begin + per);
    const uint step_mod = a.ring ? (ATTN_SG % a.ring) : ATTN_SG;
    uint slot = a.ring ? ((p_begin + sg) % a.ring) : (p_begin + sg);

    float m = -INFINITY, l = 0.0f;
    float4 o[ATTN_MAX_D4];
    for (uint i = 0; i < d4_iters; ++i) o[i] = float4(0.0f);

    if (a.kv_quant == 0) {
        for (uint p = p_begin + sg; p < p_end; p += ATTN_SG) {
            const ulong base = ulong(slot) * kv_stride + kvh * a.head_dim;
            device const half4* kp = (device const half4*)(a.k_cache + base);
            float s = 0.0f;
            for (uint i = 0; i < d4_iters; ++i) {
                const uint idx = lane + (i << 5);
                if (idx < d4) s += dot(q[i], float4(kp[idx]));
            }
            const uint dist = pos - p;
            if (fast_rel && dist < a.rel_extent && lane < a.n_rel) {
                s = fma(a.rel_table[ulong(dist) * a.n_rel + lane], rel_c, s);
            }
            s = simd_sum(s);
            if (coef && !fast_rel && dist < a.rel_extent) {
                device const float* rt = a.rel_table + ulong(dist) * a.n_rel;
                float b = 0.0f;
                for (uint i = lane; i < a.n_rel; i += 32u) b += rt[i] * coef[i];
                s += simd_sum(b) * ATTN_LOG2E;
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
            slot += step_mod;
            if (a.ring && slot >= a.ring) slot -= a.ring;
        }
    } else {
        for (uint p = p_begin + sg; p < p_end; p += ATTN_SG) {
            const ulong row = ulong(slot) * a.n_head_kv + kvh;
            device const ushort* kq = (device const ushort*)((device const uchar*)a.k_cache + row * (a.head_dim >> 1));
            float s = 0.0f;
            for (uint i = 0; i < d4_iters; ++i) {
                const uint idx = lane + (i << 5);
                if (idx < d4) s += dot(q[i], tq4_decode4(kq[idx]));
            }
            s = simd_sum(s) * float(a.k_scale[row]);
            const uint dist = pos - p;
            if (coef && dist < a.rel_extent) {
                device const float* rt = a.rel_table + ulong(dist) * a.n_rel;
                if (fast_rel) {
                    const float b = (lane < a.n_rel) ? (rt[lane] * rel_c) : 0.0f;
                    s += simd_sum(b);
                } else {
                    float b = 0.0f;
                    for (uint i = lane; i < a.n_rel; i += 32u) b += rt[i] * coef[i];
                    s += simd_sum(b) * ATTN_LOG2E;
                }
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
            slot += step_mod;
            if (a.ring && slot >= a.ring) slot -= a.ring;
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
            dst[idx] = gp ? ot / (1.0f + exp2(-gp[idx] * ATTN_LOG2E)) : ot;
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
    threadgroup float4 sm_o[128];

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
    float rel_c[GQA_MAX];
    const bool fast_rel = a.rel_coef != nullptr && a.n_rel <= stream_stride;
    for (uint g = 0; g < gqa; ++g) {
        device const float4* qp = (device const float4*)(a.q + (ulong(z) * a.n_head + h0 + g) * a.head_dim);
        q[g] = lane_ok ? (qp[d_lane] * scale2) : float4(0.0f);
        o[g] = float4(0.0f);
        m[g] = -INFINITY;
        l[g] = 0.0f;
        if (fast_rel) {
            device const float* coef_g = a.rel_coef + (ulong(z) * a.n_head + h0 + g) * a.n_rel;
            rel_c[g] = d_lane < a.n_rel ? (coef_g[d_lane] * ATTN_LOG2E) : 0.0f;
        } else {
            rel_c[g] = 0.0f;
        }
    }

    const uint n_pos = pos - start + 1;
    const uint per = (n_pos + a.n_split - 1) / a.n_split;
    const uint p_begin = start + split * per;
    const uint p_end = min(pos + 1, p_begin + per);
    const uint step2 = n_streams * 2u;
    const uint step_mod = a.ring ? (n_streams % a.ring) : n_streams;
    uint slot = a.ring ? ((p_begin + stream_id) % a.ring) : (p_begin + stream_id);

    const bool split_has_rel = a.rel_coef != nullptr && (p_end > p_begin) && (pos < p_end - 1 + a.rel_extent);
    if (a.kv_quant == 0) {
        if (!split_has_rel) {
            uint p = p_begin + stream_id;
            for (; p + n_streams < p_end; p += step2) {
                uint slot1 = slot + step_mod;
                if (a.ring && slot1 >= a.ring) slot1 -= a.ring;
                const ulong base0 = ulong(slot) * kv_stride + kvh * a.head_dim;
                const ulong base1 = ulong(slot1) * kv_stride + kvh * a.head_dim;
                const float4 kv0 = lane_ok ? float4(((device const half4*)(a.k_cache + base0))[d_lane]) : float4(0.0f);
                const float4 kv1 = lane_ok ? float4(((device const half4*)(a.k_cache + base1))[d_lane]) : float4(0.0f);
                const float4 vv0 = lane_ok ? float4(((device const half4*)(a.v_cache + base0))[d_lane]) : float4(0.0f);
                const float4 vv1 = lane_ok ? float4(((device const half4*)(a.v_cache + base1))[d_lane]) : float4(0.0f);
                for (uint g = 0; g < gqa; ++g) {
                    float s0 = dot(q[g], kv0);
                    float s1 = dot(q[g], kv1);
                    if (half_warp) {
                        s0 += simd_shuffle_xor(s0, 8); s0 += simd_shuffle_xor(s0, 4);
                        s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 1);
                        s1 += simd_shuffle_xor(s1, 8); s1 += simd_shuffle_xor(s1, 4);
                        s1 += simd_shuffle_xor(s1, 2); s1 += simd_shuffle_xor(s1, 1);
                    } else {
                        s0 = simd_sum(s0);
                        s1 = simd_sum(s1);
                    }
                    const float m_new = max(m[g], max(s0, s1));
                    const float corr = exp2(m[g] - m_new);
                    const float pe0 = exp2(s0 - m_new);
                    const float pe1 = exp2(s1 - m_new);
                    o[g] = fma(vv1, pe1, fma(vv0, pe0, o[g] * corr));
                    l[g] = fma(l[g], corr, pe0 + pe1);
                    m[g] = m_new;
                }
                slot = slot1 + step_mod;
                if (a.ring && slot >= a.ring) slot -= a.ring;
            }
            if (p < p_end) {
                const ulong base = ulong(slot) * kv_stride + kvh * a.head_dim;
                const float4 kv = lane_ok ? float4(((device const half4*)(a.k_cache + base))[d_lane]) : float4(0.0f);
                const float4 vv = lane_ok ? float4(((device const half4*)(a.v_cache + base))[d_lane]) : float4(0.0f);
                for (uint g = 0; g < gqa; ++g) {
                    float s = dot(q[g], kv);
                    if (half_warp) {
                        s += simd_shuffle_xor(s, 8); s += simd_shuffle_xor(s, 4);
                        s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 1);
                    } else {
                        s = simd_sum(s);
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
                const ulong base = ulong(slot) * kv_stride + kvh * a.head_dim;
                device const half4* kp = (device const half4*)(a.k_cache + base);
                device const half4* vp = (device const half4*)(a.v_cache + base);
                const float4 kv = lane_ok ? float4(kp[d_lane]) : float4(0.0f);
                const float4 vv = lane_ok ? float4(vp[d_lane]) : float4(0.0f);
                const uint dist = pos - p;
                const bool has_rel = dist < a.rel_extent;
                device const float* rt = has_rel ? (a.rel_table + dist * a.n_rel) : nullptr;
                const float rt_v = (fast_rel && has_rel && d_lane < a.n_rel) ? rt[d_lane] : 0.0f;
                for (uint g = 0; g < gqa; ++g) {
                    float s = dot(q[g], kv);
                    if (fast_rel && has_rel) s = fma(rt_v, rel_c[g], s);
                    if (half_warp) {
                        s += simd_shuffle_xor(s, 8);
                        s += simd_shuffle_xor(s, 4);
                        s += simd_shuffle_xor(s, 2);
                        s += simd_shuffle_xor(s, 1);
                    } else {
                        s = simd_sum(s);
                    }
                    if (has_rel && !fast_rel) {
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
                slot += step_mod;
                if (a.ring && slot >= a.ring) slot -= a.ring;
            }
        }
    } else if (!split_has_rel) {
        const uint hd_half = a.head_dim >> 1;
        uint p = p_begin + stream_id;
        for (; p + n_streams < p_end; p += step2) {
            uint slot1 = slot + step_mod;
            if (a.ring && slot1 >= a.ring) slot1 -= a.ring;
            const ulong row0 = ulong(slot) * a.n_head_kv + kvh;
            const ulong row1 = ulong(slot1) * a.n_head_kv + kvh;
            const ushort kw0 = lane_ok ? ((device const ushort*)((device const uchar*)a.k_cache + row0 * hd_half))[d_lane] : 0;
            const ushort kw1 = lane_ok ? ((device const ushort*)((device const uchar*)a.k_cache + row1 * hd_half))[d_lane] : 0;
            const ushort vw0 = lane_ok ? ((device const ushort*)((device const uchar*)a.v_cache + row0 * hd_half))[d_lane] : 0;
            const ushort vw1 = lane_ok ? ((device const ushort*)((device const uchar*)a.v_cache + row1 * hd_half))[d_lane] : 0;
            const float k_sc0 = float(a.k_scale[row0]);
            const float k_sc1 = float(a.k_scale[row1]);
            const float v_sc0 = float(a.v_scale[row0]);
            const float v_sc1 = float(a.v_scale[row1]);
            const float4 kv0 = lane_ok ? (tq4_decode4(kw0) * k_sc0) : float4(0.0f);
            const float4 kv1 = lane_ok ? (tq4_decode4(kw1) * k_sc1) : float4(0.0f);
            const float4 vv0 = lane_ok ? tq4_decode4(vw0) : float4(0.0f);
            const float4 vv1 = lane_ok ? tq4_decode4(vw1) : float4(0.0f);
            for (uint g = 0; g < gqa; ++g) {
                float s0 = dot(q[g], kv0);
                float s1 = dot(q[g], kv1);
                if (half_warp) {
                    s0 += simd_shuffle_xor(s0, 8); s0 += simd_shuffle_xor(s0, 4);
                    s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 1);
                    s1 += simd_shuffle_xor(s1, 8); s1 += simd_shuffle_xor(s1, 4);
                    s1 += simd_shuffle_xor(s1, 2); s1 += simd_shuffle_xor(s1, 1);
                } else {
                    s0 = simd_sum(s0);
                    s1 = simd_sum(s1);
                }
                const float m_new = max(m[g], max(s0, s1));
                const float corr = exp2(m[g] - m_new);
                const float pe0 = exp2(s0 - m_new);
                const float pe1 = exp2(s1 - m_new);
                o[g] = fma(vv1, pe1 * v_sc1, fma(vv0, pe0 * v_sc0, o[g] * corr));
                l[g] = fma(l[g], corr, pe0 + pe1);
                m[g] = m_new;
            }
            slot = slot1 + step_mod;
            if (a.ring && slot >= a.ring) slot -= a.ring;
        }
        if (p < p_end) {
            const ulong row = ulong(slot) * a.n_head_kv + kvh;
            device const ushort* kq = (device const ushort*)((device const uchar*)a.k_cache + row * hd_half);
            device const ushort* vq = (device const ushort*)((device const uchar*)a.v_cache + row * hd_half);
            const float k_sc = float(a.k_scale[row]);
            const float v_sc = float(a.v_scale[row]);
            const float4 kv = lane_ok ? (tq4_decode4(kq[d_lane]) * k_sc) : float4(0.0f);
            const float4 vv = lane_ok ? tq4_decode4(vq[d_lane]) : float4(0.0f);
            for (uint g = 0; g < gqa; ++g) {
                float s = dot(q[g], kv);
                if (half_warp) {
                    s += simd_shuffle_xor(s, 8); s += simd_shuffle_xor(s, 4);
                    s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 1);
                } else {
                    s = simd_sum(s);
                }
                const float m_new = max(m[g], s);
                const float corr = exp2(m[g] - m_new);
                const float pe = exp2(s - m_new);
                o[g] = fma(vv, pe * v_sc, o[g] * corr);
                l[g] = fma(l[g], corr, pe);
                m[g] = m_new;
            }
        }
    } else {
        const uint hd_half = a.head_dim >> 1;
        uint p = p_begin + stream_id;
        for (; p + n_streams < p_end; p += step2) {
            uint slot1 = slot + step_mod;
            if (a.ring && slot1 >= a.ring) slot1 -= a.ring;
            const ulong row0 = ulong(slot) * a.n_head_kv + kvh;
            const ulong row1 = ulong(slot1) * a.n_head_kv + kvh;
            const ushort kw0 = lane_ok ? ((device const ushort*)((device const uchar*)a.k_cache + row0 * hd_half))[d_lane] : 0;
            const ushort kw1 = lane_ok ? ((device const ushort*)((device const uchar*)a.k_cache + row1 * hd_half))[d_lane] : 0;
            const ushort vw0 = lane_ok ? ((device const ushort*)((device const uchar*)a.v_cache + row0 * hd_half))[d_lane] : 0;
            const ushort vw1 = lane_ok ? ((device const ushort*)((device const uchar*)a.v_cache + row1 * hd_half))[d_lane] : 0;
            const float k_sc0 = float(a.k_scale[row0]);
            const float k_sc1 = float(a.k_scale[row1]);
            const float v_sc0 = float(a.v_scale[row0]);
            const float v_sc1 = float(a.v_scale[row1]);
            const float4 kv0 = lane_ok ? (tq4_decode4(kw0) * k_sc0) : float4(0.0f);
            const float4 kv1 = lane_ok ? (tq4_decode4(kw1) * k_sc1) : float4(0.0f);
            const float4 vv0 = lane_ok ? tq4_decode4(vw0) : float4(0.0f);
            const float4 vv1 = lane_ok ? tq4_decode4(vw1) : float4(0.0f);
            const uint dist0 = pos - p;
            const uint dist1 = pos - (p + n_streams);
            const bool has_rel0 = dist0 < a.rel_extent;
            const bool has_rel1 = dist1 < a.rel_extent;
            device const float* rt0 = has_rel0 ? (a.rel_table + dist0 * a.n_rel) : nullptr;
            device const float* rt1 = has_rel1 ? (a.rel_table + dist1 * a.n_rel) : nullptr;
            const float rt_v0 = (fast_rel && has_rel0 && d_lane < a.n_rel) ? rt0[d_lane] : 0.0f;
            const float rt_v1 = (fast_rel && has_rel1 && d_lane < a.n_rel) ? rt1[d_lane] : 0.0f;
            for (uint g = 0; g < gqa; ++g) {
                float s0 = dot(q[g], kv0);
                float s1 = dot(q[g], kv1);
                if (fast_rel && has_rel0) s0 = fma(rt_v0, rel_c[g], s0);
                if (fast_rel && has_rel1) s1 = fma(rt_v1, rel_c[g], s1);
                if (half_warp) {
                    s0 += simd_shuffle_xor(s0, 8); s0 += simd_shuffle_xor(s0, 4);
                    s0 += simd_shuffle_xor(s0, 2); s0 += simd_shuffle_xor(s0, 1);
                    s1 += simd_shuffle_xor(s1, 8); s1 += simd_shuffle_xor(s1, 4);
                    s1 += simd_shuffle_xor(s1, 2); s1 += simd_shuffle_xor(s1, 1);
                } else {
                    s0 = simd_sum(s0);
                    s1 = simd_sum(s1);
                }
                if (!fast_rel) {
                    device const float* coef_g = a.rel_coef + (ulong(z) * a.n_head + h0 + g) * a.n_rel;
                    if (has_rel0) {
                        float b = 0.0f;
                        for (uint i = 0; i < a.n_rel; ++i) b += rt0[i] * coef_g[i];
                        s0 += b * ATTN_LOG2E;
                    }
                    if (has_rel1) {
                        float b = 0.0f;
                        for (uint i = 0; i < a.n_rel; ++i) b += rt1[i] * coef_g[i];
                        s1 += b * ATTN_LOG2E;
                    }
                }
                const float m_new = max(m[g], max(s0, s1));
                const float corr = exp2(m[g] - m_new);
                const float pe0 = exp2(s0 - m_new);
                const float pe1 = exp2(s1 - m_new);
                o[g] = fma(vv1, pe1 * v_sc1, fma(vv0, pe0 * v_sc0, o[g] * corr));
                l[g] = fma(l[g], corr, pe0 + pe1);
                m[g] = m_new;
            }
            slot = slot1 + step_mod;
            if (a.ring && slot >= a.ring) slot -= a.ring;
        }
        if (p < p_end) {
            const ulong row = ulong(slot) * a.n_head_kv + kvh;
            device const ushort* kq = (device const ushort*)((device const uchar*)a.k_cache + row * hd_half);
            device const ushort* vq = (device const ushort*)((device const uchar*)a.v_cache + row * hd_half);
            const float k_sc = float(a.k_scale[row]);
            const float v_sc = float(a.v_scale[row]);
            const float4 kv = lane_ok ? (tq4_decode4(kq[d_lane]) * k_sc) : float4(0.0f);
            const float4 vv = lane_ok ? tq4_decode4(vq[d_lane]) : float4(0.0f);
            const uint dist = pos - p;
            const bool has_rel = dist < a.rel_extent;
            device const float* rt = has_rel ? (a.rel_table + dist * a.n_rel) : nullptr;
            const float rt_v = (fast_rel && has_rel && d_lane < a.n_rel) ? rt[d_lane] : 0.0f;
            for (uint g = 0; g < gqa; ++g) {
                float s = dot(q[g], kv);
                if (fast_rel && has_rel) s = fma(rt_v, rel_c[g], s);
                if (half_warp) {
                    s += simd_shuffle_xor(s, 8); s += simd_shuffle_xor(s, 4);
                    s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 1);
                } else {
                    s = simd_sum(s);
                }
                if (has_rel && !fast_rel) {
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

    const uint tid = sg * 32 + lane;
    const uint stride = a.head_dim + 4;
    const bool direct_out = (a.out && a.n_split == 1 && a.kv_quant == 0);
    for (uint g = 0; g < gqa; ++g) {
        if (lane_ok) sm_o[stream_id * stream_stride + d_lane] = o[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < d4) {
            float4 ot = float4(0.0f);
            for (uint s = 0; s < n_streams; ++s) ot = fma(sm_o[s * stream_stride + tid], sm_c[g][s], ot);
            if (direct_out) {
                const float inv = sm_lt[g] > 0.0f ? (1.0f / sm_lt[g]) : 0.0f;
                const ulong row_idx = ulong(z) * a.n_head + h0 + g;
                ((device float4*)(a.out + row_idx * a.head_dim))[tid] = ot * inv;
            } else {
                device float4* dst = (device float4*)(a.partial + ((ulong(z) * a.n_head + h0 + g) * a.n_split + split) * stride);
                dst[tid] = ot;
            }
        }
        if (g + 1 < gqa) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!direct_out && tid < gqa) {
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

inline float4 fwht_simd4(float4 v, uint lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (uint mask = 1; mask < 32; mask <<= 1) {
        const float4 p = simd_shuffle_xor(v, ushort(mask));
        v = (lane & mask) ? (p - v) : (v + p);
    }
    return v;
}

inline float2 fwht_simd2(float2 v, uint lane) {
    v = float2(v.x + v.y, v.x - v.y);
    #pragma unroll
    for (uint mask = 1; mask < 32; mask <<= 1) {
        const float2 p = simd_shuffle_xor(v, ushort(mask));
        v = (lane & mask) ? (p - v) : (v + p);
    }
    return v;
}

inline float fwht_simd1(float v, uint lane) {
    #pragma unroll
    for (uint mask = 1; mask < 32; mask <<= 1) {
        const float p = simd_shuffle_xor(v, ushort(mask));
        v = (lane & mask) ? (p - v) : (v + p);
    }
    return v;
}

inline float fa_rel_fast(constant AttnArgs& a, uint dist, thread const float4* cf4) {
    if (dist >= a.rel_extent) return 0.0f;
    device const float* rt = a.rel_table + ulong(dist) * a.n_rel;
    if ((a.n_rel & 3u) == 0u) {
        device const float4* rt4 = (device const float4*)rt;
        const uint n4 = a.n_rel >> 2;
        float b = 0.0f;
        for (uint i = 0; i < n4; ++i) b += dot(rt4[i], cf4[i]);
        return b;
    }
    thread const float* cf = (thread const float*)cf4;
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
    float4 cf4[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    if (rel && row_ok) {
        device const float* rel_cf = a.rel_coef + (ulong(q0 + row) * a.n_head + h) * a.n_rel;
        if ((a.n_rel & 3u) == 0u) {
            device const float4* rcf4 = (device const float4*)rel_cf;
            const uint n4 = min(4u, a.n_rel >> 2);
            for (uint i = 0; i < n4; ++i) cf4[i] = rcf4[i] * ATTN_LOG2E;
        } else {
            thread float* cf = (thread float*)cf4;
            for (uint i = 0; i < min(16u, a.n_rel); ++i) cf[i] = rel_cf[i] * ATTN_LOG2E;
        }
    }

    simdgroup_float8x8 o[FA_MAX_KT];
    #pragma unroll
    for (uint k = 0; k < FA_MAX_KT; ++k) {
        if (k >= n_kt) break;
        o[k] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m = -INFINITY, l = 0.0f;

    const bool fast_ring = (a.ring >= FA_BK);
    const uint kb_step = a.ring ? (FA_BK % a.ring) : FA_BK;
    uint slot0 = a.ring ? (lo % a.ring) : lo;

    for (uint kb = lo; kb <= hi; kb += FA_BK) {
        if (a.kv_quant == 0) {
            for (uint e = tid; e < FA_BK * hd4; e += FA_THREADS) {
                const uint r = e / hd4;
                const uint c4 = e - r * hd4;
                const uint p = kb + r;
                half4 kv = half4(0.0h), vv = half4(0.0h);
                if (p <= hi) {
                    uint slot_u = slot0 + r;
                    if (fast_ring) {
                        if (slot_u >= a.ring) slot_u -= a.ring;
                    } else if (a.ring) {
                        slot_u = p % a.ring;
                    }
                    const ulong base = (ulong(slot_u) * a.n_head_kv + kvh) * hd;
                    kv = ((device const half4*)(a.k_cache + base))[c4];
                    vv = ((device const half4*)(a.v_cache + base))[c4];
                }
                ((threadgroup half4*)sk)[e] = kv;
                ((threadgroup half4*)sv)[e] = vv;
            }
        } else {
            for (uint e = tid; e < FA_BK * hd4; e += FA_THREADS) {
                const uint r = e / hd4;
                const uint c4 = e - r * hd4;
                const uint p = kb + r;
                half4 kv = half4(0.0h), vv = half4(0.0h);
                if (p <= hi) {
                    uint slot_u = slot0 + r;
                    if (fast_ring) {
                        if (slot_u >= a.ring) slot_u -= a.ring;
                    } else if (a.ring) {
                        slot_u = p % a.ring;
                    }
                    const ulong kv_row = ulong(slot_u) * a.n_head_kv + kvh;
                    device const ushort* kq = (device const ushort*)((device const uchar*)a.k_cache + kv_row * (hd >> 1));
                    device const ushort* vq = (device const ushort*)((device const uchar*)a.v_cache + kv_row * (hd >> 1));
                    kv = half4(tq4_decode4(kq[c4]) * float(a.k_scale[kv_row]));
                    vv = half4(tq4_decode4(vq[c4]) * float(a.v_scale[kv_row]));
                }
                ((threadgroup half4*)sk)[e] = kv;
                ((threadgroup half4*)sv)[e] = vv;
            }
        }
        if (a.ring) {
            slot0 += kb_step;
            if (slot0 >= a.ring) slot0 -= a.ring;
        } else {
            slot0 += FA_BK;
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
        const bool no_rel_tile = !rel || (qpos >= kb + FA_BK - 1 + a.rel_extent);
        const bool full = row_ok && kb + FA_BK - 1 <= qpos && kb >= qlo && no_rel_tile;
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
                    if (!no_rel_tile && ok) sc += fa_rel_fast(a, qpos - p, cf4);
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

    if (a.out && a.kv_quant != 0) {
        float inv = 0.0f;
        if (row_ok) {
            const ulong row_idx = ulong(q0 + row) * a.n_head + h;
            float li = l, sc = 1.0f;
            if (a.sink) {
                const float sk_v = a.sink[row_idx] * ATTN_LOG2E;
                const float mf = max(m, sk_v);
                sc = m == -INFINITY ? 0.0f : exp2(m - mf);
                li = li * sc + exp2(sk_v - mf);
            }
            inv = li > 0.0f ? (sc / li) : 0.0f;
        }
        #pragma unroll
        for (uint k = 0; k < FA_MAX_KT; ++k) {
            if (k >= n_kt) break;
            *(thread float2*)&o[k].thread_elements() *= inv;
        }
        threadgroup float* sg_out = tg_mem + ulong(sg) * 8 * hd;
        #pragma unroll
        for (uint k = 0; k < FA_MAX_KT; ++k) {
            if (k >= n_kt) break;
            simdgroup_store(o[k], sg_out + k * 8, hd);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float rn = rsqrt(float(hd));
        for (uint r = 0; r < 8; ++r) {
            const uint gr = sg * 8 + r;
            if (gr >= nq) break;
            const ulong row_idx = ulong(q0 + gr) * a.n_head + h;
            if (hd == 128) {
                const uint d = lane * 4;
                float4 v = fwht_simd4(*(threadgroup float4*)(sg_out + r * hd + d), lane);
                v *= float4(tq_sign(d), tq_sign(d + 1), tq_sign(d + 2), tq_sign(d + 3)) * rn;
                if (a.gate) {
                    const float4 g = *(device const float4*)(a.gate + row_idx * hd + d);
                    v /= 1.0f + exp2(-g * ATTN_LOG2E);
                }
                if (a.out_half) {
                    *(device half4*)((device half*)a.out + row_idx * hd + d) = half4(v);
                } else {
                    *(device float4*)(a.out + row_idx * hd + d) = v;
                }
            } else if (hd == 64) {
                const uint d = lane * 2;
                float2 v = fwht_simd2(*(threadgroup float2*)(sg_out + r * hd + d), lane);
                v *= float2(tq_sign(d), tq_sign(d + 1)) * rn;
                if (a.gate) {
                    const float2 g = *(device const float2*)(a.gate + row_idx * hd + d);
                    v /= 1.0f + exp2(-g * ATTN_LOG2E);
                }
                if (a.out_half) {
                    *(device half2*)((device half*)a.out + row_idx * hd + d) = half2(v);
                } else {
                    *(device float2*)(a.out + row_idx * hd + d) = v;
                }
            } else {
                const uint d = lane;
                float v = fwht_simd1(sg_out[r * hd + d], lane) * tq_sign(d) * rn;
                if (a.gate) {
                    v /= 1.0f + exp2(-a.gate[row_idx * hd + d] * ATTN_LOG2E);
                }
                if (a.out_half) {
                    ((device half*)a.out)[row_idx * hd + d] = half(v);
                } else {
                    a.out[row_idx * hd + d] = v;
                }
            }
        }
        return;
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
            if (gp) v /= 1.0f + exp2(-(*(device const float2*)(gp + c)) * ATTN_LOG2E);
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
    threadgroup float sw[64];
    threadgroup float inv_l_tg;
    // Parallel SIMD split-K max/exp2/sum reduction in first simdgroup (handles any n_split <= 64)
    if (tid < 32u) {
        const float sink = a.sink ? a.sink[a.n_head ? h % a.n_head : h] : -INFINITY;
        float m_local = tid == 0u ? sink : -INFINITY;
        for (uint s = tid; s < a.n_split; s += 32u) {
            m_local = max(m_local, base[s * stride + a.head_dim]);
        }
        const float m = simd_max(m_local);
        float l_local = (tid == 0u && a.sink) ? exp2((sink - m) * ATTN_LOG2E) : 0.0f;
        for (uint s = tid; s < a.n_split; s += 32u) {
            const float ms = base[s * stride + a.head_dim];
            const float w = ms != -INFINITY ? exp2((ms - m) * ATTN_LOG2E) : 0.0f;
            sw[s] = w;
            if (ms != -INFINITY) l_local += base[s * stride + a.head_dim + 1] * w;
        }
        const float l = simd_sum(l_local);
        if (tid == 0u) inv_l_tg = l > 0.0f ? (1.0f / l) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float rot[KV_MAX_HEAD_DIM];
    const float inv_l = inv_l_tg;
    if ((a.head_dim & 3u) == 0u) {
        const uint d4 = a.head_dim >> 2;
        const uint stride4 = stride >> 2;
        device const float4* base4 = (device const float4*)base;
        device float4* out4 = (device float4*)(a.out + ulong(h) * a.head_dim);
        device const float4* gate4 = a.gate ? (device const float4*)(a.gate + ulong(h) * a.head_dim) : nullptr;
        threadgroup float4* rot4 = (threadgroup float4*)rot;
        // Partition each warp into power-of-2 groups of `g` lanes cooperating on split-K per d4 element.
        uint g = 1u;
        if (a.n_split >= 2u && d4 > 0u) {
            const uint ratio = nt / d4;
            while ((g << 1) <= ratio && (g << 1) <= 32u) g <<= 1;
        }
        if (g > 1u) {
            const uint sub = tid & (g - 1u);
            const uint i = tid >> ctz(g);
            if (i < d4) {
                float4 o = float4(0.0f);
                for (uint s = sub; s < a.n_split; s += g) {
                    const float w = sw[s];
                    if (w != 0.0f) o = fma(base4[s * stride4 + i], w, o);
                }
                for (uint off = g >> 1; off > 0u; off >>= 1) {
                    o += simd_shuffle_xor(o, ushort(off));
                }
                if (sub == 0u) {
                    o *= inv_l;
                    if (a.kv_quant) {
                        rot4[i] = o;
                    } else {
                        out4[i] = gate4 ? o / (1.0f + exp2(-gate4[i] * ATTN_LOG2E)) : o;
                    }
                }
            }
        } else {
            for (uint i = tid; i < d4; i += nt) {
                float4 o = float4(0.0f);
                for (uint s = 0; s < a.n_split; ++s) {
                    const float w = sw[s];
                    if (w != 0.0f) o = fma(base4[s * stride4 + i], w, o);
                }
                o *= inv_l;
                if (a.kv_quant) {
                    rot4[i] = o;
                } else {
                    out4[i] = gate4 ? o / (1.0f + exp2(-gate4[i] * ATTN_LOG2E)) : o;
                }
            }
        }
    } else {
        for (uint d = tid; d < a.head_dim; d += nt) {
            float o = 0.0f;
            for (uint s = 0; s < a.n_split; ++s) {
                const float w = sw[s];
                if (w != 0.0f) o = fma(base[s * stride + d], w, o);
            }
            o *= inv_l;
            if (a.kv_quant) {
                rot[d] = o;
                continue;
            }
            const uint i = h * a.head_dim + d;
            a.out[i] = a.gate ? o / (1.0f + exp2(-a.gate[i] * ATTN_LOG2E)) : o;
        }
    }
    if (!a.kv_quant) return;
    tg_fwht(rot, a.head_dim, tid, nt);
    const float rn = rsqrt(float(a.head_dim));
    for (uint d = tid; d < a.head_dim; d += nt) {
        const uint i = h * a.head_dim + d;
        const float o = rot[d] * tq_sign(d) * rn;
        a.out[i] = a.gate ? o / (1.0f + exp2(-a.gate[i] * ATTN_LOG2E)) : o;
    }
}
