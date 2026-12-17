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

struct HcInitArgs {
    device const float* embd;
    device float* res_hc;
    uint n_embd;
    uint hc;
    uint n_tok;
    uint _pad;
};

kernel void k_hc_init(constant HcInitArgs& a [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x;
    const uint t = gid.y;
    if (i >= a.n_embd || t >= a.n_tok) return;
    const float v = a.embd[ulong(t) * a.n_embd + i];
    device float* dst = a.res_hc + ulong(t) * a.hc * a.n_embd + i;
    for (uint s = 0; s < a.hc; ++s) {
        dst[ulong(s) * a.n_embd] = v;
    }
}

struct HcNormArgs {
    device const float* x;
    device const float* w;
    device float* y;
    device half* y_half;
    uint n_embd;
    uint hc;
    uint n_tok;
    float eps;
};

kernel void k_hc_norm(constant HcNormArgs& a [[buffer(0)]],
                      uint2 tgp [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint2 nt2 [[threads_per_threadgroup]]) {
    const uint nt = nt2.x;
    threadgroup float scratch[32];
    const uint s = tgp.x;
    const uint t = tgp.y;
    if (s >= a.hc || t >= a.n_tok) return;
    const ulong off = (ulong(t) * a.hc + s) * a.n_embd;
    device const float* xp = a.x + off;
    device const float* wp = a.w + ulong(s) * a.n_embd;
    device float* yp = a.y + off;
    device half* yhp = a.y_half ? a.y_half + off : nullptr;

    float ss = 0.0f;
    for (uint i = tid; i < a.n_embd; i += nt) {
        const float v = xp[i];
        ss += v * v;
    }
    const float inv = rsqrt(tg_sum(ss, scratch, tid, nt) / float(a.n_embd) + a.eps);
    for (uint i = tid; i < a.n_embd; i += nt) {
        const float v = xp[i] * inv * wp[i];
        yp[i] = v;
        if (yhp) yhp[i] = half(v);
    }
}

struct HcScaleSiluArgs {
    device float* buf;
    device half* lo_half;
    uint hc_lr;
    uint stride;
    uint n_tok;
    float scale;
};

kernel void k_hc_scale_silu(constant HcScaleSiluArgs& a [[buffer(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x;
    const uint t = gid.y;
    if (i >= a.stride || t >= a.n_tok) return;
    device float* row = a.buf + ulong(t) * a.stride;
    float v = row[i] * a.scale;
    if (i < a.hc_lr) {
        v = v / (1.0f + exp(-v));
        if (a.lo_half) a.lo_half[ulong(t) * a.hc_lr + i] = half(v);
    }
    row[i] = v;
}

struct HcPreArgs {
    device const float* xn;
    device const float* gate;
    device float* out;
    device half* out_half;
    uint n_embd;
    uint hc;
    uint n_tok;
    float inv_hc;
};

kernel void k_hc_pre(constant HcPreArgs& a [[buffer(0)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x;
    const uint t = gid.y;
    if (i >= a.n_embd || t >= a.n_tok) return;
    const ulong base = ulong(t) * a.hc * a.n_embd + i;
    float acc = 0.0f;
    for (uint s = 0; s < a.hc; ++s) {
        const ulong idx = base + ulong(s) * a.n_embd;
        const float g = a.gate[idx];
        acc += a.xn[idx] / (1.0f + exp(-g));
    }
    const float v = acc * a.inv_hc;
    a.out[ulong(t) * a.n_embd + i] = v;
    if (a.out_half) a.out_half[ulong(t) * a.n_embd + i] = half(v);
}

struct HcPostArgs {
    device float* res_hc;
    device const float* block_out;
    device const float* inject;
    uint n_embd;
    uint hc;
    uint n_tok;
    uint inject_stride;
};

kernel void k_hc_post(constant HcPostArgs& a [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x;
    const uint t = gid.y;
    if (i >= a.n_embd || t >= a.n_tok) return;
    const float b = a.block_out[ulong(t) * a.n_embd + i];
    device const float* inj = a.inject + ulong(t) * a.inject_stride;
    device float* dst = a.res_hc + ulong(t) * a.hc * a.n_embd + i;
    for (uint s = 0; s < a.hc; ++s) {
        const float w = 2.0f / (1.0f + exp(-inj[s]));
        dst[ulong(s) * a.n_embd] += b * w;
    }
}

struct HcPostNormArgs {
    device float* res_hc;
    device const float* block_out;
    device const float* inject;
    device const float* norm_w;
    device float* xn_out;
    device half* xn_half;
    uint n_embd;
    uint hc;
    uint n_tok;
    uint inject_stride;
    float eps;
    uint _pad;
};

kernel void k_hc_post_norm(constant HcPostNormArgs& a [[buffer(0)]],
                           uint2 tgp [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint2 nt2 [[threads_per_threadgroup]]) {
    const uint nt = nt2.x;
    threadgroup float scratch[32];
    const uint s = tgp.x;
    const uint t = tgp.y;
    if (s >= a.hc || t >= a.n_tok) return;
    const ulong off = (ulong(t) * a.hc + s) * a.n_embd;
    device float* rp = a.res_hc + off;
    device const float* bo = a.block_out + ulong(t) * a.n_embd;
    const float inj = a.inject[ulong(t) * a.inject_stride + s];
    const float w = 2.0f / (1.0f + exp(-inj));

    float ss = 0.0f;
    for (uint i = tid; i < a.n_embd; i += nt) {
        const float v = rp[i] + bo[i] * w;
        rp[i] = v;
        ss += v * v;
    }
    const float inv = rsqrt(tg_sum(ss, scratch, tid, nt) / float(a.n_embd) + a.eps);
    device const float* nw = a.norm_w + ulong(s) * a.n_embd;
    device float* dst = a.xn_out + off;
    device half* dst_h = a.xn_half ? (a.xn_half + off) : nullptr;
    for (uint i = tid; i < a.n_embd; i += nt) {
        const float v = rp[i] * inv * nw[i];
        dst[i] = v;
        if (dst_h) dst_h[i] = half(v);
    }
}

struct GdnConvArgs {
    device const float* qkvz;
    device const float* conv_w;
    device float* conv_state;
    device float* conv_state_bak;
    device float* out;
    uint conv_dim;
    uint qkvz_stride;
    uint kernel_size;
    uint n_tok;
};

kernel void k_gdn_conv_silu(constant GdnConvArgs& a [[buffer(0)]],
                            uint gid [[thread_position_in_grid]]) {
    const uint c = gid;
    if (c >= a.conv_dim) return;
    const uint K = a.kernel_size;
    const uint S = K - 1;
    device const float* w = a.conv_w + ulong(c) * K;
    device float* st = a.conv_state + ulong(c) * S;

    float h[8];
    for (uint i = 0; i < S; ++i) h[i] = st[i];

    for (uint t = 0; t < a.n_tok; ++t) {
        const float x = a.qkvz[ulong(t) * a.qkvz_stride + c];
        float acc = w[S] * x;
        for (uint i = 0; i < S; ++i) acc += w[i] * h[i];
        a.out[ulong(t) * a.conv_dim + c] = acc / (1.0f + exp(-acc));
        for (uint i = 0; i + 1 < S; ++i) h[i] = h[i + 1];
        if (S > 0) h[S - 1] = x;
        if (a.n_tok > 1 && t == 0 && a.conv_state_bak) {
            device float* bk = a.conv_state_bak + ulong(c) * S;
            for (uint i = 0; i < S; ++i) bk[i] = h[i];
        }
    }
    for (uint i = 0; i < S; ++i) st[i] = h[i];
}

struct GdnStepArgs {
    device const float* qkv_conv;
    device const float* qkvz;
    device const float* ba;
    device const float* ssm_dt;
    device const float* ssm_a;
    device const float* ssm_norm;
    device float* state;
    device float* state_bak;
    device float* out;
    device half* out_half;
    uint head_dim;
    uint n_k_heads;
    uint n_v_heads;
    uint conv_dim;
    uint qkvz_stride;
    uint n_tok;
    float eps;
    float scale;
};

kernel void k_gdn_step(constant GdnStepArgs& a [[buffer(0)]],
                       uint h [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint nt [[threads_per_threadgroup]]) {
    threadgroup float scratch[32];
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_v[128];

    const uint D = a.head_dim;
    if (h >= a.n_v_heads || tid >= D) return;
    const uint kh = h % a.n_k_heads;
    const uint k_off = a.n_k_heads * D;
    const uint v_off = 2 * k_off;
    const uint z_off = a.conv_dim;
    const float dt_bias = a.ssm_dt[h];
    const float ssm_a_val = a.ssm_a[h];
    const float norm_w = a.ssm_norm[tid];

    // State layout: S[h][i][j] where i = key dim (0..D-1), j = val dim (tid)
    // Consecutive threads tid=0..D-1 access contiguous memory!
    device float* S_col = a.state + ulong(h) * D * D + tid;

    for (uint t = 0; t < a.n_tok; ++t) {
        device const float* row = a.qkv_conv + ulong(t) * a.conv_dim;
        const float q_raw = row[kh * D + tid];
        const float k_raw = row[k_off + kh * D + tid];
        const float v_val = row[v_off + h * D + tid];

        const float q_ss = tg_sum(q_raw * q_raw, scratch, tid, nt);
        const float k_ss = tg_sum(k_raw * k_raw, scratch, tid, nt);
        s_q[tid] = q_raw * rsqrt(q_ss + a.eps);
        s_k[tid] = k_raw * rsqrt(k_ss + a.eps);
        s_v[tid] = v_val;

        device const float* ba_t = a.ba + ulong(t) * (2 * a.n_v_heads);
        const float beta = 1.0f / (1.0f + exp(-ba_t[h]));
        const float alpha_b = ba_t[a.n_v_heads + h] + dt_bias;
        const float sp = alpha_b > 20.0f ? alpha_b : log(1.0f + exp(alpha_b));
        const float decay = exp(sp * ssm_a_val);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_mem = 0.0f;
        #pragma unroll 4
        for (uint i = 0; i < D; ++i) {
            kv_mem = fma(S_col[i * D], s_k[i], kv_mem);
        }
        const float delta = (s_v[tid] - kv_mem * decay) * beta;

        float o = 0.0f;
        #pragma unroll 4
        for (uint i = 0; i < D; ++i) {
            const float s_new = fma(S_col[i * D], decay, s_k[i] * delta);
            S_col[i * D] = s_new;
            if (a.n_tok > 1 && t == 0 && a.state_bak) {
                a.state_bak[ulong(h) * D * D + i * D + tid] = s_new;
            }
            o = fma(s_new, s_q[i], o);
        }
        o *= a.scale;

        const float o_ss = tg_sum(o * o, scratch, tid, nt);
        const float z = a.qkvz[ulong(t) * a.qkvz_stride + z_off + h * D + tid];
        const float gated = o * rsqrt(o_ss / float(D) + a.eps) * norm_w / (1.0f + exp(-z));

        const ulong out_idx = ulong(t) * (a.n_v_heads * D) + h * D + tid;
        a.out[out_idx] = gated;
        if (a.out_half) a.out_half[out_idx] = half(gated);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_gdn_step_tiled(constant GdnStepArgs& a [[buffer(0)]],
                             uint2 tgp [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint2 nt2 [[threads_per_threadgroup]]) {
    const uint nt = nt2.x;
    const uint h = tgp.x;
    const uint j_tile = tgp.y;
    const uint D = a.head_dim;
    if (h >= a.n_v_heads || tid >= D) return;

    threadgroup float scratch[32];
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_v[32];
    threadgroup float s_S[128][33];
    threadgroup float s_red[4][33];

    const uint kh = h % a.n_k_heads;
    const uint k_off = a.n_k_heads * D;
    const uint v_off = 2 * k_off;
    const float dt_bias = a.ssm_dt[h];
    const float ssm_a_val = a.ssm_a[h];
    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint col = j_tile * 32 + lane;
    device float* S_base = a.state + ulong(h) * D * D + col;

    for (uint i = sg; i < D; i += 4) {
        s_S[i][lane] = S_base[i * D];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint i0 = sg * 32;
    for (uint t = 0; t < a.n_tok; ++t) {
        device const float* row = a.qkv_conv + ulong(t) * a.conv_dim;
        const float q_raw = row[kh * D + tid];
        const float k_raw = row[k_off + kh * D + tid];
        const float q_ss = tg_sum(q_raw * q_raw, scratch, tid, nt);
        const float k_ss = tg_sum(k_raw * k_raw, scratch, tid, nt);
        s_q[tid] = q_raw * rsqrt(q_ss + a.eps);
        s_k[tid] = k_raw * rsqrt(k_ss + a.eps);
        if (sg == 0) s_v[lane] = row[v_off + h * D + col];

        device const float* ba_t = a.ba + ulong(t) * (2 * a.n_v_heads);
        const float beta = 1.0f / (1.0f + exp(-ba_t[h]));
        const float alpha_b = ba_t[a.n_v_heads + h] + dt_bias;
        const float sp = alpha_b > 20.0f ? alpha_b : log(1.0f + exp(alpha_b));
        const float decay = exp(sp * ssm_a_val);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        float partial_kv = 0.0f;
        #pragma unroll 4
        for (uint i = i0; i < i0 + 32; ++i) {
            partial_kv = fma(s_S[i][lane], s_k[i], partial_kv);
        }
        s_red[sg][lane] = partial_kv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float kv_mem = (s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane]) * decay;
        const float delta = (s_v[lane] - kv_mem) * beta;

        float partial_o = 0.0f;
        #pragma unroll 4
        for (uint i = i0; i < i0 + 32; ++i) {
            const float s_new = fma(s_S[i][lane], decay, s_k[i] * delta);
            s_S[i][lane] = s_new;
            partial_o = fma(s_new, s_q[i], partial_o);
        }
        s_red[sg][lane] = partial_o;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            const float o = (s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane]) * a.scale;
            a.out[ulong(t) * (a.n_v_heads * D) + h * D + col] = o;
        }
        if (a.n_tok > 1 && t == 0 && a.state_bak) {
            device float* S_bak = a.state_bak + ulong(h) * D * D + col;
            for (uint i = sg; i < D; i += 4) {
                S_bak[i * D] = s_S[i][lane];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = sg; i < D; i += 4) {
        S_base[i * D] = s_S[i][lane];
    }
}

kernel void k_gdn_norm_gate(constant GdnStepArgs& a [[buffer(0)]],
                            uint2 tgp [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint2 nt2 [[threads_per_threadgroup]]) {
    const uint nt = nt2.x;
    const uint h = tgp.x;
    const uint t = tgp.y;
    const uint D = a.head_dim;
    if (h >= a.n_v_heads || t >= a.n_tok || tid >= D) return;

    threadgroup float scratch[32];
    const ulong out_idx = ulong(t) * (a.n_v_heads * D) + h * D + tid;
    const float o = a.out[out_idx];
    const float o_ss = tg_sum(o * o, scratch, tid, nt);
    const float z = a.qkvz[ulong(t) * a.qkvz_stride + a.conv_dim + h * D + tid];
    const float gated = o * rsqrt(o_ss / float(D) + a.eps) * a.ssm_norm[tid] / (1.0f + exp(-z));
    a.out[out_idx] = gated;
    if (a.out_half) a.out_half[out_idx] = half(gated);
}

struct Qwen4QkvPrepArgs {
    device const float* q_full;
    device const float* k_in;
    device const float* v_in;
    device const float* q_norm;
    device const float* k_norm;
    device const float* inv_freq;
    device float* q_out;
    device float* gate_out;
    device half* k_cache;
    device half* v_cache;
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint n_rot;
    uint pos;
    uint n_tok;
    float eps;
    uint _pad;
};

kernel void k_qwen4_qkv_prep(constant Qwen4QkvPrepArgs& a [[buffer(0)]],
                             uint2 tgp [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint2 nt2 [[threads_per_threadgroup]]) {
    const uint nt = nt2.x;
    threadgroup float scratch[32];
    threadgroup float buf[256];
    const uint h = tgp.x;
    const uint t = tgp.y;
    const uint D = a.head_dim;
    if (t >= a.n_tok) return;

    const float p = float(a.pos + t);
    const uint half_rot = a.n_rot / 2;

    if (h < a.n_head) {
        const ulong src_off = (ulong(t) * a.n_head + h) * (2 * D);
        const ulong dst_off = (ulong(t) * a.n_head + h) * D;
        device const float* q_src = a.q_full + src_off;
        device const float* g_src = q_src + D;
        device float* g_dst = a.gate_out + dst_off;

        float ss = 0.0f;
        for (uint i = tid; i < D; i += nt) {
            const float qv = q_src[i];
            buf[i] = qv;
            ss += qv * qv;
            g_dst[i] = g_src[i];
        }
        const float inv = rsqrt(tg_sum(ss, scratch, tid, nt) / float(D) + a.eps);
        for (uint i = tid; i < D; i += nt) {
            buf[i] = buf[i] * inv * a.q_norm[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float* q_dst = a.q_out + dst_off;
        for (uint i = tid; i < D; i += nt) {
            if (i < half_rot) {
                const float ang = p * a.inv_freq[i];
                const float c = cos(ang), s = sin(ang);
                q_dst[i] = buf[i] * c - buf[i + half_rot] * s;
            } else if (i < a.n_rot) {
                const uint j = i - half_rot;
                const float ang = p * a.inv_freq[j];
                const float c = cos(ang), s = sin(ang);
                q_dst[i] = buf[j] * s + buf[i] * c;
            } else {
                q_dst[i] = buf[i];
            }
        }
        return;
    }

    const uint kh = h - a.n_head;
    if (kh < a.n_head_kv) {
        const ulong kv_off = (ulong(t) * a.n_head_kv + kh) * D;
        const ulong cache_off = (ulong(a.pos + t) * a.n_head_kv + kh) * D;
        device const float* k_src = a.k_in + kv_off;
        device const float* v_src = a.v_in + kv_off;
        device half* k_dst = a.k_cache + cache_off;
        device half* v_dst = a.v_cache + cache_off;

        float ss = 0.0f;
        for (uint i = tid; i < D; i += nt) {
            const float kv = k_src[i];
            buf[i] = kv;
            ss += kv * kv;
            v_dst[i] = half(v_src[i]);
        }
        const float inv = rsqrt(tg_sum(ss, scratch, tid, nt) / float(D) + a.eps);
        for (uint i = tid; i < D; i += nt) {
            buf[i] = buf[i] * inv * a.k_norm[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < D; i += nt) {
            if (i < half_rot) {
                const float ang = p * a.inv_freq[i];
                const float c = cos(ang), s = sin(ang);
                k_dst[i] = half(buf[i] * c - buf[i + half_rot] * s);
            } else if (i < a.n_rot) {
                const uint j = i - half_rot;
                const float ang = p * a.inv_freq[j];
                const float c = cos(ang), s = sin(ang);
                k_dst[i] = half(buf[j] * s + buf[i] * c);
            } else {
                k_dst[i] = half(buf[i]);
            }
        }
    }
}

struct PleGateArgs {
    device const float* key;
    device const float* value;
    device const float* hidden;
    device const float* norm_key;
    device const float* norm_query;
    device const float* norm_conv;
    device float* gated_out;
    device float* conv_in;
    uint n_embd;
    uint hc;
    uint n_tok;
    float eps;
};

kernel void k_ple_gate(constant PleGateArgs& a [[buffer(0)]],
                       uint2 tgp [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint2 nt2 [[threads_per_threadgroup]]) {
    const uint nt = nt2.x;
    threadgroup float scratch[32];
    const uint s = tgp.x;
    const uint t = tgp.y;
    if (s >= a.hc || t >= a.n_tok) return;

    const ulong off = (ulong(t) * a.hc + s) * a.n_embd;
    device const float* kp = a.key + off;
    device const float* qp = a.hidden + off;
    device const float* vp = a.value + ulong(t) * a.n_embd;
    device const float* nkw = a.norm_key + ulong(s) * a.n_embd;
    device const float* nqw = a.norm_query + ulong(s) * a.n_embd;
    device const float* ncw = a.norm_conv + ulong(s) * a.n_embd;

    float kss = 0.0f, qss = 0.0f;
    for (uint i = tid; i < a.n_embd; i += nt) {
        const float kv = kp[i];
        const float qv = qp[i];
        kss += kv * kv;
        qss += qv * qv;
    }
    const float kinv = rsqrt(tg_sum(kss, scratch, tid, nt) / float(a.n_embd) + a.eps);
    const float qinv = rsqrt(tg_sum(qss, scratch, tid, nt) / float(a.n_embd) + a.eps);

    float dot_s = 0.0f;
    for (uint i = tid; i < a.n_embd; i += nt) {
        dot_s += (kp[i] * kinv * nkw[i]) * (qp[i] * qinv * nqw[i]);
    }
    const float sv = tg_sum(dot_s, scratch, tid, nt) * rsqrt(float(a.n_embd));
    const float mag = sqrt(max(fabs(sv), 1e-6f));
    const float sgn = sv > 0.0f ? 1.0f : (sv < 0.0f ? -1.0f : 0.0f);
    const float gate = 1.0f / (1.0f + exp(-(sgn * mag)));

    device float* gd = a.gated_out + off;
    float gss = 0.0f;
    for (uint i = tid; i < a.n_embd; i += nt) {
        const float gv = vp[i] * gate;
        gd[i] = gv;
        gss += gv * gv;
    }
    const float ginv = rsqrt(tg_sum(gss, scratch, tid, nt) / float(a.n_embd) + a.eps);
    device float* ci = a.conv_in + off;
    for (uint i = tid; i < a.n_embd; i += nt) {
        ci[i] = gd[i] * ginv * ncw[i];
    }
}

struct PleConvArgs {
    device const float* conv_in;
    device const float* gated;
    device const ushort* conv_w_bf16;
    device float* conv_state;
    device float* conv_state_bak;
    device float* res_hc;
    uint channels;
    uint kernel_size;
    uint dilation;
    uint n_tok;
    uint w_type;
    uint _pad;
};

kernel void k_ple_dilated_conv(constant PleConvArgs& a [[buffer(0)]],
                               uint gid [[thread_position_in_grid]]) {
    const uint c = gid;
    if (c >= a.channels) return;
    const uint K = a.kernel_size;
    const uint D = a.dilation;
    const uint H = (K - 1) * D;
    device const ushort* w_bf = a.conv_w_bf16 + ulong(c) * K;
    device float* st = a.conv_state + ulong(c) * H;

    float w[8];
    if (a.w_type == W_F16) {
        for (uint k = 0; k < K; ++k) w[k] = float(as_type<half>(w_bf[k]));
    } else if (a.w_type == W_F32) {
        device const float* w_f32 = (device const float*)a.conv_w_bf16 + ulong(c) * K;
        for (uint k = 0; k < K; ++k) w[k] = w_f32[k];
    } else {
        for (uint k = 0; k < K; ++k) w[k] = bf16_to_float(w_bf[k]);
    }

    float hist[16];
    for (uint i = 0; i < H; ++i) hist[i] = st[i];

    for (uint t = 0; t < a.n_tok; ++t) {
        const ulong idx = ulong(t) * a.channels + c;
        const float x = a.conv_in[idx];
        float acc = w[K - 1] * x;
        for (uint k = 0; k + 1 < K; ++k) {
            acc += w[k] * hist[k * D];
        }
        const float co = acc / (1.0f + exp(-acc));
        a.res_hc[idx] += a.gated[idx] + co;
        for (uint i = 0; i + 1 < H; ++i) hist[i] = hist[i + 1];
        if (H > 0) hist[H - 1] = x;
        if (a.n_tok > 1 && t == 0 && a.conv_state_bak) {
            device float* bk = a.conv_state_bak + ulong(c) * H;
            for (uint i = 0; i < H; ++i) bk[i] = hist[i];
        }
    }
    for (uint i = 0; i < H; ++i) st[i] = hist[i];
}

struct ShexpGateAddArgs {
    device const float* cur;
    device const float* gate_w;
    device const float* shexp_out;
    device float* moe_out;
    uint n_embd;
    uint n_tok;
    uint _pad[2];
};

kernel void k_shexp_gate_add(constant ShexpGateAddArgs& a [[buffer(0)]],
                             uint t [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint nt [[threads_per_threadgroup]]) {
    threadgroup float scratch[32];
    if (t >= a.n_tok) return;
    const ulong off = ulong(t) * a.n_embd;
    device const float* x = a.cur + off;
    float s = 0.0f;
    for (uint i = tid; i < a.n_embd; i += nt) s += x[i] * a.gate_w[i];
    const float g = 1.0f / (1.0f + exp(-tg_sum(s, scratch, tid, nt)));
    device const float* sh = a.shexp_out + off;
    device float* mo = a.moe_out + off;
    for (uint i = tid; i < a.n_embd; i += nt) mo[i] += sh[i] * g;
}

struct MoeShexpCombineArgs {
    device const float* expert_out;
    device const float* expert_weights;
    device const float* cur;
    device const float* gate_w;
    device const float* shexp_out;
    device float* out;
    uint n_embd;
    uint n_experts;
    uint n_tok;
    uint _pad;
};

kernel void k_moe_shexp_combine(constant MoeShexpCombineArgs& a [[buffer(0)]],
                                uint2 tgp [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint2 nt2 [[threads_per_threadgroup]]) {
    const uint nt = nt2.x;
    threadgroup float scratch[32];
    const uint t = tgp.y;
    if (t >= a.n_tok) return;
    const ulong off = ulong(t) * a.n_embd;
    device const float* x = a.cur + off;
    float s = 0.0f;
    for (uint i = tid; i < a.n_embd; i += nt) s += x[i] * a.gate_w[i];
    const float g = 1.0f / (1.0f + exp(-tg_sum(s, scratch, tid, nt)));

    const uint i = tgp.x * nt + tid;
    if (i >= a.n_embd) return;
    device const float* w = a.expert_weights + ulong(t) * a.n_experts;
    device const float* y = a.expert_out + ulong(t) * a.n_experts * a.n_embd;
    float acc = a.shexp_out[off + i] * g;
    for (uint e = 0; e < a.n_experts; ++e) {
        acc = fma(y[ulong(e) * a.n_embd + i], w[e], acc);
    }
    a.out[off + i] = acc;
}

struct HcUpPreArgs {
    device const uchar* w_up;
    device const float* lo;
    device const float* xn;
    device float* out;
    uint n_embd;
    uint hc;
    uint hc_lr;
    uint lo_stride;
    uint n_tok;
    uint _pad;
};

kernel void k_hc_up_pre(constant HcUpPreArgs& a [[buffer(0)]],
                        uint tgp [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 s_lo0[64];
    threadgroup half4 s_lo1[64];
    threadgroup half4 s_lo2[64];
    const uint tid = sg * 32 + lane;
    if (tid < 64) {
        s_lo0[tid] = half4(((device const float4*)a.lo)[tid]);
        if (a.n_tok > 1) s_lo1[tid] = half4(((device const float4*)(a.lo + a.lo_stride))[tid]);
        if (a.n_tok > 2) s_lo2[tid] = half4(((device const float4*)(a.lo + 2 * a.lo_stride))[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint li = lane & 7;
    const uint i = tgp * 16 + sg * 4 + (lane >> 3);
    if (i >= a.n_embd) return;

    half4 x0[8];
    #pragma unroll
    for (uint j = 0; j < 8; ++j) x0[j] = s_lo0[li * 8 + j];

    const ulong rb = 8 * 34;
    const float inv_hc = 1.0f / float(a.hc);
    if (a.n_tok == 1) {
        float acc0 = 0.0f;
        for (uint s = 0; s < a.hc; ++s) {
            device const uchar* blk = a.w_up + ulong(s * a.n_embd + i) * rb + li * 34;
            device const packed_char4* q = (device const packed_char4*)(blk + 2);
            float g = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) g += float(dot(half4(char4(q[j])), x0[j]));
            g *= float(*(device const half*)blk);
            g += simd_shuffle_xor(g, ushort(4));
            g += simd_shuffle_xor(g, ushort(2));
            g += simd_shuffle_xor(g, ushort(1));
            if (li == 0) acc0 += a.xn[ulong(s) * a.n_embd + i] / (1.0f + exp(-g));
        }
        if (li == 0) a.out[i] = acc0 * inv_hc;
    } else if (a.n_tok == 2) {
        half4 x1[8];
        #pragma unroll
        for (uint j = 0; j < 8; ++j) x1[j] = s_lo1[li * 8 + j];
        float acc0 = 0.0f, acc1 = 0.0f;
        const ulong hc_dim = ulong(a.hc) * a.n_embd;
        for (uint s = 0; s < a.hc; ++s) {
            device const uchar* blk = a.w_up + ulong(s * a.n_embd + i) * rb + li * 34;
            device const packed_char4* q = (device const packed_char4*)(blk + 2);
            float g0 = 0.0f, g1 = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                const half4 wv = half4(char4(q[j]));
                g0 += float(dot(wv, x0[j]));
                g1 += float(dot(wv, x1[j]));
            }
            const float d = float(*(device const half*)blk);
            g0 *= d; g1 *= d;
            g0 += simd_shuffle_xor(g0, ushort(4)); g1 += simd_shuffle_xor(g1, ushort(4));
            g0 += simd_shuffle_xor(g0, ushort(2)); g1 += simd_shuffle_xor(g1, ushort(2));
            g0 += simd_shuffle_xor(g0, ushort(1)); g1 += simd_shuffle_xor(g1, ushort(1));
            if (li == 0) {
                acc0 += a.xn[ulong(s) * a.n_embd + i] / (1.0f + exp(-g0));
                acc1 += a.xn[hc_dim + ulong(s) * a.n_embd + i] / (1.0f + exp(-g1));
            }
        }
        if (li == 0) {
            a.out[i] = acc0 * inv_hc;
            a.out[a.n_embd + i] = acc1 * inv_hc;
        }
    } else {
        half4 x1[8], x2[8];
        #pragma unroll
        for (uint j = 0; j < 8; ++j) { x1[j] = s_lo1[li * 8 + j]; x2[j] = s_lo2[li * 8 + j]; }
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        const ulong hc_dim = ulong(a.hc) * a.n_embd;
        for (uint s = 0; s < a.hc; ++s) {
            device const uchar* blk = a.w_up + ulong(s * a.n_embd + i) * rb + li * 34;
            device const packed_char4* q = (device const packed_char4*)(blk + 2);
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                const half4 wv = half4(char4(q[j]));
                g0 += float(dot(wv, x0[j]));
                g1 += float(dot(wv, x1[j]));
                g2 += float(dot(wv, x2[j]));
            }
            const float d = float(*(device const half*)blk);
            g0 *= d; g1 *= d; g2 *= d;
            g0 += simd_shuffle_xor(g0, ushort(4)); g1 += simd_shuffle_xor(g1, ushort(4)); g2 += simd_shuffle_xor(g2, ushort(4));
            g0 += simd_shuffle_xor(g0, ushort(2)); g1 += simd_shuffle_xor(g1, ushort(2)); g2 += simd_shuffle_xor(g2, ushort(2));
            g0 += simd_shuffle_xor(g0, ushort(1)); g1 += simd_shuffle_xor(g1, ushort(1)); g2 += simd_shuffle_xor(g2, ushort(1));
            if (li == 0) {
                acc0 += a.xn[ulong(s) * a.n_embd + i] / (1.0f + exp(-g0));
                acc1 += a.xn[hc_dim + ulong(s) * a.n_embd + i] / (1.0f + exp(-g1));
                acc2 += a.xn[2 * hc_dim + ulong(s) * a.n_embd + i] / (1.0f + exp(-g2));
            }
        }
        if (li == 0) {
            a.out[i] = acc0 * inv_hc;
            a.out[a.n_embd + i] = acc1 * inv_hc;
            a.out[2 * a.n_embd + i] = acc2 * inv_hc;
        }
    }
}

struct MtpEhConcatArgs {
    device const float* embd;
    device const float* h_in;
    device const float* enorm;
    device const float* hnorm;
    device float* eh_out;
    uint n_embd;
    uint hc;
    uint n_tok;
    float eps;
};

kernel void k_mtp_eh_concat(constant MtpEhConcatArgs& a [[buffer(0)]],
                            uint t [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint nt [[threads_per_threadgroup]]) {
    threadgroup float scratch[32];
    if (t >= a.n_tok) return;
    const uint N = a.n_embd;
    const uint hc_dim = a.hc * N;
    device const float* ep = a.embd + ulong(t) * N;
    device const float* hp = a.h_in + ulong(t) * hc_dim;

    float ess = 0.0f;
    for (uint i = tid; i < N; i += nt) {
        const float v = ep[i];
        ess += v * v;
    }
    const float einv = rsqrt(tg_sum(ess, scratch, tid, nt) / float(N) + a.eps);

    float hss = 0.0f;
    for (uint i = tid; i < hc_dim; i += nt) {
        const float v = hp[i];
        hss += v * v;
    }
    const float hinv = rsqrt(tg_sum(hss, scratch, tid, nt) / float(hc_dim) + a.eps);

    for (uint s = 0; s < a.hc; ++s) {
        device float* dst = a.eh_out + (ulong(t) * a.hc + s) * (2 * N);
        for (uint i = tid; i < N; i += nt) {
            dst[i] = ep[i] * einv * a.enorm[i];
            dst[N + i] = hp[ulong(s) * N + i] * hinv * a.hnorm[ulong(s) * N + i];
        }
    }
}

struct Q6kToNvfp4Args {
    device const uchar* w_q6k;
    device uchar* w_nvfp4;
    uint n_vocab;
    uint n_embd;
};

inline uchar float_to_ue4m3(float s) {
    if (s <= 0.0f) return 0u;
    if (s >= 448.0f) return 0x7Eu;
    if (s < 0x1p-6f) {
        const uint m = uint(rint(s * 512.0f));
        return uchar(min(m, 7u));
    }
    const uint bits = as_type<uint>(s);
    int e = int((bits >> 23) & 0xFFu) - 120;
    uint m = ((bits >> 20) & 7u) + ((bits >> 19) & 1u);
    if (m >= 8u) { m = 0u; ++e; }
    if (e <= 0) return 1u;
    if (e >= 15) return 0x7Eu;
    return uchar((uint(e) << 3) | m);
}

inline uchar quant_e2m1(float v) {
    const uchar sign = v < 0.0f ? 8u : 0u;
    const float a = fabs(v);
    uchar mag = 0u;
    if (a >= 5.0f) mag = 7u;
    else if (a >= 3.5f) mag = 6u;
    else if (a >= 2.5f) mag = 5u;
    else if (a >= 1.75f) mag = 4u;
    else if (a >= 1.25f) mag = 3u;
    else if (a >= 0.75f) mag = 2u;
    else if (a >= 0.25f) mag = 1u;
    return sign | mag;
}

kernel void k_q6k_to_nvfp4(constant Q6kToNvfp4Args& a [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint blk64 = gid.x;
    const uint row = gid.y;
    const uint n_blk64 = a.n_embd / 64;
    if (blk64 >= n_blk64 || row >= a.n_vocab) return;

    device const uchar* wrow = a.w_q6k + ulong(row) * row_bytes(W_Q6_K, a.n_embd);
    device uchar* dst = a.w_nvfp4 + ulong(row) * (ulong(n_blk64) * 36) + ulong(blk64) * 36;

    for (uint half32 = 0; half32 < 2; ++half32) {
        half4 h[8];
        load32_q6_k_half(wrow, blk64 * 2 + half32, h);
        for (uint sub = 0; sub < 2; ++sub) {
            float v[16];
            float amax = 0.0f;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                const float4 f = float4(h[sub * 4 + i]);
                v[i * 4 + 0] = f.x; v[i * 4 + 1] = f.y; v[i * 4 + 2] = f.z; v[i * 4 + 3] = f.w;
                amax = max(amax, max(max(fabs(f.x), fabs(f.y)), max(fabs(f.z), fabs(f.w))));
            }
            const uint s_idx = half32 * 2 + sub;
            const uchar sc_b = float_to_ue4m3(amax / 6.0f);
            dst[s_idx] = sc_b;
            const float sc = ue4m3_bits_to_float(sc_b);
            const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
            device uchar* qs = dst + 4 + s_idx * 8;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                qs[j] = quant_e2m1(v[j] * inv) | (quant_e2m1(v[j + 8] * inv) << 4);
            }
        }
    }
}
