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
    uint _pad;
};

constant constexpr uint ATTN_SG = 4;
constant constexpr uint ATTN_MAX_D4 = 4;

kernel void k_attn_decode(constant AttnArgs& a [[buffer(0)]],
                          uint3 tgp [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm_m[ATTN_SG];
    threadgroup float sm_l[ATTN_SG];
    threadgroup float4 sm_o[ATTN_SG][32 * ATTN_MAX_D4];

    const uint h = tgp.x;
    const uint split = tgp.y;
    const uint kvh = h / (a.n_head / a.n_head_kv);
    const uint d4 = a.head_dim / 4;
    const uint kv_stride = a.n_head_kv * a.head_dim;

    float4 q[ATTN_MAX_D4];
    const uint z = tgp.z;
    const uint pos = a.pos + z;
    const uint start = a.window && pos + 1 > a.window ? pos + 1 - a.window : a.start;
    device const float4* qp = (device const float4*)(a.q + (ulong(z) * a.n_head + h) * a.head_dim);
    for (uint i = 0; i < ATTN_MAX_D4; ++i) q[i] = lane + 32 * i < d4 ? qp[lane + 32 * i] : 0.0f;
    device const float* coef = a.rel_coef ? a.rel_coef + (ulong(z) * a.n_head + h) * a.n_rel : nullptr;

    const uint n_pos = pos - start + 1;
    const uint per = (n_pos + a.n_split - 1) / a.n_split;
    const uint p_begin = start + split * per;
    const uint p_end = min(pos + 1, p_begin + per);

    float m = -INFINITY, l = 0.0f;
    float4 o[ATTN_MAX_D4] = {0.0f};
    for (uint p = p_begin + sg; p < p_end; p += ATTN_SG) {
        const ulong slot = ulong(a.ring ? p % a.ring : p);
        const ulong base = slot * kv_stride + kvh * a.head_dim;
        const ulong row = slot * a.n_head_kv + kvh;
        device const half4* kp = (device const half4*)(a.k_cache + base);
        device const ushort* kq = (device const ushort*)((device const uchar*)a.k_cache + row * (a.head_dim / 2));
        float s = 0.0f;
        #pragma unroll
        for (uint i = 0; i < ATTN_MAX_D4; ++i) {
            if (lane + 32 * i < d4) {
                s += dot(q[i], a.kv_quant ? tq4_decode4(kq[lane + 32 * i]) : float4(kp[lane + 32 * i]));
            }
        }
        s = simd_sum(s) * a.scale * (a.kv_quant ? float(a.k_scale[row]) : 1.0f);
        const uint dist = pos - p;
        if (coef && dist < a.rel_extent) {
            device const float* rt = a.rel_table + dist * a.n_rel;
            float b = 0.0f;
            for (uint i = 0; i < a.n_rel; ++i) b += rt[i] * coef[i];
            s += b;
        }
        const float m_new = max(m, s);
        const float corr = exp(m - m_new);
        const float pe = exp(s - m_new);
        device const half4* vp = (device const half4*)(a.v_cache + base);
        device const ushort* vq = (device const ushort*)((device const uchar*)a.v_cache + row * (a.head_dim / 2));
        const float pv = a.kv_quant ? pe * float(a.v_scale[row]) : pe;
        #pragma unroll
        for (uint i = 0; i < ATTN_MAX_D4; ++i) {
            if (lane + 32 * i < d4) {
                o[i] = o[i] * corr + pv * (a.kv_quant ? tq4_decode4(vq[lane + 32 * i]) : float4(vp[lane + 32 * i]));
            }
        }
        l = l * corr + pe;
        m = m_new;
    }
    if (lane == 0) {
        sm_m[sg] = m;
        sm_l[sg] = l;
    }
    for (uint i = 0; i < ATTN_MAX_D4; ++i) sm_o[sg][lane + 32 * i] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;

    float mt = sm_m[0];
    for (uint i = 1; i < ATTN_SG; ++i) mt = max(mt, sm_m[i]);
    float lt = 0.0f;
    float4 ot[ATTN_MAX_D4] = {0.0f};
    for (uint g = 0; g < ATTN_SG; ++g) {
        const float c = sm_m[g] == -INFINITY ? 0.0f : exp(sm_m[g] - mt);
        lt += sm_l[g] * c;
        for (uint i = 0; i < ATTN_MAX_D4; ++i) ot[i] += sm_o[g][lane + 32 * i] * c;
    }
    const uint stride = a.head_dim + 4;
    device float* out = a.partial + ((ulong(z) * a.n_head + h) * a.n_split + split) * stride;
    for (uint i = 0; i < ATTN_MAX_D4; ++i) {
        if (lane + 32 * i < d4) ((device float4*)out)[lane + 32 * i] = ot[i];
    }
    if (lane == 0) {
        out[a.head_dim] = mt;
        out[a.head_dim + 1] = lt;
    }
}

constant uint FC_HEAD_DIM [[function_constant(2)]];
constant constexpr uint FA_BQ = 8;
constant constexpr uint FA_BK = 64;
constant constexpr uint FA_MAX_D = 128;
constant constexpr uint FA_SG = 4;
constant constexpr uint FA_THREADS = FA_SG * 32;
constant constexpr uint FA_KT_PER_SG = FA_BK / 8 / FA_SG;
constant constexpr uint FA_ROWS_PER_SG = FA_BQ / FA_SG;
constant constexpr uint FA_MAX_CT = FA_MAX_D / 8 / FA_SG;
constant constexpr uint FA_MAX_REL = 16;

inline float fa_rel(constant AttnArgs& a, uint dist, thread const float* cf) {
    if (dist >= a.rel_extent) return 0.0f;
    device const float* rt = a.rel_table + ulong(dist) * a.n_rel;
    float b = 0.0f;
    for (uint i = 0; i < a.n_rel; ++i) b += rt[i] * cf[i];
    return b;
}

inline uint fa_lo(constant AttnArgs& a, uint pos) {
    return a.window && pos + 1 > a.window ? pos + 1 - a.window : a.start;
}

inline device const half* fa_tile(constant AttnArgs& a, device const half* cache, uint p, uint kvh) {
    const ulong slot = a.ring ? p % a.ring : p;
    return cache + slot * a.n_head_kv * a.head_dim + kvh * a.head_dim;
}

kernel void k_attn_prefill(constant AttnArgs& a [[buffer(0)]],
                           uint2 tgp [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half sq[FA_BQ * FA_MAX_D];
    threadgroup float ss[FA_BQ * FA_BK];
    threadgroup half sp[FA_BQ * FA_BK];
    threadgroup float sd[64];
    threadgroup float so[FA_BQ * FA_MAX_D];

    const uint hd = FC_HEAD_DIM;
    const uint h = tgp.y, q0 = tgp.x * FA_BQ;
    const uint kvh = h / (a.n_head / a.n_head_kv);
    const uint ld = a.n_head_kv * hd;
    const uint nq = min(FA_BQ, a.n_tok - q0);
    const uint hi = a.pos + q0 + nq - 1;
    const uint lo = fa_lo(a, a.pos + q0);
    const uint n_kt = hd / 8, n_ct = n_kt / FA_SG;
    const uint col0 = sg * n_ct;

    for (uint e = tid; e < FA_BQ * hd; e += FA_THREADS) {
        const uint r = e / hd;
        sq[e] = r < nq ? half(a.q[(ulong(q0 + r) * a.n_head + h) * hd + e % hd] * a.scale) : 0.0h;
    }
    if (tid < 64) sd[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o[FA_MAX_CT];
    #pragma unroll
    for (uint j = 0; j < FA_MAX_CT; ++j) o[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m[FA_ROWS_PER_SG], l[FA_ROWS_PER_SG];
    float cf[FA_ROWS_PER_SG][FA_MAX_REL];
    const bool rel = a.rel_coef != 0;
    #pragma unroll
    for (uint i = 0; i < FA_ROWS_PER_SG; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
        const uint r = sg * FA_ROWS_PER_SG + i;
        for (uint j = 0; j < FA_MAX_REL; ++j) {
            cf[i][j] = rel && r < nq && j < a.n_rel ? a.rel_coef[(ulong(q0 + r) * a.n_head + h) * a.n_rel + j] : 0.0f;
        }
    }

    for (uint kb = lo & ~(FA_BK - 1); kb <= hi; kb += FA_BK) {
        #pragma unroll
        for (uint t = 0; t < FA_KT_PER_SG; ++t) {
            const uint kt = sg * FA_KT_PER_SG + t;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (kb + kt * 8 <= hi && kb + kt * 8 + 7 >= lo) {
                device const half* kp = fa_tile(a, a.k_cache, kb + kt * 8, kvh);
                #pragma unroll
                for (uint k = 0; k < FA_MAX_D / 8; ++k) {
                    if (k >= n_kt) break;
                    simdgroup_half8x8 mq, mk;
                    simdgroup_load(mq, sq + k * 8, hd);
                    simdgroup_load(mk, kp + k * 8, ld, 0, true);
                    simdgroup_multiply_accumulate(acc, mq, mk, acc);
                }
            }
            simdgroup_store(acc, ss + kt * 8, FA_BK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint i = 0; i < FA_ROWS_PER_SG; ++i) {
            const uint r = sg * FA_ROWS_PER_SG + i;
            const uint qpos = a.pos + q0 + r, qlo = fa_lo(a, qpos);
            const uint p0 = kb + lane, p1 = p0 + 32;
            const bool ok0 = r < nq && p0 <= qpos && p0 >= qlo;
            const bool ok1 = r < nq && p1 <= qpos && p1 >= qlo;
            float s0 = ok0 ? ss[r * FA_BK + lane] : -INFINITY;
            float s1 = ok1 ? ss[r * FA_BK + lane + 32] : -INFINITY;
            if (rel) {
                if (ok0) s0 += fa_rel(a, qpos - p0, cf[i]);
                if (ok1) s1 += fa_rel(a, qpos - p1, cf[i]);
            }
            const float m_new = max(m[i], simd_max(max(s0, s1)));
            const bool empty = m_new == -INFINITY;
            const float corr = empty ? 1.0f : exp(m[i] - m_new);
            const float e0 = empty ? 0.0f : exp(s0 - m_new);
            const float e1 = empty ? 0.0f : exp(s1 - m_new);
            l[i] = l[i] * corr + simd_sum(e0 + e1);
            m[i] = m_new;
            sp[r * FA_BK + lane] = half(e0);
            sp[r * FA_BK + lane + 32] = half(e1);
            if (lane == 0) sd[r * 9] = corr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dg;
        simdgroup_load(dg, sd, 8);
        #pragma unroll
        for (uint j = 0; j < FA_MAX_CT; ++j) {
            if (j < n_ct) simdgroup_multiply(o[j], dg, o[j]);
        }
        #pragma unroll
        for (uint kk = 0; kk < FA_BK / 8; ++kk) {
            simdgroup_half8x8 mp;
            simdgroup_load(mp, sp + kk * 8, FA_BK);
            device const half* vp = fa_tile(a, a.v_cache, kb + kk * 8, kvh);
            #pragma unroll
            for (uint j = 0; j < FA_MAX_CT; ++j) {
                if (j >= n_ct) break;
                simdgroup_half8x8 mv;
                simdgroup_load(mv, vp + (col0 + j) * 8, ld);
                simdgroup_multiply_accumulate(o[j], mp, mv, o[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint j = 0; j < FA_MAX_CT; ++j) {
        if (j < n_ct) simdgroup_store(o[j], so + (col0 + j) * 8, hd);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint stride = hd + 4;
    for (uint e = tid; e < nq * hd; e += FA_THREADS) {
        const uint r = e / hd;
        a.partial[(ulong(q0 + r) * a.n_head + h) * stride + e % hd] = so[e];
    }
    if (lane == 0) {
        #pragma unroll
        for (uint i = 0; i < FA_ROWS_PER_SG; ++i) {
            const uint r = sg * FA_ROWS_PER_SG + i;
            if (r >= nq) continue;
            device float* out = a.partial + (ulong(q0 + r) * a.n_head + h) * stride;
            out[hd] = m[i];
            out[hd + 1] = l[i];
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
    for (uint d = tid; d < a.head_dim; d += nt) {
        float o = 0.0f;
        for (uint s = 0; s < a.n_split; ++s) {
            const float ms = base[s * stride + a.head_dim];
            if (ms != -INFINITY) o += base[s * stride + d] * exp(ms - m);
        }
        o = l > 0.0f ? o / l : 0.0f;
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
