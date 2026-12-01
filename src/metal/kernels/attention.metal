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
    uint _pad;
};

constant constexpr uint ATTN_SG = 4;
constant constexpr uint ATTN_MAX_D4 = 4;

kernel void k_attn_decode(constant AttnArgs& a [[buffer(0)]],
                          uint2 tgp [[threadgroup_position_in_grid]],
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
    device const float4* qp = (device const float4*)(a.q + h * a.head_dim);
    for (uint i = 0; i < ATTN_MAX_D4; ++i) q[i] = lane + 32 * i < d4 ? qp[lane + 32 * i] : 0.0f;
    device const float* coef = a.rel_coef ? a.rel_coef + h * a.n_rel : nullptr;

    const uint n_pos = a.pos - a.start + 1;
    const uint per = (n_pos + a.n_split - 1) / a.n_split;
    const uint p_begin = a.start + split * per;
    const uint p_end = min(a.pos + 1, p_begin + per);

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
        const uint dist = a.pos - p;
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
    device float* out = a.partial + (ulong(h) * a.n_split + split) * stride;
    for (uint i = 0; i < ATTN_MAX_D4; ++i) {
        if (lane + 32 * i < d4) ((device float4*)out)[lane + 32 * i] = ot[i];
    }
    if (lane == 0) {
        out[a.head_dim] = mt;
        out[a.head_dim + 1] = lt;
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
    uint _pad;
};

kernel void k_attn_reduce(constant AttnReduceArgs& a [[buffer(0)]],
                          uint h [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint nt [[threads_per_threadgroup]]) {
    const uint stride = a.head_dim + 4;
    device const float* base = a.partial + ulong(h) * a.n_split * stride;
    const float sink = a.sink ? a.sink[h] : -INFINITY;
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
