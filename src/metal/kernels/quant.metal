#include <metal_stdlib>
using namespace metal;

enum WeightType : uint {
    W_F32 = 0,
    W_F16 = 1,
    W_Q8_0 = 8,
    W_Q5_K = 13,
    W_BF16 = 30,
    W_MXFP4 = 39,
    W_NVFP4 = 40,
};

inline float ue4m3_to_float(uchar x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int e = (x >> 3) & 0xF;
    const int m = x & 0x7;
    const float raw = e == 0 ? float(m) * 0x1p-9f : (1.0f + float(m) * 0.125f) * exp2(float(e - 7));
    return raw * 0.5f;
}

inline float bf16_to_float(ushort v) {
    return as_type<float>(uint(v) << 16);
}

inline ulong row_bytes(uint type, uint cols) {
    switch (type) {
        case W_Q8_0: return ulong(cols) / 32 * 34;
        case W_Q5_K: return ulong(cols) / 256 * 176;
        case W_MXFP4: return ulong(cols) / 32 * 17;
        case W_NVFP4: return ulong(cols) / 64 * 36;
        case W_F16:
        case W_BF16: return ulong(cols) * 2;
        default: return ulong(cols) * 4;
    }
}

inline uint load_u32_unaligned(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

inline void load16_q8_0(device const uchar* row, uint c, thread float4* o) {
    device const uchar* blk = row + (c >> 1) * 34;
    const float d = float(*(device const half*)blk);
    device const packed_char4* q = (device const packed_char4*)(blk + 2 + (c & 1) * 16);
    for (uint i = 0; i < 4; ++i) o[i] = float4(char4(q[i])) * d;
}

inline half4 e2m1x4(ushort4 n) {
    return as_type<half4>(ushort4(((n & 8) << 12) | ((n & 7) << 9)));
}

inline void load16_nvfp4(device const uchar* row, uint c, thread float4* o) {
    device const uchar* blk = row + (c >> 2) * 36;
    const uint s = c & 3;
    const float d = ue4m3_to_float(blk[s]) * 32768.0f;
    device const uint* qs = (device const uint*)(blk + 4 + s * 8);
    for (uint j = 0; j < 2; ++j) {
        const uint v = qs[j];
        const ushort4 lo = ushort4(v & 0xF, (v >> 8) & 0xF, (v >> 16) & 0xF, (v >> 24) & 0xF);
        const ushort4 hi = ushort4((v >> 4) & 0xF, (v >> 12) & 0xF, (v >> 20) & 0xF, v >> 28);
        o[j] = float4(e2m1x4(lo)) * d;
        o[2 + j] = float4(e2m1x4(hi)) * d;
    }
}

inline void q5k_scale_min(device const uchar* q, uint j, thread float& sc, thread float& mn) {
    if (j < 4) {
        sc = float(q[j] & 63);
        mn = float(q[j + 4] & 63);
    } else {
        sc = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        mn = float((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline void load16_q5_k(device const uchar* row, uint c, thread float4* o) {
    device const uchar* blk = row + (c >> 4) * 176;
    const uint within = c & 15;
    const uint sub = within >> 1;
    const uint l0 = (within & 1) * 16;
    const float d = float(*(device const half*)blk);
    const float dmin = float(*(device const half*)(blk + 2));
    float sc, mn;
    q5k_scale_min(blk + 4, sub, sc, mn);
    const float scale = d * sc;
    const float offset = dmin * mn;
    device const uchar* qh = blk + 16;
    device const uchar* ql = blk + 48 + (sub >> 1) * 32;
    const uint shift = (sub & 1) * 4;
    const uchar hbit = uchar(1u << sub);
    for (uint i = 0; i < 4; ++i) {
        float4 v;
        for (uint k = 0; k < 4; ++k) {
            const uint l = l0 + i * 4 + k;
            const uint q = ((ql[l] >> shift) & 0xF) + ((qh[l] & hbit) ? 16 : 0);
            v[k] = scale * float(q) - offset;
        }
        o[i] = v;
    }
}

inline void load16_mxfp4(device const uchar* row, uint c, thread float4* o) {
    device const uchar* blk = row + (c >> 1) * 17;
    const uint shift = (c & 1) * 4;
    const float d = as_type<float>(uint(blk[0]) << 23) * 16384.0f;
    for (uint i = 0; i < 4; ++i) {
        const uint q = load_u32_unaligned(blk + 1 + 4 * i) >> shift;
        const ushort4 n = ushort4(q & 0xF, (q >> 8) & 0xF, (q >> 16) & 0xF, (q >> 24) & 0xF);
        o[i] = float4(e2m1x4(n)) * d;
    }
}

inline void load16(uint type, device const uchar* row, uint c, thread float4* o) {
    switch (type) {
        case W_MXFP4: load16_mxfp4(row, c, o); return;
        case W_Q8_0: load16_q8_0(row, c, o); return;
        case W_NVFP4: load16_nvfp4(row, c, o); return;
        case W_Q5_K: load16_q5_k(row, c, o); return;
        case W_F16: {
            device const half4* p = (device const half4*)row + c * 4;
            for (uint i = 0; i < 4; ++i) o[i] = float4(p[i]);
            return;
        }
        case W_BF16: {
            device const ushort4* p = (device const ushort4*)row + c * 4;
            for (uint i = 0; i < 4; ++i) {
                const ushort4 b = p[i];
                o[i] = float4(bf16_to_float(b.x), bf16_to_float(b.y), bf16_to_float(b.z), bf16_to_float(b.w));
            }
            return;
        }
        default: {
            device const float4* p = (device const float4*)row + c * 4;
            for (uint i = 0; i < 4; ++i) o[i] = p[i];
            return;
        }
    }
}

inline uint unit_elems(uint type) {
    switch (type) {
        case W_F32: return 4;
        case W_MXFP4:
        case W_NVFP4: return 32;
        case W_Q5_K: return 16;
        default: return 8;
    }
}

inline float ue4m3_bits_to_float(uint x) {
    const uint e = (x >> 3) & 0xF;
    const uint m = x & 0x7;
    const float normal = as_type<float>(((e + 120) << 23) | (m << 20));
    const float v = e == 0 ? float(m) * 0x1p-9f : normal;
    return x == 0x7F ? 0.0f : v;
}

inline float4 e2m1_pair_bytes(uint v) {
    const uint a = (v & 0xF) | ((v & 0xF00) << 8);
    const uint b = ((v >> 16) & 0xF) | ((v >> 8) & 0xF0000);
    const uint ha = ((a & 0x00080008u) << 12) | ((a & 0x00070007u) << 9);
    const uint hb = ((b & 0x00080008u) << 12) | ((b & 0x00070007u) << 9);
    return float4(float2(as_type<half2>(ha)), float2(as_type<half2>(hb)));
}

inline float dot_unit_nvfp4(device const uchar* row, uint u, thread const float4* x) {
    device const uchar* blk = row + (u >> 1) * 36;
    const uint s = (u & 1) * 2;
    device const uint* qs = (device const uint*)(blk + 4 + s * 8);
    const uint4 q = uint4(qs[0], qs[1], qs[2], qs[3]);
    const float a0 = dot(e2m1_pair_bytes(q.x), x[0]) + dot(e2m1_pair_bytes(q.y), x[1]) +
                     dot(e2m1_pair_bytes(q.x >> 4), x[2]) + dot(e2m1_pair_bytes(q.y >> 4), x[3]);
    const float a1 = dot(e2m1_pair_bytes(q.z), x[4]) + dot(e2m1_pair_bytes(q.w), x[5]) +
                     dot(e2m1_pair_bytes(q.z >> 4), x[6]) + dot(e2m1_pair_bytes(q.w >> 4), x[7]);
    const ushort sc = *(device const ushort*)(blk + s);
    return (a0 * ue4m3_bits_to_float(sc & 0xFF) + a1 * ue4m3_bits_to_float(sc >> 8)) * 16384.0f;
}

inline float dot_unit_mxfp4(device const uchar* row, uint u, thread const float4* x) {
    device const uchar* blk = row + u * 17;
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint q = load_u32_unaligned(blk + 1 + 4 * i);
        acc += dot(e2m1_pair_bytes(q), x[i]) + dot(e2m1_pair_bytes(q >> 4), x[4 + i]);
    }
    const uint e = blk[0];
    return acc * (as_type<float>(e << 23) * 16384.0f);
}

inline float dot_unit_q8_0(device const uchar* row, uint u, thread const float4* x) {
    device const uchar* blk = row + (u >> 2) * 34;
    device const packed_char4* q = (device const packed_char4*)(blk + 2 + (u & 3) * 8);
    const float acc = dot(float4(char4(q[0])), x[0]) + dot(float4(char4(q[1])), x[1]);
    return acc * float(*(device const half*)blk);
}

inline float dot_unit_q5_k(device const uchar* row, uint u, thread const float4* x) {
    device const uchar* blk = row + (u >> 4) * 176;
    const uint within = u & 15;
    const uint sub = within >> 1;
    const uint l0 = (within & 1) * 16;
    float sc, mn;
    q5k_scale_min(blk + 4, sub, sc, mn);
    device const uchar* qh = blk + 16 + l0;
    device const uchar* ql = blk + 48 + (sub >> 1) * 32 + l0;
    const uint shift = (sub & 1) * 4;
    float qx = 0.0f, sx = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        float4 q;
        for (uint k = 0; k < 4; ++k) {
            const uint l = i * 4 + k;
            q[k] = float(((ql[l] >> shift) & 0xF) | (((qh[l] >> sub) & 1) << 4));
        }
        qx += dot(q, x[i]);
        sx += x[i].x + x[i].y + x[i].z + x[i].w;
    }
    return float(*(device const half*)blk) * sc * qx - float(*(device const half*)(blk + 2)) * mn * sx;
}

inline float dot_unit(uint type, device const uchar* row, uint u, thread const float4* x) {
    switch (type) {
        case W_F32: return dot(((device const float4*)row)[u], x[0]);
        case W_F16: {
            device const half4* p = (device const half4*)row + 2 * u;
            return dot(float4(p[0]), x[0]) + dot(float4(p[1]), x[1]);
        }
        case W_BF16: {
            device const ushort4* p = (device const ushort4*)row + 2 * u;
            float acc = 0.0f;
            for (uint i = 0; i < 2; ++i) {
                const uint4 b = uint4(p[i]) << 16;
                acc += dot(as_type<float4>(b), x[i]);
            }
            return acc;
        }
        case W_Q8_0: return dot_unit_q8_0(row, u, x);
        case W_NVFP4: return dot_unit_nvfp4(row, u, x);
        case W_MXFP4: return dot_unit_mxfp4(row, u, x);
        default: return dot_unit_q5_k(row, u, x);
    }
}

enum GluOp : uint {
    GLU_SWIGLU = 0,
    GLU_GEGLU = 1,
    GLU_SITU = 2,
};

inline float glu_apply(uint op, float g, float u, float alpha, float beta) {
    if (op == GLU_SWIGLU) return g / (1.0f + exp(-g)) * u;
    if (op == GLU_GEGLU) return 0.5f * g * (1.0f + precise::tanh(0.7978845608f * (g + 0.044715f * g * g * g))) * u;
    const float act = alpha * precise::tanh(g / alpha) / (1.0f + exp(-g));
    return act * (beta > 0.0f ? beta * precise::tanh(u / beta) : u);
}

inline float tg_sum(float v, threadgroup float* scratch, uint tid, uint n_threads) {
    v = simd_sum(v);
    if (tid % 32 == 0) scratch[tid / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint i = 0; i < (n_threads + 31) / 32; ++i) t += scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

enum KvQuant : uint {
    KVQ_NONE = 0,
    KVQ_ROTATE = 1,
    KVQ_TQ4 = 2,
};

constant constexpr uint KV_MAX_HEAD_DIM = 512;
constant float TQ4_LEVELS[16] = {-2.7326f, -2.0690f, -1.6181f, -1.2562f, -0.9424f, -0.6568f, -0.3881f, -0.1284f,
                                 0.1284f,  0.3881f,  0.6568f,  0.9424f,  1.2562f,  1.6181f,  2.0690f,  2.7326f};
constant float TQ4_BOUNDS[15] = {-2.4008f, -1.84355f, -1.43715f, -1.0993f, -0.7996f, -0.52245f, -0.25825f, 0.0f,
                                 0.25825f, 0.52245f,  0.7996f,   1.0993f,  1.43715f, 1.84355f,  2.4008f};

inline float tq_sign(uint i) {
    return (popcount(i * 0x9E3779B1u) & 1) ? -1.0f : 1.0f;
}

inline uint tq4_encode(float x) {
    uint c = x >= TQ4_BOUNDS[7] ? 8u : 0u;
    c += x >= TQ4_BOUNDS[c + 3] ? 4u : 0u;
    c += x >= TQ4_BOUNDS[c + 1] ? 2u : 0u;
    c += x >= TQ4_BOUNDS[c] ? 1u : 0u;
    return c;
}

inline float4 tq4_decode4(ushort b) {
    return float4(TQ4_LEVELS[b & 15], TQ4_LEVELS[(b >> 4) & 15], TQ4_LEVELS[(b >> 8) & 15], TQ4_LEVELS[b >> 12]);
}

inline void tg_fwht(threadgroup float* v, uint n, uint tid, uint nt) {
    for (uint h = 1; h < n; h <<= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p = tid; p < n / 2; p += nt) {
            const uint i = ((p & ~(h - 1)) << 1) | (p & (h - 1));
            const float x = v[i], y = v[i + h];
            v[i] = x + y;
            v[i + h] = x - y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
