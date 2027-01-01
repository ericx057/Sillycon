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

struct GemmDesc {
    device const uchar* w;
    device const float* x;
    device float* y;
    device const float* bias;
    device const uint* row_map;
    device const uint* expert_off;
    device const float* mat_scale;
    ulong mat_stride;
    uint rows;
    uint cols;
    uint n_tok;
    uint x_stride;
    uint y_stride;
    uint accumulate;
    float out_scale;
    uint tile0;
    uint row_tiles;
    uint wtype;
    uint x_div;
    uint y_map;
    uint n_mats;
    uint flags;
    device const uint* moe_tiles;
};

struct GemmArgs {
    uint n_desc;
    uint _pad[3];
    GemmDesc d[4];
};

constant constexpr uint GM_BM = 64;
constant constexpr uint GM_BN = 64;
constant constexpr uint GM_BK = 32;
constant constexpr uint GM_THREADS = 256;
constant bool FC_XHALF [[function_constant(3)]];
constant constexpr uint GM_GLU = 1;
constant constexpr uint GM_YHALF = 4;

inline uint gm_blk(uint r, uint k) {
    return ((r >> 3) * (GM_BK / 8) + (k >> 3)) * 64 + (r & 7) * 8 + (k & 7);
}

inline void gm_store4(threadgroup half4* dst, thread const float4* v, bool ok) {
    if (ok) {
        dst[0] = half4(v[0]);
        dst[1] = half4(v[1]);
        dst[16] = half4(v[2]);
        dst[17] = half4(v[3]);
    } else {
        dst[0] = half4(0.0h);
        dst[1] = half4(0.0h);
        dst[16] = half4(0.0h);
        dst[17] = half4(0.0h);
    }
}

inline void gm_store4h(threadgroup half4* dst, thread const half4* h) {
    dst[0] = h[0];
    dst[1] = h[1];
    dst[16] = h[2];
    dst[17] = h[3];
}

inline void gm_load_a(device const uchar* wrow, uint k0, uint lc, thread half4* h) {
    if (FC_WTYPE == W_Q8_0) {
        device const uchar* blk = wrow + (k0 >> 5) * 34;
        const half dd = *(device const half*)blk;
        device const packed_char4* q = (device const packed_char4*)(blk + 2 + lc * 16);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) h[i] = half4(char4(q[i])) * dd;
    } else if (FC_WTYPE == W_NVFP4) {
        load16_nvfp4_half(wrow, (k0 >> 4) + lc, h);
    } else if (FC_WTYPE == W_F16) {
        device const half4* p = (device const half4*)wrow + ((k0 >> 4) + lc) * 4;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) h[i] = p[i];
    } else if (FC_WTYPE == W_BF16) {
        device const ushort4* p = (device const ushort4*)wrow + ((k0 >> 4) + lc) * 4;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) h[i] = half4(as_type<float4>(uint4(p[i]) << 16));
    } else {
        float4 v[4];
        load16(FC_WTYPE, wrow, (k0 >> 4) + lc, v);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) h[i] = half4(v[i]);
    }
}

inline void gm_store8_h(threadgroup half4* dst, thread const half4* v, bool ok) {
    if (ok) {
        dst[0] = v[0];
        dst[1] = v[1];
        dst[16] = v[2];
        dst[17] = v[3];
        dst[32] = v[4];
        dst[33] = v[5];
        dst[48] = v[6];
        dst[49] = v[7];
    } else {
        dst[0] = half4(0.0h);
        dst[1] = half4(0.0h);
        dst[16] = half4(0.0h);
        dst[17] = half4(0.0h);
        dst[32] = half4(0.0h);
        dst[33] = half4(0.0h);
        dst[48] = half4(0.0h);
        dst[49] = half4(0.0h);
    }
}

template <uint NJ = 2>
inline void gm_mma(thread simdgroup_float8x8* acc, threadgroup const half* sa, threadgroup const half* sb,
                   uint sr, uint sc) {
    #pragma unroll
    for (uint kk = 0; kk < GM_BK; kk += 8) {
        simdgroup_half8x8 ma[4], mb[NJ];
        simdgroup_barrier(mem_flags::mem_none);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], sa + gm_blk(sr + i * 8, kk), 8);
        simdgroup_barrier(mem_flags::mem_none);
        #pragma unroll
        for (uint j = 0; j < NJ; ++j) simdgroup_load(mb[j], sb + gm_blk(sc + j * 8, kk), 8, 0, true);
        simdgroup_barrier(mem_flags::mem_none);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < NJ; ++j) simdgroup_multiply_accumulate(acc[i * 2 + j], ma[i], mb[j], acc[i * 2 + j]);
        }
    }
}

inline uint find_gemm_desc(constant GemmArgs& a, uint tg) {
    uint lo = 0, hi = a.n_desc;
    while (lo + 1 < hi) {
        const uint mid = (lo + hi) >> 1;
        if (tg >= a.d[mid].tile0) lo = mid;
        else hi = mid;
    }
    return lo;
}

kernel void k_gemm(constant GemmArgs& a [[buffer(0)]],
                   uint2 tgp [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]]) {
    // 16 KB threadgroup buffer: aliases two 8 KB ping-pong (sa, sb) stages during K-loop,
    // then stores the 64x64 float output tile in the epilogue (zero extra SRAM).
    threadgroup float shared[GM_BM * GM_BN];
    constexpr uint STAGE_HALFS = (GM_BM + GM_BN) * GM_BK;
    threadgroup half* sa0 = (threadgroup half*)shared;
    threadgroup half* sb0 = sa0 + GM_BM * GM_BK;
    threadgroup half* sa1 = sa0 + STAGE_HALFS;
    threadgroup half* sb1 = sa1 + GM_BM * GM_BK;

    const uint di = find_gemm_desc(a, tgp.x);
    constant GemmDesc& d = a.d[di];

    uint r0, mat, t0, base, n_tok;
    if (d.moe_tiles) {
        const uint packed = d.moe_tiles[tgp.y];
        mat = packed >> 16;
        t0 = packed & 0xFFFFu;
        base = d.expert_off[mat];
        n_tok = d.expert_off[mat + 1] - base;
        r0 = (tgp.x - d.tile0) * GM_BM;
    } else {
        const uint local = tgp.x - d.tile0;
        r0 = (local % d.row_tiles) * ((d.flags & GM_GLU) ? GM_BM / 2 : GM_BM);
        const uint col_tile = local / d.row_tiles;
        const uint tok_tiles = (d.n_tok + GM_BN - 1) / GM_BN;
        mat = d.n_mats ? col_tile / tok_tiles : 0;
        t0 = (col_tile - mat * tok_tiles) * GM_BN;
        base = d.n_mats ? d.expert_off[mat] : 0;
        n_tok = d.n_mats ? d.expert_off[mat + 1] - base : d.n_tok;
        if (t0 >= n_tok) return;
    }

    device const uchar* wmat = d.w + ulong(mat) * d.mat_stride;
    const ulong rb = row_bytes(FC_WTYPE, d.cols);

    const bool use_load32 = (FC_WTYPE == W_MXFP4 || FC_WTYPE == W_Q4_K || FC_WTYPE == W_Q5_K ||
                             FC_WTYPE == W_Q6_K || FC_WTYPE == W_IQ2_XS || FC_WTYPE == W_IQ2_S ||
                             FC_WTYPE == W_IQ3_XXS || FC_WTYPE == W_IQ3_S || FC_WTYPE == W_IQ4_NL ||
                             FC_WTYPE == W_IQ4_XS);
    const bool loads_a = tid < GM_THREADS / 2;
    const uint lid = tid & (GM_THREADS / 2 - 1);
    const uint lr = use_load32 ? (tid & 63) : (lid >> 1);
    const uint lc = lid & 1;
    const bool glu = (d.flags & GM_GLU) != 0;
    const uint ar = glu ? (lr & (GM_BM / 2 - 1)) : lr;
    device const uchar* wsrc = glu && lr >= GM_BM / 2 ? wmat + d.mat_stride : wmat;
    device const uchar* wrow = wsrc + ulong(min(r0 + ar, d.rows - 1)) * rb;

    const uint lt = lid >> 1;
    const uint lk = (lid & 1) * 16;
    const uint xi = base + min(t0 + lt, n_tok - 1);
    const uint xr = d.x_div ? d.row_map[xi] / d.x_div : xi;
    device const float4* xrow = (device const float4*)(d.x + ulong(xr) * d.x_stride + lk);
    device const half4* xrow_h = (device const half4*)((device const half*)d.x + ulong(xr) * d.x_stride + lk);

    const uint sa_off = gm_blk(lr, use_load32 ? 0 : lc * 16);
    const uint sb_off = gm_blk(lt, lk);

    const uint sr = (sg & 1) * 32, sc = (sg >> 1) * 16;
    const uint live = t0 + sc >= n_tok ? 0 : (t0 + sc + 8 >= n_tok ? 1 : 2);
    simdgroup_float8x8 acc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (d.cols > 0u) {
        // Prologue: stage tile k0 = 0 into buffer 0
        if (use_load32) {
            if (tid < 64) {
                half4 tmp[8];
                load32_half(FC_WTYPE, wrow, 0u, tmp);
                gm_store8_h((threadgroup half4*)(sa0 + sa_off), tmp, true);
            } else if (!loads_a) {
                threadgroup half4* sb_w = (threadgroup half4*)(sb0 + sb_off);
                sb_w[0] = FC_XHALF ? xrow_h[0] : half4(xrow[0]);
                sb_w[1] = FC_XHALF ? xrow_h[1] : half4(xrow[1]);
                sb_w[16] = FC_XHALF ? xrow_h[2] : half4(xrow[2]);
                sb_w[17] = FC_XHALF ? xrow_h[3] : half4(xrow[3]);
            }
        } else {
            half4 h[4];
            if (loads_a) {
                gm_load_a(wrow, 0u, lc, h);
                gm_store4h((threadgroup half4*)(sa0 + sa_off), h);
            } else {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) h[i] = FC_XHALF ? xrow_h[i] : half4(xrow[i]);
                gm_store4h((threadgroup half4*)(sb0 + sb_off), h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Software-pipelined ping-pong main loop: 1 barrier per K-tile, overlaps next load with current MMA
        uint stage = 0u;
        for (uint k0 = 0; k0 < d.cols; k0 += GM_BK) {
            const uint next_k = k0 + GM_BK;
            const bool has_next = next_k < d.cols;
            threadgroup half* sa_cur = stage ? sa1 : sa0;
            threadgroup half* sb_cur = stage ? sb1 : sb0;
            threadgroup half* sa_nxt = stage ? sa0 : sa1;
            threadgroup half* sb_nxt = stage ? sb0 : sb1;

            if (use_load32) {
                half4 tmp[8];
                if (has_next) {
                    if (tid < 64) {
                        load32_half(FC_WTYPE, wrow, next_k >> 5, tmp);
                    } else if (!loads_a) {
                        const uint base4 = next_k >> 2;
                        #pragma unroll
                        for (uint i = 0; i < 4; ++i) tmp[i] = FC_XHALF ? xrow_h[base4 + i] : half4(xrow[base4 + i]);
                    }
                }
                if (live == 2) {
                    gm_mma(acc, sa_cur, sb_cur, sr, sc);
                } else if (live == 1) {
                    gm_mma<1>(acc, sa_cur, sb_cur, sr, sc);
                }
                if (has_next) {
                    if (tid < 64) {
                        gm_store8_h((threadgroup half4*)(sa_nxt + sa_off), tmp, true);
                    } else if (!loads_a) {
                        threadgroup half4* sb_w = (threadgroup half4*)(sb_nxt + sb_off);
                        sb_w[0] = tmp[0];
                        sb_w[1] = tmp[1];
                        sb_w[16] = tmp[2];
                        sb_w[17] = tmp[3];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    stage ^= 1u;
                }
            } else {
                half4 h[4];
                if (has_next) {
                    if (loads_a) {
                        gm_load_a(wrow, next_k, lc, h);
                    } else {
                        const uint base4 = next_k >> 2;
                        #pragma unroll
                        for (uint i = 0; i < 4; ++i) h[i] = FC_XHALF ? xrow_h[base4 + i] : half4(xrow[base4 + i]);
                    }
                }
                if (live == 2) {
                    gm_mma(acc, sa_cur, sb_cur, sr, sc);
                } else if (live == 1) {
                    gm_mma<1>(acc, sa_cur, sb_cur, sr, sc);
                }
                if (has_next) {
                    threadgroup half4* dst_nxt = loads_a
                        ? (threadgroup half4*)(sa_nxt + sa_off)
                        : (threadgroup half4*)(sb_nxt + sb_off);
                    gm_store4h(dst_nxt, h);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    stage ^= 1u;
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i * 2 + j], shared + (sc + j * 8) * GM_BM + sr + i * 8, GM_BM, 0, true);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (glu) {
        constexpr uint HB = GM_BM / 2;
        for (uint e = tid; e < HB * GM_BN; e += GM_THREADS) {
            const uint t = e / HB, r = e % HB;
            if (t0 + t >= n_tok || r0 + r >= d.rows) continue;
            const float g = shared[t * GM_BM + r], u = shared[t * GM_BM + HB + r];
            const float v = g / (1.0f + exp2(-g * 1.4426950408889634f)) * u;
            const ulong yi = ulong(t0 + t) * d.y_stride + r0 + r;
            if (d.flags & GM_YHALF) {
                ((device half*)d.y)[yi] = half(v);
            } else {
                d.y[yi] = v;
            }
        }
        return;
    }
    const float ms = d.mat_scale ? d.mat_scale[mat] : 1.0f;
    for (uint e = tid; e < GM_BM * GM_BN; e += GM_THREADS) {
        const uint t = e / GM_BM, r = e % GM_BM;
        if (t0 + t >= n_tok || r0 + r >= d.rows) continue;
        float v = shared[e] * ms;
        if (d.bias) v += d.bias[r0 + r];
        if (d.out_scale != 0.0f) v *= d.out_scale;
        const uint yi = base + t0 + t;
        const uint yr = d.y_map ? d.row_map[yi] : yi;
        device float* y = d.y + ulong(yr) * d.y_stride + r0 + r;
        *y = d.accumulate ? *y + v : v;
    }
}

kernel void k_gemm_bn32(constant GemmArgs& a [[buffer(0)]],
                        uint2 tgp [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BN32 = 32;
    constexpr uint TH32 = 128;
    constexpr uint STAGE_HALFS32 = (GM_BM + BN32) * GM_BK;
    // 12 KB threadgroup buffer: aliases two 6 KB ping-pong stages during K-loop,
    // and holds the 8 KB (64x32 float) output tile in the epilogue.
    threadgroup float shared[STAGE_HALFS32];
    threadgroup half* sa0 = (threadgroup half*)shared;
    threadgroup half* sb0 = sa0 + GM_BM * GM_BK;
    threadgroup half* sa1 = sa0 + STAGE_HALFS32;
    threadgroup half* sb1 = sa1 + GM_BM * GM_BK;

    const uint di = find_gemm_desc(a, tgp.x);
    constant GemmDesc& d = a.d[di];

    uint r0, mat, t0, base, n_tok;
    if (d.moe_tiles) {
        const uint packed = d.moe_tiles[tgp.y];
        mat = packed >> 16;
        t0 = packed & 0xFFFFu;
        base = d.expert_off[mat];
        n_tok = d.expert_off[mat + 1] - base;
        r0 = (tgp.x - d.tile0) * GM_BM;
    } else {
        const uint local = tgp.x - d.tile0;
        r0 = (local % d.row_tiles) * GM_BM;
        const uint col_tile = local / d.row_tiles;
        const uint tok_tiles = (d.n_tok + BN32 - 1) / BN32;
        mat = d.n_mats ? col_tile / tok_tiles : 0;
        t0 = (col_tile - mat * tok_tiles) * BN32;
        base = d.n_mats ? d.expert_off[mat] : 0;
        n_tok = d.n_mats ? d.expert_off[mat + 1] - base : d.n_tok;
        if (t0 >= n_tok) return;
    }

    device const uchar* wmat = d.w + ulong(mat) * d.mat_stride;
    const ulong rb = row_bytes(FC_WTYPE, d.cols);

    const uint lr = tid & 63;
    const bool a_ok = r0 + lr < d.rows;
    device const uchar* wrow = wmat + ulong(min(r0 + lr, d.rows - 1)) * rb;

    const uint lt = (tid & 63) >> 1;
    const uint lk = (tid & 1) * 16;
    const bool b_ok = t0 + lt < n_tok;
    const uint xi = base + min(t0 + lt, n_tok - 1);
    const uint xr = d.x_div ? d.row_map[xi] / d.x_div : xi;
    device const float4* xrow = (device const float4*)(d.x + ulong(xr) * d.x_stride + lk);
    device const half4* xrow_h = (device const half4*)((device const half*)d.x + ulong(xr) * d.x_stride + lk);

    const uint sa_off = gm_blk(lr, 0);
    const uint sb_off = gm_blk(lt, lk);

    const uint sr = (sg & 1) * 32, sc = (sg >> 1) * 16;
    const uint live = t0 + sc >= n_tok ? 0 : (t0 + sc + 8 >= n_tok ? 1 : 2);
    simdgroup_float8x8 acc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (d.cols > 0u) {
        if (tid < 64) {
            half4 tmp[8];
            if (a_ok) load32_half(FC_WTYPE, wrow, 0u, tmp);
            gm_store8_h((threadgroup half4*)(sa0 + sa_off), tmp, a_ok);
        } else {
            threadgroup half4* sb_w = (threadgroup half4*)(sb0 + sb_off);
            if (b_ok) {
                sb_w[0] = FC_XHALF ? xrow_h[0] : half4(xrow[0]);
                sb_w[1] = FC_XHALF ? xrow_h[1] : half4(xrow[1]);
                sb_w[16] = FC_XHALF ? xrow_h[2] : half4(xrow[2]);
                sb_w[17] = FC_XHALF ? xrow_h[3] : half4(xrow[3]);
            } else {
                sb_w[0] = half4(0.0h); sb_w[1] = half4(0.0h); sb_w[16] = half4(0.0h); sb_w[17] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint stage = 0u;
        for (uint k0 = 0; k0 < d.cols; k0 += GM_BK) {
            const uint next_k = k0 + GM_BK;
            const bool has_next = next_k < d.cols;
            threadgroup half* sa_cur = stage ? sa1 : sa0;
            threadgroup half* sb_cur = stage ? sb1 : sb0;
            threadgroup half* sa_nxt = stage ? sa0 : sa1;
            threadgroup half* sb_nxt = stage ? sb0 : sb1;

            half4 tmp[8];
            if (has_next) {
                if (tid < 64) {
                    if (a_ok) load32_half(FC_WTYPE, wrow, next_k >> 5, tmp);
                } else if (b_ok) {
                    const uint base4 = next_k >> 2;
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) tmp[i] = FC_XHALF ? xrow_h[base4 + i] : half4(xrow[base4 + i]);
                }
            }
            if (live == 2) {
                gm_mma(acc, sa_cur, sb_cur, sr, sc);
            } else if (live == 1) {
                gm_mma<1>(acc, sa_cur, sb_cur, sr, sc);
            }
            if (has_next) {
                if (tid < 64) {
                    gm_store8_h((threadgroup half4*)(sa_nxt + sa_off), tmp, a_ok);
                } else {
                    threadgroup half4* sb_w = (threadgroup half4*)(sb_nxt + sb_off);
                    if (b_ok) {
                        sb_w[0] = tmp[0]; sb_w[1] = tmp[1]; sb_w[16] = tmp[2]; sb_w[17] = tmp[3];
                    } else {
                        sb_w[0] = half4(0.0h); sb_w[1] = half4(0.0h); sb_w[16] = half4(0.0h); sb_w[17] = half4(0.0h);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                stage ^= 1u;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i * 2 + j], shared + (sc + j * 8) * GM_BM + sr + i * 8, GM_BM, 0, true);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ms = d.mat_scale ? d.mat_scale[mat] : 1.0f;
    for (uint e = tid; e < GM_BM * BN32; e += TH32) {
        const uint t = e / GM_BM, r = e % GM_BM;
        if (t0 + t >= n_tok || r0 + r >= d.rows) continue;
        float v = shared[e] * ms;
        if (d.bias) v += d.bias[r0 + r];
        if (d.out_scale != 0.0f) v *= d.out_scale;
        const uint yi = base + t0 + t;
        const uint yr = d.y_map ? d.row_map[yi] : yi;
        device float* y = d.y + ulong(yr) * d.y_stride + r0 + r;
        *y = d.accumulate ? *y + v : v;
    }
}
