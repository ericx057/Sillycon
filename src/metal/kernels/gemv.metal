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

struct GemvDesc {
    device const uchar* w;
    device const float* x;
    device float* y;
    device const int* ids;
    device const float* mat_scale;
    ulong mat_stride;
    uint rows;
    uint cols;
    uint type;
    uint tile0;
    uint n_mats;
    uint x_stride;
    uint y_stride;
    uint lanes_per_row;
    device const float* bias;
    uint bias_stride;
    uint accumulate;
    float out_scale;
    uint glu_op;
    device const uchar* w_up;
    float glu_alpha;
    float glu_beta;
};

inline void gemv_store(constant GemvDesc& d, uint mat, uint row, float s, float scale) {
    float v = s * scale;
    if (d.bias) v += d.bias[ulong(mat) * d.bias_stride + row];
    if (d.out_scale != 0.0f) v *= d.out_scale;
    if (d.glu_op == 3u && row < uint(d.glu_alpha)) v = v / (1.0f + exp2(-v * 1.4426950408889634f));
    device float* y = d.y + ulong(mat) * d.y_stride + row;
    *y = d.accumulate ? *y + v : v;
}

struct GemvArgs {
    uint n_desc;
    uint _pad[3];
    GemvDesc d[12];
};

constant uint FC_WTYPE [[function_constant(0)]];
constant uint FC_ROWS [[function_constant(1)]];
constant constexpr uint GEMV_SG = 4;
constant constexpr uint GEMV_MAX_R = 8;

inline float sum_half4(half4 v) {
    return float((v.x + v.y) + (v.z + v.w));
}

inline uint find_gemv_desc(constant GemvArgs& a, uint tg) {
    uint lo = 0, hi = a.n_desc;
    while (lo + 1 < hi) {
        const uint mid = (lo + hi) >> 1;
        if (tg >= a.d[mid].tile0) lo = mid;
        else hi = mid;
    }
    return lo;
}

kernel void k_gemv(constant GemvArgs& a [[buffer(0)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint nt [[threads_per_threadgroup]]) {
    threadgroup float partial[GEMV_SG][GEMV_MAX_R];
    const uint di = find_gemv_desc(a, tg);
    constant GemvDesc& d = a.d[di];
    const bool glu = d.w_up != nullptr;
    const uint R = glu ? FC_ROWS / 2 : FC_ROWS;
    const uint lpr = d.lanes_per_row;
    const uint tid = sg * 32 + lane;
    const uint rows_per_tile = (nt / lpr) * R;
    const uint tiles_per_mat = (d.rows + rows_per_tile - 1) / rows_per_tile;
    const uint local = tg - d.tile0;
    const uint mat = local / tiles_per_mat;
    const uint li = tid % lpr;
    const uint row0 = (local % tiles_per_mat) * rows_per_tile + (tid / lpr) * R;
    if (row0 >= d.rows) return;
    const uint n_rows = min(R, d.rows - row0);

    const bool use_half = (FC_WTYPE == W_NVFP4 || FC_WTYPE == W_Q4_K ||
                           FC_WTYPE == W_Q5_K || FC_WTYPE == W_Q6_K || FC_WTYPE == W_IQ2_XS ||
                           FC_WTYPE == W_IQ2_S || FC_WTYPE == W_IQ3_XXS || FC_WTYPE == W_IQ3_S ||
                           FC_WTYPE == W_IQ4_NL || FC_WTYPE == W_IQ4_XS);
    const bool need_sx = (FC_WTYPE == W_Q4_K || FC_WTYPE == W_Q5_K || FC_WTYPE == W_Q6_K);
    const uint w_index = d.ids ? uint(d.ids[mat]) : mat;
    const ulong rb = row_bytes(FC_WTYPE, d.cols);
    device const uchar* w = d.w + ulong(w_index) * d.mat_stride + ulong(row0) * rb;
    device const uchar* wu = glu ? d.w_up + ulong(w_index) * d.mat_stride + ulong(row0) * rb : w;
    device const float4* x = (device const float4*)(d.x + ulong(mat) * d.x_stride);
    const uint unit = unit_elems(FC_WTYPE);
    const uint n_units = d.cols / unit;
    float acc[GEMV_MAX_R] = {0.0f};
    if (use_half) {
        if (n_rows == R) {
            for (uint u = li; u < n_units; u += lpr) {
                half4 xh[8];
                float sx_lo = 0.0f, sx_hi = 0.0f;
                #pragma unroll
                for (uint i = 0; i < unit / 4; ++i) {
                    const half4 v = half4(x[u * (unit / 4) + i]);
                    xh[i] = v;
                    if (need_sx) {
                        if (i < 4) sx_lo += sum_half4(v);
                        else sx_hi += sum_half4(v);
                    }
                }
                #pragma unroll
                for (uint r = 0; r < FC_ROWS; ++r) {
                    device const uchar* wr = r < R ? w + r * rb : wu + (r - R) * rb;
                    acc[r] += dot_unit_half_sx(FC_WTYPE, wr, u, xh, sx_lo, sx_hi);
                }
            }
        } else {
            for (uint u = li; u < n_units; u += lpr) {
                half4 xh[8];
                float sx_lo = 0.0f, sx_hi = 0.0f;
                #pragma unroll
                for (uint i = 0; i < unit / 4; ++i) {
                    const half4 v = half4(x[u * (unit / 4) + i]);
                    xh[i] = v;
                    if (need_sx) {
                        if (i < 4) sx_lo += sum_half4(v);
                        else sx_hi += sum_half4(v);
                    }
                }
                #pragma unroll
                for (uint r = 0; r < FC_ROWS; ++r) {
                    const uint rr = r < R ? r : r - R;
                    device const uchar* wr = r < R ? w + r * rb : wu + rr * rb;
                    if (rr < n_rows) acc[r] += dot_unit_half_sx(FC_WTYPE, wr, u, xh, sx_lo, sx_hi);
                }
            }
        }
    } else if (n_rows == R) {
        for (uint u = li; u < n_units; u += lpr) {
            float4 xv[8];
            #pragma unroll
            for (uint i = 0; i < unit / 4; ++i) xv[i] = x[u * (unit / 4) + i];
            #pragma unroll
            for (uint r = 0; r < FC_ROWS; ++r) {
                device const uchar* wr = r < R ? w + r * rb : wu + (r - R) * rb;
                acc[r] += dot_unit(FC_WTYPE, wr, u, xv);
            }
        }
    } else {
        for (uint u = li; u < n_units; u += lpr) {
            float4 xv[8];
            #pragma unroll
            for (uint i = 0; i < unit / 4; ++i) xv[i] = x[u * (unit / 4) + i];
            #pragma unroll
            for (uint r = 0; r < FC_ROWS; ++r) {
                const uint rr = r < R ? r : r - R;
                device const uchar* wr = r < R ? w + r * rb : wu + rr * rb;
                if (rr < n_rows) acc[r] += dot_unit(FC_WTYPE, wr, u, xv);
            }
        }
    }
    const float scale = d.mat_scale ? d.mat_scale[w_index] : 1.0f;
    if (lpr <= 32) {
        #pragma unroll
        for (uint r = 0; r < FC_ROWS; ++r) {
            if (lpr == 32) {
                acc[r] = simd_sum(acc[r]);
            } else {
                for (uint off = lpr / 2; off > 0; off >>= 1) acc[r] += simd_shuffle_xor(acc[r], ushort(off));
            }
        }
        if (li != 0) return;
        if (glu) {
            for (uint r = 0; r < n_rows; ++r) {
                const float g = acc[r] * scale;
                const float u = acc[r + R] * scale;
                gemv_store(d, mat, row0 + r, glu_apply(d.glu_op, g, u, d.glu_alpha, d.glu_beta), 1.0f);
            }
            return;
        }
        for (uint r = 0; r < n_rows; ++r) gemv_store(d, mat, row0 + r, acc[r], scale);
        return;
    }
    #pragma unroll
    for (uint r = 0; r < FC_ROWS; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0) partial[sg][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (li < n_rows) {
        const uint sg0 = (tid / lpr) * (lpr / 32);
        float s = 0.0f;
        for (uint k = 0; k < lpr / 32; ++k) s += partial[sg0 + k][li];
        gemv_store(d, mat, row0 + li, s, scale);
    }
}

kernel void k_gemv_dedup(constant GemvArgs& a [[buffer(0)]],
                         uint tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint nt [[threads_per_threadgroup]]) {
    const uint di = find_gemv_desc(a, tg);
    constant GemvDesc& d = a.d[di];
    const bool glu = d.w_up != nullptr;
    const uint R = glu ? FC_ROWS / 2 : FC_ROWS;
    const uint lpr = d.lanes_per_row;
    const uint tid = sg * 32 + lane;
    const uint rows_per_tile = (nt / lpr) * R;
    const uint tiles_per_mat = (d.rows + rows_per_tile - 1) / rows_per_tile;
    const uint local = tg - d.tile0;
    const uint mat = local / tiles_per_mat;
    const uint li = tid % lpr;
    const uint row0 = (local % tiles_per_mat) * rows_per_tile + (tid / lpr) * R;

    const uint w_index = uint(d.ids[mat]);
    const uint dedup_k = d.bias_stride & 0xFFu;
    const bool dedup_xpm = ((d.bias_stride >> 8) & 1u) != 0u;
    int partner = -1;
    // Uniform warp-parallel partner search (O(ceil(K/32)) via simd_any / simd_min) before row0 early return.
    if (nt >= 32u) {
        if (mat >= dedup_k) {
            for (uint base = 0; base < dedup_k; base += 32u) {
                const uint j = base + lane;
                const bool hit = (j < dedup_k) && (uint(d.ids[j]) == w_index);
                if (simd_any(hit)) return;
            }
        } else {
            for (uint base = 0; base < dedup_k; base += 32u) {
                const uint j = dedup_k + base + lane;
                const bool hit = (base + lane < dedup_k) && (uint(d.ids[j]) == w_index);
                const uint first_j = simd_min(hit ? j : 0xFFFFFFFFu);
                if (first_j != 0xFFFFFFFFu) {
                    partner = int(first_j);
                    break;
                }
            }
        }
    } else if (mat >= dedup_k) {
        for (uint j = 0; j < dedup_k; ++j) {
            if (uint(d.ids[j]) == w_index) return;
        }
    } else {
        for (uint j = dedup_k; j < 2 * dedup_k; ++j) {
            if (uint(d.ids[j]) == w_index) { partner = int(j); break; }
        }
    }
    if (row0 >= d.rows) return;
    const uint n_rows = min(R, d.rows - row0);

    const ulong rb = row_bytes(FC_WTYPE, d.cols);
    device const uchar* w = d.w + ulong(w_index) * d.mat_stride + ulong(row0) * rb;
    device const uchar* wu = glu ? d.w_up + ulong(w_index) * d.mat_stride + ulong(row0) * rb : w;
    const ulong x_off = dedup_xpm ? ulong(mat) * d.x_stride : (mat >= dedup_k ? ulong(d.x_stride) : 0ul);
    device const float4* x = (device const float4*)(d.x + x_off);
    const uint unit = unit_elems(FC_WTYPE);
    const uint n_units = d.cols / unit;
    const bool use_half = (FC_WTYPE == W_NVFP4 || FC_WTYPE == W_Q4_K ||
                           FC_WTYPE == W_Q5_K || FC_WTYPE == W_Q6_K || FC_WTYPE == W_IQ2_XS ||
                           FC_WTYPE == W_IQ2_S || FC_WTYPE == W_IQ3_XXS || FC_WTYPE == W_IQ3_S ||
                           FC_WTYPE == W_IQ4_NL || FC_WTYPE == W_IQ4_XS);
    const bool need_sx = (FC_WTYPE == W_Q4_K || FC_WTYPE == W_Q5_K || FC_WTYPE == W_Q6_K);
    const float scale = d.mat_scale ? d.mat_scale[w_index] : 1.0f;

    if (partner >= 0) {
        const ulong xp_off = dedup_xpm ? ulong(partner) * d.x_stride : ulong(d.x_stride);
        device const float4* xp = (device const float4*)(d.x + xp_off);
        float acc0[GEMV_MAX_R] = {0.0f};
        float acc1[GEMV_MAX_R] = {0.0f};
        if (use_half) {
            if (n_rows == R) {
                for (uint u = li; u < n_units; u += lpr) {
                    half4 xh0[8], xh1[8];
                    float sx0_lo = 0.0f, sx0_hi = 0.0f, sx1_lo = 0.0f, sx1_hi = 0.0f;
                    #pragma unroll
                    for (uint i = 0; i < unit / 4; ++i) {
                        const half4 v0 = half4(x[u * (unit / 4) + i]);
                        const half4 v1 = half4(xp[u * (unit / 4) + i]);
                        xh0[i] = v0;
                        xh1[i] = v1;
                        if (need_sx) {
                            if (i < 4) { sx0_lo += sum_half4(v0); sx1_lo += sum_half4(v1); }
                            else { sx0_hi += sum_half4(v0); sx1_hi += sum_half4(v1); }
                        }
                    }
                    #pragma unroll
                    for (uint r = 0; r < FC_ROWS; ++r) {
                        device const uchar* wr = r < R ? w + r * rb : wu + (r - R) * rb;
                        dot_unit_half2(FC_WTYPE, wr, u, xh0, xh1, sx0_lo, sx0_hi, sx1_lo, sx1_hi, acc0[r], acc1[r]);
                    }
                }
            } else {
                for (uint u = li; u < n_units; u += lpr) {
                    half4 xh0[8], xh1[8];
                    float sx0_lo = 0.0f, sx0_hi = 0.0f, sx1_lo = 0.0f, sx1_hi = 0.0f;
                    #pragma unroll
                    for (uint i = 0; i < unit / 4; ++i) {
                        const half4 v0 = half4(x[u * (unit / 4) + i]);
                        const half4 v1 = half4(xp[u * (unit / 4) + i]);
                        xh0[i] = v0;
                        xh1[i] = v1;
                        if (need_sx) {
                            if (i < 4) { sx0_lo += sum_half4(v0); sx1_lo += sum_half4(v1); }
                            else { sx0_hi += sum_half4(v0); sx1_hi += sum_half4(v1); }
                        }
                    }
                    #pragma unroll
                    for (uint r = 0; r < FC_ROWS; ++r) {
                        const uint rr = r < R ? r : r - R;
                        device const uchar* wr = r < R ? w + r * rb : wu + rr * rb;
                        if (rr < n_rows) dot_unit_half2(FC_WTYPE, wr, u, xh0, xh1, sx0_lo, sx0_hi, sx1_lo, sx1_hi, acc0[r], acc1[r]);
                    }
                }
            }
        } else if (n_rows == R) {
            for (uint u = li; u < n_units; u += lpr) {
                float4 xf0[8], xf1[8];
                #pragma unroll
                for (uint i = 0; i < unit / 4; ++i) {
                    xf0[i] = x[u * (unit / 4) + i];
                    xf1[i] = xp[u * (unit / 4) + i];
                }
                #pragma unroll
                for (uint r = 0; r < FC_ROWS; ++r) {
                    device const uchar* wr = r < R ? w + r * rb : wu + (r - R) * rb;
                    dot_unit_f2(FC_WTYPE, wr, u, xf0, xf1, acc0[r], acc1[r]);
                }
            }
        } else {
            for (uint u = li; u < n_units; u += lpr) {
                float4 xf0[8], xf1[8];
                #pragma unroll
                for (uint i = 0; i < unit / 4; ++i) {
                    xf0[i] = x[u * (unit / 4) + i];
                    xf1[i] = xp[u * (unit / 4) + i];
                }
                #pragma unroll
                for (uint r = 0; r < FC_ROWS; ++r) {
                    const uint rr = r < R ? r : r - R;
                    device const uchar* wr = r < R ? w + r * rb : wu + rr * rb;
                    if (rr < n_rows) dot_unit_f2(FC_WTYPE, wr, u, xf0, xf1, acc0[r], acc1[r]);
                }
            }
        }
        #pragma unroll
        for (uint r = 0; r < FC_ROWS; ++r) {
            if (lpr == 32) {
                acc0[r] = simd_sum(acc0[r]);
                acc1[r] = simd_sum(acc1[r]);
            } else {
                for (uint off = lpr / 2; off > 0; off >>= 1) {
                    acc0[r] += simd_shuffle_xor(acc0[r], ushort(off));
                    acc1[r] += simd_shuffle_xor(acc1[r], ushort(off));
                }
            }
        }
        if (li != 0) return;
        if (glu) {
            for (uint r = 0; r < n_rows; ++r) {
                gemv_store(d, mat, row0 + r, glu_apply(d.glu_op, acc0[r] * scale, acc0[r + R] * scale, d.glu_alpha, d.glu_beta), 1.0f);
                gemv_store(d, uint(partner), row0 + r, glu_apply(d.glu_op, acc1[r] * scale, acc1[r + R] * scale, d.glu_alpha, d.glu_beta), 1.0f);
            }
        } else {
            for (uint r = 0; r < n_rows; ++r) {
                gemv_store(d, mat, row0 + r, acc0[r], scale);
                gemv_store(d, uint(partner), row0 + r, acc1[r], scale);
            }
        }
        return;
    }

    float acc[GEMV_MAX_R] = {0.0f};
    if (use_half) {
        if (n_rows == R) {
            for (uint u = li; u < n_units; u += lpr) {
                half4 xh[8];
                float sx_lo = 0.0f, sx_hi = 0.0f;
                #pragma unroll
                for (uint i = 0; i < unit / 4; ++i) {
                    const half4 v = half4(x[u * (unit / 4) + i]);
                    xh[i] = v;
                    if (need_sx) {
                        if (i < 4) sx_lo += sum_half4(v);
                        else sx_hi += sum_half4(v);
                    }
                }
                #pragma unroll
                for (uint r = 0; r < FC_ROWS; ++r) {
                    device const uchar* wr = r < R ? w + r * rb : wu + (r - R) * rb;
                    acc[r] += dot_unit_half_sx(FC_WTYPE, wr, u, xh, sx_lo, sx_hi);
                }
            }
        } else {
            for (uint u = li; u < n_units; u += lpr) {
                half4 xh[8];
                float sx_lo = 0.0f, sx_hi = 0.0f;
                #pragma unroll
                for (uint i = 0; i < unit / 4; ++i) {
                    const half4 v = half4(x[u * (unit / 4) + i]);
                    xh[i] = v;
                    if (need_sx) {
                        if (i < 4) sx_lo += sum_half4(v);
                        else sx_hi += sum_half4(v);
                    }
                }
                #pragma unroll
                for (uint r = 0; r < FC_ROWS; ++r) {
                    const uint rr = r < R ? r : r - R;
                    device const uchar* wr = r < R ? w + r * rb : wu + rr * rb;
                    if (rr < n_rows) acc[r] += dot_unit_half_sx(FC_WTYPE, wr, u, xh, sx_lo, sx_hi);
                }
            }
        }
    } else if (n_rows == R) {
        for (uint u = li; u < n_units; u += lpr) {
            float4 xv[8];
            #pragma unroll
            for (uint i = 0; i < unit / 4; ++i) xv[i] = x[u * (unit / 4) + i];
            #pragma unroll
            for (uint r = 0; r < FC_ROWS; ++r) {
                device const uchar* wr = r < R ? w + r * rb : wu + (r - R) * rb;
                acc[r] += dot_unit(FC_WTYPE, wr, u, xv);
            }
        }
    } else {
        for (uint u = li; u < n_units; u += lpr) {
            float4 xv[8];
            #pragma unroll
            for (uint i = 0; i < unit / 4; ++i) xv[i] = x[u * (unit / 4) + i];
            #pragma unroll
            for (uint r = 0; r < FC_ROWS; ++r) {
                const uint rr = r < R ? r : r - R;
                device const uchar* wr = r < R ? w + r * rb : wu + rr * rb;
                if (rr < n_rows) acc[r] += dot_unit(FC_WTYPE, wr, u, xv);
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < FC_ROWS; ++r) {
        if (lpr == 32) {
            acc[r] = simd_sum(acc[r]);
        } else {
            for (uint off = lpr / 2; off > 0; off >>= 1) acc[r] += simd_shuffle_xor(acc[r], ushort(off));
        }
    }
    if (li != 0) return;
    if (glu) {
        for (uint r = 0; r < n_rows; ++r) {
            gemv_store(d, mat, row0 + r, glu_apply(d.glu_op, acc[r] * scale, acc[r + R] * scale, d.glu_alpha, d.glu_beta), 1.0f);
        }
    } else {
        for (uint r = 0; r < n_rows; ++r) gemv_store(d, mat, row0 + r, acc[r], scale);
    }
}

kernel void k_gemv2(constant GemvArgs& a [[buffer(0)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint nt [[threads_per_threadgroup]]) {
    threadgroup float partial0[GEMV_SG][4];
    threadgroup float partial1[GEMV_SG][4];
    const uint di = find_gemv_desc(a, tg);
    constant GemvDesc& d = a.d[di];
    const uint R = max(1u, FC_ROWS / 2);
    const uint lpr = d.lanes_per_row;
    const uint tid = sg * 32 + lane;
    const uint rows_per_tile = (nt / lpr) * R;
    const uint local = tg - d.tile0;
    const uint li = tid % lpr;
    const uint row0 = local * rows_per_tile + (tid / lpr) * R;
    if (row0 >= d.rows) return;
    const uint n_rows = min(R, d.rows - row0);

    const ulong rb = row_bytes(FC_WTYPE, d.cols);
    device const uchar* w = d.w + ulong(row0) * rb;
    device const float4* x0 = (device const float4*)d.x;
    device const float4* x1 = (device const float4*)(d.x + d.x_stride);
    const uint unit = unit_elems(FC_WTYPE);
    const uint n_units = d.cols / unit;

    const bool use_half = (FC_WTYPE == W_NVFP4 || FC_WTYPE == W_Q4_K ||
                           FC_WTYPE == W_Q5_K || FC_WTYPE == W_Q6_K || FC_WTYPE == W_IQ2_XS ||
                           FC_WTYPE == W_IQ2_S || FC_WTYPE == W_IQ3_XXS || FC_WTYPE == W_IQ3_S ||
                           FC_WTYPE == W_IQ4_NL || FC_WTYPE == W_IQ4_XS);
    float acc0[4] = {0.0f};
    float acc1[4] = {0.0f};
    if (use_half) {
        const bool need_sx = (FC_WTYPE == W_Q4_K || FC_WTYPE == W_Q5_K || FC_WTYPE == W_Q6_K);
        if (n_rows == R) {
            for (uint u = li; u < n_units; u += lpr) {
                half4 xh0[8], xh1[8];
                float sx0_lo = 0.0f, sx0_hi = 0.0f, sx1_lo = 0.0f, sx1_hi = 0.0f;
                #pragma unroll
                for (uint i = 0; i < unit / 4; ++i) {
                    const half4 v0 = half4(x0[u * (unit / 4) + i]);
                    const half4 v1 = half4(x1[u * (unit / 4) + i]);
                    xh0[i] = v0;
                    xh1[i] = v1;
                    if (need_sx) {
                        if (i < 4) { sx0_lo += sum_half4(v0); sx1_lo += sum_half4(v1); }
                        else { sx0_hi += sum_half4(v0); sx1_hi += sum_half4(v1); }
                    }
                }
                #pragma unroll
                for (uint r = 0; r < R; ++r) {
                    dot_unit_half2(FC_WTYPE, w + r * rb, u, xh0, xh1, sx0_lo, sx0_hi, sx1_lo, sx1_hi, acc0[r], acc1[r]);
                }
            }
        } else {
            for (uint u = li; u < n_units; u += lpr) {
                half4 xh0[8], xh1[8];
                float sx0_lo = 0.0f, sx0_hi = 0.0f, sx1_lo = 0.0f, sx1_hi = 0.0f;
                #pragma unroll
                for (uint i = 0; i < unit / 4; ++i) {
                    const half4 v0 = half4(x0[u * (unit / 4) + i]);
                    const half4 v1 = half4(x1[u * (unit / 4) + i]);
                    xh0[i] = v0;
                    xh1[i] = v1;
                    if (need_sx) {
                        if (i < 4) { sx0_lo += sum_half4(v0); sx1_lo += sum_half4(v1); }
                        else { sx0_hi += sum_half4(v0); sx1_hi += sum_half4(v1); }
                    }
                }
                #pragma unroll
                for (uint r = 0; r < R; ++r) {
                    if (r < n_rows) dot_unit_half2(FC_WTYPE, w + r * rb, u, xh0, xh1, sx0_lo, sx0_hi, sx1_lo, sx1_hi, acc0[r], acc1[r]);
                }
            }
        }
    } else {
        if (n_rows == R) {
            for (uint u = li; u < n_units; u += lpr) {
                float4 xv0[8], xv1[8];
                #pragma unroll
                for (uint i = 0; i < unit / 4; ++i) {
                    xv0[i] = x0[u * (unit / 4) + i];
                    xv1[i] = x1[u * (unit / 4) + i];
                }
                #pragma unroll
                for (uint r = 0; r < R; ++r) {
                    dot_unit_f2(FC_WTYPE, w + r * rb, u, xv0, xv1, acc0[r], acc1[r]);
                }
            }
        } else {
            for (uint u = li; u < n_units; u += lpr) {
                float4 xv0[8], xv1[8];
                #pragma unroll
                for (uint i = 0; i < unit / 4; ++i) {
                    xv0[i] = x0[u * (unit / 4) + i];
                    xv1[i] = x1[u * (unit / 4) + i];
                }
                #pragma unroll
                for (uint r = 0; r < R; ++r) {
                    if (r < n_rows) dot_unit_f2(FC_WTYPE, w + r * rb, u, xv0, xv1, acc0[r], acc1[r]);
                }
            }
        }
    }
    const float scale = d.mat_scale ? d.mat_scale[0] : 1.0f;
    if (lpr <= 32) {
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            if (lpr == 32) {
                acc0[r] = simd_sum(acc0[r]);
                acc1[r] = simd_sum(acc1[r]);
            } else {
                for (uint off = lpr / 2; off > 0; off >>= 1) {
                    acc0[r] += simd_shuffle_xor(acc0[r], ushort(off));
                    acc1[r] += simd_shuffle_xor(acc1[r], ushort(off));
                }
            }
        }
        if (li != 0) return;
        for (uint r = 0; r < n_rows; ++r) {
            gemv_store(d, 0, row0 + r, acc0[r], scale);
            gemv_store(d, 1, row0 + r, acc1[r], scale);
        }
        return;
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        const float s0 = simd_sum(acc0[r]);
        const float s1 = simd_sum(acc1[r]);
        if (lane == 0) {
            partial0[sg][r] = s0;
            partial1[sg][r] = s1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (li < n_rows) {
        const uint sg0 = (tid / lpr) * (lpr / 32);
        float s0 = 0.0f, s1 = 0.0f;
        for (uint k = 0; k < lpr / 32; ++k) {
            s0 += partial0[sg0 + k][li];
            s1 += partial1[sg0 + k][li];
        }
        gemv_store(d, 0, row0 + li, s0, scale);
        gemv_store(d, 1, row0 + li, s1, scale);
    }
}

kernel void k_gemv3(constant GemvArgs& a [[buffer(0)]],
                    uint tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint nt [[threads_per_threadgroup]]) {
    threadgroup float partial0[GEMV_SG][GEMV_MAX_R];
    threadgroup float partial1[GEMV_SG][GEMV_MAX_R];
    threadgroup float partial2[GEMV_SG][GEMV_MAX_R];
    const uint di = find_gemv_desc(a, tg);
    constant GemvDesc& d = a.d[di];
    const uint R = max(1u, FC_ROWS / 2);
    const uint lpr = d.lanes_per_row;
    const uint tid = sg * 32 + lane;
    const uint rows_per_tile = (nt / lpr) * R;
    const uint local = tg - d.tile0;
    const uint li = tid % lpr;
    const uint row0 = local * rows_per_tile + (tid / lpr) * R;
    if (row0 >= d.rows) return;
    const uint n_rows = min(R, d.rows - row0);

    const ulong rb = row_bytes(FC_WTYPE, d.cols);
    device const uchar* w = d.w + ulong(row0) * rb;
    device const float4* x0 = (device const float4*)d.x;
    device const float4* x1 = (device const float4*)(d.x + d.x_stride);
    device const float4* x2 = (device const float4*)(d.x + 2 * d.x_stride);
    const uint unit = unit_elems(FC_WTYPE);
    const uint n_units = d.cols / unit;

    const bool use_half = (FC_WTYPE == W_NVFP4 || FC_WTYPE == W_Q4_K ||
                           FC_WTYPE == W_Q5_K || FC_WTYPE == W_Q6_K || FC_WTYPE == W_IQ2_XS ||
                           FC_WTYPE == W_IQ2_S || FC_WTYPE == W_IQ3_XXS || FC_WTYPE == W_IQ3_S ||
                           FC_WTYPE == W_IQ4_NL || FC_WTYPE == W_IQ4_XS);
    float acc0[GEMV_MAX_R] = {0.0f};
    float acc1[GEMV_MAX_R] = {0.0f};
    float acc2[GEMV_MAX_R] = {0.0f};
    if (use_half) {
        const bool need_sx = (FC_WTYPE == W_Q4_K || FC_WTYPE == W_Q5_K || FC_WTYPE == W_Q6_K);
        if (n_rows == R) {
            for (uint u = li; u < n_units; u += lpr) {
                half4 xh0[8], xh1[8], xh2[8];
                float sx0_lo = 0.0f, sx0_hi = 0.0f, sx1_lo = 0.0f, sx1_hi = 0.0f, sx2_lo = 0.0f, sx2_hi = 0.0f;
                #pragma unroll
                for (uint i = 0; i < unit / 4; ++i) {
                    const half4 v0 = half4(x0[u * (unit / 4) + i]);
                    const half4 v1 = half4(x1[u * (unit / 4) + i]);
                    const half4 v2 = half4(x2[u * (unit / 4) + i]);
                    xh0[i] = v0; xh1[i] = v1; xh2[i] = v2;
                    if (need_sx) {
                        if (i < 4) { sx0_lo += sum_half4(v0); sx1_lo += sum_half4(v1); sx2_lo += sum_half4(v2); }
                        else { sx0_hi += sum_half4(v0); sx1_hi += sum_half4(v1); sx2_hi += sum_half4(v2); }
                    }
                }
                #pragma unroll
                for (uint r = 0; r < R; ++r) {
                    dot_unit_half3(FC_WTYPE, w + r * rb, u, xh0, xh1, xh2,
                                   sx0_lo, sx0_hi, sx1_lo, sx1_hi, sx2_lo, sx2_hi, acc0[r], acc1[r], acc2[r]);
                }
            }
        } else {
            for (uint u = li; u < n_units; u += lpr) {
                half4 xh0[8], xh1[8], xh2[8];
                float sx0_lo = 0.0f, sx0_hi = 0.0f, sx1_lo = 0.0f, sx1_hi = 0.0f, sx2_lo = 0.0f, sx2_hi = 0.0f;
                #pragma unroll
                for (uint i = 0; i < unit / 4; ++i) {
                    const half4 v0 = half4(x0[u * (unit / 4) + i]);
                    const half4 v1 = half4(x1[u * (unit / 4) + i]);
                    const half4 v2 = half4(x2[u * (unit / 4) + i]);
                    xh0[i] = v0; xh1[i] = v1; xh2[i] = v2;
                    if (need_sx) {
                        if (i < 4) { sx0_lo += sum_half4(v0); sx1_lo += sum_half4(v1); sx2_lo += sum_half4(v2); }
                        else { sx0_hi += sum_half4(v0); sx1_hi += sum_half4(v1); sx2_hi += sum_half4(v2); }
                    }
                }
                #pragma unroll
                for (uint r = 0; r < R; ++r) {
                    if (r < n_rows) {
                        dot_unit_half3(FC_WTYPE, w + r * rb, u, xh0, xh1, xh2,
                                       sx0_lo, sx0_hi, sx1_lo, sx1_hi, sx2_lo, sx2_hi, acc0[r], acc1[r], acc2[r]);
                    }
                }
            }
        }
    } else if (n_rows == R) {
        for (uint u = li; u < n_units; u += lpr) {
            float4 xv0[8], xv1[8], xv2[8];
            #pragma unroll
            for (uint i = 0; i < unit / 4; ++i) {
                xv0[i] = x0[u * (unit / 4) + i];
                xv1[i] = x1[u * (unit / 4) + i];
                xv2[i] = x2[u * (unit / 4) + i];
            }
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                dot_unit_f3(FC_WTYPE, w + r * rb, u, xv0, xv1, xv2, acc0[r], acc1[r], acc2[r]);
            }
        }
    } else {
        for (uint u = li; u < n_units; u += lpr) {
            float4 xv0[8], xv1[8], xv2[8];
            #pragma unroll
            for (uint i = 0; i < unit / 4; ++i) {
                xv0[i] = x0[u * (unit / 4) + i];
                xv1[i] = x1[u * (unit / 4) + i];
                xv2[i] = x2[u * (unit / 4) + i];
            }
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                if (r < n_rows) {
                    dot_unit_f3(FC_WTYPE, w + r * rb, u, xv0, xv1, xv2, acc0[r], acc1[r], acc2[r]);
                }
            }
        }
    }
    const float scale = d.mat_scale ? d.mat_scale[0] : 1.0f;
    if (lpr <= 32) {
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            if (lpr == 32) {
                acc0[r] = simd_sum(acc0[r]);
                acc1[r] = simd_sum(acc1[r]);
                acc2[r] = simd_sum(acc2[r]);
            } else {
                for (uint off = lpr / 2; off > 0; off >>= 1) {
                    acc0[r] += simd_shuffle_xor(acc0[r], ushort(off));
                    acc1[r] += simd_shuffle_xor(acc1[r], ushort(off));
                    acc2[r] += simd_shuffle_xor(acc2[r], ushort(off));
                }
            }
        }
        if (li != 0) return;
        for (uint r = 0; r < n_rows; ++r) {
            gemv_store(d, 0, row0 + r, acc0[r], scale);
            gemv_store(d, 1, row0 + r, acc1[r], scale);
            gemv_store(d, 2, row0 + r, acc2[r], scale);
        }
        return;
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        const float s0 = simd_sum(acc0[r]);
        const float s1 = simd_sum(acc1[r]);
        const float s2 = simd_sum(acc2[r]);
        if (lane == 0) {
            partial0[sg][r] = s0;
            partial1[sg][r] = s1;
            partial2[sg][r] = s2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (li < n_rows) {
        const uint sg0 = (tid / lpr) * (lpr / 32);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (uint k = 0; k < lpr / 32; ++k) {
            s0 += partial0[sg0 + k][li];
            s1 += partial1[sg0 + k][li];
            s2 += partial2[sg0 + k][li];
        }
        gemv_store(d, 0, row0 + li, s0, scale);
        gemv_store(d, 1, row0 + li, s1, scale);
        gemv_store(d, 2, row0 + li, s2, scale);
    }
}

struct GetRowArgs {
    device const uchar* table;
    device const int* index;
    device float* out;
    uint type;
    uint cols;
    float scale;
};

kernel void k_get_row(constant GetRowArgs& a [[buffer(0)]],
                      uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    if (c >= a.cols / 16) return;
    device const uchar* row = a.table + ulong(a.index[gid.y]) * row_bytes(a.type, a.cols);
    float4 v[4];
    load16(a.type, row, c, v);
    device float4* o = (device float4*)(a.out + ulong(gid.y) * a.cols + c * 16);
    const float s = a.scale != 0.0f ? a.scale : 1.0f;
    for (uint i = 0; i < 4; ++i) o[i] = v[i] * s;
}
