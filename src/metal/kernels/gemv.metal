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

kernel void k_gemv(constant GemvArgs& a [[buffer(0)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint nt [[threads_per_threadgroup]]) {
    threadgroup float partial[GEMV_SG][GEMV_MAX_R];
    uint di = 0;
    while (di + 1 < a.n_desc && tg >= a.d[di + 1].tile0) ++di;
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

    const uint w_index = d.ids ? uint(d.ids[mat]) : mat;
    const ulong rb = row_bytes(FC_WTYPE, d.cols);
    device const uchar* w = d.w + ulong(w_index) * d.mat_stride + ulong(row0) * rb;
    device const uchar* wu = glu ? d.w_up + ulong(w_index) * d.mat_stride + ulong(row0) * rb : w;
    device const float4* x = (device const float4*)(d.x + ulong(mat) * d.x_stride);
    const uint unit = unit_elems(FC_WTYPE);
    const uint n_units = d.cols / unit;

    float acc[GEMV_MAX_R] = {0.0f};
    if (FC_WTYPE == W_NVFP4) {
        if (n_rows == R) {
            for (uint u = li; u < n_units; u += lpr) {
                half4 xh[8];
                #pragma unroll
                for (uint i = 0; i < 8; ++i) xh[i] = half4(x[u * 8 + i]);
                #pragma unroll
                for (uint r = 0; r < FC_ROWS; ++r) {
                    device const uchar* wr = r < R ? w + r * rb : wu + (r - R) * rb;
                    acc[r] += dot_unit_nvfp4_h(wr, u, xh);
                }
            }
        } else {
            for (uint u = li; u < n_units; u += lpr) {
                half4 xh[8];
                #pragma unroll
                for (uint i = 0; i < 8; ++i) xh[i] = half4(x[u * 8 + i]);
                #pragma unroll
                for (uint r = 0; r < FC_ROWS; ++r) {
                    const uint rr = r < R ? r : r - R;
                    device const uchar* wr = r < R ? w + r * rb : wu + rr * rb;
                    if (rr < n_rows) acc[r] += dot_unit_nvfp4_h(wr, u, xh);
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
