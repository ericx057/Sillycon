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

#include "msl_codegen.h"

#include <algorithm>
#include <sstream>

namespace sillycon::detail {

std::string msl_common_preamble() {
    return R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant half kFp4E2M1Lut[16] = {
    0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
   -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

inline half4 fp4x4_to_half4(uint packed16) {
    return half4(kFp4E2M1Lut[packed16 & 0xFu],
                 kFp4E2M1Lut[(packed16 >> 4) & 0xFu],
                 kFp4E2M1Lut[(packed16 >> 8) & 0xFu],
                 kFp4E2M1Lut[(packed16 >> 12) & 0xFu]);
}

inline float2 fp8x2_to_float2(uchar2 c) {
    uint2 v = uint2(c);
    uint2 sign = (v >> 7) & 1u;
    uint2 exp  = (v >> 3) & 0xFu;
    uint2 mant = v & 0x7u;
    float2 norm_f = as_type<float2>((sign << 31) | ((exp + 120u) << 23) | (mant << 20));
    float2 sub_f = float2(mant) * (1.0f / 512.0f);
    sub_f = select(sub_f, -sub_f, sign != 0u);
    return select(norm_f, sub_f, exp == 0u);
}

inline float4 fp8x4_to_float4(uchar4 c) {
    uint4 v = uint4(c);
    uint4 sign = (v >> 7) & 1u;
    uint4 exp  = (v >> 3) & 0xFu;
    uint4 mant = v & 0x7u;
    float4 norm_f = as_type<float4>((sign << 31) | ((exp + 120u) << 23) | (mant << 20));
    float4 sub_f = float4(mant) * (1.0f / 512.0f);
    sub_f = select(sub_f, -sub_f, sign != 0u);
    return select(norm_f, sub_f, exp == 0u);
}

inline half4 fp8x4_to_half4(uint packed32) {
    return half4(fp8x4_to_float4(as_type<uchar4>(packed32)));
}

inline float e8m0_to_float(uchar code) {
    return as_type<float>(uint(code) << 23);
}

inline half read_unaligned_half(device const uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return as_type<half>(bits);
}

inline float fp8_e4m3_to_float(uchar v) {
    uint sign = (uint(v) >> 7) & 1u;
    uint exp  = (uint(v) >> 3) & 0xFu;
    uint mant = uint(v) & 0x7u;
    if (exp == 0u) {
        float mag = float(mant) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    uint bits = (sign << 31) | ((exp + 120u) << 23) | (mant << 20);
    return as_type<float>(bits);
}

inline uchar float_to_fp8_e4m3_fast(float val) {
    uchar sign = val < 0.0f ? 0x80u : 0x00u;
    float a = fabs(val);
    if (a >= 448.0f) return sign | 0x7Eu;
    if (a < (1.0f / 1024.0f)) return sign;
    if (a < (1.0f / 64.0f)) {
        uint mant = clamp(uint(rint(a * 512.0f)), 0u, 7u);
        return sign | uchar(mant);
    }
    uint bits = as_type<uint>(a);
    int exp = int((bits >> 23) & 0xFFu) - 120;
    uint mant = ((bits >> 20) & 0x7u);
    uint round_bit = (bits >> 19) & 1u;
    mant += round_bit;
    if (mant >= 8u) {
        mant = 0u;
        exp += 1;
    }
    if (exp <= 0) return sign;
    if (exp >= 15) {
        exp = 15;
        mant = min(mant, 6u);
    }
    return sign | uchar((uint(exp) << 3) | mant);
}

inline float load_scale_fp16(device const uchar* scales, uint idx) {
    return float(((device const half*)scales)[idx]);
}
inline float load_scale_bf16(device const uchar* scales, uint idx) {
    return float(((device const bfloat*)scales)[idx]);
}
inline float load_scale_fp32(device const uchar* scales, uint idx) {
    return ((device const float*)scales)[idx];
}
inline float load_scale_e8m0(device const uchar* scales, uint idx) {
    return e8m0_to_float(scales[idx]);
}

inline void get_scale_min_k4(uint j, device const uchar* q, thread uchar& sc, thread uchar& m) {
    const uchar b0 = q[j & 3u];
    const uchar b1 = q[(j & 3u) + 4u];
    const uchar b2 = q[j + 4u];
    const bool hi = (j >= 4u);
    sc = hi ? uchar((b2 & 0xFu) | ((b0 >> 2) & 0x30u)) : uchar(b0 & 63u);
    m  = hi ? uchar((b2 >> 4)   | ((b1 >> 2) & 0x30u)) : uchar(b1 & 63u);
}

inline float dequant_gguf_elem(device const uchar* W, uint row, uint gk, uint K, uint mode) {
    if (mode == 6u) {
        uint nblocks = K / 32u;
        device const uchar* blk = W + (row * nblocks + (gk / 32u)) * 18u;
        float d = float(read_unaligned_half(blk));
        uint local = gk & 31u;
        uchar b = blk[2u + (local & 15u)];
        int q = int(local < 16u ? (b & 0xFu) : (b >> 4)) - 8;
        return float(q) * d;
    }
    if (mode == 7u) {
        uint nblocks = K / 32u;
        device const uchar* blk = W + (row * nblocks + (gk / 32u)) * 20u;
        float d = float(read_unaligned_half(blk));
        float m = float(read_unaligned_half(blk + 2u));
        uint local = gk & 31u;
        uchar b = blk[4u + (local & 15u)];
        uint q = (local < 16u) ? (b & 0xFu) : (b >> 4);
        return float(q) * d + m;
    }
    if (mode == 8u) {
        uint nblocks = K / 32u;
        device const uchar* blk = W + (row * nblocks + (gk / 32u)) * 34u;
        float d = float(read_unaligned_half(blk));
        char q = as_type<char>(blk[2u + (gk & 31u)]);
        return float(q) * d;
    }
    if (mode == 9u) {
        uint nblocks = K / 256u;
        device const uchar* blk = W + (row * nblocks + (gk / 256u)) * 144u;
        float d = float(read_unaligned_half(blk));
        float dmin = float(read_unaligned_half(blk + 2u));
        uint local = gk & 255u;
        uint chunk = local / 64u;
        uint in_chunk = local & 63u;
        bool is_hi = in_chunk >= 32u;
        uint l = in_chunk & 31u;
        uchar sc, m;
        get_scale_min_k4(chunk * 2u + (is_hi ? 1u : 0u), blk + 4u, sc, m);
        uchar b = blk[16u + chunk * 32u + l];
        uint q = is_hi ? (b >> 4) : (b & 0xFu);
        return d * float(sc) * float(q) - dmin * float(m);
    }
    if (mode == 10u) {
        uint nblocks = K / 256u;
        device const uchar* blk = W + (row * nblocks + (gk / 256u)) * 176u;
        float d = float(read_unaligned_half(blk));
        float dmin = float(read_unaligned_half(blk + 2u));
        uint local = gk & 255u;
        uint chunk = local / 64u;
        uint in_chunk = local & 63u;
        bool is_hi = in_chunk >= 32u;
        uint l = in_chunk & 31u;
        uchar sc, m;
        get_scale_min_k4(chunk * 2u + (is_hi ? 1u : 0u), blk + 4u, sc, m);
        uchar b = blk[48u + chunk * 32u + l];
        uchar qh_byte = blk[16u + l];
        uint hb = (qh_byte & (1u << (chunk * 2u + (is_hi ? 1u : 0u)))) ? 16u : 0u;
        uint q = (is_hi ? (b >> 4) : (b & 0xFu)) + hb;
        return d * float(sc) * float(q) - dmin * float(m);
    }
    if (mode == 11u) {
        uint nblocks = K / 256u;
        device const uchar* blk = W + (row * nblocks + (gk / 256u)) * 210u;
        float d = float(read_unaligned_half(blk + 208u));
        uint local = gk & 255u;
        uint half_idx = local / 128u;
        uint rem = local & 127u;
        uint quad = rem / 32u;
        uint l = rem & 31u;
        uint is = l / 16u;
        device const uchar* ql = blk + half_idx * 64u;
        device const uchar* qh = blk + 128u + half_idx * 32u;
        device const char* sc = (device const char*)(blk + 192u + half_idx * 8u);
        uint low4 = 0u;
        uint hi2 = (qh[l] >> (quad * 2u)) & 3u;
        if (quad == 0u) low4 = ql[l] & 0xFu;
        else if (quad == 1u) low4 = ql[l + 32u] & 0xFu;
        else if (quad == 2u) low4 = ql[l] >> 4;
        else low4 = ql[l + 32u] >> 4;
        int q = int(low4 | (hi2 << 4)) - 32;
        return d * float(sc[is + quad * 2u]) * float(q);
    }
    return 0.0f;
}
)MSL";
}

std::string scale_type_str(ScaleFormat fmt) {
    switch (fmt) {
        case ScaleFormat::FP16: return "half";
        case ScaleFormat::BF16: return "bfloat";
        case ScaleFormat::FP32: return "float";
        case ScaleFormat::E8M0: return "uchar";
    }
    return "half";
}

std::string scale_loader_expr(ScaleFormat fmt) {
    switch (fmt) {
        case ScaleFormat::FP16: return "load_scale_fp16(scales, sc_idx)";
        case ScaleFormat::BF16: return "load_scale_bf16(scales, sc_idx)";
        case ScaleFormat::FP32: return "load_scale_fp32(scales, sc_idx)";
        case ScaleFormat::E8M0: return "load_scale_e8m0(scales, sc_idx)";
    }
    return "load_scale_fp16(scales, sc_idx)";
}

std::string emit_sram_dot_helper(const std::string& fn_name,
                                 QuantMode qm,
                                 ScaleFormat sf,
                                 uint32_t group_size,
                                 uint32_t batch_m,
                                 bool dual_row) {
    std::ostringstream ss;
    std::string sc_expr = scale_loader_expr(sf);
    ss << "inline void " << fn_name << "(\n"
       << "    device const half* X,\n"
       << "    device const uchar* W0,\n"
       << "    device const uchar* S0,\n"
       << "    device const half* B0,\n"
       << "    uint row0,\n";
    if (dual_row) {
        ss << "    device const uchar* W1,\n"
           << "    device const uchar* S1,\n"
           << "    device const half* B1,\n"
           << "    uint row1,\n"
           << "    bool has1,\n";
    }
    ss << "    uint K,\n"
       << "    uint groups_per_row,\n"
       << "    uint lane,\n"
       << "    thread float acc0[" << batch_m << "]";
    if (dual_row) ss << ",\n    thread float acc1[" << batch_m << "]";
    ss << ") {\n"
       << "    (void)S0; (void)B0; (void)groups_per_row;\n";
    if (dual_row) ss << "    (void)S1; (void)B1;\n";

    auto emit_scale = [&](const char* s_var) {
        std::string expr = sc_expr;
        size_t pos = expr.find("scales");
        if (pos != std::string::npos) expr.replace(pos, 6, s_var);
        return expr;
    };

    std::string g_expr = div_pow2_expr("k", group_size);
    const char* unroll_m = (batch_m <= 2u) ? "#pragma unroll\n" : "";
    if (qm == QuantMode::FP16 || qm == QuantMode::BF16) {
        std::string w_ty = (qm == QuantMode::FP16) ? "half" : "bfloat";
        std::string w4_ty = (qm == QuantMode::FP16) ? "half4" : "bfloat4";
        ss << "    device const " << w_ty << "* w0 = ((device const " << w_ty << "*)W0) + row0 * K;\n";
        if (dual_row) ss << "    device const " << w_ty << "* w1 = has1 ? (((device const " << w_ty << "*)W1) + row1 * K) : w0;\n";
        ss << "    for (uint k = lane << 3; k + 7u < K; k += 256u) {\n"
           << "        half4 a0 = half4(*(device const " << w4_ty << "*)(w0 + k));\n"
           << "        half4 a1 = half4(*(device const " << w4_ty << "*)(w0 + k + 4u));\n";
        if (dual_row) {
            ss << "        half4 b0 = has1 ? half4(*(device const " << w4_ty << "*)(w1 + k)) : half4(0.0h);\n"
               << "        half4 b1 = has1 ? half4(*(device const " << w4_ty << "*)(w1 + k + 4u)) : half4(0.0h);\n";
        }
        ss << "        " << unroll_m << "        for (uint m = 0; m < " << batch_m << "u; ++m) {\n"
           << "            device const half* xm = X + m * K + k;\n"
           << "            half4 x0 = *(device const half4*)(xm);\n"
           << "            half4 x1 = *(device const half4*)(xm + 4u);\n"
           << "            acc0[m] += float(dot(x0, a0) + dot(x1, a1));\n";
        if (dual_row) ss << "            if (has1) acc1[m] += float(dot(x0, b0) + dot(x1, b1));\n";
        ss << "        }\n    }\n"
           << "    for (uint ks = (K & ~7u) + lane; ks < K; ks += 32u) {\n"
           << "        float a = float(w0[ks]);\n";
        if (dual_row) ss << "        float b = has1 ? float(w1[ks]) : 0.0f;\n";
        ss << "        " << unroll_m << "        for (uint m = 0; m < " << batch_m << "u; ++m) {\n"
           << "            float xv = float(X[m * K + ks]);\n"
           << "            acc0[m] += xv * a;\n";
        if (dual_row) ss << "            if (has1) acc1[m] += xv * b;\n";
        ss << "        }\n    }\n";
    } else if (qm == QuantMode::FP8_E4M3) {
        ss << "    device const uchar* w0 = W0 + row0 * K;\n";
        if (dual_row) ss << "    device const uchar* w1 = has1 ? (W1 + row1 * K) : w0;\n";
        ss << "    for (uint k = lane << 3; k + 7u < K; k += 256u) {\n"
           << "        uint g = " << g_expr << ";\n"
           << "        uint sc_idx = row0 * groups_per_row + g;\n"
           << "        float s0 = " << emit_scale("S0") << ";\n";
        if (dual_row) ss << "        float s1 = 0.0f; if (has1) { uint sc_idx = row1 * groups_per_row + g; s1 = " << emit_scale("S1") << "; }\n";
        ss << "        uint2 p0 = *(device const uint2*)(w0 + k);\n"
           << "        half4 a0 = fp8x4_to_half4(p0.x); half4 a1 = fp8x4_to_half4(p0.y);\n";
        if (dual_row) {
            ss << "        uint2 p1 = has1 ? *(device const uint2*)(w1 + k) : uint2(0u);\n"
               << "        half4 b0 = has1 ? fp8x4_to_half4(p1.x) : half4(0.0h);\n"
               << "        half4 b1 = has1 ? fp8x4_to_half4(p1.y) : half4(0.0h);\n";
        }
        ss << "        " << unroll_m << "        for (uint m = 0; m < " << batch_m << "u; ++m) {\n"
           << "            device const half* xm = X + m * K + k;\n"
           << "            half4 x0 = *(device const half4*)(xm); half4 x1 = *(device const half4*)(xm + 4u);\n"
           << "            acc0[m] = fma(float(dot(x0, a0) + dot(x1, a1)), s0, acc0[m]);\n";
        if (dual_row) ss << "            if (has1) acc1[m] = fma(float(dot(x0, b0) + dot(x1, b1)), s1, acc1[m]);\n";
        ss << "        }\n    }\n";
    } else if (qm == QuantMode::FP4_E2M1 || qm == QuantMode::MLX_AFFINE_Q4) {
        bool is_affine = (qm == QuantMode::MLX_AFFINE_Q4);
        ss << "    uint n_u32 = K >> 3;\n"
           << "    device const uint* w0 = ((device const uint*)W0) + row0 * n_u32;\n";
        if (dual_row) ss << "    device const uint* w1 = has1 ? (((device const uint*)W1) + row1 * n_u32) : w0;\n";
        ss << "    for (uint kw = lane; kw < n_u32; kw += 32u) {\n"
           << "        uint k = kw << 3; uint g = " << g_expr << ";\n"
           << "        uint p0 = w0[kw];\n";
        if (dual_row) ss << "        uint p1 = has1 ? w1[kw] : 0u;\n";
        ss << "        uint sc_idx = row0 * groups_per_row + g;\n"
           << "        float s0 = " << emit_scale("S0") << ";\n";
        if (is_affine) ss << "        float b0 = float(B0[sc_idx]);\n";
        if (dual_row) {
            ss << "        float s1 = 0.0f;\n";
            if (is_affine) ss << "        float b1 = 0.0f;\n";
            ss << "        if (has1) { uint sc_idx = row1 * groups_per_row + g; s1 = " << emit_scale("S1") << ";";
            if (is_affine) ss << " b1 = float(B1[sc_idx]);";
            ss << " }\n";
        }
        if (is_affine) {
            ss << "        half4 v0lo = half4(half((p0>>0)&15u), half((p0>>4)&15u), half((p0>>8)&15u), half((p0>>12)&15u));\n"
               << "        half4 v0hi = half4(half((p0>>16)&15u), half((p0>>20)&15u), half((p0>>24)&15u), half((p0>>28)&15u));\n";
            if (dual_row) {
                ss << "        half4 v1lo = has1 ? half4(half((p1>>0)&15u), half((p1>>4)&15u), half((p1>>8)&15u), half((p1>>12)&15u)) : half4(0.0h);\n"
                   << "        half4 v1hi = has1 ? half4(half((p1>>16)&15u), half((p1>>20)&15u), half((p1>>24)&15u), half((p1>>28)&15u)) : half4(0.0h);\n";
            }
        } else {
            ss << "        half4 v0lo = fp4x4_to_half4(p0); half4 v0hi = fp4x4_to_half4(p0 >> 16);\n";
            if (dual_row) {
                ss << "        half4 v1lo = has1 ? fp4x4_to_half4(p1) : half4(0.0h);\n"
                   << "        half4 v1hi = has1 ? fp4x4_to_half4(p1 >> 16) : half4(0.0h);\n";
            }
        }
        ss << "        " << unroll_m << "        for (uint m = 0; m < " << batch_m << "u; ++m) {\n"
           << "            device const half* xm = X + m * K + k;\n"
           << "            half4 xlo = *(device const half4*)(xm); half4 xhi = *(device const half4*)(xm + 4u);\n";
        if (is_affine) {
            ss << "            half4 xs = xlo + xhi; float sx = float((xs.x + xs.y) + (xs.z + xs.w));\n"
               << "            acc0[m] += float(dot(xlo, v0lo) + dot(xhi, v0hi)) * s0 + sx * b0;\n";
            if (dual_row) ss << "            if (has1) acc1[m] += float(dot(xlo, v1lo) + dot(xhi, v1hi)) * s1 + sx * b1;\n";
        } else {
            ss << "            acc0[m] = fma(float(dot(xlo, v0lo) + dot(xhi, v0hi)), s0, acc0[m]);\n";
            if (dual_row) ss << "            if (has1) acc1[m] = fma(float(dot(xlo, v1lo) + dot(xhi, v1hi)), s1, acc1[m]);\n";
        }
        ss << "        }\n    }\n";
    } else if (qm == QuantMode::GGUF_Q4_0 || qm == QuantMode::GGUF_Q4_1 || qm == QuantMode::GGUF_Q8_0) {
        uint32_t blk_bytes = (qm == QuantMode::GGUF_Q4_0) ? 18u : (qm == QuantMode::GGUF_Q4_1 ? 20u : 34u);
        ss << "    uint nb = K / 32u;\n"
           << "    for (uint bi = lane; bi < nb; bi += 32u) {\n"
           << "        device const uchar* blk0 = W0 + (row0 * nb + bi) * " << blk_bytes << "u;\n";
        if (dual_row) ss << "        device const uchar* blk1 = has1 ? (W1 + (row1 * nb + bi) * " << blk_bytes << "u) : blk0;\n";
        ss << "        float d0 = float(read_unaligned_half(blk0));\n";
        if (dual_row) ss << "        float d1 = has1 ? float(read_unaligned_half(blk1)) : 0.0f;\n";
        ss << "        uint kbase = bi * 32u;\n"
           << "        half g0[" << batch_m << "];";
        if (dual_row) ss << " half g1[" << batch_m << "];";
        ss << "\n        for (uint m = 0; m < " << batch_m << "u; ++m) { g0[m] = 0.0h;";
        if (dual_row) ss << " g1[m] = 0.0h;";
        ss << " }\n";
        if (qm == QuantMode::GGUF_Q4_0) {
            ss << "        for (uint j = 0; j < 16u; j += 4u) {\n"
               << "            uchar4 q0 = uchar4(blk0[2+j], blk0[3+j], blk0[4+j], blk0[5+j]);\n"
               << "            half4 a0 = half4(int(q0.x & 15u)-8, int(q0.y & 15u)-8, int(q0.z & 15u)-8, int(q0.w & 15u)-8);\n"
               << "            half4 a1 = half4(int(q0.x >> 4)-8, int(q0.y >> 4)-8, int(q0.z >> 4)-8, int(q0.w >> 4)-8);\n";
            if (dual_row) {
                ss << "            half4 b0 = half4(0.0h), b1 = half4(0.0h);\n"
                   << "            if (has1) { uchar4 q1 = uchar4(blk1[2+j], blk1[3+j], blk1[4+j], blk1[5+j]);\n"
                   << "                b0 = half4(int(q1.x&15u)-8, int(q1.y&15u)-8, int(q1.z&15u)-8, int(q1.w&15u)-8);\n"
                   << "                b1 = half4(int(q1.x>>4)-8, int(q1.y>>4)-8, int(q1.z>>4)-8, int(q1.w>>4)-8); }\n";
            }
            ss << "            for (uint m = 0; m < " << batch_m << "u; ++m) {\n"
               << "                device const half* xm = X + m * K + kbase;\n"
               << "                half4 x0 = *(device const half4*)(xm + j); half4 x1 = *(device const half4*)(xm + j + 16u);\n"
               << "                g0[m] += dot(x0, a0) + dot(x1, a1);\n";
            if (dual_row) ss << "                if (has1) g1[m] += dot(x0, b0) + dot(x1, b1);\n";
            ss << "            }\n        }\n"
               << "        for (uint m = 0; m < " << batch_m << "u; ++m) { acc0[m] += float(g0[m]) * d0;";
            if (dual_row) ss << " if (has1) acc1[m] += float(g1[m]) * d1;";
            ss << " }\n";
        } else if (qm == QuantMode::GGUF_Q4_1) {
            ss << "        float m0 = float(read_unaligned_half(blk0 + 2u));\n";
            if (dual_row) ss << "        float m1 = has1 ? float(read_unaligned_half(blk1 + 2u)) : 0.0f;\n";
            ss << "        half gx[" << batch_m << "]; for (uint m = 0; m < " << batch_m << "u; ++m) gx[m] = 0.0h;\n"
               << "        for (uint j = 0; j < 16u; j += 4u) {\n"
               << "            uchar4 q0 = uchar4(blk0[4+j], blk0[5+j], blk0[6+j], blk0[7+j]);\n"
               << "            half4 a0 = half4(q0.x & 15u, q0.y & 15u, q0.z & 15u, q0.w & 15u);\n"
               << "            half4 a1 = half4(q0.x >> 4, q0.y >> 4, q0.z >> 4, q0.w >> 4);\n";
            if (dual_row) {
                ss << "            half4 b0 = half4(0.0h), b1 = half4(0.0h);\n"
                   << "            if (has1) { uchar4 q1 = uchar4(blk1[4+j], blk1[5+j], blk1[6+j], blk1[7+j]);\n"
                   << "                b0 = half4(q1.x&15u, q1.y&15u, q1.z&15u, q1.w&15u);\n"
                   << "                b1 = half4(q1.x>>4, q1.y>>4, q1.z>>4, q1.w>>4); }\n";
            }
            ss << "            for (uint m = 0; m < " << batch_m << "u; ++m) {\n"
               << "                device const half* xm = X + m * K + kbase;\n"
               << "                half4 x0 = *(device const half4*)(xm + j); half4 x1 = *(device const half4*)(xm + j + 16u);\n"
               << "                g0[m] += dot(x0, a0) + dot(x1, a1);\n";
            if (dual_row) ss << "                if (has1) g1[m] += dot(x0, b0) + dot(x1, b1);\n";
            ss << "                half4 xs = x0 + x1; gx[m] += (xs.x + xs.y) + (xs.z + xs.w);\n"
               << "            }\n        }\n"
               << "        for (uint m = 0; m < " << batch_m << "u; ++m) { acc0[m] += float(g0[m])*d0 + float(gx[m])*m0;";
            if (dual_row) ss << " if (has1) acc1[m] += float(g1[m])*d1 + float(gx[m])*m1;";
            ss << " }\n";
        } else {
            ss << "        for (uint j = 0; j < 32u; j += 4u) {\n"
               << "            half4 a = half4(as_type<char>(blk0[2+j]), as_type<char>(blk0[3+j]), as_type<char>(blk0[4+j]), as_type<char>(blk0[5+j]));\n";
            if (dual_row) ss << "            half4 b = has1 ? half4(as_type<char>(blk1[2+j]), as_type<char>(blk1[3+j]), as_type<char>(blk1[4+j]), as_type<char>(blk1[5+j])) : half4(0.0h);\n";
            ss << "            for (uint m = 0; m < " << batch_m << "u; ++m) {\n"
               << "                half4 xv = *(device const half4*)(X + m * K + kbase + j);\n"
               << "                g0[m] += dot(xv, a);\n";
            if (dual_row) ss << "                if (has1) g1[m] += dot(xv, b);\n";
            ss << "            }\n        }\n"
               << "        for (uint m = 0; m < " << batch_m << "u; ++m) { acc0[m] += float(g0[m]) * d0;";
            if (dual_row) ss << " if (has1) acc1[m] += float(g1[m]) * d1;";
            ss << " }\n";
        }
        ss << "    }\n";
    } else if (qm == QuantMode::GGUF_Q4_K || qm == QuantMode::GGUF_Q5_K || qm == QuantMode::GGUF_Q6_K) {
        uint32_t sb_bytes = (qm == QuantMode::GGUF_Q4_K) ? 144u : (qm == QuantMode::GGUF_Q5_K ? 176u : 210u);
        ss << "    uint nsb = K >> 8; uint l = lane;\n"
           << "    for (uint s = 0; s < nsb; ++s) {\n"
           << "        device const uchar* blk0 = W0 + (row0 * nsb + s) * " << sb_bytes << "u;\n";
        if (dual_row) ss << "        device const uchar* blk1 = has1 ? (W1 + (row1 * nsb + s) * " << sb_bytes << "u) : blk0;\n";
        ss << "        uint kbase = s << 8;\n";
        if (qm == QuantMode::GGUF_Q4_K || qm == QuantMode::GGUF_Q5_K) {
            bool is_q5 = (qm == QuantMode::GGUF_Q5_K);
            ss << "        uint c = lane >> 3; uint l4 = (lane & 7u) << 2;\n"
               << "        float d0 = float(read_unaligned_half(blk0)); float dm0 = float(read_unaligned_half(blk0 + 2u));\n"
               << "        uchar sc0a, m0a, sc0b, m0b;\n"
               << "        get_scale_min_k4(c << 1, blk0 + 4u, sc0a, m0a); get_scale_min_k4((c << 1) | 1u, blk0 + 4u, sc0b, m0b);\n"
               << "        float d0a = d0 * float(sc0a), mm0a = dm0 * float(m0a);\n"
               << "        float d0b = d0 * float(sc0b), mm0b = dm0 * float(m0b);\n"
               << "        uchar4 q0 = *(device const uchar4*)(blk0 + " << (is_q5 ? 48u : 16u) << "u + (c << 5) + l4);\n";
            if (is_q5) {
                ss << "        uchar4 qh0 = *(device const uchar4*)(blk0 + 16u + l4);\n"
                   << "        uint u0a = 1u << (c << 1); uint u0b = 1u << ((c << 1) | 1u);\n"
                   << "        half4 a0 = half4((q0.x&15u)+((qh0.x&u0a)?16u:0u), (q0.y&15u)+((qh0.y&u0a)?16u:0u), (q0.z&15u)+((qh0.z&u0a)?16u:0u), (q0.w&15u)+((qh0.w&u0a)?16u:0u));\n"
                   << "        half4 a1 = half4((q0.x>>4)+((qh0.x&u0b)?16u:0u), (q0.y>>4)+((qh0.y&u0b)?16u:0u), (q0.z>>4)+((qh0.z&u0b)?16u:0u), (q0.w>>4)+((qh0.w&u0b)?16u:0u));\n";
            } else {
                ss << "        half4 a0 = half4(q0.x & 15u, q0.y & 15u, q0.z & 15u, q0.w & 15u);\n"
                   << "        half4 a1 = half4(q0.x >> 4, q0.y >> 4, q0.z >> 4, q0.w >> 4);\n";
            }
            if (dual_row) {
                ss << "        float d1a = 0.0f, mm1a = 0.0f, d1b = 0.0f, mm1b = 0.0f;\n"
                   << "        half4 b0 = half4(0.0h), b1 = half4(0.0h);\n"
                   << "        if (has1) {\n"
                   << "            float d1 = float(read_unaligned_half(blk1)); float dm1 = float(read_unaligned_half(blk1 + 2u));\n"
                   << "            uchar sc1a, m1a, sc1b, m1b;\n"
                   << "            get_scale_min_k4(c << 1, blk1 + 4u, sc1a, m1a); get_scale_min_k4((c << 1) | 1u, blk1 + 4u, sc1b, m1b);\n"
                   << "            d1a = d1 * float(sc1a); mm1a = dm1 * float(m1a); d1b = d1 * float(sc1b); mm1b = dm1 * float(m1b);\n"
                   << "            uchar4 q1 = *(device const uchar4*)(blk1 + " << (is_q5 ? 48u : 16u) << "u + (c << 5) + l4);\n";
                if (is_q5) {
                    ss << "            uchar4 qh1 = *(device const uchar4*)(blk1 + 16u + l4);\n"
                       << "            b0 = half4((q1.x&15u)+((qh1.x&u0a)?16u:0u), (q1.y&15u)+((qh1.y&u0a)?16u:0u), (q1.z&15u)+((qh1.z&u0a)?16u:0u), (q1.w&15u)+((qh1.w&u0a)?16u:0u));\n"
                       << "            b1 = half4((q1.x>>4)+((qh1.x&u0b)?16u:0u), (q1.y>>4)+((qh1.y&u0b)?16u:0u), (q1.z>>4)+((qh1.z&u0b)?16u:0u), (q1.w>>4)+((qh1.w&u0b)?16u:0u));\n";
                } else {
                    ss << "            b0 = half4(q1.x & 15u, q1.y & 15u, q1.z & 15u, q1.w & 15u);\n"
                       << "            b1 = half4(q1.x >> 4, q1.y >> 4, q1.z >> 4, q1.w >> 4);\n";
                }
                ss << "        }\n";
            }
            ss << "        uint off = kbase + (c << 6) + l4;\n"
               << "        " << unroll_m << "        for (uint m = 0; m < " << batch_m << "u; ++m) {\n"
               << "            device const half* xm = X + m * K + off;\n"
               << "            half4 x0 = *(device const half4*)(xm); half4 x1 = *(device const half4*)(xm + 32u);\n"
               << "            float sx0 = float((x0.x + x0.y) + (x0.z + x0.w)); float sx1 = float((x1.x + x1.y) + (x1.z + x1.w));\n"
               << "            acc0[m] += float(dot(x0, a0)) * d0a - sx0 * mm0a + float(dot(x1, a1)) * d0b - sx1 * mm0b;\n";
            if (dual_row) ss << "            if (has1) acc1[m] += float(dot(x0, b0)) * d1a - sx0 * mm1a + float(dot(x1, b1)) * d1b - sx1 * mm1b;\n";
            ss << "        }\n";
        } else {
            ss << "        float d0 = float(read_unaligned_half(blk0 + 208u));\n";
            if (dual_row) ss << "        float d1 = has1 ? float(read_unaligned_half(blk1 + 208u)) : 0.0f;\n";
            ss << "        uint is = l >> 4;\n"
               << "        #pragma unroll\n        for (uint h = 0; h < 2u; ++h) {\n"
               << "            device const uchar* ql0 = blk0 + (h << 6); device const uchar* qh0 = blk0 + 128u + (h << 5);\n"
               << "            device const char* sc0 = (device const char*)(blk0 + 192u + (h << 3));\n"
               << "            uchar u0a = ql0[l], u0b = ql0[l + 32u], h0 = qh0[l];\n"
               << "            float a0 = d0 * float(sc0[is + 0u]) * float(int((u0a & 15u) | (((h0 >> 0) & 3u) << 4)) - 32);\n"
               << "            float a1 = d0 * float(sc0[is + 2u]) * float(int((u0b & 15u) | (((h0 >> 2) & 3u) << 4)) - 32);\n"
               << "            float a2 = d0 * float(sc0[is + 4u]) * float(int((u0a >> 4)  | (((h0 >> 4) & 3u) << 4)) - 32);\n"
               << "            float a3 = d0 * float(sc0[is + 6u]) * float(int((u0b >> 4)  | (((h0 >> 6) & 3u) << 4)) - 32);\n";
            if (dual_row) {
                ss << "            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;\n"
                   << "            if (has1) {\n"
                   << "                device const uchar* ql1 = blk1 + (h << 6); device const uchar* qh1 = blk1 + 128u + (h << 5);\n"
                   << "                device const char* sc1 = (device const char*)(blk1 + 192u + (h << 3));\n"
                   << "                uchar u1a = ql1[l], u1b = ql1[l + 32u], h1 = qh1[l];\n"
                   << "                b0 = d1 * float(sc1[is + 0u]) * float(int((u1a & 15u) | (((h1 >> 0) & 3u) << 4)) - 32);\n"
                   << "                b1 = d1 * float(sc1[is + 2u]) * float(int((u1b & 15u) | (((h1 >> 2) & 3u) << 4)) - 32);\n"
                   << "                b2 = d1 * float(sc1[is + 4u]) * float(int((u1a >> 4)  | (((h1 >> 4) & 3u) << 4)) - 32);\n"
                   << "                b3 = d1 * float(sc1[is + 6u]) * float(int((u1b >> 4)  | (((h1 >> 6) & 3u) << 4)) - 32);\n"
                   << "            }\n";
            }
            ss << "            uint off = kbase + (h << 7) + l;\n"
               << "            " << unroll_m << "            for (uint m = 0; m < " << batch_m << "u; ++m) {\n"
               << "                device const half* xm = X + m * K + off;\n"
               << "                float x0 = float(xm[0]), x1 = float(xm[32]), x2 = float(xm[64]), x3 = float(xm[96]);\n"
               << "                acc0[m] += x0*a0 + x1*a1 + x2*a2 + x3*a3;\n";
            if (dual_row) ss << "                if (has1) acc1[m] += x0*b0 + x1*b1 + x2*b2 + x3*b3;\n";
            ss << "            }\n        }\n";
        }
        ss << "    }\n";
    }
    ss << "}\n";
    return ss.str();
}

std::string emit_quant_gemv_msl(const KernelSpec& spec, std::string& kernel_name) {
    kernel_name = "mf_qmv";
    uint32_t bm = std::clamp(spec.batch_m, 1u, 8u);
    bool use_quad = (bm <= 6u && supports_quad_row(spec.quant_mode));

    std::ostringstream ss;
    ss << msl_common_preamble();
    ss << "constant constexpr uint BATCH_M = " << bm << "u;\n";
    ss << "struct GemvParams { uint M; uint N; uint K; uint groups_per_row; };\n";
    if (use_quad) {
        ss << emit_quad_dot_helper("dot_w_quad", spec.quant_mode, spec.scale_format, spec.group_size, bm, false);
    } else {
        ss << emit_sram_dot_helper("dot_w", spec.quant_mode, spec.scale_format, spec.group_size, bm, true);
    }

    ss << "kernel void mf_qmv(\n"
       << "    device const half* X [[buffer(0)]],\n"
       << "    device const uchar* W [[buffer(1)]],\n"
       << "    device const uchar* scales [[buffer(2)]],\n"
       << "    device const half* biases [[buffer(3)]],\n"
       << "    device half* Y [[buffer(4)]],\n"
       << "    device const half* residual [[buffer(5)]],\n"
       << "    constant GemvParams& p [[buffer(6)]],\n"
       << "    uint3 tgp [[threadgroup_position_in_grid]],\n"
       << "    uint lane [[thread_index_in_simdgroup]],\n"
       << "    uint sg [[simdgroup_index_in_threadgroup]]) {\n"
       << "    (void)biases; (void)residual;\n";
    if (use_quad) {
        ss << "    uint row0 = (tgp.x * 2u + sg) * 4u;\n"
           << "    if (row0 >= p.N) return;\n"
           << "    bool has1 = (row0 + 1u) < p.N, has2 = (row0 + 2u) < p.N, has3 = (row0 + 3u) < p.N;\n"
           << "    float acc0[BATCH_M], acc1[BATCH_M], acc2[BATCH_M], acc3[BATCH_M];\n"
           << "    for (uint m = 0; m < BATCH_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f; }\n"
           << "    dot_w_quad(X, W, scales, row0, has1, has2, has3, p.K, p.groups_per_row, lane, acc0, acc1, acc2, acc3);\n"
           << "    for (uint m = 0; m < BATCH_M; ++m) {\n"
           << "        float s0 = simd_sum(acc0[m]);\n"
           << "        float s1 = has1 ? simd_sum(acc1[m]) : 0.0f;\n"
           << "        float s2 = has2 ? simd_sum(acc2[m]) : 0.0f;\n"
           << "        float s3 = has3 ? simd_sum(acc3[m]) : 0.0f;\n"
           << "        if (lane == 0u) {\n"
           << "            uint base = m * p.N + row0;\n";
        if (spec.epilogue == EpilogueOp::AddResidual) {
            ss << "            Y[base] = half(s0 + float(residual[base]));\n"
               << "            if (has1) Y[base + 1u] = half(s1 + float(residual[base + 1u]));\n"
               << "            if (has2) Y[base + 2u] = half(s2 + float(residual[base + 2u]));\n"
               << "            if (has3) Y[base + 3u] = half(s3 + float(residual[base + 3u]));\n";
        } else {
            ss << "            Y[base] = half(s0);\n"
               << "            if (has1) Y[base + 1u] = half(s1);\n"
               << "            if (has2) Y[base + 2u] = half(s2);\n"
               << "            if (has3) Y[base + 3u] = half(s3);\n";
        }
        ss << "        }\n    }\n}\n";
    } else {
        ss << "    uint row0 = (tgp.x * 4u + sg) * 2u;\n"
           << "    if (row0 >= p.N) return;\n"
           << "    bool has1 = (row0 + 1u) < p.N;\n"
           << "    float acc0[BATCH_M], acc1[BATCH_M];\n"
           << "    for (uint m = 0; m < BATCH_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }\n"
           << "    dot_w(X, W, scales, biases, row0, W, scales, biases, row0 + 1u, has1, p.K, p.groups_per_row, lane, acc0, acc1);\n"
           << "    for (uint m = 0; m < BATCH_M; ++m) {\n"
           << "        float s0 = simd_sum(acc0[m]);\n"
           << "        float s1 = has1 ? simd_sum(acc1[m]) : 0.0f;\n"
           << "        if (lane == 0u) {\n";
        if (spec.epilogue == EpilogueOp::AddResidual) {
            ss << "            Y[m * p.N + row0] = half(s0 + float(residual[m * p.N + row0]));\n"
               << "            if (has1) Y[m * p.N + row0 + 1u] = half(s1 + float(residual[m * p.N + row0 + 1u]));\n";
        } else {
            ss << "            Y[m * p.N + row0] = half(s0);\n"
               << "            if (has1) Y[m * p.N + row0 + 1u] = half(s1);\n";
        }
        ss << "        }\n    }\n}\n";
    }
    return ss.str();
}

std::string emit_tiled_gemm_msl(const KernelSpec& spec, std::string& kernel_name) {
    kernel_name = "mf_tiled_gemm";
    std::ostringstream ss;
    ss << msl_common_preamble();
    ss << "constant constexpr uint GROUP_SIZE = " << spec.group_size << "u;\n";
    ss << "constant constexpr uint BM = 64u;\n"
       << "constant constexpr uint BN = 64u;\n"
       << "constant constexpr uint BK = 32u;\n"
       << "constant constexpr uint PAD = 8u;\n"
       << "struct GemmParams { uint M; uint N; uint K; uint groups_per_row; };\n";

    std::string sc_expr = scale_loader_expr(spec.scale_format);
    ss << "kernel void mf_tiled_gemm(\n"
       << "    device const half* A [[buffer(0)]],\n"
       << "    device const uchar* W [[buffer(1)]],\n"
       << "    device const uchar* scales [[buffer(2)]],\n"
       << "    device const half* biases [[buffer(3)]],\n"
       << "    device half* C [[buffer(4)]],\n"
       << "    device const half* residual [[buffer(5)]],\n"
       << "    constant GemmParams& p [[buffer(6)]],\n"
       << "    uint2 tgp [[threadgroup_position_in_grid]],\n"
       << "    uint tid [[thread_index_in_threadgroup]],\n"
       << "    uint lane [[thread_index_in_simdgroup]],\n"
       << "    uint sg [[simdgroup_index_in_threadgroup]]) {\n"
       << "    (void)scales; (void)biases;\n"
       << "    uint grid_m = (p.M + BM - 1u) / BM;\n"
       << "    uint grid_n = (p.N + BN - 1u) / BN;\n"
       << "    uint linear_id = tgp.y * grid_n + tgp.x;\n"
       << "    uint group_m = 8u;\n"
       << "    uint group_size_tiles = group_m * grid_n;\n"
       << "    uint group_id = linear_id / group_size_tiles;\n"
       << "    uint first_m = group_id * group_m;\n"
       << "    uint cur_group_m = min(grid_m - first_m, group_m);\n"
       << "    uint in_group = linear_id % group_size_tiles;\n"
       << "    uint tile_m_idx = first_m + (in_group % cur_group_m);\n"
       << "    uint tile_n_idx = in_group / cur_group_m;\n"
       << "    uint block_m = tile_m_idx * BM;\n"
       << "    uint block_n = tile_n_idx * BN;\n"
       << "    threadgroup half As[BM][BK + PAD];\n"
       << "    threadgroup half Bs[BK][BN + PAD];\n"
       << "    uint sg_row = (sg / 2u) * 32u;\n"
       << "    uint sg_col = (sg % 2u) * 32u;\n"
       << "    simdgroup_float8x8 acc[4][4];\n"
       << "    for (uint i = 0; i < 4; ++i)\n"
       << "        for (uint j = 0; j < 4; ++j)\n"
       << "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
       << "    for (uint k0 = 0; k0 < p.K; k0 += BK) {\n"
       << "        for (uint idx = tid; idx < BM * (BK / 4u); idx += 128u) {\n"
       << "            uint r = idx / (BK / 4u);\n"
       << "            uint c4 = (idx % (BK / 4u)) * 4u;\n"
       << "            uint gm = block_m + r;\n"
       << "            uint gk = k0 + c4;\n"
       << "            half4 av = (gm < p.M && gk + 3u < p.K) ? *(device const half4*)(A + gm * p.K + gk) : half4(0.0h);\n"
       << "            As[r][c4 + 0] = av.x; As[r][c4 + 1] = av.y; As[r][c4 + 2] = av.z; As[r][c4 + 3] = av.w;\n"
       << "        }\n";

    if (spec.quant_mode == QuantMode::FP4_E2M1 || spec.quant_mode == QuantMode::MLX_AFFINE_Q4) {
        bool is_affine = (spec.quant_mode == QuantMode::MLX_AFFINE_Q4);
        ss << "        for (uint idx = tid; idx < BN * 4u; idx += 128u) {\n"
           << "            uint n_local = idx / 4u; uint pk_local = idx % 4u;\n"
           << "            uint gn = block_n + n_local; uint gk = k0 + pk_local * 8u; uint k_off = pk_local * 8u;\n"
           << "            if (gn < p.N && gk + 7u < p.K) {\n"
           << "                uint pack = ((device const uint*)W)[gn * (p.K / 8u) + (gk / 8u)];\n"
           << "                uint sc_idx = gn * p.groups_per_row + (gk / GROUP_SIZE);\n"
           << "                half s = half(" << sc_expr << ");\n";
        if (is_affine) {
            ss << "                half b = biases[sc_idx];\n"
               << "                for (uint sub = 0; sub < 8u; ++sub) Bs[k_off + sub][n_local] = half((pack >> (sub * 4u)) & 0xFu) * s + b;\n";
        } else {
            ss << "                half4 lo = fp4x4_to_half4(pack) * s;\n"
               << "                half4 hi = fp4x4_to_half4(pack >> 16) * s;\n"
               << "                Bs[k_off+0][n_local]=lo.x; Bs[k_off+1][n_local]=lo.y; Bs[k_off+2][n_local]=lo.z; Bs[k_off+3][n_local]=lo.w;\n"
               << "                Bs[k_off+4][n_local]=hi.x; Bs[k_off+5][n_local]=hi.y; Bs[k_off+6][n_local]=hi.z; Bs[k_off+7][n_local]=hi.w;\n";
        }
        ss << "            } else { for (uint sub = 0; sub < 8u; ++sub) Bs[k_off + sub][n_local] = 0.0h; }\n"
           << "        }\n";
    } else if (spec.quant_mode == QuantMode::FP8_E4M3) {
        ss << "        for (uint idx = tid; idx < BN * (BK / 4u); idx += 128u) {\n"
           << "            uint n_local = idx / (BK / 4u); uint k_off = (idx % (BK / 4u)) * 4u;\n"
           << "            uint gn = block_n + n_local; uint gk = k0 + k_off;\n"
           << "            if (gn < p.N && gk + 3u < p.K) {\n"
           << "                uint sc_idx = gn * p.groups_per_row + (gk / GROUP_SIZE);\n"
           << "                half s = half(" << sc_expr << ");\n"
           << "                uint w32 = *(device const uint*)(W + gn * p.K + gk);\n"
           << "                half4 wv = fp8x4_to_half4(w32) * s;\n"
           << "                Bs[k_off+0][n_local] = wv.x; Bs[k_off+1][n_local] = wv.y;\n"
           << "                Bs[k_off+2][n_local] = wv.z; Bs[k_off+3][n_local] = wv.w;\n"
           << "            } else { Bs[k_off+0][n_local]=0.0h; Bs[k_off+1][n_local]=0.0h; Bs[k_off+2][n_local]=0.0h; Bs[k_off+3][n_local]=0.0h; }\n"
           << "        }\n";
    } else if (spec.quant_mode == QuantMode::FP16 || spec.quant_mode == QuantMode::BF16) {
        std::string w4_ty = (spec.quant_mode == QuantMode::FP16) ? "half4" : "bfloat4";
        std::string w_ty = (spec.quant_mode == QuantMode::FP16) ? "half" : "bfloat";
        ss << "        for (uint idx = tid; idx < BN * (BK / 4u); idx += 128u) {\n"
           << "            uint n_local = idx / (BK / 4u); uint k_off = (idx % (BK / 4u)) * 4u;\n"
           << "            uint gn = block_n + n_local; uint gk = k0 + k_off;\n"
           << "            if (gn < p.N && gk + 3u < p.K) {\n"
           << "                half4 w4 = half4(*(device const " << w4_ty << "*)(((device const " << w_ty << "*)W) + gn * p.K + gk));\n"
           << "                Bs[k_off+0][n_local]=w4.x; Bs[k_off+1][n_local]=w4.y; Bs[k_off+2][n_local]=w4.z; Bs[k_off+3][n_local]=w4.w;\n"
           << "            } else { Bs[k_off+0][n_local]=0.0h; Bs[k_off+1][n_local]=0.0h; Bs[k_off+2][n_local]=0.0h; Bs[k_off+3][n_local]=0.0h; }\n"
           << "        }\n";
    } else if (spec.quant_mode == QuantMode::GGUF_Q4_K) {
        ss << "        for (uint idx = tid; idx < BN * 2u; idx += 128u) {\n"
           << "            uint n_local = idx >> 1; uint sub_half = idx & 1u;\n"
           << "            uint gn = block_n + n_local; uint k_off = sub_half << 4;\n"
           << "            if (gn < p.N && k0 + 31u < p.K) {\n"
           << "                uint nsb = p.K >> 8;\n"
           << "                device const uchar* blk = W + (gn * nsb + (k0 >> 8)) * 144u;\n"
           << "                uint loc = k0 & 255u; uint chunk = loc >> 6; bool is_hi = (loc & 63u) >= 32u;\n"
           << "                uchar sc, mv;\n"
           << "                get_scale_min_k4(chunk * 2u + (is_hi ? 1u : 0u), blk + 4u, sc, mv);\n"
           << "                half dd = half(float(read_unaligned_half(blk)) * float(sc));\n"
           << "                half mm = half(float(read_unaligned_half(blk + 2u)) * float(mv));\n"
           << "                uint shift = is_hi ? 4u : 0u;\n"
           << "                device const packed_uchar4* qptr = (device const packed_uchar4*)(blk + 16u + chunk * 32u + k_off);\n"
           << "                #pragma unroll\n"
           << "                for (uint j = 0; j < 4u; ++j) {\n"
           << "                    uchar4 q = (uchar4(qptr[j]) >> shift) & 0xFu;\n"
           << "                    half4 v = half4(q) * dd - mm;\n"
           << "                    Bs[k_off + j * 4u + 0u][n_local] = v.x; Bs[k_off + j * 4u + 1u][n_local] = v.y;\n"
           << "                    Bs[k_off + j * 4u + 2u][n_local] = v.z; Bs[k_off + j * 4u + 3u][n_local] = v.w;\n"
           << "                }\n"
           << "            } else { for (uint j = 0; j < 16u; ++j) Bs[k_off + j][n_local] = 0.0h; }\n"
           << "        }\n";
    } else if (spec.quant_mode == QuantMode::GGUF_Q8_0) {
        ss << "        for (uint idx = tid; idx < BN * 2u; idx += 128u) {\n"
           << "            uint n_local = idx >> 1; uint sub_half = idx & 1u;\n"
           << "            uint gn = block_n + n_local; uint k_off = sub_half << 4;\n"
           << "            if (gn < p.N && k0 + 31u < p.K) {\n"
           << "                uint nblocks = p.K >> 5;\n"
           << "                device const uchar* blk = W + (gn * nblocks + (k0 >> 5)) * 34u;\n"
           << "                half d = read_unaligned_half(blk);\n"
           << "                device const packed_char4* qptr = (device const packed_char4*)(blk + 2u + k_off);\n"
           << "                #pragma unroll\n"
           << "                for (uint j = 0; j < 4u; ++j) {\n"
           << "                    half4 v = half4(char4(qptr[j])) * d;\n"
           << "                    Bs[k_off + j * 4u + 0u][n_local] = v.x; Bs[k_off + j * 4u + 1u][n_local] = v.y;\n"
           << "                    Bs[k_off + j * 4u + 2u][n_local] = v.z; Bs[k_off + j * 4u + 3u][n_local] = v.w;\n"
           << "                }\n"
           << "            } else { for (uint j = 0; j < 16u; ++j) Bs[k_off + j][n_local] = 0.0h; }\n"
           << "        }\n";
    } else if (spec.quant_mode == QuantMode::GGUF_Q4_0) {
        ss << "        for (uint idx = tid; idx < BN * 2u; idx += 128u) {\n"
           << "            uint n_local = idx >> 1; uint sub_half = idx & 1u;\n"
           << "            uint gn = block_n + n_local; uint k_off = sub_half << 4;\n"
           << "            if (gn < p.N && k0 + 31u < p.K) {\n"
           << "                uint nblocks = p.K >> 5;\n"
           << "                device const uchar* blk = W + (gn * nblocks + (k0 >> 5)) * 18u;\n"
           << "                half d = read_unaligned_half(blk);\n"
           << "                uint shift = sub_half << 2;\n"
           << "                device const packed_uchar4* qptr = (device const packed_uchar4*)(blk + 2u);\n"
           << "                #pragma unroll\n"
           << "                for (uint j = 0; j < 4u; ++j) {\n"
           << "                    uchar4 q = (uchar4(qptr[j]) >> shift) & 0xFu;\n"
           << "                    half4 v = half4(int4(q) - 8) * d;\n"
           << "                    Bs[k_off + j * 4u + 0u][n_local] = v.x; Bs[k_off + j * 4u + 1u][n_local] = v.y;\n"
           << "                    Bs[k_off + j * 4u + 2u][n_local] = v.z; Bs[k_off + j * 4u + 3u][n_local] = v.w;\n"
           << "                }\n"
           << "            } else { for (uint j = 0; j < 16u; ++j) Bs[k_off + j][n_local] = 0.0h; }\n"
           << "        }\n";
    } else if (spec.quant_mode == QuantMode::GGUF_Q4_1) {
        ss << "        for (uint idx = tid; idx < BN * 2u; idx += 128u) {\n"
           << "            uint n_local = idx >> 1; uint sub_half = idx & 1u;\n"
           << "            uint gn = block_n + n_local; uint k_off = sub_half << 4;\n"
           << "            if (gn < p.N && k0 + 31u < p.K) {\n"
           << "                uint nblocks = p.K >> 5;\n"
           << "                device const uchar* blk = W + (gn * nblocks + (k0 >> 5)) * 20u;\n"
           << "                half d = read_unaligned_half(blk);\n"
           << "                half m = read_unaligned_half(blk + 2u);\n"
           << "                uint shift = sub_half << 2;\n"
           << "                device const packed_uchar4* qptr = (device const packed_uchar4*)(blk + 4u);\n"
           << "                #pragma unroll\n"
           << "                for (uint j = 0; j < 4u; ++j) {\n"
           << "                    uchar4 q = (uchar4(qptr[j]) >> shift) & 0xFu;\n"
           << "                    half4 v = half4(q) * d + m;\n"
           << "                    Bs[k_off + j * 4u + 0u][n_local] = v.x; Bs[k_off + j * 4u + 1u][n_local] = v.y;\n"
           << "                    Bs[k_off + j * 4u + 2u][n_local] = v.z; Bs[k_off + j * 4u + 3u][n_local] = v.w;\n"
           << "                }\n"
           << "            } else { for (uint j = 0; j < 16u; ++j) Bs[k_off + j][n_local] = 0.0h; }\n"
           << "        }\n";
    } else if (spec.quant_mode == QuantMode::GGUF_Q5_K) {
        ss << "        for (uint idx = tid; idx < BN * 2u; idx += 128u) {\n"
           << "            uint n_local = idx >> 1; uint sub_half = idx & 1u;\n"
           << "            uint gn = block_n + n_local; uint k_off = sub_half << 4;\n"
           << "            if (gn < p.N && k0 + 31u < p.K) {\n"
           << "                uint nsb = p.K >> 8;\n"
           << "                device const uchar* blk = W + (gn * nsb + (k0 >> 8)) * 176u;\n"
           << "                uint loc = k0 & 255u; uint chunk = loc >> 6; bool is_hi = (loc & 63u) >= 32u;\n"
           << "                uint sub_idx = chunk * 2u + (is_hi ? 1u : 0u);\n"
           << "                uchar sc, mv;\n"
           << "                get_scale_min_k4(sub_idx, blk + 4u, sc, mv);\n"
           << "                half dd = half(float(read_unaligned_half(blk)) * float(sc));\n"
           << "                half mm = half(float(read_unaligned_half(blk + 2u)) * float(mv));\n"
           << "                uint shift = is_hi ? 4u : 0u;\n"
           << "                device const packed_uchar4* ql = (device const packed_uchar4*)(blk + 48u + chunk * 32u + k_off);\n"
           << "                device const packed_uchar4* qh = (device const packed_uchar4*)(blk + 16u + k_off);\n"
           << "                #pragma unroll\n"
           << "                for (uint j = 0; j < 4u; ++j) {\n"
           << "                    uchar4 lo = (uchar4(ql[j]) >> shift) & 0xFu;\n"
           << "                    uchar4 hi = ((uchar4(qh[j]) >> sub_idx) & 1u) << 4;\n"
           << "                    half4 v = half4(lo | hi) * dd - mm;\n"
           << "                    Bs[k_off + j * 4u + 0u][n_local] = v.x; Bs[k_off + j * 4u + 1u][n_local] = v.y;\n"
           << "                    Bs[k_off + j * 4u + 2u][n_local] = v.z; Bs[k_off + j * 4u + 3u][n_local] = v.w;\n"
           << "                }\n"
           << "            } else { for (uint j = 0; j < 16u; ++j) Bs[k_off + j][n_local] = 0.0h; }\n"
           << "        }\n";
    } else if (spec.quant_mode == QuantMode::GGUF_Q6_K) {
        ss << "        for (uint idx = tid; idx < BN * 2u; idx += 128u) {\n"
           << "            uint n_local = idx >> 1; uint sub_half = idx & 1u;\n"
           << "            uint gn = block_n + n_local; uint k_off = sub_half << 4;\n"
           << "            if (gn < p.N && k0 + 31u < p.K) {\n"
           << "                uint nsb = p.K >> 8;\n"
           << "                device const uchar* blk = W + (gn * nsb + (k0 >> 8)) * 210u;\n"
           << "                float d = float(read_unaligned_half(blk + 208u));\n"
           << "                uint loc = k0 & 255u; uint half_idx = loc >> 7; uint rem = loc & 127u; uint quad = rem >> 5;\n"
           << "                device const char* sc = (device const char*)(blk + 192u + half_idx * 8u);\n"
           << "                half ds = half(d * float(sc[sub_half + quad * 2u]));\n"
           << "                device const packed_uchar4* ql = (device const packed_uchar4*)(blk + half_idx * 64u + ((quad & 1u) ? 32u : 0u) + k_off);\n"
           << "                device const packed_uchar4* qh = (device const packed_uchar4*)(blk + 128u + half_idx * 32u + k_off);\n"
           << "                uint ql_shift = (quad >= 2u) ? 4u : 0u;\n"
           << "                uint qh_shift = quad * 2u;\n"
           << "                #pragma unroll\n"
           << "                for (uint j = 0; j < 4u; ++j) {\n"
           << "                    uchar4 lo = (uchar4(ql[j]) >> ql_shift) & 0xFu;\n"
           << "                    uchar4 hi = ((uchar4(qh[j]) >> qh_shift) & 3u) << 4;\n"
           << "                    half4 v = half4(int4(lo | hi) - 32) * ds;\n"
           << "                    Bs[k_off + j * 4u + 0u][n_local] = v.x; Bs[k_off + j * 4u + 1u][n_local] = v.y;\n"
           << "                    Bs[k_off + j * 4u + 2u][n_local] = v.z; Bs[k_off + j * 4u + 3u][n_local] = v.w;\n"
           << "                }\n"
           << "            } else { for (uint j = 0; j < 16u; ++j) Bs[k_off + j][n_local] = 0.0h; }\n"
           << "        }\n";
    } else {
        ss << "        for (uint idx = tid; idx < BN * BK; idx += 128u) {\n"
           << "            uint n_local = idx / BK; uint k_off = idx % BK;\n"
           << "            uint gn = block_n + n_local; uint gk = k0 + k_off;\n"
           << "            Bs[k_off][n_local] = (gn < p.N && gk < p.K) ? half(dequant_gguf_elem(W, gn, gk, p.K, "
           << static_cast<uint32_t>(spec.quant_mode) << "u)) : 0.0h;\n"
           << "        }\n";
    }

        ss << "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "        #pragma unroll\n        for (uint kk = 0; kk < BK; kk += 8u) {\n"
       << "            simdgroup_half8x8 a_frag[4];\n"
       << "            simdgroup_half8x8 b_frag[4];\n"
       << "            #pragma unroll\n            for (uint i = 0; i < 4; ++i) simdgroup_load(a_frag[i], &As[sg_row + (i << 3)][kk], BK + PAD);\n"
       << "            #pragma unroll\n            for (uint j = 0; j < 4; ++j) simdgroup_load(b_frag[j], &Bs[kk][sg_col + (j << 3)], BN + PAD);\n"
       << "            #pragma unroll\n            for (uint i = 0; i < 4; ++i)\n"
       << "                #pragma unroll\n                for (uint j = 0; j < 4; ++j)\n"
       << "                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);\n"
       << "        }\n"
       << "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "    }\n"
       << "    threadgroup float Cs[4][64];\n"
       << "    #pragma unroll\n    for (uint i = 0; i < 4; ++i) {\n"
       << "        #pragma unroll\n        for (uint j = 0; j < 4; ++j) {\n"
       << "            simdgroup_store(acc[i][j], &Cs[sg][0], 8u);\n"
       << "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "            uint base_m = block_m + sg_row + (i << 3);\n"
       << "            uint base_n = block_n + sg_col + (j << 3);\n"
       << "            #pragma unroll\n            for (uint e = lane; e < 64u; e += 32u) {\n"
       << "                uint gm = base_m + (e >> 3);\n"
       << "                uint gn = base_n + (e & 7u);\n"
       << "                if (gm < p.M && gn < p.N) {\n";
    if (spec.epilogue == EpilogueOp::AddResidual) {
        ss << "                    C[gm * p.N + gn] = half(Cs[sg][e] + float(residual[gm * p.N + gn]));\n";
    } else {
        ss << "                    C[gm * p.N + gn] = half(Cs[sg][e]);\n";
    }
    ss << "                }\n            }\n"
       << "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "        }\n    }\n}\n";
    return ss.str();
}

}  // namespace sillycon::detail
