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

bool supports_quad_row(QuantMode qm) {
    return qm == QuantMode::FP4_E2M1 || qm == QuantMode::FP8_E4M3 ||
           qm == QuantMode::FP16 || qm == QuantMode::BF16;
}

std::string emit_quad_dot_helper(const std::string& fn_name,
                                 QuantMode qm,
                                 ScaleFormat sf,
                                 uint32_t group_size,
                                 uint32_t batch_m,
                                 bool split_two_matrices) {
    std::ostringstream ss;
    std::string sc_expr = scale_loader_expr(sf);
    auto emit_scale = [&](const char* s_var) {
        std::string expr = sc_expr;
        size_t pos = expr.find("scales");
        if (pos != std::string::npos) expr.replace(pos, 6, s_var);
        return expr;
    };

    ss << "inline void " << fn_name << "(\n"
       << "    device const half* X,\n"
       << "    device const uchar* WA, device const uchar* SA,\n";
    if (split_two_matrices) {
        ss << "    device const uchar* WB, device const uchar* SB,\n"
           << "    uint row0, bool has1,\n";
    } else {
        ss << "    uint row0, bool has1, bool has2, bool has3,\n";
    }
    ss << "    uint K, uint groups_per_row, uint lane,\n"
       << "    thread float acc0[" << batch_m << "], thread float acc1[" << batch_m << "],\n"
       << "    thread float acc2[" << batch_m << "], thread float acc3[" << batch_m << "]) {\n"
       << "    (void)SA; (void)groups_per_row;\n";
    if (split_two_matrices) ss << "    (void)SB;\n";

    std::string g_expr = div_pow2_expr("k", group_size);
    const char* unroll_m = (batch_m <= 2u) ? "#pragma unroll\n" : "";
    if (qm == QuantMode::FP4_E2M1) {
        ss << "    uint n_u32 = K >> 3;\n"
           << "    device const uint* w0 = ((device const uint*)WA) + row0 * n_u32;\n"
           << "    device const uint* w1 = has1 ? (w0 + n_u32) : w0;\n";
        if (split_two_matrices) {
            ss << "    device const uint* w2 = ((device const uint*)WB) + row0 * n_u32;\n"
               << "    device const uint* w3 = has1 ? (w2 + n_u32) : w2;\n";
        } else {
            ss << "    device const uint* w2 = has2 ? (w0 + (n_u32 << 1)) : w0;\n"
               << "    device const uint* w3 = has3 ? (w0 + 3u * n_u32) : w0;\n";
        }
        ss << "    for (uint kw = lane; kw < n_u32; kw += 32u) {\n"
           << "        uint k = kw << 3; uint g = " << g_expr << ";\n"
           << "        uint p0 = w0[kw];\n"
           << "        uint p1 = has1 ? w1[kw] : 0u;\n";
        if (split_two_matrices) {
            ss << "        uint p2 = w2[kw];\n"
               << "        uint p3 = has1 ? w3[kw] : 0u;\n";
        } else {
            ss << "        uint p2 = has2 ? w2[kw] : 0u;\n"
               << "        uint p3 = has3 ? w3[kw] : 0u;\n";
        }
        ss << "        half4 xlo[" << batch_m << "], xhi[" << batch_m << "];\n"
           << "        " << unroll_m
           << "        for (uint m = 0; m < " << batch_m << "u; ++m) {\n"
           << "            device const half* xm = X + m * K + k;\n"
           << "            xlo[m] = *(device const half4*)(xm); xhi[m] = *(device const half4*)(xm + 4u);\n"
           << "        }\n"
           << "        { uint sc_idx = row0 * groups_per_row + g; float s = " << emit_scale("SA") << ";\n"
           << "          half4 lo = fp4x4_to_half4(p0); half4 hi = fp4x4_to_half4(p0 >> 16);\n"
           << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc0[m] = fma(float(dot(xlo[m], lo) + dot(xhi[m], hi)), s, acc0[m]); }\n"
           << "        if (has1) { uint sc_idx = (row0 + 1u) * groups_per_row + g; float s = " << emit_scale("SA") << ";\n"
           << "          half4 lo = fp4x4_to_half4(p1); half4 hi = fp4x4_to_half4(p1 >> 16);\n"
           << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc1[m] = fma(float(dot(xlo[m], lo) + dot(xhi[m], hi)), s, acc1[m]); }\n";
        if (split_two_matrices) {
            ss << "        { uint sc_idx = row0 * groups_per_row + g; float s = " << emit_scale("SB") << ";\n"
               << "          half4 lo = fp4x4_to_half4(p2); half4 hi = fp4x4_to_half4(p2 >> 16);\n"
               << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc2[m] = fma(float(dot(xlo[m], lo) + dot(xhi[m], hi)), s, acc2[m]); }\n"
               << "        if (has1) { uint sc_idx = (row0 + 1u) * groups_per_row + g; float s = " << emit_scale("SB") << ";\n"
               << "          half4 lo = fp4x4_to_half4(p3); half4 hi = fp4x4_to_half4(p3 >> 16);\n"
               << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc3[m] = fma(float(dot(xlo[m], lo) + dot(xhi[m], hi)), s, acc3[m]); }\n";
        } else {
            ss << "        if (has2) { uint sc_idx = (row0 + 2u) * groups_per_row + g; float s = " << emit_scale("SA") << ";\n"
               << "          half4 lo = fp4x4_to_half4(p2); half4 hi = fp4x4_to_half4(p2 >> 16);\n"
               << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc2[m] = fma(float(dot(xlo[m], lo) + dot(xhi[m], hi)), s, acc2[m]); }\n"
               << "        if (has3) { uint sc_idx = (row0 + 3u) * groups_per_row + g; float s = " << emit_scale("SA") << ";\n"
               << "          half4 lo = fp4x4_to_half4(p3); half4 hi = fp4x4_to_half4(p3 >> 16);\n"
               << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc3[m] = fma(float(dot(xlo[m], lo) + dot(xhi[m], hi)), s, acc3[m]); }\n";
        }
        ss << "    }\n";
    } else if (qm == QuantMode::FP8_E4M3) {
        ss << "    device const uchar* w0 = WA + row0 * K;\n"
           << "    device const uchar* w1 = has1 ? (w0 + K) : w0;\n";
        if (split_two_matrices) {
            ss << "    device const uchar* w2 = WB + row0 * K;\n"
               << "    device const uchar* w3 = has1 ? (w2 + K) : w2;\n";
        } else {
            ss << "    device const uchar* w2 = has2 ? (w0 + (K << 1)) : w0;\n"
               << "    device const uchar* w3 = has3 ? (w0 + 3u * K) : w0;\n";
        }
        ss << "    for (uint k = lane << 3; k + 7u < K; k += 256u) {\n"
           << "        uint g = " << g_expr << ";\n"
           << "        uint2 p0 = *(device const uint2*)(w0 + k);\n"
           << "        uint2 p1 = has1 ? *(device const uint2*)(w1 + k) : uint2(0u);\n";
        if (split_two_matrices) {
            ss << "        uint2 p2 = *(device const uint2*)(w2 + k);\n"
               << "        uint2 p3 = has1 ? *(device const uint2*)(w3 + k) : uint2(0u);\n";
        } else {
            ss << "        uint2 p2 = has2 ? *(device const uint2*)(w2 + k) : uint2(0u);\n"
               << "        uint2 p3 = has3 ? *(device const uint2*)(w3 + k) : uint2(0u);\n";
        }
        ss << "        half4 xlo[" << batch_m << "], xhi[" << batch_m << "];\n"
           << "        " << unroll_m
           << "        for (uint m = 0; m < " << batch_m << "u; ++m) {\n"
           << "            device const half* xm = X + m * K + k;\n"
           << "            xlo[m] = *(device const half4*)(xm); xhi[m] = *(device const half4*)(xm + 4u);\n"
           << "        }\n"
           << "        { uint sc_idx = row0 * groups_per_row + g; float s = " << emit_scale("SA") << ";\n"
           << "          half4 lo = fp8x4_to_half4(p0.x); half4 hi = fp8x4_to_half4(p0.y);\n"
           << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc0[m] = fma(float(dot(xlo[m], lo) + dot(xhi[m], hi)), s, acc0[m]); }\n"
           << "        if (has1) { uint sc_idx = (row0 + 1u) * groups_per_row + g; float s = " << emit_scale("SA") << ";\n"
           << "          half4 lo = fp8x4_to_half4(p1.x); half4 hi = fp8x4_to_half4(p1.y);\n"
           << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc1[m] = fma(float(dot(xlo[m], lo) + dot(xhi[m], hi)), s, acc1[m]); }\n";
        if (split_two_matrices) {
            ss << "        { uint sc_idx = row0 * groups_per_row + g; float s = " << emit_scale("SB") << ";\n"
               << "          half4 lo = fp8x4_to_half4(p2.x); half4 hi = fp8x4_to_half4(p2.y);\n"
               << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc2[m] = fma(float(dot(xlo[m], lo) + dot(xhi[m], hi)), s, acc2[m]); }\n"
               << "        if (has1) { uint sc_idx = (row0 + 1u) * groups_per_row + g; float s = " << emit_scale("SB") << ";\n"
               << "          half4 lo = fp8x4_to_half4(p3.x); half4 hi = fp8x4_to_half4(p3.y);\n"
               << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc3[m] = fma(float(dot(xlo[m], lo) + dot(xhi[m], hi)), s, acc3[m]); }\n";
        } else {
            ss << "        if (has2) { uint sc_idx = (row0 + 2u) * groups_per_row + g; float s = " << emit_scale("SA") << ";\n"
               << "          half4 lo = fp8x4_to_half4(p2.x); half4 hi = fp8x4_to_half4(p2.y);\n"
               << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc2[m] = fma(float(dot(xlo[m], lo) + dot(xhi[m], hi)), s, acc2[m]); }\n"
               << "        if (has3) { uint sc_idx = (row0 + 3u) * groups_per_row + g; float s = " << emit_scale("SA") << ";\n"
               << "          half4 lo = fp8x4_to_half4(p3.x); half4 hi = fp8x4_to_half4(p3.y);\n"
               << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc3[m] = fma(float(dot(xlo[m], lo) + dot(xhi[m], hi)), s, acc3[m]); }\n";
        }
        ss << "    }\n";
    } else {
        std::string w_ty = (qm == QuantMode::FP16) ? "half" : "bfloat";
        std::string w4_ty = (qm == QuantMode::FP16) ? "half4" : "bfloat4";
        ss << "    device const " << w_ty << "* w0 = ((device const " << w_ty << "*)WA) + row0 * K;\n"
           << "    device const " << w_ty << "* w1 = has1 ? (w0 + K) : w0;\n";
        if (split_two_matrices) {
            ss << "    device const " << w_ty << "* w2 = ((device const " << w_ty << "*)WB) + row0 * K;\n"
               << "    device const " << w_ty << "* w3 = has1 ? (w2 + K) : w2;\n";
        } else {
            ss << "    device const " << w_ty << "* w2 = has2 ? (w0 + (K << 1)) : w0;\n"
               << "    device const " << w_ty << "* w3 = has3 ? (w0 + 3u * K) : w0;\n";
        }
        ss << "    for (uint k = lane << 3; k + 7u < K; k += 256u) {\n"
           << "        half4 xlo[" << batch_m << "], xhi[" << batch_m << "];\n"
           << "        " << unroll_m
           << "        for (uint m = 0; m < " << batch_m << "u; ++m) {\n"
           << "            device const half* xm = X + m * K + k;\n"
           << "            xlo[m] = *(device const half4*)(xm); xhi[m] = *(device const half4*)(xm + 4u);\n"
           << "        }\n"
           << "        { half4 lo = half4(*(device const " << w4_ty << "*)(w0+k)); half4 hi = half4(*(device const " << w4_ty << "*)(w0+k+4u));\n"
           << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc0[m] += float(dot(xlo[m], lo) + dot(xhi[m], hi)); }\n"
           << "        if (has1) { half4 lo = half4(*(device const " << w4_ty << "*)(w1+k)); half4 hi = half4(*(device const " << w4_ty << "*)(w1+k+4u));\n"
           << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc1[m] += float(dot(xlo[m], lo) + dot(xhi[m], hi)); }\n";
        if (split_two_matrices) {
            ss << "        { half4 lo = half4(*(device const " << w4_ty << "*)(w2+k)); half4 hi = half4(*(device const " << w4_ty << "*)(w2+k+4u));\n"
               << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc2[m] += float(dot(xlo[m], lo) + dot(xhi[m], hi)); }\n"
               << "        if (has1) { half4 lo = half4(*(device const " << w4_ty << "*)(w3+k)); half4 hi = half4(*(device const " << w4_ty << "*)(w3+k+4u));\n"
               << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc3[m] += float(dot(xlo[m], lo) + dot(xhi[m], hi)); }\n";
        } else {
            ss << "        if (has2) { half4 lo = half4(*(device const " << w4_ty << "*)(w2+k)); half4 hi = half4(*(device const " << w4_ty << "*)(w2+k+4u));\n"
               << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc2[m] += float(dot(xlo[m], lo) + dot(xhi[m], hi)); }\n"
               << "        if (has3) { half4 lo = half4(*(device const " << w4_ty << "*)(w3+k)); half4 hi = half4(*(device const " << w4_ty << "*)(w3+k+4u));\n"
               << "          " << unroll_m << "          for (uint m = 0; m < " << batch_m << "u; ++m) acc3[m] += float(dot(xlo[m], lo) + dot(xhi[m], hi)); }\n";
        }
        ss << "    }\n"
           << "    for (uint ks = (K & ~7u) + lane; ks < K; ks += 32u) {\n"
           << "        float a0 = float(w0[ks]), a1 = has1 ? float(w1[ks]) : 0.0f;\n"
           << "        float a2 = " << (split_two_matrices ? "float(w2[ks])" : "has2 ? float(w2[ks]) : 0.0f") << ";\n"
           << "        float a3 = " << (split_two_matrices ? "has1 ? float(w3[ks]) : 0.0f" : "has3 ? float(w3[ks]) : 0.0f") << ";\n"
           << "        " << unroll_m
           << "        for (uint m = 0; m < " << batch_m << "u; ++m) {\n"
           << "            float xv = float(X[m * K + ks]);\n"
           << "            acc0[m] += xv * a0; if (has1) acc1[m] += xv * a1;\n"
           << "            " << (split_two_matrices ? "acc2[m] += xv * a2; if (has1) acc3[m] += xv * a3;" : "if (has2) acc2[m] += xv * a2; if (has3) acc3[m] += xv * a3;") << "\n"
           << "        }\n    }\n";
    }
    ss << "}\n";
    return ss.str();
}

std::string emit_fused_rmsnorm_qkv_msl(const KernelSpec& spec, std::string& kernel_name) {
    kernel_name = "mf_fused_rmsnorm_qkv";
    uint32_t bm = std::clamp(spec.batch_m, 1u, 8u);
    bool same_quant = (spec.quant_mode == spec.quant_mode_b &&
                       spec.quant_mode == spec.quant_mode_c &&
                       spec.scale_format == spec.scale_format_b &&
                       spec.scale_format == spec.scale_format_c &&
                       spec.group_size == spec.group_size_b &&
                       spec.group_size == spec.group_size_c);
    bool use_quad = (same_quant && bm <= 6u && supports_quad_row(spec.quant_mode));

    std::ostringstream ss;
    ss << msl_common_preamble();
    ss << "constant constexpr uint BATCH_M = " << bm << "u;\n";
    ss << R"MSL(
struct FusedQkvParams {
    uint M;
    uint K;
    uint q_dim;
    uint kv_dim;
    uint q_groups;
    uint k_groups;
    uint v_groups;
    uint q_tgs;
    uint k_tgs;
    float eps;
};
)MSL";
    if (use_quad) {
        ss << emit_quad_dot_helper("dot_qkv_quad", spec.quant_mode, spec.scale_format, spec.group_size, bm, false);
    } else if (same_quant) {
        ss << emit_sram_dot_helper("dot_qkv", spec.quant_mode, spec.scale_format, spec.group_size, bm, true);
    } else {
        ss << emit_sram_dot_helper("dot_q", spec.quant_mode, spec.scale_format, spec.group_size, bm, true);
        ss << emit_sram_dot_helper("dot_k", spec.quant_mode_b, spec.scale_format_b, spec.group_size_b, bm, true);
        ss << emit_sram_dot_helper("dot_v", spec.quant_mode_c, spec.scale_format_c, spec.group_size_c, bm, true);
    }

    ss << R"MSL(
kernel void mf_fused_rmsnorm_qkv(
    device const half* X_normed [[buffer(0)]],
    device const half* norm_w [[buffer(1)]],
    device const uchar* Wq [[buffer(2)]],
    device const uchar* Sq [[buffer(3)]],
    device const half* Bq [[buffer(4)]],
    device const uchar* Wk [[buffer(5)]],
    device const uchar* Sk [[buffer(6)]],
    device const half* Bk [[buffer(7)]],
    device const uchar* Wv [[buffer(8)]],
    device const uchar* Sv [[buffer(9)]],
    device const half* Bv [[buffer(10)]],
    device half* Q_out [[buffer(11)]],
    device half* K_out [[buffer(12)]],
    device half* V_out [[buffer(13)]],
    constant FusedQkvParams& p [[buffer(14)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)norm_w;
    uint which = 0u;
    uint local_tg = tgp.x;
    uint out_dim = p.q_dim;
    uint groups = p.q_groups;
    device const uchar* W = Wq;
    device const uchar* S = Sq;
    device const half* B = Bq;
    device half* Y = Q_out;
    if (tgp.x >= p.q_tgs + p.k_tgs) {
        which = 2u;
        local_tg = tgp.x - (p.q_tgs + p.k_tgs);
        out_dim = p.kv_dim;
        groups = p.v_groups;
        W = Wv; S = Sv; B = Bv; Y = V_out;
    } else if (tgp.x >= p.q_tgs) {
        which = 1u;
        local_tg = tgp.x - p.q_tgs;
        out_dim = p.kv_dim;
        groups = p.k_groups;
        W = Wk; S = Sk; B = Bk; Y = K_out;
    }
    (void)which; (void)groups; (void)W; (void)S; (void)B;
)MSL";
    if (use_quad) {
        ss << "    uint row0 = (local_tg * 2u + sg) * 4u;\n"
           << "    if (row0 >= out_dim) return;\n"
           << "    bool has1 = (row0 + 1u) < out_dim, has2 = (row0 + 2u) < out_dim, has3 = (row0 + 3u) < out_dim;\n"
           << "    float acc0[BATCH_M], acc1[BATCH_M], acc2[BATCH_M], acc3[BATCH_M];\n"
           << "    for (uint m = 0; m < BATCH_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f; }\n"
           << "    dot_qkv_quad(X_normed, W, S, row0, has1, has2, has3, p.K, groups, lane, acc0, acc1, acc2, acc3);\n"
           << "    for (uint m = 0; m < BATCH_M; ++m) {\n"
           << "        float s0 = simd_sum(acc0[m]);\n"
           << "        float s1 = has1 ? simd_sum(acc1[m]) : 0.0f;\n"
           << "        float s2 = has2 ? simd_sum(acc2[m]) : 0.0f;\n"
           << "        float s3 = has3 ? simd_sum(acc3[m]) : 0.0f;\n"
           << "        if (lane == 0u) {\n"
           << "            uint base = m * out_dim + row0;\n"
           << "            Y[base] = half(s0);\n"
           << "            if (has1) Y[base + 1u] = half(s1);\n"
           << "            if (has2) Y[base + 2u] = half(s2);\n"
           << "            if (has3) Y[base + 3u] = half(s3);\n"
           << "        }\n    }\n}\n";
    } else {
        ss << "    uint row0 = (local_tg * 4u + sg) * 2u;\n"
           << "    if (row0 >= out_dim) return;\n"
           << "    bool has1 = (row0 + 1u) < out_dim;\n"
           << "    float acc0[BATCH_M], acc1[BATCH_M];\n"
           << "    for (uint m = 0; m < BATCH_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }\n";
        if (same_quant) {
            ss << "    dot_qkv(X_normed, W, S, B, row0, W, S, B, row0 + 1u, has1, p.K, groups, lane, acc0, acc1);\n";
        } else {
            ss << "    if (which == 0u) dot_q(X_normed, Wq, Sq, Bq, row0, Wq, Sq, Bq, row0 + 1u, has1, p.K, p.q_groups, lane, acc0, acc1);\n"
               << "    else if (which == 1u) dot_k(X_normed, Wk, Sk, Bk, row0, Wk, Sk, Bk, row0 + 1u, has1, p.K, p.k_groups, lane, acc0, acc1);\n"
               << "    else dot_v(X_normed, Wv, Sv, Bv, row0, Wv, Sv, Bv, row0 + 1u, has1, p.K, p.v_groups, lane, acc0, acc1);\n";
        }
        ss << "    for (uint m = 0; m < BATCH_M; ++m) {\n"
           << "        float s0 = simd_sum(acc0[m]);\n"
           << "        float s1 = has1 ? simd_sum(acc1[m]) : 0.0f;\n"
           << "        if (lane == 0u) {\n"
           << "            Y[m * out_dim + row0] = half(s0);\n"
           << "            if (has1) Y[m * out_dim + row0 + 1u] = half(s1);\n"
           << "        }\n    }\n}\n";
    }
    return ss.str();
}

std::string emit_fused_rmsnorm_gate_up_swiglu_msl(const KernelSpec& spec, std::string& kernel_name) {
    kernel_name = "mf_fused_rmsnorm_gate_up_swiglu";
    uint32_t bm = std::clamp(spec.batch_m, 1u, 8u);
    bool same_quant = (spec.quant_mode == spec.quant_mode_b &&
                       spec.scale_format == spec.scale_format_b &&
                       spec.group_size == spec.group_size_b);
    bool use_quad = (same_quant && bm <= 6u && supports_quad_row(spec.quant_mode));

    std::ostringstream ss;
    ss << msl_common_preamble();
    ss << "constant constexpr uint BATCH_M = " << bm << "u;\n";
    ss << R"MSL(
struct FusedMlpParams {
    uint M;
    uint K;
    uint inter_dim;
    uint gate_groups;
    uint up_groups;
    float eps;
};
)MSL";
    if (use_quad) {
        ss << emit_quad_dot_helper("dot_gate_up_quad", spec.quant_mode, spec.scale_format, spec.group_size, bm, true);
    } else if (same_quant) {
        ss << emit_sram_dot_helper("dot_gate_up_same", spec.quant_mode, spec.scale_format, spec.group_size, bm, true);
    } else {
        ss << emit_sram_dot_helper("dot_gate_only", spec.quant_mode, spec.scale_format, spec.group_size, bm, false);
        ss << emit_sram_dot_helper("dot_up_only", spec.quant_mode_b, spec.scale_format_b, spec.group_size_b, bm, false);
    }

    ss << R"MSL(
kernel void mf_fused_rmsnorm_gate_up_swiglu(
    device const half* X_normed [[buffer(0)]],
    device const half* norm_w [[buffer(1)]],
    device const uchar* Wg [[buffer(2)]],
    device const uchar* Sg [[buffer(3)]],
    device const half* Bg [[buffer(4)]],
    device const uchar* Wu [[buffer(5)]],
    device const uchar* Su [[buffer(6)]],
    device const half* Bu [[buffer(7)]],
    device half* Out [[buffer(8)]],
    constant FusedMlpParams& p [[buffer(9)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)norm_w; (void)Bg; (void)Bu;
)MSL";
    if (use_quad) {
        ss << "    uint row0 = (tgp.x * 2u + sg) * 2u;\n"
           << "    if (row0 >= p.inter_dim) return;\n"
           << "    bool has1 = (row0 + 1u) < p.inter_dim;\n"
           << "    float g0[BATCH_M], g1[BATCH_M], u0[BATCH_M], u1[BATCH_M];\n"
           << "    for (uint m = 0; m < BATCH_M; ++m) { g0[m] = 0.0f; g1[m] = 0.0f; u0[m] = 0.0f; u1[m] = 0.0f; }\n"
           << "    dot_gate_up_quad(X_normed, Wg, Sg, Wu, Su, row0, has1, p.K, p.gate_groups, lane, g0, g1, u0, u1);\n"
           << "    for (uint m = 0; m < BATCH_M; ++m) {\n"
           << "        float sg0 = simd_sum(g0[m]), su0 = simd_sum(u0[m]);\n"
           << "        float sg1 = has1 ? simd_sum(g1[m]) : 0.0f;\n"
           << "        float su1 = has1 ? simd_sum(u1[m]) : 0.0f;\n"
           << "        if (lane == 0u) {\n"
           << "            uint base = m * p.inter_dim + row0;\n"
           << "            Out[base] = half((sg0 / (1.0f + fast::exp2(-sg0 * 1.4426950408889634f))) * su0);\n"
           << "            if (has1) Out[base + 1u] = half((sg1 / (1.0f + fast::exp2(-sg1 * 1.4426950408889634f))) * su1);\n"
           << "        }\n    }\n}\n";
    } else {
        ss << "    uint row = tgp.x * 4u + sg;\n"
           << "    if (row >= p.inter_dim) return;\n"
           << "    float g_acc[BATCH_M], u_acc[BATCH_M];\n"
           << "    for (uint m = 0; m < BATCH_M; ++m) { g_acc[m] = 0.0f; u_acc[m] = 0.0f; }\n";
        if (same_quant) {
            ss << "    dot_gate_up_same(X_normed, Wg, Sg, Bg, row, Wu, Su, Bu, row, true, p.K, p.gate_groups, lane, g_acc, u_acc);\n";
        } else {
            ss << "    dot_gate_only(X_normed, Wg, Sg, Bg, row, p.K, p.gate_groups, lane, g_acc);\n"
               << "    dot_up_only(X_normed, Wu, Su, Bu, row, p.K, p.up_groups, lane, u_acc);\n";
        }
        ss << "    for (uint m = 0; m < BATCH_M; ++m) {\n"
           << "        float sg_val = simd_sum(g_acc[m]);\n"
           << "        float su_val = simd_sum(u_acc[m]);\n"
           << "        if (lane == 0u) {\n"
           << "            float silu = sg_val / (1.0f + fast::exp2(-sg_val * 1.4426950408889634f));\n"
           << "            Out[m * p.inter_dim + row] = half(silu * su_val);\n"
           << "        }\n    }\n}\n";
    }
    return ss.str();
}

std::string emit_single_pass_flash_decode_msl(const KernelSpec& spec, std::string& kernel_name) {
    kernel_name = "mf_single_pass_flash_decode";
    std::ostringstream ss;
    ss << msl_common_preamble();
    ss << "constant constexpr uint HEAD_DIM = " << spec.head_dim << "u;\n";
    ss << "constant constexpr uint PAGE_SIZE = " << spec.page_size << "u;\n";
    ss << "constant constexpr bool KV_FP8 = " << (spec.kv_dtype == DType::FP8_E4M3 ? "true" : "false") << ";\n";
    std::string page_div = div_pow2_expr("k_pos", spec.page_size);
    std::string page_mod = mod_pow2_expr("k_pos", spec.page_size);
    ss << "#define MF_PAGE_DIV(k_pos) " << page_div << "\n"
       << "#define MF_PAGE_MOD(k_pos) " << page_mod << "\n";
    ss << R"MSL(
struct SingleDecodeParams {
    uint batch_size;
    uint num_q_heads;
    uint num_kv_heads;
    uint max_blocks_per_seq;
    float scale;
};

kernel void mf_single_pass_flash_decode(
    device const half* Q [[buffer(0)]],
    device const uchar* K_pool [[buffer(1)]],
    device const uchar* V_pool [[buffer(2)]],
    device const half* K_scales [[buffer(3)]],
    device const half* V_scales [[buffer(4)]],
    device const uint* seq_lens [[buffer(5)]],
    device const uint* block_tables [[buffer(6)]],
    device half* Out [[buffer(7)]],
    constant SingleDecodeParams& p [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)tid;
    uint qh = tgp.x;
    uint seq_id = tgp.y;
    if (seq_id >= p.batch_size || qh >= p.num_q_heads) return;

    uint kv_len = seq_lens[seq_id];
    uint kv_ratio = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / kv_ratio;

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_out[4][HEAD_DIM];

    device const half* q_ptr = Q + (seq_id * p.num_q_heads + qh) * HEAD_DIM;
    device const uint* seq_blocks = block_tables + seq_id * p.max_blocks_per_seq;
    uint page_elems = PAGE_SIZE * p.num_kv_heads * HEAD_DIM;
    uint page_scales = PAGE_SIZE * p.num_kv_heads;

    float m_i = -INFINITY;
    float l_i = 0.0f;

    if (HEAD_DIM == 64u) {
        uint d2 = lane * 2u;
        float2 q_reg = float2(*(device const half2*)(q_ptr + d2)) * p.scale;
        float2 out_acc = float2(0.0f);
        for (uint k_pos = sg; k_pos < kv_len; k_pos += 4u) {
            uint slot = seq_blocks[MF_PAGE_DIV(k_pos)];
            uint blk_off = MF_PAGE_MOD(k_pos);
            uint sc_idx = slot * page_scales + blk_off * p.num_kv_heads + kvh;
            uint base_elem = slot * page_elems + (blk_off * p.num_kv_heads + kvh) * 64u + d2;
            float score;
            if (KV_FP8) {
                float ks = float(K_scales[sc_idx]);
                uchar2 k2 = *(device const uchar2*)(K_pool + base_elem);
                score = simd_sum(dot(q_reg, fp8x2_to_float2(k2))) * ks;
            } else {
                half2 k2 = *(device const half2*)(((device const half*)K_pool) + base_elem);
                score = simd_sum(dot(q_reg, float2(k2)));
            }
            float m_new = max(m_i, score);
            float alpha = fast::exp(m_i - m_new);
            float p_val = fast::exp(score - m_new);
            l_i = l_i * alpha + p_val;
            m_i = m_new;
            if (KV_FP8) {
                float pv = p_val * float(V_scales[sc_idx]);
                uchar2 v2 = *(device const uchar2*)(V_pool + base_elem);
                out_acc = out_acc * alpha + pv * fp8x2_to_float2(v2);
            } else {
                half2 v2 = *(device const half2*)(((device const half*)V_pool) + base_elem);
                out_acc = out_acc * alpha + p_val * float2(v2);
            }
        }
        if (lane == 0u) { sg_m[sg] = m_i; sg_l[sg] = l_i; }
        sg_out[sg][d2] = out_acc.x;
        sg_out[sg][d2 + 1u] = out_acc.y;
    } else if (HEAD_DIM == 128u) {
        uint d4 = lane * 4u;
        float4 q_reg = float4(*(device const half4*)(q_ptr + d4)) * p.scale;
        float4 out_acc = float4(0.0f);
        for (uint k_pos = sg; k_pos < kv_len; k_pos += 4u) {
            uint slot = seq_blocks[MF_PAGE_DIV(k_pos)];
            uint blk_off = MF_PAGE_MOD(k_pos);
            uint sc_idx = slot * page_scales + blk_off * p.num_kv_heads + kvh;
            uint base_elem = slot * page_elems + (blk_off * p.num_kv_heads + kvh) * 128u + d4;
            float score;
            if (KV_FP8) {
                float ks = float(K_scales[sc_idx]);
                uchar4 k4 = *(device const uchar4*)(K_pool + base_elem);
                score = simd_sum(dot(q_reg, fp8x4_to_float4(k4))) * ks;
            } else {
                half4 k4 = *(device const half4*)(((device const half*)K_pool) + base_elem);
                score = simd_sum(dot(q_reg, float4(k4)));
            }
            float m_new = max(m_i, score);
            float alpha = fast::exp(m_i - m_new);
            float p_val = fast::exp(score - m_new);
            l_i = l_i * alpha + p_val;
            m_i = m_new;
            if (KV_FP8) {
                float pv = p_val * float(V_scales[sc_idx]);
                uchar4 v4 = *(device const uchar4*)(V_pool + base_elem);
                out_acc = out_acc * alpha + pv * fp8x4_to_float4(v4);
            } else {
                half4 v4 = *(device const half4*)(((device const half*)V_pool) + base_elem);
                out_acc = out_acc * alpha + p_val * float4(v4);
            }
        }
        if (lane == 0u) { sg_m[sg] = m_i; sg_l[sg] = l_i; }
        sg_out[sg][d4] = out_acc.x; sg_out[sg][d4 + 1u] = out_acc.y;
        sg_out[sg][d4 + 2u] = out_acc.z; sg_out[sg][d4 + 3u] = out_acc.w;
    } else {
        float q_reg[8];
        float out_acc[8];
        uint elems_per_lane = (HEAD_DIM + 31u) / 32u;
        for (uint e = 0; e < elems_per_lane; ++e) {
            uint d = lane + e * 32u;
            q_reg[e] = (d < HEAD_DIM) ? (float(q_ptr[d]) * p.scale) : 0.0f;
            out_acc[e] = 0.0f;
        }
        for (uint k_pos = sg; k_pos < kv_len; k_pos += 4u) {
            uint slot = seq_blocks[MF_PAGE_DIV(k_pos)];
            uint blk_off = MF_PAGE_MOD(k_pos);
            uint sc_idx = slot * page_scales + blk_off * p.num_kv_heads + kvh;
            uint base_elem = slot * page_elems + (blk_off * p.num_kv_heads + kvh) * HEAD_DIM;
            float partial = 0.0f;
            if (KV_FP8) {
                for (uint e = 0; e < elems_per_lane; ++e) {
                    uint d = lane + e * 32u;
                    if (d < HEAD_DIM) partial += q_reg[e] * fp8_e4m3_to_float(K_pool[base_elem + d]);
                }
                partial *= float(K_scales[sc_idx]);
            } else {
                device const half* K_h = (device const half*)K_pool;
                for (uint e = 0; e < elems_per_lane; ++e) {
                    uint d = lane + e * 32u;
                    if (d < HEAD_DIM) partial += q_reg[e] * float(K_h[base_elem + d]);
                }
            }
            float score = simd_sum(partial);
            float m_new = max(m_i, score);
            float alpha = fast::exp(m_i - m_new);
            float p_val = fast::exp(score - m_new);
            l_i = l_i * alpha + p_val;
            m_i = m_new;
            if (KV_FP8) {
                float pv = p_val * float(V_scales[sc_idx]);
                for (uint e = 0; e < elems_per_lane; ++e) {
                    uint d = lane + e * 32u;
                    if (d < HEAD_DIM) out_acc[e] = out_acc[e] * alpha + pv * fp8_e4m3_to_float(V_pool[base_elem + d]);
                }
            } else {
                device const half* V_h = (device const half*)V_pool;
                for (uint e = 0; e < elems_per_lane; ++e) {
                    uint d = lane + e * 32u;
                    if (d < HEAD_DIM) out_acc[e] = out_acc[e] * alpha + p_val * float(V_h[base_elem + d]);
                }
            }
        }
        if (lane == 0u) { sg_m[sg] = m_i; sg_l[sg] = l_i; }
        for (uint e = 0; e < elems_per_lane; ++e) {
            uint d = lane + e * 32u;
            if (d < HEAD_DIM) sg_out[sg][d] = out_acc[e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sg_m[0], sg_m[1]), max(sg_m[2], sg_m[3]));
        float w0 = sg_l[0] > 0.0f ? fast::exp(sg_m[0] - gm) : 0.0f;
        float w1 = sg_l[1] > 0.0f ? fast::exp(sg_m[1] - gm) : 0.0f;
        float w2 = sg_l[2] > 0.0f ? fast::exp(sg_m[2] - gm) : 0.0f;
        float w3 = sg_l[3] > 0.0f ? fast::exp(sg_m[3] - gm) : 0.0f;
        float denom = sg_l[0] * w0 + sg_l[1] * w1 + sg_l[2] * w2 + sg_l[3] * w3;
        float inv_l = denom > 0.0f ? (1.0f / denom) : 0.0f;
        device half* o_ptr = Out + (seq_id * p.num_q_heads + qh) * HEAD_DIM;
        for (uint d = lane; d < HEAD_DIM; d += 32u) {
            float v = sg_out[0][d] * w0 + sg_out[1][d] * w1 + sg_out[2][d] * w2 + sg_out[3][d] * w3;
            o_ptr[d] = half(v * inv_l);
        }
    }
}
)MSL";
    return ss.str();
}

}  // namespace sillycon::detail
