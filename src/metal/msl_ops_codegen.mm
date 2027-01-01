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

#include <sstream>

namespace sillycon::detail {

std::string emit_varlen_flash_attn_msl(const KernelSpec& spec, std::string& kernel_name) {
    kernel_name = "mf_varlen_flash_attn";
    std::ostringstream ss;
    ss << msl_common_preamble();
    ss << "constant constexpr uint HEAD_DIM = " << spec.head_dim << ";\n";
    ss << "constant constexpr uint PAGE_SIZE = " << spec.page_size << ";\n";
    ss << "constant constexpr bool KV_FP8 = " << (spec.kv_dtype == DType::FP8_E4M3 ? "true" : "false") << ";\n";
    ss << "#define MF_PAGE_DIV(k_pos) " << div_pow2_expr("k_pos", spec.page_size) << "\n"
       << "#define MF_PAGE_MOD(k_pos) " << mod_pow2_expr("k_pos", spec.page_size) << "\n";
    ss << R"MSL(
struct VarlenAttnParams {
    uint total_q_tokens;
    uint num_q_heads;
    uint num_kv_heads;
    uint max_blocks_per_seq;
    float scale;
};

kernel void mf_varlen_flash_attn(
    device const half* Q [[buffer(0)]],
    device const uchar* K_pool [[buffer(1)]],
    device const uchar* V_pool [[buffer(2)]],
    device const half* K_scales [[buffer(3)]],
    device const half* V_scales [[buffer(4)]],
    device const uint* token_seq_id [[buffer(5)]],
    device const uint* token_pos [[buffer(6)]],
    device const uint* block_tables [[buffer(7)]],
    device half* Out [[buffer(8)]],
    constant VarlenAttnParams& p [[buffer(9)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)tid;
    uint q_tok = tgp.x;
    uint qh = tgp.y;
    if (q_tok >= p.total_q_tokens || qh >= p.num_q_heads) return;

    uint kv_ratio = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / kv_ratio;
    uint seq_id = token_seq_id[q_tok];
    uint kv_len = token_pos[q_tok] + 1u;

    device const half* q_ptr = Q + (q_tok * p.num_q_heads + qh) * HEAD_DIM;
    device const uint* seq_blocks = block_tables + seq_id * p.max_blocks_per_seq;
    uint page_elems = PAGE_SIZE * p.num_kv_heads * HEAD_DIM;
    uint page_scales = PAGE_SIZE * p.num_kv_heads;

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_out[4][HEAD_DIM];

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
        device half* o_ptr = Out + (q_tok * p.num_q_heads + qh) * HEAD_DIM;
        for (uint d = lane; d < HEAD_DIM; d += 32u) {
            float v = sg_out[0][d] * w0 + sg_out[1][d] * w1 + sg_out[2][d] * w2 + sg_out[3][d] * w3;
            o_ptr[d] = half(v * inv_l);
        }
    }
}
)MSL";
    return ss.str();
}

std::string emit_paged_flash_decode_msl(const KernelSpec& spec, std::string& kernel_name) {
    kernel_name = "mf_paged_flash_decode";
    std::ostringstream ss;
    ss << msl_common_preamble();
    ss << "constant constexpr uint HEAD_DIM = " << spec.head_dim << ";\n";
    ss << "constant constexpr uint PAGE_SIZE = " << spec.page_size << ";\n";
    ss << "constant constexpr bool KV_FP8 = " << (spec.kv_dtype == DType::FP8_E4M3 ? "true" : "false") << ";\n";
    ss << "#define MF_PAGE_DIV(k_pos) " << div_pow2_expr("k_pos", spec.page_size) << "\n"
       << "#define MF_PAGE_MOD(k_pos) " << mod_pow2_expr("k_pos", spec.page_size) << "\n";
    ss << R"MSL(
struct FlashDecodeParams {
    uint batch_size;
    uint num_q_heads;
    uint num_kv_heads;
    uint max_blocks_per_seq;
    uint num_splits;
    float scale;
};

kernel void mf_paged_flash_decode(
    device const half* Q [[buffer(0)]],
    device const uchar* K_pool [[buffer(1)]],
    device const uchar* V_pool [[buffer(2)]],
    device const half* K_scales [[buffer(3)]],
    device const half* V_scales [[buffer(4)]],
    device const uint* seq_lens [[buffer(5)]],
    device const uint* block_tables [[buffer(6)]],
    device float* partial_out [[buffer(7)]],
    device float* partial_m [[buffer(8)]],
    device float* partial_l [[buffer(9)]],
    constant FlashDecodeParams& p [[buffer(10)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint split_id = tgp.x;
    uint qh = tgp.y;
    uint seq_id = tgp.z;
    if (seq_id >= p.batch_size || qh >= p.num_q_heads || split_id >= p.num_splits) return;

    uint kv_len = seq_lens[seq_id];
    uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits;
    uint start_k = split_id * chunk;
    uint end_k = min(start_k + chunk, kv_len);

    uint out_idx = (seq_id * p.num_q_heads + qh) * p.num_splits + split_id;
    if (start_k >= end_k) {
        if (tid == 0u) {
            partial_m[out_idx] = -INFINITY;
            partial_l[out_idx] = 0.0f;
        }
        return;
    }

    uint kv_ratio = p.num_q_heads / p.num_kv_heads;
    uint kvh = qh / kv_ratio;
    device const half* q_ptr = Q + (seq_id * p.num_q_heads + qh) * HEAD_DIM;
    device const uint* seq_blocks = block_tables + seq_id * p.max_blocks_per_seq;

    float q_reg[8];
    float out_acc[8];
    uint elems_per_lane = (HEAD_DIM + 31u) / 32u;
    for (uint e = 0; e < elems_per_lane; ++e) {
        uint d = tid + e * 32u;
        q_reg[e] = (d < HEAD_DIM) ? (float(q_ptr[d]) * p.scale) : 0.0f;
        out_acc[e] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    uint page_elems = PAGE_SIZE * p.num_kv_heads * HEAD_DIM;
    uint page_scales = PAGE_SIZE * p.num_kv_heads;
    constexpr float kLog2e = 1.4426950408889634f;

    for (uint k_pos = start_k; k_pos < end_k; ++k_pos) {
        uint slot = seq_blocks[MF_PAGE_DIV(k_pos)];
        uint blk_off = MF_PAGE_MOD(k_pos);
        uint sc_idx = slot * page_scales + blk_off * p.num_kv_heads + kvh;
        uint base_elem = slot * page_elems + (blk_off * p.num_kv_heads + kvh) * HEAD_DIM;

        float partial = 0.0f;
        if (KV_FP8) {
            float ks = float(K_scales[sc_idx]);
            for (uint e = 0; e < elems_per_lane; ++e) {
                uint d = tid + e * 32u;
                if (d < HEAD_DIM) partial += q_reg[e] * fp8_e4m3_to_float(K_pool[base_elem + d]);
            }
            partial *= ks;
        } else {
            device const half* K_h = (device const half*)K_pool;
            for (uint e = 0; e < elems_per_lane; ++e) {
                uint d = tid + e * 32u;
                if (d < HEAD_DIM) partial += q_reg[e] * float(K_h[base_elem + d]);
            }
        }
        float score = simd_sum(partial);
        float m_new = max(m_i, score);
        float alpha = fast::exp2((m_i - m_new) * kLog2e);
        float p_val = fast::exp2((score - m_new) * kLog2e);
        l_i = l_i * alpha + p_val;
        m_i = m_new;

        if (KV_FP8) {
            float pv = p_val * float(V_scales[sc_idx]);
            for (uint e = 0; e < elems_per_lane; ++e) {
                uint d = tid + e * 32u;
                if (d < HEAD_DIM) {
                    out_acc[e] = fma(pv, fp8_e4m3_to_float(V_pool[base_elem + d]), out_acc[e] * alpha);
                }
            }
        } else {
            device const half* V_h = (device const half*)V_pool;
            for (uint e = 0; e < elems_per_lane; ++e) {
                uint d = tid + e * 32u;
                if (d < HEAD_DIM) {
                    out_acc[e] = fma(p_val, float(V_h[base_elem + d]), out_acc[e] * alpha);
                }
            }
        }
    }

    if (tid == 0u) {
        partial_m[out_idx] = m_i;
        partial_l[out_idx] = l_i;
    }
    device float* po = partial_out + out_idx * HEAD_DIM;
    for (uint e = 0; e < elems_per_lane; ++e) {
        uint d = tid + e * 32u;
        if (d < HEAD_DIM) po[d] = out_acc[e];
    }
}
)MSL";
    return ss.str();
}

std::string emit_flash_decode_reduce_msl(const KernelSpec& spec, std::string& kernel_name) {
    kernel_name = "mf_flash_decode_reduce";
    std::ostringstream ss;
    ss << msl_common_preamble();
    ss << "constant constexpr uint HEAD_DIM = " << spec.head_dim << ";\n";
    ss << R"MSL(
struct ReduceParams { uint batch_size; uint num_q_heads; uint num_splits; };

kernel void mf_flash_decode_reduce(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_m [[buffer(1)]],
    device const float* partial_l [[buffer(2)]],
    device half* Out [[buffer(3)]],
    constant ReduceParams& p [[buffer(4)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint qh = tgp.x;
    uint seq_id = tgp.y;
    if (seq_id >= p.batch_size || qh >= p.num_q_heads) return;

    constexpr float kLog2e = 1.4426950408889634f;
    uint base_idx = (seq_id * p.num_q_heads + qh) * p.num_splits;
    float local_m = -INFINITY;
    for (uint s = tid; s < p.num_splits; s += 32u) {
        local_m = max(local_m, partial_m[base_idx + s]);
    }
    float global_m = simd_max(local_m);

    threadgroup float w_sh[64];
    float local_l = 0.0f;
    for (uint s = tid; s < p.num_splits; s += 32u) {
        float l_s = partial_l[base_idx + s];
        float w = (l_s > 0.0f) ? fast::exp2((partial_m[base_idx + s] - global_m) * kLog2e) : 0.0f;
        if (s < 64u) w_sh[s] = w;
        local_l += l_s * w;
    }
    float total_l = simd_sum(local_l);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float inv_l = total_l > 0.0f ? (1.0f / total_l) : 0.0f;
    device half* o_ptr = Out + (seq_id * p.num_q_heads + qh) * HEAD_DIM;
    for (uint d = tid; d < HEAD_DIM; d += 32u) {
        float acc = 0.0f;
        for (uint s = 0; s < p.num_splits; ++s) {
            float w;
            if (s < 64u) {
                w = w_sh[s];
            } else {
                float l_s = partial_l[base_idx + s];
                w = (l_s > 0.0f) ? fast::exp2((partial_m[base_idx + s] - global_m) * kLog2e) : 0.0f;
            }
            if (w > 0.0f) {
                acc = fma(partial_out[(base_idx + s) * HEAD_DIM + d], w, acc);
            }
        }
        o_ptr[d] = half(acc * inv_l);
    }
}
)MSL";
    return ss.str();
}

std::string emit_fused_rmsnorm_msl(const KernelSpec& spec, std::string& kernel_name) {
    kernel_name = "mf_fused_rmsnorm";
    std::ostringstream ss;
    ss << msl_common_preamble();
    bool fuse_res = (spec.epilogue == EpilogueOp::AddResidual);
    ss << "constant constexpr bool FUSE_RESIDUAL = " << (fuse_res ? "true" : "false") << ";\n";
    ss << R"MSL(
struct RmsNormParams { uint rows; uint hidden; float eps; };

kernel void mf_fused_rmsnorm(
    device const half* X [[buffer(0)]],
    device half* Residual [[buffer(1)]],
    device const half* Weight [[buffer(2)]],
    device half* Out [[buffer(3)]],
    constant RmsNormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows) return;
    threadgroup float sg_sums[8];
    uint base = row * p.hidden;
    float ss_val = 0.0f;
    if ((p.hidden & 3u) == 0u && p.hidden <= 8192u) {
        uint n4 = p.hidden >> 2;
        device const half4* x4 = (device const half4*)(X + base);
        device half4* r4 = (device half4*)(Residual + base);
        device const half4* w4 = (device const half4*)Weight;
        device half4* o4 = (device half4*)(Out + base);
        float4 cached[8];
        uint cnt = 0u;
        for (uint i = tid; i < n4; i += 256u) {
            float4 v = float4(x4[i]);
            if (FUSE_RESIDUAL) {
                v += float4(r4[i]);
                r4[i] = half4(v);
            }
            cached[cnt++] = v;
            ss_val += dot(v, v);
        }
        ss_val = simd_sum(ss_val);
        if (lane == 0u) sg_sums[sg] = ss_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
            float total = simd_sum(v);
            if (lane == 0u) sg_sums[0] = rsqrt(total / float(p.hidden) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = sg_sums[0];
        uint idx = 0u;
        for (uint i = tid; i < n4; i += 256u) {
            o4[i] = half4(cached[idx++] * inv_rms * float4(w4[i]));
        }
        return;
    }
    for (uint i = tid; i < p.hidden; i += 256u) {
        float v = float(X[base + i]);
        if (FUSE_RESIDUAL) {
            v += float(Residual[base + i]);
            Residual[base + i] = half(v);
        }
        ss_val += v * v;
    }
    ss_val = simd_sum(ss_val);
    if (lane == 0u) sg_sums[sg] = ss_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrt(total / float(p.hidden) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sums[0];
    for (uint i = tid; i < p.hidden; i += 256u) {
        float v = FUSE_RESIDUAL ? float(Residual[base + i]) : float(X[base + i]);
        Out[base + i] = half(v * inv_rms * float(Weight[i]));
    }
}
)MSL";
    return ss.str();
}

std::string emit_fused_rope_kv_msl(const KernelSpec& spec, std::string& kernel_name) {
    kernel_name = "mf_fused_rope_kv";
    std::ostringstream ss;
    ss << msl_common_preamble();
    ss << "constant constexpr uint HEAD_DIM = " << spec.head_dim << ";\n";
    ss << "constant constexpr uint PAGE_SIZE = " << spec.page_size << ";\n";
    ss << "constant constexpr bool KV_FP8 = " << (spec.kv_dtype == DType::FP8_E4M3 ? "true" : "false") << ";\n";
    ss << "#define MF_PAGE_DIV(k_pos) " << div_pow2_expr("k_pos", spec.page_size) << "\n"
       << "#define MF_PAGE_MOD(k_pos) " << mod_pow2_expr("k_pos", spec.page_size) << "\n";
    ss << "constant constexpr bool QK_NORM = " << (spec.qk_norm ? "true" : "false") << ";\n";
    ss << R"MSL(
struct RopeKvParams {
    uint total_tokens;
    uint num_q_heads;
    uint num_kv_heads;
    uint max_blocks_per_seq;
    float rope_theta;
    float rms_eps;
};

kernel void mf_fused_rope_kv(
    device half* Q [[buffer(0)]],
    device half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device const half* Q_norm_w [[buffer(3)]],
    device const half* K_norm_w [[buffer(4)]],
    device uchar* K_pool [[buffer(5)]],
    device uchar* V_pool [[buffer(6)]],
    device half* K_scales [[buffer(7)]],
    device half* V_scales [[buffer(8)]],
    device const uint* token_seq_id [[buffer(9)]],
    device const uint* token_pos [[buffer(10)]],
    device const uint* block_tables [[buffer(11)]],
    constant RopeKvParams& p [[buffer(12)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint tok = tgp.x;
    uint head = tgp.y;
    if (tok >= p.total_tokens) return;

    uint pos = token_pos[tok];
    uint half_dim = HEAD_DIM / 2u;
    float neg_2log2_over_hd = (-2.0f / float(HEAD_DIM)) * log2(p.rope_theta);

    if (head < p.num_q_heads) {
        device half* q_ptr = Q + (tok * p.num_q_heads + head) * HEAD_DIM;
        if (QK_NORM) {
            float ss = 0.0f;
            for (uint d = tid; d < HEAD_DIM; d += 32u) { float v = float(q_ptr[d]); ss += v * v; }
            float inv = rsqrt(simd_sum(ss) / float(HEAD_DIM) + p.rms_eps);
            for (uint d = tid; d < HEAD_DIM; d += 32u) q_ptr[d] = half(float(q_ptr[d]) * inv * float(Q_norm_w[d]));
        }
        #pragma unroll
        for (uint i = tid; i < half_dim; i += 32u) {
            float freq = exp2(float(i) * neg_2log2_over_hd);
            float angle = float(pos) * freq;
            float c;
            float s = fast::sincos(angle, c);
            float x0 = float(q_ptr[i]);
            float x1 = float(q_ptr[i + half_dim]);
            q_ptr[i] = half(x0 * c - x1 * s);
            q_ptr[i + half_dim] = half(x1 * c + x0 * s);
        }
        return;
    }

    uint kvh = head - p.num_q_heads;
    if (kvh >= p.num_kv_heads) return;

    device half* k_ptr = K + (tok * p.num_kv_heads + kvh) * HEAD_DIM;
    device const half* v_ptr = V + (tok * p.num_kv_heads + kvh) * HEAD_DIM;

    if (QK_NORM) {
        float ss = 0.0f;
        #pragma unroll
        for (uint d = tid; d < HEAD_DIM; d += 32u) { float v = float(k_ptr[d]); ss += v * v; }
        float inv = rsqrt(simd_sum(ss) / float(HEAD_DIM) + p.rms_eps);
        #pragma unroll
        for (uint d = tid; d < HEAD_DIM; d += 32u) k_ptr[d] = half(float(k_ptr[d]) * inv * float(K_norm_w[d]));
    }
    #pragma unroll
    for (uint i = tid; i < half_dim; i += 32u) {
        float freq = exp2(float(i) * neg_2log2_over_hd);
        float angle = float(pos) * freq;
        float c;
        float s = fast::sincos(angle, c);
        float x0 = float(k_ptr[i]);
        float x1 = float(k_ptr[i + half_dim]);
        k_ptr[i] = half(x0 * c - x1 * s);
        k_ptr[i + half_dim] = half(x1 * c + x0 * s);
    }

    uint seq_id = token_seq_id[tok];
    uint slot = block_tables[seq_id * p.max_blocks_per_seq + MF_PAGE_DIV(pos)];
    uint blk_off = MF_PAGE_MOD(pos);
    uint page_elems = PAGE_SIZE * p.num_kv_heads * HEAD_DIM;
    uint base_elem = slot * page_elems + (blk_off * p.num_kv_heads + kvh) * HEAD_DIM;

    if (KV_FP8) {
        float k_max = 0.0f;
        float v_max = 0.0f;
        for (uint d = tid; d < HEAD_DIM; d += 32u) {
            k_max = max(k_max, fabs(float(k_ptr[d])));
            v_max = max(v_max, fabs(float(v_ptr[d])));
        }
        k_max = simd_max(k_max);
        v_max = simd_max(v_max);
        float ks = max(k_max / 448.0f, 1e-6f);
        float vs = max(v_max / 448.0f, 1e-6f);
        uint scale_idx = slot * PAGE_SIZE * p.num_kv_heads + blk_off * p.num_kv_heads + kvh;
        if (tid == 0u) {
            K_scales[scale_idx] = half(ks);
            V_scales[scale_idx] = half(vs);
        }
        float inv_ks = 1.0f / ks;
        float inv_vs = 1.0f / vs;
        for (uint d = tid; d < HEAD_DIM; d += 32u) {
            K_pool[base_elem + d] = float_to_fp8_e4m3_fast(float(k_ptr[d]) * inv_ks);
            V_pool[base_elem + d] = float_to_fp8_e4m3_fast(float(v_ptr[d]) * inv_vs);
        }
    } else {
        device half* K_h = (device half*)K_pool;
        device half* V_h = (device half*)V_pool;
        for (uint d = tid; d < HEAD_DIM; d += 32u) {
            K_h[base_elem + d] = k_ptr[d];
            V_h[base_elem + d] = v_ptr[d];
        }
    }
}
)MSL";
    return ss.str();
}

std::string emit_fused_swiglu_msl(std::string& kernel_name) {
    kernel_name = "mf_fused_swiglu";
    return msl_common_preamble() + R"MSL(
struct SwiGluParams { uint total_elems; };

kernel void mf_fused_swiglu(
    device const half* gate [[buffer(0)]],
    device const half* up [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant SwiGluParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.total_elems) return;
    float g = float(gate[gid]);
    float silu = g / (1.0f + fast::exp2(-g * 1.4426950408889634f));
    out[gid] = half(silu * float(up[gid]));
}
)MSL";
}

std::string emit_residual_tool_probe_msl(const KernelSpec& spec, std::string& kernel_name) {
    kernel_name = "mf_residual_tool_probe";
    std::ostringstream ss;
    ss << msl_common_preamble();
    ss << "constant constexpr bool NORMALIZE_H = " << (spec.normalize_probe ? "true" : "false") << ";\n";
    ss << R"MSL(
struct ProbeParams { uint hidden; uint num_classes; uint token_offset; };

kernel void mf_residual_tool_probe(
    device const half* hidden_states [[buffer(0)]],
    device const float* probe_weights [[buffer(1)]],
    device const float* probe_bias [[buffer(2)]],
    device float* scores_out [[buffer(3)]],
    constant ProbeParams& p [[buffer(4)]],
    uint cls [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (cls >= p.num_classes) return;
    device const half* h = hidden_states + p.token_offset * p.hidden;
    device const float* w = probe_weights + cls * p.hidden;

    float norm_sq = 0.0f;
    float dot_acc = 0.0f;
    if ((p.hidden & 3u) == 0u) {
        uint n4 = p.hidden >> 2;
        device const half4* h4 = (device const half4*)h;
        device const float4* w4 = (device const float4*)w;
        for (uint i = tid; i < n4; i += 32u) {
            float4 hv = float4(h4[i]);
            norm_sq += dot(hv, hv);
            dot_acc += dot(hv, w4[i]);
        }
    } else {
        for (uint i = tid; i < p.hidden; i += 32u) {
            float hv = float(h[i]);
            norm_sq += hv * hv;
            dot_acc += hv * w[i];
        }
    }
    norm_sq = simd_sum(norm_sq);
    dot_acc = simd_sum(dot_acc);
    if (tid == 0u) {
        float inv_norm = NORMALIZE_H ? rsqrt(norm_sq + 1e-8f) : 1.0f;
        scores_out[cls] = dot_acc * inv_norm + probe_bias[cls];
    }
}
)MSL";
    return ss.str();
}

std::string emit_embedding_lookup_msl(const KernelSpec& spec, std::string& kernel_name) {
    kernel_name = "mf_embedding_lookup";
    std::ostringstream ss;
    ss << msl_common_preamble();
    ss << "constant constexpr uint GROUP_SIZE = " << spec.group_size << ";\n";
    ss << "struct EmbedParams { uint num_tokens; uint hidden; uint groups_per_row; };\n";
    std::string sc_expr = scale_loader_expr(spec.scale_format);
    ss << "kernel void mf_embedding_lookup(\n"
       << "    device const uint* token_ids [[buffer(0)]],\n"
       << "    device const uchar* table [[buffer(1)]],\n"
       << "    device const uchar* scales [[buffer(2)]],\n"
       << "    device const half* biases [[buffer(3)]],\n"
       << "    device half* out [[buffer(4)]],\n"
       << "    constant EmbedParams& p [[buffer(5)]],\n"
       << "    uint2 gid [[thread_position_in_grid]]) {\n"
       << "    (void)scales; (void)biases;\n"
       << "    uint d = gid.x; uint tok = gid.y;\n"
       << "    if (tok >= p.num_tokens || d >= p.hidden) return;\n"
       << "    uint row = token_ids[tok];\n";
    if (spec.quant_mode == QuantMode::FP16) {
        ss << "    out[tok * p.hidden + d] = ((device const half*)table)[row * p.hidden + d];\n";
    } else if (spec.quant_mode == QuantMode::BF16) {
        ss << "    out[tok * p.hidden + d] = half(((device const bfloat*)table)[row * p.hidden + d]);\n";
    } else if (spec.quant_mode == QuantMode::FP8_E4M3) {
        ss << "    uint sc_idx = row * p.groups_per_row + (d / GROUP_SIZE);\n"
           << "    out[tok * p.hidden + d] = half(fp8_e4m3_to_float(table[row * p.hidden + d]) * (" << sc_expr << "));\n";
    } else if (spec.quant_mode == QuantMode::FP4_E2M1) {
        ss << "    uint packed = ((device const uint*)table)[row * (p.hidden / 8u) + (d / 8u)];\n"
           << "    uint nib = (packed >> ((d & 7u) * 4u)) & 0xFu;\n"
           << "    uint sc_idx = row * p.groups_per_row + (d / GROUP_SIZE);\n"
           << "    out[tok * p.hidden + d] = half(float(kFp4E2M1Lut[nib]) * (" << sc_expr << "));\n";
    } else if (spec.quant_mode == QuantMode::MLX_AFFINE_Q4) {
        ss << "    uint packed = ((device const uint*)table)[row * (p.hidden / 8u) + (d / 8u)];\n"
           << "    uint nib = (packed >> ((d & 7u) * 4u)) & 0xFu;\n"
           << "    uint sc_idx = row * p.groups_per_row + (d / GROUP_SIZE);\n"
           << "    out[tok * p.hidden + d] = half(float(nib) * (" << sc_expr << ") + float(biases[sc_idx]));\n";
    } else {
        ss << "    out[tok * p.hidden + d] = half(dequant_gguf_elem(table, row, d, p.hidden, "
           << static_cast<uint32_t>(spec.quant_mode) << "u));\n";
    }
    ss << "}\n";
    return ss.str();
}

std::string emit_argmax_msl(std::string& kernel_name) {
    kernel_name = "mf_argmax_logits";
    return msl_common_preamble() + R"MSL(
struct ArgmaxParams { uint rows; uint vocab; };

kernel void mf_argmax_logits(
    device const half* logits [[buffer(0)]],
    device uint* out_tokens [[buffer(1)]],
    constant ArgmaxParams& p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (row >= p.rows) return;
    threadgroup float sg_val[8];
    threadgroup uint sg_idx[8];
    device const half* row_ptr = logits + row * p.vocab;
    float best_v = -INFINITY;
    uint best_i = 0u;
    if ((p.vocab & 3u) == 0u) {
        uint n4 = p.vocab >> 2;
        device const half4* row4 = (device const half4*)row_ptr;
        for (uint i = tid; i < n4; i += 256u) {
            float4 v = float4(row4[i]);
            uint base = i << 2;
            if (v.x > best_v) { best_v = v.x; best_i = base; }
            if (v.y > best_v) { best_v = v.y; best_i = base + 1u; }
            if (v.z > best_v) { best_v = v.z; best_i = base + 2u; }
            if (v.w > best_v) { best_v = v.w; best_i = base + 3u; }
        }
    } else {
        for (uint i = tid; i < p.vocab; i += 256u) {
            float v = float(row_ptr[i]);
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
    }
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        float ov = simd_shuffle_down(best_v, offset);
        uint oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sg_val[sg] = best_v;
        sg_idx[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_val[lane] : -INFINITY;
        uint idx = (lane < 8u) ? sg_idx[lane] : 0u;
        for (uint offset = 4u; offset > 0u; offset >>= 1u) {
            float ov = simd_shuffle_down(v, offset);
            uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) out_tokens[row] = idx;
    }
}
)MSL";
}

std::string emit_fused_chain_msl(const KernelSpec& spec, std::string& kernel_name) {
    kernel_name = "mf_fused_chain";
    std::ostringstream ss;
    ss << msl_common_preamble();
    ss << "struct ChainParams { uint count; float scalar; };\n"
       << "kernel void mf_fused_chain(\n"
       << "    device const half* A [[buffer(0)]],\n"
       << "    device const half* B [[buffer(1)]],\n"
       << "    device half* Out [[buffer(2)]],\n"
       << "    constant ChainParams& p [[buffer(3)]],\n"
       << "    uint gid [[thread_position_in_grid]]) {\n"
       << "    if (gid >= p.count) return;\n"
       << "    float v = float(A[gid]);\n"
       << "    float b = float(B[gid]);\n";
    for (FusionOpKind op : spec.fusion_ops) {
        switch (op) {
            case FusionOpKind::AddResidual: ss << "    v = v + b;\n"; break;
            case FusionOpKind::Scale: ss << "    v = v * p.scalar;\n"; break;
            case FusionOpKind::SiLU: ss << "    v = v / (1.0f + fast::exp2(-v * 1.4426950408889634f));\n"; break;
            case FusionOpKind::Mul: ss << "    v = v * b;\n"; break;
            case FusionOpKind::RmsNorm: break;
        }
    }
    ss << "    Out[gid] = half(v);\n}\n";
    return ss.str();
}

}  // namespace sillycon::detail
