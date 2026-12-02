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

#pragma once

#include "sillycon/metal/micro_compiler.h"

#include <bit>
#include <string>

namespace sillycon::detail {

inline std::string div_pow2_expr(const char* var, uint32_t d) {
    if (d > 0u && (d & (d - 1u)) == 0u) {
        return "((" + std::string(var) + ") >> " + std::to_string(std::countr_zero(d)) + "u)";
    }
    return "((" + std::string(var) + ") / " + std::to_string(d) + "u)";
}

inline std::string mod_pow2_expr(const char* var, uint32_t d) {
    if (d > 0u && (d & (d - 1u)) == 0u) {
        return "((" + std::string(var) + ") & " + std::to_string(d - 1u) + "u)";
    }
    return "((" + std::string(var) + ") % " + std::to_string(d) + "u)";
}

std::string msl_common_preamble();
std::string scale_type_str(ScaleFormat fmt);
std::string scale_loader_expr(ScaleFormat fmt);
bool supports_quad_row(QuantMode qm);
std::string emit_quad_dot_helper(const std::string& fn_name,
                                 QuantMode qm,
                                 ScaleFormat sf,
                                 uint32_t group_size,
                                 uint32_t batch_m,
                                 bool split_two_matrices = false);
std::string emit_sram_dot_helper(const std::string& fn_name,
                                 QuantMode qm,
                                 ScaleFormat sf,
                                 uint32_t group_size,
                                 uint32_t batch_m,
                                 bool dual_row = true);

std::string emit_quant_gemv_msl(const KernelSpec& spec, std::string& kernel_name);
std::string emit_tiled_gemm_msl(const KernelSpec& spec, std::string& kernel_name);
std::string emit_fused_rmsnorm_qkv_msl(const KernelSpec& spec, std::string& kernel_name);
std::string emit_fused_rmsnorm_gate_up_swiglu_msl(const KernelSpec& spec, std::string& kernel_name);
std::string emit_single_pass_flash_decode_msl(const KernelSpec& spec, std::string& kernel_name);
std::string emit_varlen_flash_attn_msl(const KernelSpec& spec, std::string& kernel_name);
std::string emit_paged_flash_decode_msl(const KernelSpec& spec, std::string& kernel_name);
std::string emit_flash_decode_reduce_msl(const KernelSpec& spec, std::string& kernel_name);
std::string emit_fused_rmsnorm_msl(const KernelSpec& spec, std::string& kernel_name);
std::string emit_fused_rope_kv_msl(const KernelSpec& spec, std::string& kernel_name);
std::string emit_fused_swiglu_msl(std::string& kernel_name);
std::string emit_residual_tool_probe_msl(const KernelSpec& spec, std::string& kernel_name);
std::string emit_embedding_lookup_msl(const KernelSpec& spec, std::string& kernel_name);
std::string emit_argmax_msl(std::string& kernel_name);
std::string emit_fused_chain_msl(const KernelSpec& spec, std::string& kernel_name);

}  // namespace sillycon::detail
