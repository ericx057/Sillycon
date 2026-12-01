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
