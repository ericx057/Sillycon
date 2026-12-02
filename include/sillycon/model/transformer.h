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

#include "sillycon/memory/jit_gc.h"
#include "sillycon/metal/device.h"
#include "sillycon/metal/kernels.h"
#include "sillycon/model/mlx_loader.h"
#include "sillycon/runtime/kv_cache.h"
#include "sillycon/types.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace sillycon {

struct VarlenBatchInput {
    std::vector<uint32_t> token_ids;
    std::vector<uint32_t> token_seq_local_id;
    std::vector<uint32_t> token_positions;
    std::vector<uint64_t> seq_ids;
    std::vector<uint32_t> seq_kv_lens;
    bool all_single_token_decode = false;
    bool compute_argmax_only = false;
    std::vector<uint32_t> logit_token_indices;
};

struct ResidualTapHook {
    uint32_t tap_layer = 0;
    uint32_t token_offset = 0;
    const MetalBuffer* probe_weights = nullptr;
    const MetalBuffer* probe_bias = nullptr;
    uint32_t num_classes = 0;
    bool normalize_h = true;
    std::function<bool(const float* scores, uint32_t num_classes)> should_early_exit;
};

struct ForwardOutput {
    std::vector<uint32_t> argmax_tokens;
    std::vector<std::vector<float>> logits_f32;
    std::vector<float> tapped_residual_f32;
    std::vector<float> probe_scores;
    uint64_t fence_id = 0;
    double gpu_ms = 0.0;
    uint32_t layers_executed = 0;
    uint32_t layers_skipped = 0;
    bool early_exited = false;
};

class TransformerRunner {
public:
    static Result<std::unique_ptr<TransformerRunner>> create(
        std::shared_ptr<MetalDevice> device,
        std::shared_ptr<KernelRunner> kernels,
        std::shared_ptr<MlxModelWeights> weights,
        uint32_t max_batch_tokens = 512,
        uint32_t max_batch_seqs = 32);

    Result<ForwardOutput> forward(const VarlenBatchInput& batch,
                                  PagedKVCache& kv_cache,
                                  const ResidualTapHook* tap_hook = nullptr,
                                  int32_t stop_after_layer = -1);

    [[nodiscard]] const ModelConfig& config() const { return weights_->config; }
    [[nodiscard]] const ActivationSlotPlan& activation_plan() const { return act_plan_; }

private:
    TransformerRunner() = default;

    Result<void> allocate_workspaces(uint32_t max_tokens, uint32_t max_seqs);

    std::shared_ptr<MetalDevice> device_;
    std::shared_ptr<KernelRunner> kernels_;
    std::shared_ptr<MlxModelWeights> weights_;

    uint32_t max_batch_tokens_ = 0;
    uint32_t max_batch_seqs_ = 0;
    uint32_t max_blocks_per_seq_ = 0;
    uint32_t max_logit_rows_ = 0;
    uint32_t flash_decode_splits_ = 8;
    static constexpr uint32_t kMaxProbeClasses = 256;

    ActivationSlotPlan act_plan_;
    std::vector<MetalBuffer> act_slots_;

    MetalBuffer token_ids_buf_;
    MetalBuffer token_seq_buf_;
    MetalBuffer token_pos_buf_;
    MetalBuffer seq_lens_buf_;
    MetalBuffer block_tables_buf_;

    MetalBuffer q_buf_;
    MetalBuffer k_buf_;
    MetalBuffer v_buf_;
    MetalBuffer attn_out_buf_;
    MetalBuffer gate_buf_;
    MetalBuffer up_buf_;
    MetalBuffer partial_out_buf_;
    MetalBuffer partial_m_buf_;
    MetalBuffer partial_l_buf_;
    MetalBuffer logits_buf_;
    MetalBuffer argmax_buf_;
    MetalBuffer probe_scores_buf_;
};

}  // namespace sillycon
