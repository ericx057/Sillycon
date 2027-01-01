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

#include "sillycon/metal/device.h"
#include "sillycon/metal/micro_compiler.h"
#include "sillycon/types.h"

#include <cstdint>
#include <memory>

namespace sillycon {

struct BufferView {
    const MetalBuffer* buffer = nullptr;
    size_t offset = 0;

    [[nodiscard]] bool valid() const { return buffer != nullptr && buffer->valid(); }
};

struct QuantLinearWeight {
    BufferView weight;
    BufferView scales;
    BufferView biases;
    QuantSpec spec;
    uint32_t out_features = 0;
    uint32_t in_features = 0;
};

class CommandBatch {
public:
    explicit CommandBatch(std::shared_ptr<MetalDevice> device);
    ~CommandBatch();

    CommandBatch(const CommandBatch&) = delete;
    CommandBatch& operator=(const CommandBatch&) = delete;

    void* raw_command_buffer() const { return cmd_buf_; }
    void* raw_encoder() const { return encoder_; }
    void bind_pipeline(void* pso);

    uint64_t commit_async();
    uint64_t commit_and_wait();
    [[nodiscard]] double last_gpu_ms() const { return last_gpu_ms_; }

private:
    void end_encoder();

    std::shared_ptr<MetalDevice> device_;
    void* cmd_buf_ = nullptr;
    void* encoder_ = nullptr;
    void* last_pso_ = nullptr;
    double last_gpu_ms_ = 0.0;
    bool committed_ = false;
};

class KernelRunner {
public:
    KernelRunner(std::shared_ptr<MetalDevice> device, std::shared_ptr<MicroCompiler> compiler);

    Result<void> encode_linear(CommandBatch& batch,
                               BufferView x,
                               const QuantLinearWeight& w,
                               BufferView y,
                               uint32_t m,
                               EpilogueOp epilogue = EpilogueOp::None,
                               BufferView residual = {});

    Result<void> encode_fused_rmsnorm_qkv(CommandBatch& batch,
                                          BufferView x,
                                          BufferView norm_w,
                                          const QuantLinearWeight& wq,
                                          const QuantLinearWeight& wk,
                                          const QuantLinearWeight& wv,
                                          BufferView q_out,
                                          BufferView k_out,
                                          BufferView v_out,
                                          uint32_t m,
                                          float eps);

    Result<void> encode_fused_rmsnorm_gate_up_swiglu(CommandBatch& batch,
                                                     BufferView x,
                                                     BufferView norm_w,
                                                     const QuantLinearWeight& w_gate,
                                                     const QuantLinearWeight& w_up,
                                                     BufferView out,
                                                     uint32_t m,
                                                     float eps);

    Result<void> encode_single_pass_flash_decode(CommandBatch& batch,
                                                 BufferView q,
                                                 BufferView k_pool,
                                                 BufferView v_pool,
                                                 BufferView k_scales,
                                                 BufferView v_scales,
                                                 BufferView seq_lens,
                                                 BufferView block_tables,
                                                 BufferView out,
                                                 uint32_t batch_size,
                                                 uint32_t num_q_heads,
                                                 uint32_t num_kv_heads,
                                                 uint32_t head_dim,
                                                 uint32_t page_size,
                                                 uint32_t max_blocks_per_seq,
                                                 DType kv_dtype);

    Result<void> encode_rmsnorm(CommandBatch& batch,
                                BufferView x,
                                BufferView residual,
                                BufferView weight,
                                BufferView out,
                                uint32_t rows,
                                uint32_t hidden,
                                float eps,
                                bool fuse_residual);

    Result<void> encode_rope_kv_write(CommandBatch& batch,
                                      BufferView q,
                                      BufferView k,
                                      BufferView v,
                                      BufferView q_norm_w,
                                      BufferView k_norm_w,
                                      BufferView k_pool,
                                      BufferView v_pool,
                                      BufferView k_scales,
                                      BufferView v_scales,
                                      BufferView token_seq_id,
                                      BufferView token_pos,
                                      BufferView block_tables,
                                      uint32_t total_tokens,
                                      uint32_t num_q_heads,
                                      uint32_t num_kv_heads,
                                      uint32_t head_dim,
                                      uint32_t page_size,
                                      uint32_t max_blocks_per_seq,
                                      float rope_theta,
                                      float rms_eps,
                                      DType kv_dtype,
                                      bool qk_norm);

    Result<void> encode_varlen_flash_attn(CommandBatch& batch,
                                          BufferView q,
                                          BufferView k_pool,
                                          BufferView v_pool,
                                          BufferView k_scales,
                                          BufferView v_scales,
                                          BufferView token_seq_id,
                                          BufferView token_pos,
                                          BufferView block_tables,
                                          BufferView out,
                                          uint32_t total_q_tokens,
                                          uint32_t num_q_heads,
                                          uint32_t num_kv_heads,
                                          uint32_t head_dim,
                                          uint32_t page_size,
                                          uint32_t max_blocks_per_seq,
                                          DType kv_dtype);

    Result<void> encode_paged_flash_decode(CommandBatch& batch,
                                           BufferView q,
                                           BufferView k_pool,
                                           BufferView v_pool,
                                           BufferView k_scales,
                                           BufferView v_scales,
                                           BufferView seq_lens,
                                           BufferView block_tables,
                                           BufferView partial_out,
                                           BufferView partial_m,
                                           BufferView partial_l,
                                           BufferView out,
                                           uint32_t batch_size,
                                           uint32_t num_q_heads,
                                           uint32_t num_kv_heads,
                                           uint32_t head_dim,
                                           uint32_t page_size,
                                           uint32_t max_blocks_per_seq,
                                           uint32_t num_splits,
                                           DType kv_dtype);

    Result<void> encode_swiglu(CommandBatch& batch,
                               BufferView gate,
                               BufferView up,
                               BufferView out,
                               uint32_t total_elems);

    Result<void> encode_residual_probe(CommandBatch& batch,
                                       BufferView hidden_states,
                                       BufferView probe_weights,
                                       BufferView probe_bias,
                                       BufferView scores_out,
                                       uint32_t hidden,
                                       uint32_t num_classes,
                                       uint32_t token_offset,
                                       bool normalize_h = true);

    Result<void> encode_embedding(CommandBatch& batch,
                                  BufferView token_ids,
                                  const QuantLinearWeight& embed_table,
                                  BufferView out,
                                  uint32_t num_tokens);

    Result<void> encode_argmax(CommandBatch& batch,
                               BufferView logits,
                               BufferView out_tokens,
                               uint32_t rows,
                               uint32_t vocab);

    [[nodiscard]] const MetalBuffer& dummy_buffer() const { return dummy_buf_; }

private:
    void* resolve_buf(BufferView view, size_t& out_offset) const;
    std::shared_ptr<MetalDevice> device_;
    std::shared_ptr<MicroCompiler> compiler_;
    MetalBuffer dummy_buf_;
};

}  // namespace sillycon
