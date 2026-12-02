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

#include "sillycon/model/transformer.h"

#include <algorithm>
#include <cstring>

namespace sillycon {

Result<std::unique_ptr<TransformerRunner>> TransformerRunner::create(
    std::shared_ptr<MetalDevice> device,
    std::shared_ptr<KernelRunner> kernels,
    std::shared_ptr<MlxModelWeights> weights,
    uint32_t max_batch_tokens,
    uint32_t max_batch_seqs) {
    if (!device || !kernels || !weights) {
        return err("Invalid null dependency in TransformerRunner::create");
    }
    auto runner = std::unique_ptr<TransformerRunner>(new TransformerRunner());
    runner->device_ = std::move(device);
    runner->kernels_ = std::move(kernels);
    runner->weights_ = std::move(weights);
    auto alloc = runner->allocate_workspaces(max_batch_tokens, max_batch_seqs);
    if (!alloc) return alloc.error();
    return runner;
}

Result<void> TransformerRunner::allocate_workspaces(uint32_t max_tokens, uint32_t max_seqs) {
    max_batch_tokens_ = max_tokens;
    max_batch_seqs_ = max_seqs;
    const auto& cfg = weights_->config;
    max_blocks_per_seq_ = std::max<uint32_t>((cfg.max_position_embeddings + 15u) / 16u, 64u);

    size_t hidden_bytes = static_cast<size_t>(max_tokens) * cfg.hidden_size * sizeof(uint16_t);
    std::vector<TensorLifetime> lifetimes = {
        {0, 0, 100, hidden_bytes},
        {1, 1, 4, hidden_bytes},
        {2, 2, 5, hidden_bytes},
        {3, 5, 8, hidden_bytes},
    };
    act_plan_ = JitGarbageCollector::plan_activation_slots(lifetimes);
    act_slots_.clear();
    act_slots_.reserve(act_plan_.total_slots_needed);
    for (uint32_t s = 0; s < act_plan_.total_slots_needed; ++s) {
        auto b = device_->alloc_shared(std::max<size_t>(hidden_bytes, 256), true);
        if (!b) return b.error();
        act_slots_.push_back(std::move(b.value()));
    }

    auto alloc_buf = [&](MetalBuffer& dst, size_t bytes) -> Result<void> {
        auto res = device_->alloc_shared(std::max<size_t>(bytes, 256), true);
        if (!res) return res.error();
        dst = std::move(res.value());
        return ok();
    };

    uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
    uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    if (auto r = alloc_buf(token_ids_buf_, max_tokens * sizeof(uint32_t)); !r) return r;
    if (auto r = alloc_buf(token_seq_buf_, max_tokens * sizeof(uint32_t)); !r) return r;
    if (auto r = alloc_buf(token_pos_buf_, max_tokens * sizeof(uint32_t)); !r) return r;
    if (auto r = alloc_buf(seq_lens_buf_, max_seqs * sizeof(uint32_t)); !r) return r;
    if (auto r = alloc_buf(block_tables_buf_, static_cast<size_t>(max_seqs) * max_blocks_per_seq_ * sizeof(uint32_t)); !r) return r;

    if (auto r = alloc_buf(q_buf_, static_cast<size_t>(max_tokens) * q_dim * sizeof(uint16_t)); !r) return r;
    if (auto r = alloc_buf(k_buf_, static_cast<size_t>(max_tokens) * kv_dim * sizeof(uint16_t)); !r) return r;
    if (auto r = alloc_buf(v_buf_, static_cast<size_t>(max_tokens) * kv_dim * sizeof(uint16_t)); !r) return r;
    if (auto r = alloc_buf(attn_out_buf_, static_cast<size_t>(max_tokens) * q_dim * sizeof(uint16_t)); !r) return r;
    if (auto r = alloc_buf(gate_buf_, static_cast<size_t>(max_tokens) * cfg.intermediate_size * sizeof(uint16_t)); !r) return r;
    if (auto r = alloc_buf(up_buf_, static_cast<size_t>(max_tokens) * cfg.intermediate_size * sizeof(uint16_t)); !r) return r;

    size_t partial_entries = static_cast<size_t>(max_seqs) * cfg.num_attention_heads * flash_decode_splits_;
    if (auto r = alloc_buf(partial_out_buf_, partial_entries * cfg.head_dim * sizeof(float)); !r) return r;
    if (auto r = alloc_buf(partial_m_buf_, partial_entries * sizeof(float)); !r) return r;
    if (auto r = alloc_buf(partial_l_buf_, partial_entries * sizeof(float)); !r) return r;

    max_logit_rows_ = std::min<uint32_t>(max_tokens, 64);
    if (auto r = alloc_buf(logits_buf_, static_cast<size_t>(max_logit_rows_) * cfg.vocab_size * sizeof(uint16_t)); !r) return r;
    if (auto r = alloc_buf(argmax_buf_, max_logit_rows_ * sizeof(uint32_t)); !r) return r;
    if (auto r = alloc_buf(probe_scores_buf_, kMaxProbeClasses * sizeof(float)); !r) return r;

    return ok();
}

Result<ForwardOutput> TransformerRunner::forward(const VarlenBatchInput& batch,
                                                 PagedKVCache& kv_cache,
                                                 const ResidualTapHook* tap_hook,
                                                 int32_t stop_after_layer) {
    uint32_t M = static_cast<uint32_t>(batch.token_ids.size());
    uint32_t B = static_cast<uint32_t>(batch.seq_ids.size());
    if (M == 0 || B == 0) [[unlikely]] return err("Empty batch in TransformerRunner::forward");
    if (M > max_batch_tokens_ || B > max_batch_seqs_) [[unlikely]] {
        return err("Batch exceeds pre-allocated TransformerRunner workspace capacity");
    }
    if (batch.token_seq_local_id.size() < M || batch.token_positions.size() < M || batch.seq_kv_lens.size() < B) [[unlikely]] {
        return err("Batch metadata size mismatch in TransformerRunner::forward");
    }
    if (batch.logit_token_indices.size() > max_logit_rows_) [[unlikely]] {
        return err("logit_token_indices exceeds pre-allocated logit buffer capacity");
    }
    if (tap_hook && tap_hook->num_classes > kMaxProbeClasses) [[unlikely]] {
        return err("ResidualTapHook num_classes exceeds probe score buffer capacity");
    }

    const auto& cfg = weights_->config;
    const auto& kv_cfg = kv_cache.config();

    std::memcpy(token_ids_buf_.data(), batch.token_ids.data(), M * sizeof(uint32_t));
    std::memcpy(token_seq_buf_.data(), batch.token_seq_local_id.data(), M * sizeof(uint32_t));
    std::memcpy(token_pos_buf_.data(), batch.token_positions.data(), M * sizeof(uint32_t));
    std::memcpy(seq_lens_buf_.data(), batch.seq_kv_lens.data(), B * sizeof(uint32_t));

    auto* bt = block_tables_buf_.as<uint32_t>();
    for (uint32_t s = 0; s < B; ++s) {
        const auto* seq = kv_cache.get_sequence(batch.seq_ids[s]);
        if (!seq) [[unlikely]] return err("Missing sequence KV state in TransformerRunner::forward");
        uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(seq->block_slots.size()), max_blocks_per_seq_);
        std::memcpy(bt + s * max_blocks_per_seq_, seq->block_slots.data(), count * sizeof(uint32_t));
    }

    BufferView hidden_v{&act_slots_[act_plan_.tensor_to_slot[0]], 0};
    BufferView norm_v{&act_slots_[act_plan_.tensor_to_slot[1]], 0};
    BufferView tmp_v{&act_slots_[act_plan_.tensor_to_slot[2]], 0};

    uint32_t final_layer = (stop_after_layer >= 0 && static_cast<uint32_t>(stop_after_layer) < cfg.num_hidden_layers)
        ? static_cast<uint32_t>(stop_after_layer) + 1u
        : cfg.num_hidden_layers;

    bool has_tap = (tap_hook != nullptr && tap_hook->probe_weights != nullptr &&
                    tap_hook->probe_bias != nullptr && tap_hook->num_classes > 0 &&
                    tap_hook->tap_layer < final_layer);

    uint32_t max_kv_len = 0;
    for (uint32_t l : batch.seq_kv_lens) max_kv_len = std::max(max_kv_len, l);

    auto encode_layer = [&](CommandBatch& cmd, uint32_t l) -> Result<void> {
        const auto& lw = weights_->layers[l];
        if (auto r = kernels_->encode_rmsnorm(cmd, hidden_v, {}, lw.input_layernorm, norm_v, M, cfg.hidden_size, cfg.rms_norm_eps, false); !r) return r;
        if (M <= 8) {
            if (auto r = kernels_->encode_fused_rmsnorm_qkv(
                    cmd, norm_v, lw.input_layernorm,
                    lw.q_proj, lw.k_proj, lw.v_proj,
                    {&q_buf_, 0}, {&k_buf_, 0}, {&v_buf_, 0},
                    M, cfg.rms_norm_eps); !r) return r;
        } else {
            if (auto r = kernels_->encode_linear(cmd, norm_v, lw.q_proj, {&q_buf_, 0}, M); !r) return r;
            if (auto r = kernels_->encode_linear(cmd, norm_v, lw.k_proj, {&k_buf_, 0}, M); !r) return r;
            if (auto r = kernels_->encode_linear(cmd, norm_v, lw.v_proj, {&v_buf_, 0}, M); !r) return r;
        }

        if (auto r = kernels_->encode_rope_kv_write(
                cmd, {&q_buf_, 0}, {&k_buf_, 0}, {&v_buf_, 0},
                lw.q_norm, lw.k_norm,
                kv_cache.k_pool(l), kv_cache.v_pool(l),
                kv_cache.k_scales(l), kv_cache.v_scales(l),
                {&token_seq_buf_, 0}, {&token_pos_buf_, 0}, {&block_tables_buf_, 0},
                M, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                kv_cfg.page_size, max_blocks_per_seq_, cfg.rope_theta, cfg.rms_norm_eps,
                kv_cfg.kv_dtype, cfg.qk_norm); !r) return r;

        if (batch.all_single_token_decode && M == B) {
            if (max_kv_len <= 512) {
                if (auto r = kernels_->encode_single_pass_flash_decode(
                        cmd, {&q_buf_, 0}, kv_cache.k_pool(l), kv_cache.v_pool(l),
                        kv_cache.k_scales(l), kv_cache.v_scales(l),
                        {&seq_lens_buf_, 0}, {&block_tables_buf_, 0},
                        {&attn_out_buf_, 0}, B, cfg.num_attention_heads, cfg.num_key_value_heads,
                        cfg.head_dim, kv_cfg.page_size, max_blocks_per_seq_, kv_cfg.kv_dtype); !r) return r;
            } else {
                if (auto r = kernels_->encode_paged_flash_decode(
                        cmd, {&q_buf_, 0}, kv_cache.k_pool(l), kv_cache.v_pool(l),
                        kv_cache.k_scales(l), kv_cache.v_scales(l),
                        {&seq_lens_buf_, 0}, {&block_tables_buf_, 0},
                        {&partial_out_buf_, 0}, {&partial_m_buf_, 0}, {&partial_l_buf_, 0},
                        {&attn_out_buf_, 0}, B, cfg.num_attention_heads, cfg.num_key_value_heads,
                        cfg.head_dim, kv_cfg.page_size, max_blocks_per_seq_,
                        flash_decode_splits_, kv_cfg.kv_dtype); !r) return r;
            }
        } else {
            if (auto r = kernels_->encode_varlen_flash_attn(
                    cmd, {&q_buf_, 0}, kv_cache.k_pool(l), kv_cache.v_pool(l),
                    kv_cache.k_scales(l), kv_cache.v_scales(l),
                    {&token_seq_buf_, 0}, {&token_pos_buf_, 0}, {&block_tables_buf_, 0},
                    {&attn_out_buf_, 0}, M, cfg.num_attention_heads, cfg.num_key_value_heads,
                    cfg.head_dim, kv_cfg.page_size, max_blocks_per_seq_, kv_cfg.kv_dtype); !r) return r;
        }

        if (M <= 8) {
            if (auto r = kernels_->encode_linear(cmd, {&attn_out_buf_, 0}, lw.o_proj, hidden_v, M, EpilogueOp::AddResidual, hidden_v); !r) return r;
            if (auto r = kernels_->encode_rmsnorm(cmd, hidden_v, {}, lw.post_attention_layernorm, norm_v, M, cfg.hidden_size, cfg.rms_norm_eps, false); !r) return r;
            if (auto r = kernels_->encode_fused_rmsnorm_gate_up_swiglu(
                    cmd, norm_v, lw.post_attention_layernorm,
                    lw.gate_proj, lw.up_proj, {&gate_buf_, 0}, M, cfg.rms_norm_eps); !r) return r;
            if (auto r = kernels_->encode_linear(cmd, {&gate_buf_, 0}, lw.down_proj, hidden_v, M, EpilogueOp::AddResidual, hidden_v); !r) return r;
        } else {
            if (auto r = kernels_->encode_linear(cmd, {&attn_out_buf_, 0}, lw.o_proj, tmp_v, M); !r) return r;
            if (auto r = kernels_->encode_rmsnorm(cmd, tmp_v, hidden_v, lw.post_attention_layernorm, norm_v, M, cfg.hidden_size, cfg.rms_norm_eps, true); !r) return r;
            if (auto r = kernels_->encode_linear(cmd, norm_v, lw.gate_proj, {&gate_buf_, 0}, M); !r) return r;
            if (auto r = kernels_->encode_linear(cmd, norm_v, lw.up_proj, {&up_buf_, 0}, M); !r) return r;
            if (auto r = kernels_->encode_swiglu(cmd, {&gate_buf_, 0}, {&up_buf_, 0}, {&gate_buf_, 0}, M * cfg.intermediate_size); !r) return r;
            if (auto r = kernels_->encode_linear(cmd, {&gate_buf_, 0}, lw.down_proj, hidden_v, M, EpilogueOp::AddResidual, hidden_v); !r) return r;
        }
        return ok();
    };

    ForwardOutput out;
    uint32_t start_layer = 0;

    {
        CommandBatch cmd(device_);
        if (auto r = kernels_->encode_embedding(cmd, {&token_ids_buf_, 0}, weights_->embed_tokens, hidden_v, M); !r) {
            return r.error();
        }

        uint32_t split_end = has_tap ? (tap_hook->tap_layer + 1u) : final_layer;
        for (uint32_t l = 0; l < split_end; ++l) {
            if (auto r = encode_layer(cmd, l); !r) return r.error();
        }
        out.layers_executed = split_end;

        if (has_tap) {
            if (auto r = kernels_->encode_residual_probe(
                    cmd, hidden_v,
                    {tap_hook->probe_weights, 0}, {tap_hook->probe_bias, 0},
                    {&probe_scores_buf_, 0}, cfg.hidden_size, tap_hook->num_classes,
                    tap_hook->token_offset, tap_hook->normalize_h); !r) {
                return r.error();
            }
            out.fence_id = cmd.commit_and_wait();
            out.gpu_ms += cmd.last_gpu_ms();

            out.probe_scores.assign(probe_scores_buf_.as<float>(),
                                    probe_scores_buf_.as<float>() + tap_hook->num_classes);
            if (tap_hook->should_early_exit &&
                tap_hook->should_early_exit(out.probe_scores.data(), tap_hook->num_classes)) {
                out.early_exited = true;
                out.layers_skipped = cfg.num_hidden_layers - out.layers_executed;
                return out;
            }
            start_layer = split_end;
        } else if (stop_after_layer >= 0) {
            out.fence_id = cmd.commit_and_wait();
            out.gpu_ms += cmd.last_gpu_ms();
            out.layers_skipped = cfg.num_hidden_layers - out.layers_executed;
            const auto* hp = hidden_v.buffer->as<uint16_t>() + (M - 1u) * cfg.hidden_size;
            out.tapped_residual_f32.resize(cfg.hidden_size);
            for (uint32_t d = 0; d < cfg.hidden_size; ++d) {
                out.tapped_residual_f32[d] = fp16_to_float(hp[d]);
            }
            return out;
        } else {
            uint32_t fallback_idx = M - 1u;
            const uint32_t* idx_ptr = batch.logit_token_indices.empty() ? &fallback_idx : batch.logit_token_indices.data();
            size_t idx_count = batch.logit_token_indices.empty() ? 1u : batch.logit_token_indices.size();

            if (idx_count == 1u) {
                size_t row_off = static_cast<size_t>(idx_ptr[0]) * cfg.hidden_size * sizeof(uint16_t);
                if (auto r = kernels_->encode_rmsnorm(cmd, {hidden_v.buffer, row_off}, {}, weights_->final_norm, norm_v, 1, cfg.hidden_size, cfg.rms_norm_eps, false); !r) return r.error();
                if (auto r = kernels_->encode_linear(cmd, norm_v, weights_->lm_head, {&logits_buf_, 0}, 1); !r) return r.error();
                if (batch.compute_argmax_only) {
                    if (auto r = kernels_->encode_argmax(cmd, {&logits_buf_, 0}, {&argmax_buf_, 0}, 1, cfg.vocab_size); !r) return r.error();
                }
            } else if (idx_count == M && idx_ptr[0] == 0 && idx_ptr[idx_count - 1] == M - 1u && M <= 64) {
                if (auto r = kernels_->encode_rmsnorm(cmd, hidden_v, {}, weights_->final_norm, norm_v, M, cfg.hidden_size, cfg.rms_norm_eps, false); !r) return r.error();
                if (auto r = kernels_->encode_linear(cmd, norm_v, weights_->lm_head, {&logits_buf_, 0}, M); !r) return r.error();
                if (batch.compute_argmax_only) {
                    if (auto r = kernels_->encode_argmax(cmd, {&logits_buf_, 0}, {&argmax_buf_, 0}, M, cfg.vocab_size); !r) return r.error();
                }
            } else {
                if (auto r = kernels_->encode_rmsnorm(cmd, hidden_v, {}, weights_->final_norm, norm_v, M, cfg.hidden_size, cfg.rms_norm_eps, false); !r) return r.error();
                for (size_t i = 0; i < idx_count; ++i) {
                    size_t row_off = static_cast<size_t>(idx_ptr[i]) * cfg.hidden_size * sizeof(uint16_t);
                    size_t out_off = i * cfg.vocab_size * sizeof(uint16_t);
                    if (auto r = kernels_->encode_linear(cmd, {norm_v.buffer, row_off}, weights_->lm_head, {&logits_buf_, out_off}, 1); !r) return r.error();
                }
                if (batch.compute_argmax_only) {
                    if (auto r = kernels_->encode_argmax(cmd, {&logits_buf_, 0}, {&argmax_buf_, 0},
                                                         static_cast<uint32_t>(idx_count), cfg.vocab_size); !r) return r.error();
                }
            }
            out.fence_id = cmd.commit_and_wait();
            out.gpu_ms += cmd.last_gpu_ms();

            if (batch.compute_argmax_only) {
                out.argmax_tokens.assign(argmax_buf_.as<uint32_t>(), argmax_buf_.as<uint32_t>() + idx_count);
            } else {
                out.logits_f32.resize(idx_count);
                for (size_t i = 0; i < idx_count; ++i) {
                    out.logits_f32[i].resize(cfg.vocab_size);
                    const auto* row = logits_buf_.as<uint16_t>() + i * cfg.vocab_size;
                    for (uint32_t v = 0; v < cfg.vocab_size; ++v) {
                        out.logits_f32[i][v] = fp16_to_float(row[v]);
                    }
                }
            }
            return out;
        }
    }

    CommandBatch cmd2(device_);
    for (uint32_t l = start_layer; l < final_layer; ++l) {
        if (auto r = encode_layer(cmd2, l); !r) return r.error();
    }
    out.layers_executed = final_layer;
    if (auto r = kernels_->encode_rmsnorm(cmd2, hidden_v, {}, weights_->final_norm, norm_v, M, cfg.hidden_size, cfg.rms_norm_eps, false); !r) return r.error();

    std::vector<uint32_t> indices = batch.logit_token_indices;
    if (indices.empty()) indices.push_back(M - 1u);
    for (uint32_t i = 0; i < indices.size(); ++i) {
        size_t row_off = static_cast<size_t>(indices[i]) * cfg.hidden_size * sizeof(uint16_t);
        size_t out_off = static_cast<size_t>(i) * cfg.vocab_size * sizeof(uint16_t);
        if (auto r = kernels_->encode_linear(cmd2, {norm_v.buffer, row_off}, weights_->lm_head, {&logits_buf_, out_off}, 1); !r) return r.error();
    }
    if (batch.compute_argmax_only) {
        if (auto r = kernels_->encode_argmax(cmd2, {&logits_buf_, 0}, {&argmax_buf_, 0},
                                             static_cast<uint32_t>(indices.size()), cfg.vocab_size); !r) return r.error();
    }
    out.fence_id = cmd2.commit_and_wait();
    out.gpu_ms += cmd2.last_gpu_ms();

    if (batch.compute_argmax_only) {
        out.argmax_tokens.assign(argmax_buf_.as<uint32_t>(), argmax_buf_.as<uint32_t>() + indices.size());
    } else {
        out.logits_f32.resize(indices.size());
        for (size_t i = 0; i < indices.size(); ++i) {
            out.logits_f32[i].resize(cfg.vocab_size);
            const auto* row = logits_buf_.as<uint16_t>() + i * cfg.vocab_size;
            for (uint32_t v = 0; v < cfg.vocab_size; ++v) {
                out.logits_f32[i][v] = fp16_to_float(row[v]);
            }
        }
    }
    return out;
}

}  // namespace sillycon
