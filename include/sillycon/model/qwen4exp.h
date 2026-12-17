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

#include "sillycon/model/gguf_file.h"
#include "sillycon/model/inkling2.h"
#include "sillycon/types.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sillycon {

struct Qwen4ExpConfig {
    uint32_t n_layer_all = 0;
    uint32_t n_layer = 0;
    uint32_t nextn_predict_layers = 0;
    uint32_t n_embd = 0;
    uint32_t n_vocab = 0;
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim = 0;
    uint32_t n_rot = 0;
    float rope_base = 10000000.0f;
    float rms_eps = 1e-6f;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_ff_exp = 0;
    uint32_t n_ff_shexp = 0;
    uint32_t hc_mult = 4;
    uint32_t hc_low_rank = 256;
    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_state_size = 128;
    uint32_t ssm_group_count = 16;
    uint32_t ssm_dt_rank = 32;
    uint32_t ssm_inner_size = 4096;
    uint32_t ple_layer = UINT32_MAX;
    uint32_t ple_ngram_size = 3;
    uint32_t ple_heads_per_ngram = 8;
    uint32_t ple_n_heads = 0;
    uint32_t ple_head_dim = 128;
    uint32_t ple_conv_kernel = 4;
    uint32_t ple_eos_token_id = 0;
    uint32_t ple_image_token_id = 0;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;
    std::vector<bool> is_recurrent;
    uint32_t eos_token = 0;

    static bool supports(const std::string& arch);
    static Result<Qwen4ExpConfig> from_gguf(const GgufFile& file);
};

struct Qwen4ExpSnapshot {
    std::vector<uint32_t> tokens;
    uint32_t prefix_len = 0;
    std::vector<uint8_t> ssm_states;
    std::vector<uint8_t> conv_states;
    std::vector<uint8_t> ple_conv_state;
    std::vector<uint8_t> kv_data;
};

class Qwen4ExpRunner {
public:
    ~Qwen4ExpRunner();
    Qwen4ExpRunner(const Qwen4ExpRunner&) = delete;
    Qwen4ExpRunner& operator=(const Qwen4ExpRunner&) = delete;

    static Result<std::unique_ptr<Qwen4ExpRunner>> create(const std::string& gguf_path, Inkling2Options opts = {});

    void reset();
    Result<uint32_t> prefill(const std::vector<uint32_t>& tokens, uint32_t pos0, std::vector<float>* logits = nullptr);
    Result<uint32_t> step(uint32_t token, uint32_t pos, std::vector<float>* logits = nullptr);
    Result<std::vector<uint32_t>> step_mtp_greedy(uint32_t token, uint32_t pos);

    [[nodiscard]] const Qwen4ExpConfig& config() const;
    [[nodiscard]] const Inkling2StepTiming& timing() const;
    [[nodiscard]] const Inkling2StepTiming& last_timing() const { return timing(); }
    [[nodiscard]] PoolStats pool_stats() const;
    [[nodiscard]] const float* raw_logits() const;
    [[nodiscard]] bool has_mtp() const;

    Qwen4ExpSnapshot snapshot_state(const std::vector<uint32_t>& tokens) const;
    bool restore_state(const Qwen4ExpSnapshot& snap);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit Qwen4ExpRunner(std::unique_ptr<Impl> impl);
};

}  // namespace sillycon
