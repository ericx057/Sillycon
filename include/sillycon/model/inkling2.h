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

#include "sillycon/memory/pool_allocator.h"
#include "sillycon/model/gguf_file.h"
#include "sillycon/types.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sillycon {

struct Inkling2Config {
    uint32_t n_layer = 0;
    uint32_t n_embd = 0;
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_ff_exp = 0;
    uint32_t n_vocab_padded = 0;
    uint32_t n_vocab = 0;
    uint32_t n_rel = 0;
    uint32_t rel_extent = 0;
    uint32_t n_swa = 0;
    uint32_t block_size = 0;
    uint32_t conv_len = 0;
    uint32_t loop_start = 0;
    uint32_t loop_end = 0;
    uint32_t loop_count = 0;
    uint32_t gate_rank = 0;
    uint32_t log_scale_floor = 0;
    float rms_eps = 0;
    float qk_clip = 0;
    float rel_clip = 0;
    float log_scale_alpha = 0;
    float expert_weights_scale = 0;
    float situ_beta = 0;
    float situ_linear_beta = 0;
    float logit_softcap = 0;
    uint32_t eos_token = 0;
    std::vector<bool> is_swa;

    [[nodiscard]] uint32_t n_slots() const { return n_layer + (loop_count - 1) * (loop_end - loop_start); }
    static Result<Inkling2Config> from_gguf(const GgufFile& f);
};

enum class KvCacheType { F16, TQ4 };

struct Inkling2Options {
    uint32_t max_ctx = 4096;
    FitPolicy fit_policy = FitPolicy::FirstFit;
    KvCacheType kv_cache = KvCacheType::F16;
};

struct Inkling2StepTiming {
    double gpu_ms = 0;
    double wall_ms = 0;
};

struct Inkling2StateSnapshot {
    std::vector<uint32_t> tokens;
    std::vector<uint8_t> ephemeral_kv;
};

struct Inkling2FullSnapshot {
    std::vector<uint32_t> tokens;
    uint32_t prefix_len = 0;
    uint32_t kv_cache_type = 0;
    uint32_t n_slots = 0;
    std::vector<uint8_t> data;
};

class Inkling2Runner {
public:
    ~Inkling2Runner();
    Inkling2Runner(const Inkling2Runner&) = delete;
    Inkling2Runner& operator=(const Inkling2Runner&) = delete;

    static Result<std::unique_ptr<Inkling2Runner>> create(const std::string& gguf_path, const Inkling2Options& opts);

    Result<uint32_t> step(uint32_t token, uint32_t pos, std::vector<float>* logits = nullptr);
    Result<uint32_t> prefill(const std::vector<uint32_t>& tokens, uint32_t pos, std::vector<float>* logits = nullptr);
    Result<void> prefill_only(const std::vector<uint32_t>& tokens, uint32_t pos);
    void reset();
    [[nodiscard]] Inkling2StateSnapshot snapshot_ephemeral_state(const std::vector<uint32_t>& tokens) const;
    bool restore_ephemeral_state(const Inkling2StateSnapshot& snapshot);
    [[nodiscard]] Inkling2FullSnapshot snapshot_full_state(const std::vector<uint32_t>& tokens) const;
    bool restore_full_state(const Inkling2FullSnapshot& snapshot);
    bool restore_full_prefix(const Inkling2FullSnapshot& full, const Inkling2StateSnapshot& ephemeral);

    [[nodiscard]] const Inkling2Config& config() const;
    [[nodiscard]] const Inkling2Options& options() const;
    [[nodiscard]] const Inkling2StepTiming& last_timing() const;
    [[nodiscard]] PoolStats pool_stats() const;
    [[nodiscard]] const float* raw_logits() const;
    [[nodiscard]] const float* final_hidden() const;

private:
    Inkling2Runner();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace sillycon
