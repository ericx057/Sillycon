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

#include "sillycon/model/transformer.h"
#include "sillycon/runtime/kv_cache.h"
#include "sillycon/types.h"

#include <cstdint>
#include <memory>
#include <random>
#include <vector>

namespace sillycon {

struct SpeculativeConfig {
    uint32_t max_draft_tokens = 5;
    uint32_t ngram_min = 2;
    uint32_t ngram_max = 4;
    bool allow_ngram_lookup = true;
    bool adaptive_draft_len = true;
};

struct SpeculativeStepResult {
    std::vector<uint32_t> accepted_tokens;
    uint32_t drafted_count = 0;
    uint32_t accepted_from_draft = 0;
    uint64_t fence_id = 0;
    double gpu_ms = 0.0;
};

class SpeculativeDecoder {
public:
    explicit SpeculativeDecoder(SpeculativeConfig cfg = {},
                                std::shared_ptr<TransformerRunner> draft_model = nullptr,
                                std::shared_ptr<PagedKVCache> draft_kv = nullptr);

    [[nodiscard]] std::vector<uint32_t> propose_ngram(const std::vector<uint32_t>& history) const;

    Result<SpeculativeStepResult> step(uint64_t seq_id,
                                       const std::vector<uint32_t>& history,
                                       TransformerRunner& target_model,
                                       PagedKVCache& target_kv,
                                       const SamplingParams& params,
                                       std::mt19937_64& rng,
                                       uint64_t epoch);

    static uint32_t sample_from_logits(const std::vector<float>& logits,
                                       const SamplingParams& params,
                                       std::mt19937_64& rng,
                                       float* out_prob = nullptr);

private:
    static constexpr uint32_t kNgramTableSize = 4096;
    static constexpr uint32_t kNgramTableMask = kNgramTableSize - 1;
    struct NgramEntry {
        uint64_t hash = 0;
        uint32_t deep_pos = 0;
        uint32_t latest_pos = 0;
        uint32_t deep_gen = 0;
        uint32_t latest_gen = 0;
    };

    static uint64_t hash_ngram(const uint32_t* ptr, uint32_t n) noexcept;
    void index_history_incremental(uint64_t seq_id, const std::vector<uint32_t>& history);
    uint32_t propose_ngram_fast(const std::vector<uint32_t>& history,
                                uint32_t* out_draft,
                                uint32_t max_len) const;

    Result<std::vector<std::pair<uint32_t, float>>> propose_with_draft_model(
        uint64_t seq_id,
        const std::vector<uint32_t>& history,
        const SamplingParams& params,
        std::mt19937_64& rng,
        uint64_t epoch);

    SpeculativeConfig cfg_;
    uint32_t active_draft_len_ = 5;
    uint64_t ngram_seq_id_ = 0;
    size_t ngram_indexed_len_ = 0;
    uint32_t ngram_gen_ = 1;
    NgramEntry ngram_table_[kNgramTableSize];
    VarlenBatchInput verify_buf_;
    std::shared_ptr<TransformerRunner> draft_model_;
    std::shared_ptr<PagedKVCache> draft_kv_;
};

}  // namespace sillycon
