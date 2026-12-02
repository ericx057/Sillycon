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
#include "sillycon/model/inkling2.h"
#include "sillycon/types.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sillycon {

struct DecoderConfig {
    std::string arch;
    uint32_t n_layer = 0;
    uint32_t n_embd = 0;
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim = 0;
    uint32_t n_rot = 0;
    uint32_t n_ff = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_vocab = 0;
    uint32_t rope_style = 0;
    float rms_eps = 0;
    float rope_base = 0;
    float attn_scale = 0;
    float residual_scale = 0;
    float embedding_scale = 0;
    float logit_scale = 0;
    float expert_weights_scale = 0;
    bool expert_weights_norm = true;

    static Result<DecoderConfig> from_gguf(const GgufFile& f);
    static bool supports(const std::string& arch);
};

class DecoderRunner {
public:
    ~DecoderRunner();
    DecoderRunner(const DecoderRunner&) = delete;
    DecoderRunner& operator=(const DecoderRunner&) = delete;

    static Result<std::unique_ptr<DecoderRunner>> create(const std::string& gguf_path, const Inkling2Options& opts);

    Result<uint32_t> step(uint32_t token, uint32_t pos, std::vector<float>* logits = nullptr);
    Result<uint32_t> prefill(const std::vector<uint32_t>& tokens, uint32_t pos, std::vector<float>* logits = nullptr);
    void reset();

    [[nodiscard]] const DecoderConfig& config() const;
    [[nodiscard]] const Inkling2StepTiming& last_timing() const;
    [[nodiscard]] PoolStats pool_stats() const;

private:
    DecoderRunner();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace sillycon
