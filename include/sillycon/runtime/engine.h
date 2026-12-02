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
#include "sillycon/metal/kernels.h"
#include "sillycon/metal/micro_compiler.h"
#include "sillycon/model/mlx_loader.h"
#include "sillycon/model/tokenizer.h"
#include "sillycon/model/transformer.h"
#include "sillycon/runtime/kv_cache.h"
#include "sillycon/runtime/residual_tools.h"
#include "sillycon/runtime/scheduler.h"
#include "sillycon/runtime/speculative.h"
#include "sillycon/types.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace sillycon {

struct EngineConfig {
    std::string model_dir;
    std::string draft_model_dir;
    std::string kernel_cache_path;
    DType kv_dtype = DType::FP16;
    uint32_t kv_page_size = 16;
    uint32_t kv_max_pages = 512;
    uint32_t max_batch_tokens = 512;
    uint32_t max_batch_seqs = 16;
    uint32_t max_prefill_tokens_per_step = 256;
    uint32_t max_draft_tokens = 5;
    bool enable_prefix_cache = true;
    ResidualToolConfig residual_tools;
};

struct GenerationResult {
    uint64_t request_id = 0;
    std::string text;
    std::vector<uint32_t> token_ids;
    std::vector<ToolCallEvent> tool_calls;
    std::string finish_reason = "stop";
    TelemetrySnapshot telemetry;
};

class InferenceEngine {
public:
    static Result<std::unique_ptr<InferenceEngine>> create(const EngineConfig& config);

    void register_tool(ToolDefinition tool);
    Result<void> calibrate_tools(const std::vector<std::string>& negative_examples = {});
    Result<void> load_tool_probe(const std::string& path);
    Result<void> save_tool_probe(const std::string& path) const;

    Result<GenerationResult> generate(
        const std::string& prompt,
        const SamplingParams& params = {},
        std::function<void(const std::string& piece)> on_stream = nullptr);

    Result<std::vector<GenerationResult>> generate_batch(
        const std::vector<std::string>& prompts,
        const SamplingParams& params = {});

    [[nodiscard]] const ModelConfig& model_config() const { return weights_->config; }
    [[nodiscard]] const MetalDeviceInfo& device_info() const { return device_->info(); }
    [[nodiscard]] const Tokenizer& tokenizer() const { return tokenizer_; }
    [[nodiscard]] TelemetrySnapshot telemetry() const;
    [[nodiscard]] CompilerStats compiler_stats() const { return compiler_->stats(); }

private:
    InferenceEngine() = default;

    bool is_stop_token(uint32_t token_id, const SamplingParams& params) const;
    Result<GenerationResult> run_single_optimized(
        const std::vector<uint32_t>& prompt_tokens,
        const SamplingParams& params,
        std::function<void(const std::string& piece)> on_stream);

    EngineConfig cfg_;
    std::shared_ptr<MetalDevice> device_;
    std::shared_ptr<MicroCompiler> compiler_;
    std::shared_ptr<KernelRunner> kernels_;
    std::shared_ptr<MlxModelWeights> weights_;
    std::shared_ptr<TransformerRunner> transformer_;
    std::unique_ptr<PagedKVCache> kv_cache_;
    std::shared_ptr<MlxModelWeights> draft_weights_;
    std::shared_ptr<TransformerRunner> draft_transformer_;
    std::shared_ptr<PagedKVCache> draft_kv_;
    std::unique_ptr<SpeculativeDecoder> speculative_;
    std::unique_ptr<ResidualToolRouter> tool_router_;
    Tokenizer tokenizer_;

    uint64_t next_req_id_ = 1;
    uint64_t epoch_ = 1;
    TelemetrySnapshot cumulative_;
    mutable std::mutex mu_;
};

}  // namespace sillycon
