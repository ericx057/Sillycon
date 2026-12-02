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
#include "sillycon/model/tokenizer.h"
#include "sillycon/model/transformer.h"
#include "sillycon/runtime/kv_cache.h"
#include "sillycon/runtime/scheduler.h"
#include "sillycon/types.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sillycon {

struct ToolDefinition {
    std::string name;
    std::string description;
    std::string json_schema = "{}";
    std::vector<std::string> trigger_examples;
    std::string default_args_json = "{}";
    std::string fast_prefix_text;
    std::vector<uint32_t> fast_prefix_tokens;
    bool is_parameterless = false;
};

enum class ToolRouteAction : uint8_t {
    NoTool = 0,
    DirectEarlyExitDispatch = 1,
    SkipBoilerplateFastPath = 2
};

struct ToolRouteDecision {
    ToolRouteAction action = ToolRouteAction::NoTool;
    int32_t tool_index = -1;
    std::string tool_name;
    std::string arguments_json;
    std::vector<uint32_t> skip_prefix_tokens;
    float confidence = 0.0f;
    float margin_over_none = 0.0f;
};

struct ResidualToolConfig {
    uint32_t tap_layer = 0;
    float early_exit_threshold = 0.80f;
    float fast_path_threshold = 0.55f;
    float min_margin = 0.25f;
    float ridge_lambda = 0.1f;
    bool normalize_residual = true;
};

class ResidualToolRouter {
public:
    ResidualToolRouter(std::shared_ptr<MetalDevice> device,
                       uint32_t hidden_size,
                       ResidualToolConfig cfg = {});

    void register_tool(ToolDefinition tool, const Tokenizer* tokenizer = nullptr);
    void clear_tools();

    Result<void> calibrate(TransformerRunner& runner,
                           const Tokenizer& tokenizer,
                           const std::vector<std::string>& negative_examples);

    Result<void> set_probe_weights(const std::vector<float>& weights_row_major,
                                   const std::vector<float>& bias);

    Result<void> save_probe_safetensors(const std::string& path) const;
    Result<void> load_probe_safetensors(const std::string& path);

    [[nodiscard]] bool is_ready() const { return ready_ && !tools_.empty(); }
    [[nodiscard]] ResidualTapHook make_tap_hook(uint32_t token_offset = 0) const;
    [[nodiscard]] ToolRouteDecision evaluate_scores(const std::vector<float>& scores) const;
    [[nodiscard]] ToolRouteDecision evaluate_residual(const float* residual, uint32_t dim) const;
    [[nodiscard]] const std::vector<ToolDefinition>& tools() const { return tools_; }
    [[nodiscard]] const ResidualToolConfig& config() const { return cfg_; }

private:
    Result<void> upload_probe_buffers();

    std::shared_ptr<MetalDevice> device_;
    uint32_t hidden_size_ = 0;
    ResidualToolConfig cfg_;
    std::vector<ToolDefinition> tools_;
    std::vector<float> weights_host_;
    std::vector<float> bias_host_;
    MetalBuffer weights_buf_;
    MetalBuffer bias_buf_;
    bool ready_ = false;
};

}  // namespace sillycon
