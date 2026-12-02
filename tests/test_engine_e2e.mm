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

#include "sillycon/model/mlx_loader.h"
#include "sillycon/runtime/engine.h"
#include "test_framework.h"

#include <filesystem>

using namespace sillycon;

TEST_CASE(engine_e2e_fp4_fp8_kv_batch_and_residual_tools) {
    ModelConfig cfg;
    cfg.model_type = "qwen3";
    cfg.vocab_size = 256;
    cfg.hidden_size = 128;
    cfg.intermediate_size = 256;
    cfg.num_hidden_layers = 4;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 32;
    cfg.qk_norm = true;
    cfg.quant.mode = QuantMode::FP4_E2M1;
    cfg.quant.group_size = 32;

    std::string dir = test::temp_path("sillycon_test_e2e");
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    REQUIRE(MlxModelLoader::write_synthetic_mlx_model(dir, cfg, 555).ok());

    EngineConfig ecfg;
    ecfg.model_dir = dir;
    ecfg.kv_dtype = DType::FP8_E4M3;
    ecfg.kv_page_size = 8;
    ecfg.kv_max_pages = 128;
    ecfg.residual_tools.tap_layer = 1;
    ecfg.residual_tools.early_exit_threshold = 0.60f;
    ecfg.residual_tools.fast_path_threshold = 0.45f;
    ecfg.residual_tools.min_margin = 0.15f;

    auto eng_res = InferenceEngine::create(ecfg);
    REQUIRE(eng_res.ok());
    auto& engine = *eng_res.value();

    SamplingParams sp;
    sp.max_tokens = 12;
    sp.temperature = 0.0f;

    auto single = engine.generate("read file main.cpp", sp);
    REQUIRE(single.ok());
    REQUIRE(single.value().token_ids.size() <= 12);

    std::vector<std::string> batch_prompts = {
        "system prompt shared across agent turns: read file a",
        "system prompt shared across agent turns: read file b",
        "system prompt shared across agent turns: run shell"
    };
    auto batch_res = engine.generate_batch(batch_prompts, sp);
    REQUIRE(batch_res.ok());
    REQUIRE(batch_res.value().size() == 3);

    ToolDefinition ping;
    ping.name = "ping_cluster";
    ping.description = "Ping local cluster";
    ping.trigger_examples = {"ping cluster now"};
    ping.is_parameterless = true;
    engine.register_tool(ping);
    REQUIRE(engine.calibrate_tools({"normal chat message"}).ok());

    auto tool_res = engine.generate("ping cluster now", sp);
    REQUIRE(tool_res.ok());
    REQUIRE(!tool_res.value().tool_calls.empty());
    REQUIRE(tool_res.value().tool_calls[0].tool_name == "ping_cluster");
    REQUIRE(tool_res.value().tool_calls[0].early_exited == true);
    REQUIRE(tool_res.value().telemetry.skipped_layers == 2u);
    REQUIRE(tool_res.value().telemetry.skipped_tool_tokens > 0u);

    std::filesystem::remove_all(dir, ec);
}

int main() {
    return sillycon::test::run_all();
}
