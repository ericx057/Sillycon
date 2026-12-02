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

#include "sillycon/metal/device.h"
#include "sillycon/metal/kernels.h"
#include "sillycon/metal/micro_compiler.h"
#include "sillycon/model/mlx_loader.h"
#include "sillycon/model/tokenizer.h"
#include "sillycon/model/transformer.h"
#include "sillycon/runtime/kv_cache.h"
#include "sillycon/runtime/residual_tools.h"
#include "test_framework.h"

#include <filesystem>

using namespace sillycon;

TEST_CASE(residual_stream_tool_calling_early_exits_and_skips_tokens) {
    auto dev = MetalDevice::create().value();
    auto comp = std::make_shared<MicroCompiler>(dev);
    auto kernels = std::make_shared<KernelRunner>(dev, comp);

    ModelConfig cfg;
    cfg.model_type = "qwen3";
    cfg.vocab_size = 256;
    cfg.hidden_size = 128;
    cfg.intermediate_size = 256;
    cfg.num_hidden_layers = 4;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 32;
    cfg.quant.mode = QuantMode::FP8_E4M3;
    cfg.quant.group_size = 32;

    std::string dir = test::temp_path("sillycon_test_res_tools");
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    REQUIRE(MlxModelLoader::write_synthetic_mlx_model(dir, cfg, 123).ok());
    auto weights = MlxModelLoader::load(dir, dev).value();
    auto tokenizer = Tokenizer::load_from_dir(dir).value();
    auto runner = TransformerRunner::create(dev, kernels, weights).value();

    ResidualToolConfig rcfg;
    rcfg.tap_layer = 1;
    rcfg.early_exit_threshold = 0.60f;
    rcfg.fast_path_threshold = 0.45f;
    rcfg.min_margin = 0.15f;

    ResidualToolRouter router(dev, cfg.hidden_size, rcfg);

    ToolDefinition get_time;
    get_time.name = "get_system_status";
    get_time.description = "Check system status and health";
    get_time.trigger_examples = {"check system status now", "get_system_status"};
    get_time.is_parameterless = true;
    router.register_tool(get_time, &tokenizer);

    ToolDefinition read_file;
    read_file.name = "read_file";
    read_file.description = "Read a file from disk";
    read_file.trigger_examples = {"read file main.cpp", "open file path"};
    read_file.is_parameterless = false;
    router.register_tool(read_file, &tokenizer);

    REQUIRE(router.calibrate(*runner, tokenizer, {"hello world", "tell me a joke"}).ok());
    REQUIRE(router.is_ready());

    std::string probe_path = dir + "/probe.safetensors";
    REQUIRE(router.save_probe_safetensors(probe_path).ok());
    REQUIRE(router.load_probe_safetensors(probe_path).ok());

    KvCacheConfig kv_cfg;
    kv_cfg.num_layers = cfg.num_hidden_layers;
    kv_cfg.num_kv_heads = cfg.num_key_value_heads;
    kv_cfg.head_dim = cfg.head_dim;
    kv_cfg.page_size = 16;
    kv_cfg.max_pages = 32;
    auto kv = PagedKVCache::create(dev, kv_cfg).value();

    auto prompt = tokenizer.encode("check system status now", true);
    REQUIRE(kv->match_prefix_and_allocate(1, prompt, 1).ok());

    VarlenBatchInput batch;
    batch.token_ids = prompt;
    batch.token_seq_local_id.assign(prompt.size(), 0);
    for (uint32_t i = 0; i < prompt.size(); ++i) batch.token_positions.push_back(i);
    batch.seq_ids = {1};
    batch.seq_kv_lens = {static_cast<uint32_t>(prompt.size())};
    batch.logit_token_indices = {static_cast<uint32_t>(prompt.size() - 1)};

    auto hook = router.make_tap_hook(static_cast<uint32_t>(prompt.size() - 1));
    auto out = runner->forward(batch, *kv, &hook);
    REQUIRE(out.ok());
    REQUIRE(out.value().early_exited);
    REQUIRE(out.value().layers_executed == 2u);
    REQUIRE(out.value().layers_skipped == 2u);

    auto decision = router.evaluate_scores(out.value().probe_scores);
    REQUIRE(decision.action == ToolRouteAction::DirectEarlyExitDispatch);
    REQUIRE(decision.tool_name == "get_system_status");

    std::filesystem::remove_all(dir, ec);
}

int main() {
    return sillycon::test::run_all();
}
