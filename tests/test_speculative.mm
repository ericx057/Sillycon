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
#include "sillycon/model/transformer.h"
#include "sillycon/runtime/kv_cache.h"
#include "sillycon/runtime/speculative.h"
#include "test_framework.h"

#include <filesystem>

using namespace sillycon;

TEST_CASE(speculative_ngram_and_draft_model_match_greedy_target) {
    auto dev = MetalDevice::create().value();
    auto comp = std::make_shared<MicroCompiler>(dev);
    auto kernels = std::make_shared<KernelRunner>(dev, comp);

    ModelConfig cfg;
    cfg.model_type = "llama";
    cfg.vocab_size = 256;
    cfg.hidden_size = 128;
    cfg.intermediate_size = 256;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 32;
    cfg.quant.mode = QuantMode::FP4_E2M1;
    cfg.quant.group_size = 32;

    std::string dir = test::temp_path("sillycon_test_spec");
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    REQUIRE(MlxModelLoader::write_synthetic_mlx_model(dir, cfg, 99).ok());
    auto weights = MlxModelLoader::load(dir, dev).value();
    auto target = TransformerRunner::create(dev, kernels, weights).value();
    auto draft = std::shared_ptr<TransformerRunner>(TransformerRunner::create(dev, kernels, weights).value());

    KvCacheConfig kv_cfg;
    kv_cfg.num_layers = cfg.num_hidden_layers;
    kv_cfg.num_kv_heads = cfg.num_key_value_heads;
    kv_cfg.head_dim = cfg.head_dim;
    kv_cfg.page_size = 8;
    kv_cfg.max_pages = 64;

    auto target_kv = PagedKVCache::create(dev, kv_cfg).value();
    auto ref_kv = PagedKVCache::create(dev, kv_cfg).value();
    auto draft_kv = std::shared_ptr<PagedKVCache>(PagedKVCache::create(dev, kv_cfg).value());

    std::vector<uint32_t> prompt = {1, 10, 11, 12, 13, 10, 11};
    REQUIRE(target_kv->match_prefix_and_allocate(1, prompt, 1).ok());
    REQUIRE(ref_kv->match_prefix_and_allocate(2, prompt, 1).ok());

    VarlenBatchInput pre;
    pre.token_ids = prompt;
    pre.token_seq_local_id.assign(prompt.size(), 0);
    for (uint32_t i = 0; i < prompt.size(); ++i) pre.token_positions.push_back(i);
    pre.seq_kv_lens = {static_cast<uint32_t>(prompt.size())};
    pre.logit_token_indices = {static_cast<uint32_t>(prompt.size() - 1)};
    pre.compute_argmax_only = true;

    pre.seq_ids = {1};
    auto p1 = target->forward(pre, *target_kv).value();
    target_kv->commit_tokens(1, prompt);

    pre.seq_ids = {2};
    auto p2 = target->forward(pre, *ref_kv).value();
    ref_kv->commit_tokens(2, prompt);
    REQUIRE(p1.argmax_tokens[0] == p2.argmax_tokens[0]);

    std::vector<uint32_t> spec_hist = prompt;
    spec_hist.push_back(p1.argmax_tokens[0]);
    std::vector<uint32_t> ref_hist = prompt;
    ref_hist.push_back(p2.argmax_tokens[0]);

    SpeculativeDecoder spec_dec(SpeculativeConfig{3, 2, 4, true}, draft, draft_kv);
    SamplingParams sp;
    sp.temperature = 0.0f;
    std::mt19937_64 rng(42);

    auto step_res = spec_dec.step(1, spec_hist, *target, *target_kv, sp, rng, 2);
    REQUIRE(step_res.ok());
    REQUIRE(step_res.value().drafted_count == 3u);
    REQUIRE(step_res.value().accepted_from_draft == 3u);
    REQUIRE(step_res.value().accepted_tokens.size() == 4u);

    for (uint32_t expected_tok : step_res.value().accepted_tokens) {
        uint32_t pos = static_cast<uint32_t>(ref_hist.size() - 1);
        REQUIRE(ref_kv->ensure_capacity(2, pos + 1, 2).ok());
        VarlenBatchInput dec;
        dec.token_ids = {ref_hist.back()};
        dec.token_seq_local_id = {0};
        dec.token_positions = {pos};
        dec.seq_ids = {2};
        dec.seq_kv_lens = {pos + 1};
        dec.all_single_token_decode = true;
        dec.compute_argmax_only = true;
        dec.logit_token_indices = {0};
        auto out = target->forward(dec, *ref_kv).value();
        REQUIRE(out.argmax_tokens[0] == expected_tok);
        ref_hist.push_back(expected_tok);
        ref_kv->commit_tokens(2, ref_hist);
    }

    std::filesystem::remove_all(dir, ec);
}

int main() {
    return sillycon::test::run_all();
}
