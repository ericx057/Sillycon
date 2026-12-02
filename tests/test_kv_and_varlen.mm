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
#include "test_framework.h"

#include <filesystem>

using namespace sillycon;

TEST_CASE(varlen_packed_prefill_matches_single_sequence_and_prefix_cache_reuses_slots) {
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
    cfg.quant.mode = QuantMode::FP16;

    std::string dir = test::temp_path("sillycon_test_varlen");
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    REQUIRE(MlxModelLoader::write_synthetic_mlx_model(dir, cfg, 77).ok());
    auto weights = MlxModelLoader::load(dir, dev).value();
    auto runner = TransformerRunner::create(dev, kernels, weights).value();

    KvCacheConfig kv_cfg;
    kv_cfg.num_layers = cfg.num_hidden_layers;
    kv_cfg.num_kv_heads = cfg.num_key_value_heads;
    kv_cfg.head_dim = cfg.head_dim;
    kv_cfg.page_size = 8;
    kv_cfg.max_pages = 64;
    kv_cfg.kv_dtype = DType::FP16;

    auto kv = PagedKVCache::create(dev, kv_cfg).value();
    std::vector<uint32_t> seq_a = {1, 10, 11, 12, 13, 14, 15, 16, 20, 21};
    std::vector<uint32_t> seq_b = {1, 10, 11, 12, 13, 14, 15, 16, 30, 31, 32};

    auto m_a = kv->match_prefix_and_allocate(1, seq_a, 1);
    REQUIRE(m_a.ok() && m_a.value() == 0);

    VarlenBatchInput single_a;
    single_a.token_ids = seq_a;
    single_a.token_seq_local_id.assign(seq_a.size(), 0);
    for (uint32_t i = 0; i < seq_a.size(); ++i) single_a.token_positions.push_back(i);
    single_a.seq_ids = {1};
    single_a.seq_kv_lens = {static_cast<uint32_t>(seq_a.size())};
    single_a.logit_token_indices = {static_cast<uint32_t>(seq_a.size() - 1)};

    auto out_a = runner->forward(single_a, *kv);
    REQUIRE(out_a.ok());
    kv->commit_tokens(1, seq_a);

    auto m_b = kv->match_prefix_and_allocate(2, seq_b, 2);
    REQUIRE(m_b.ok());
    REQUIRE(m_b.value() == 8u);
    REQUIRE(kv->prefix_cache_hits() == 1u);

    auto kv2 = PagedKVCache::create(dev, kv_cfg).value();
    REQUIRE(kv2->match_prefix_and_allocate(10, seq_a, 1).ok());
    REQUIRE(kv2->match_prefix_and_allocate(20, seq_b, 1).ok());

    VarlenBatchInput packed;
    for (uint32_t i = 0; i < seq_a.size(); ++i) {
        packed.token_ids.push_back(seq_a[i]);
        packed.token_seq_local_id.push_back(0);
        packed.token_positions.push_back(i);
    }
    for (uint32_t i = 0; i < seq_b.size(); ++i) {
        packed.token_ids.push_back(seq_b[i]);
        packed.token_seq_local_id.push_back(1);
        packed.token_positions.push_back(i);
    }
    packed.seq_ids = {10, 20};
    packed.seq_kv_lens = {static_cast<uint32_t>(seq_a.size()), static_cast<uint32_t>(seq_b.size())};
    packed.logit_token_indices = {static_cast<uint32_t>(seq_a.size() - 1),
                                  static_cast<uint32_t>(seq_a.size() + seq_b.size() - 1)};

    auto out_packed = runner->forward(packed, *kv2);
    REQUIRE(out_packed.ok());
    REQUIRE(out_packed.value().logits_f32.size() == 2);
    for (uint32_t v = 0; v < cfg.vocab_size; ++v) {
        REQUIRE_NEAR(out_packed.value().logits_f32[0][v], out_a.value().logits_f32[0][v], 0.05);
    }

    std::filesystem::remove_all(dir, ec);
}

int main() {
    return sillycon::test::run_all();
}
