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
#include "sillycon/model/gguf_loader.h"
#include "sillycon/runtime/engine.h"
#include "test_framework.h"

#include <cmath>
#include <filesystem>
#include <vector>

using namespace sillycon;

TEST_CASE(fused_rmsnorm_qkv_and_gate_up_swiglu_match_unfused_exact) {
    auto dev = MetalDevice::create().value();
    auto comp = std::make_shared<MicroCompiler>(dev);
    KernelRunner runner(dev, comp);

    const uint32_t M = 3;
    const uint32_t K = 256;
    const uint32_t Q_DIM = 128;
    const uint32_t KV_DIM = 64;
    const uint32_t INTER = 256;
    const float eps = 1e-5f;

    auto x = dev->alloc_shared(M * K * 2).value();
    auto nw = dev->alloc_shared(K * 2).value();
    for (uint32_t i = 0; i < M * K; ++i) x.as<uint16_t>()[i] = float_to_fp16(0.3f * std::sin(float(i) * 0.11f));
    for (uint32_t i = 0; i < K; ++i) nw.as<uint16_t>()[i] = float_to_fp16(0.9f + 0.1f * std::cos(float(i)));

    auto make_fp16_w = [&](uint32_t rows, uint32_t cols, float phase) {
        auto buf = std::make_shared<MetalBuffer>(dev->alloc_shared(rows * cols * 2).value());
        for (uint32_t i = 0; i < rows * cols; ++i) {
            buf->as<uint16_t>()[i] = float_to_fp16(0.2f * std::cos(float(i) * 0.05f + phase));
        }
        QuantLinearWeight w;
        w.weight = {buf.get(), 0};
        w.out_features = rows;
        w.in_features = cols;
        w.spec.mode = QuantMode::FP16;
        return std::make_pair(buf, w);
    };

    auto [bq, wq] = make_fp16_w(Q_DIM, K, 0.1f);
    auto [bk, wk] = make_fp16_w(KV_DIM, K, 0.7f);
    auto [bv, wv] = make_fp16_w(KV_DIM, K, 1.3f);
    auto [bg, wg] = make_fp16_w(INTER, K, 2.1f);
    auto [bu, wu] = make_fp16_w(INTER, K, 2.9f);

    auto norm_ref = dev->alloc_shared(M * K * 2).value();
    auto q_ref = dev->alloc_shared(M * Q_DIM * 2).value();
    auto k_ref = dev->alloc_shared(M * KV_DIM * 2).value();
    auto v_ref = dev->alloc_shared(M * KV_DIM * 2).value();
    auto q_fused = dev->alloc_shared(M * Q_DIM * 2).value();
    auto k_fused = dev->alloc_shared(M * KV_DIM * 2).value();
    auto v_fused = dev->alloc_shared(M * KV_DIM * 2).value();

    auto gate_ref = dev->alloc_shared(M * INTER * 2).value();
    auto up_ref = dev->alloc_shared(M * INTER * 2).value();
    auto mlp_ref = dev->alloc_shared(M * INTER * 2).value();
    auto mlp_fused = dev->alloc_shared(M * INTER * 2).value();

    CommandBatch batch(dev);
    REQUIRE(runner.encode_rmsnorm(batch, {&x, 0}, {}, {&nw, 0}, {&norm_ref, 0}, M, K, eps, false).ok());
    REQUIRE(runner.encode_linear(batch, {&norm_ref, 0}, wq, {&q_ref, 0}, M).ok());
    REQUIRE(runner.encode_linear(batch, {&norm_ref, 0}, wk, {&k_ref, 0}, M).ok());
    REQUIRE(runner.encode_linear(batch, {&norm_ref, 0}, wv, {&v_ref, 0}, M).ok());
    REQUIRE(runner.encode_fused_rmsnorm_qkv(batch, {&norm_ref, 0}, {&nw, 0}, wq, wk, wv,
                                            {&q_fused, 0}, {&k_fused, 0}, {&v_fused, 0}, M, eps).ok());

    REQUIRE(runner.encode_linear(batch, {&norm_ref, 0}, wg, {&gate_ref, 0}, M).ok());
    REQUIRE(runner.encode_linear(batch, {&norm_ref, 0}, wu, {&up_ref, 0}, M).ok());
    REQUIRE(runner.encode_swiglu(batch, {&gate_ref, 0}, {&up_ref, 0}, {&mlp_ref, 0}, M * INTER).ok());
    REQUIRE(runner.encode_fused_rmsnorm_gate_up_swiglu(batch, {&norm_ref, 0}, {&nw, 0}, wg, wu,
                                                       {&mlp_fused, 0}, M, eps).ok());
    batch.commit_and_wait();

    for (uint32_t i = 0; i < M * Q_DIM; ++i) {
        REQUIRE_NEAR(fp16_to_float(q_fused.as<uint16_t>()[i]), fp16_to_float(q_ref.as<uint16_t>()[i]), 0.03);
    }
    for (uint32_t i = 0; i < M * KV_DIM; ++i) {
        REQUIRE_NEAR(fp16_to_float(k_fused.as<uint16_t>()[i]), fp16_to_float(k_ref.as<uint16_t>()[i]), 0.03);
        REQUIRE_NEAR(fp16_to_float(v_fused.as<uint16_t>()[i]), fp16_to_float(v_ref.as<uint16_t>()[i]), 0.03);
    }
    for (uint32_t i = 0; i < M * INTER; ++i) {
        REQUIRE_NEAR(fp16_to_float(mlp_fused.as<uint16_t>()[i]), fp16_to_float(mlp_ref.as<uint16_t>()[i]), 0.04);
    }
}

TEST_CASE(gguf_zero_copy_loader_and_e2e_across_q4_0_q8_0_q4_k_q6_k) {
    namespace fs = std::filesystem;
    for (QuantMode qm : {QuantMode::GGUF_Q4_0, QuantMode::GGUF_Q8_0, QuantMode::GGUF_Q4_K, QuantMode::GGUF_Q6_K}) {
        ModelConfig cfg;
        cfg.model_type = "qwen2";
        cfg.vocab_size = 256;
        cfg.hidden_size = 256;
        cfg.intermediate_size = 512;
        cfg.num_hidden_layers = 2;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 64;
        cfg.quant.mode = qm;

        std::string path = test::temp_path("sillycon_test_") + quant_mode_name(qm) + ".gguf";
        std::error_code ec;
        fs::remove(path, ec);

        REQUIRE(GgufLoader::write_synthetic_gguf(path, cfg, 777).ok());
        REQUIRE(GgufLoader::is_gguf_path(path));

        auto dev = MetalDevice::create().value();
        auto bundle = load_any_model(path, dev);
        REQUIRE(bundle.ok());
        REQUIRE(bundle.value().format == "gguf");
        REQUIRE(bundle.value().zero_copy == true);
        REQUIRE(bundle.value().weights->layers[0].q_proj.spec.mode == qm);

        EngineConfig ecfg;
        ecfg.model_dir = path;
        ecfg.kv_dtype = DType::FP8_E4M3;
        auto eng = InferenceEngine::create(ecfg);
        REQUIRE(eng.ok());

        SamplingParams sp;
        sp.max_tokens = 12;
        sp.temperature = 0.0f;
        auto gen = eng.value()->generate("hello world hello world", sp);
        REQUIRE(gen.ok());
        REQUIRE(gen.value().token_ids.size() <= 12);

        auto batch = eng.value()->generate_batch({"hello a", "hello b"}, sp);
        REQUIRE(batch.ok());
        REQUIRE(batch.value().size() == 2);

        fs::remove(path, ec);
    }
}

int main() {
    return sillycon::test::run_all();
}
