#include "sillycon/metal/device.h"
#include "sillycon/model/mlx_loader.h"
#include "sillycon/model/tokenizer.h"
#include "test_framework.h"

#include <filesystem>

using namespace sillycon;

TEST_CASE(mlx_loader_zero_copy_for_fp16_fp8_fp4_and_affine_q4) {
    auto dev = MetalDevice::create().value();
    namespace fs = std::filesystem;

    for (QuantMode qm : {QuantMode::FP16, QuantMode::FP8_E4M3, QuantMode::FP4_E2M1, QuantMode::MLX_AFFINE_Q4}) {
        ModelConfig cfg;
        cfg.model_type = "qwen3";
        cfg.vocab_size = 256;
        cfg.hidden_size = 128;
        cfg.intermediate_size = 256;
        cfg.num_hidden_layers = 2;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 32;
        cfg.qk_norm = true;
        cfg.quant.mode = qm;
        cfg.quant.group_size = 32;

        std::string dir = test::temp_path("sillycon_test_mlx_") + quant_mode_name(qm);
        std::error_code ec;
        fs::remove_all(dir, ec);

        REQUIRE(MlxModelLoader::write_synthetic_mlx_model(dir, cfg).ok());
        auto loaded = MlxModelLoader::load(dir, dev);
        REQUIRE(loaded.ok());
        auto& w = *loaded.value();
        REQUIRE(w.config.num_hidden_layers == 2);
        REQUIRE(w.config.qk_norm == true);
        REQUIRE(w.layers.size() == 2);
        REQUIRE(w.layers[0].q_proj.spec.mode == qm);
        REQUIRE(w.archive->is_zero_copy());

        auto tok = Tokenizer::load_from_dir(dir);
        REQUIRE(tok.ok());
        auto ids = tok.value().encode("<tool_call>read file</tool_call>");
        REQUIRE(!ids.empty());
        REQUIRE(ids.front() == 3u);
        REQUIRE(ids.back() == 4u);
        REQUIRE(tok.value().decode(ids) == "<tool_call>read file</tool_call>");

        fs::remove_all(dir, ec);
    }
}

int main() {
    return sillycon::test::run_all();
}
