#pragma once

#include "sillycon/metal/device.h"
#include "sillycon/metal/kernels.h"
#include "sillycon/model/safetensors.h"
#include "sillycon/types.h"

#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace sillycon {

struct TransformerLayerWeights {
    BufferView input_layernorm;
    BufferView post_attention_layernorm;
    BufferView q_norm;
    BufferView k_norm;
    QuantLinearWeight q_proj;
    QuantLinearWeight k_proj;
    QuantLinearWeight v_proj;
    QuantLinearWeight o_proj;
    QuantLinearWeight gate_proj;
    QuantLinearWeight up_proj;
    QuantLinearWeight down_proj;
};

struct MlxModelWeights {
    ModelConfig config;
    std::shared_ptr<SafeTensorsArchive> archive;
    std::shared_ptr<void> external_archive;
    QuantLinearWeight embed_tokens;
    QuantLinearWeight lm_head;
    BufferView final_norm;
    std::vector<TransformerLayerWeights> layers;
    std::deque<MetalBuffer> converted_norm_buffers;
};

class MlxModelLoader {
public:
    static Result<ModelConfig> load_config(const std::string& model_dir);

    static Result<std::shared_ptr<MlxModelWeights>> load(
        const std::string& model_dir,
        std::shared_ptr<MetalDevice> device);

    static Result<void> write_synthetic_mlx_model(
        const std::string& output_dir,
        const ModelConfig& config,
        uint64_t seed = 1337);
};

}  // namespace sillycon
