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
