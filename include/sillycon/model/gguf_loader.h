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
#include "sillycon/model/mlx_loader.h"
#include "sillycon/model/tokenizer.h"
#include "sillycon/types.h"

#include <cstdint>
#include <memory>
#include <string>

namespace sillycon {

struct LoadedModelBundle {
    std::shared_ptr<MlxModelWeights> weights;
    Tokenizer tokenizer;
    std::string format;
    bool zero_copy = false;
};

class GgufLoader {
public:
    static bool is_gguf_path(const std::string& path);
    static Result<ModelConfig> load_config(const std::string& gguf_path);
    static Result<LoadedModelBundle> load(const std::string& gguf_path,
                                          std::shared_ptr<MetalDevice> device);

    static Result<void> write_synthetic_gguf(const std::string& gguf_path,
                                             const ModelConfig& config,
                                             uint64_t seed = 2026);
};

Result<LoadedModelBundle> load_any_model(const std::string& path,
                                         std::shared_ptr<MetalDevice> device);

}  // namespace sillycon
