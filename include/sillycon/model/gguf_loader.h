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
