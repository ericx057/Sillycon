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

#include "sillycon/json.h"
#include "sillycon/types.h"

#include <cstdint>
#include <string>

namespace sillycon {

struct OpenCodeConfigOptions {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    std::string model_id = "sillycon-mlx";
    std::string display_name;
    std::string provider_id = "sillycon";
    uint32_t context_limit = 8192;
    uint32_t output_limit = 4096;
    bool set_default_model = true;
    bool enable_skill_lut = true;
};

std::string derive_model_id_from_path(const std::string& model_path);
JsonValue build_opencode_config(const OpenCodeConfigOptions& opts);
Result<JsonValue> merge_opencode_config(const JsonValue& existing, const OpenCodeConfigOptions& opts);
Result<void> write_opencode_config_file(const std::string& path, const OpenCodeConfigOptions& opts);
std::string default_global_opencode_config_path();

}  // namespace sillycon
