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

#include "sillycon/metal/kernel_args.h"
#include "sillycon/model/gguf_file.h"
#include "sillycon/types.h"

#import <Metal/Metal.h>

#include <initializer_list>
#include <string>
#include <vector>

namespace sillycon {

struct TensorRef {
    kargs::gpu_ptr addr = 0;
    uint32_t type = 0;
    std::vector<uint64_t> dims;
    uint64_t bytes = 0;
};

Result<std::vector<id<MTLBuffer>>> map_gguf_weights(id<MTLDevice> device, const GgufFile& file);
Result<TensorRef> bind_tensor(const GgufFile& file, const std::vector<id<MTLBuffer>>& buffers, const std::string& name,
                              std::initializer_list<uint32_t> allowed, bool required);
Result<id<MTLResidencySet>> make_residency(id<MTLDevice> device, id<MTLCommandQueue> queue,
                                          const std::vector<id<MTLBuffer>>& buffers);

}  // namespace sillycon
