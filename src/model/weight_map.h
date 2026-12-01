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
