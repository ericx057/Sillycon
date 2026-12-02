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
#include "sillycon/types.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace sillycon {

struct TensorMeta {
    std::string name;
    DType dtype = DType::FP16;
    std::vector<uint64_t> shape;
    size_t data_offset = 0;
    size_t byte_length = 0;
    uint32_t shard_index = 0;
};

class SafeTensorsArchive {
public:
    static Result<std::shared_ptr<SafeTensorsArchive>> open_directory(
        const std::string& model_dir,
        std::shared_ptr<MetalDevice> device);

    static Result<std::shared_ptr<SafeTensorsArchive>> open_file(
        const std::string& file_path,
        std::shared_ptr<MetalDevice> device);

    [[nodiscard]] bool has_tensor(const std::string& name) const;
    [[nodiscard]] const TensorMeta* find_meta(const std::string& name) const;
    [[nodiscard]] Result<BufferView> tensor_view(const std::string& name) const;
    [[nodiscard]] const uint8_t* tensor_bytes(const std::string& name) const;
    [[nodiscard]] size_t total_mapped_bytes() const { return total_mapped_bytes_; }
    [[nodiscard]] bool is_zero_copy() const { return zero_copy_; }
    [[nodiscard]] size_t tensor_count() const { return tensors_.size(); }

    static Result<void> write_file(
        const std::string& file_path,
        const std::vector<std::pair<TensorMeta, std::vector<uint8_t>>>& entries);

private:
    Result<void> add_shard(const std::string& file_path,
                           const std::shared_ptr<MetalDevice>& device,
                           uint32_t shard_index);

    std::vector<MetalBuffer> shard_buffers_;
    std::unordered_map<std::string, TensorMeta> tensors_;
    size_t total_mapped_bytes_ = 0;
    bool zero_copy_ = true;
};

}  // namespace sillycon
