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

#include "sillycon/types.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace sillycon {

enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    BF16 = 30,
    MXFP4 = 39,
    NVFP4 = 40,
};

struct GgufTensor {
    std::string name;
    GgmlType type = GgmlType::F32;
    std::vector<uint64_t> dims;
    uint64_t file_offset = 0;
    uint64_t size_bytes = 0;
    uint32_t split_index = 0;
};

struct GgufValue {
    std::vector<double> nums;
    std::vector<uint64_t> u64s;
    std::vector<std::string> strs;
    std::string str;
    bool is_array = false;
};

class GgufFile {
public:
    ~GgufFile();
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    static Result<std::unique_ptr<GgufFile>> open(const std::string& path, bool load_tokenizer_arrays = true);
    void release_metadata();

    [[nodiscard]] const uint8_t* data() const { return static_cast<const uint8_t*>(map_); }
    [[nodiscard]] size_t size() const { return size_; }
    [[nodiscard]] uint32_t split_count() const { return static_cast<uint32_t>(splits_.size()); }
    [[nodiscard]] const uint8_t* split_data(uint32_t idx) const {
        return idx < splits_.size() ? static_cast<const uint8_t*>(splits_[idx].map) : nullptr;
    }
    [[nodiscard]] size_t split_size(uint32_t idx) const {
        return idx < splits_.size() ? splits_[idx].size : 0;
    }
    [[nodiscard]] int split_fd(uint32_t idx) const {
        return idx < splits_.size() ? splits_[idx].fd : -1;
    }
    [[nodiscard]] const uint8_t* tensor_data(const GgufTensor& t) const {
        const uint8_t* base = split_data(t.split_index);
        return base ? base + t.file_offset : nullptr;
    }
    [[nodiscard]] const std::unordered_map<std::string, GgufTensor>& tensors() const { return tensors_; }

    Result<const GgufTensor*> tensor(const std::string& name) const;
    Result<double> num(const std::string& key) const;
    Result<std::vector<double>> arr(const std::string& key) const;
    Result<std::vector<uint64_t>> u64_arr(const std::string& key) const;
    Result<std::vector<std::string>> str_arr(const std::string& key) const;
    Result<std::string> str(const std::string& key) const;
    [[nodiscard]] bool has(const std::string& key) const { return kv_.count(key) != 0; }

private:
    struct MappedSplit {
        void* map = nullptr;
        size_t size = 0;
        int fd = -1;
    };

    GgufFile() = default;

    void* map_ = nullptr;
    size_t size_ = 0;
    std::vector<MappedSplit> splits_;
    std::unordered_map<std::string, GgufValue> kv_;
    std::unordered_map<std::string, GgufTensor> tensors_;
};

Result<uint64_t> ggml_tensor_bytes(GgmlType type, uint64_t n_elements);

}  // namespace sillycon
