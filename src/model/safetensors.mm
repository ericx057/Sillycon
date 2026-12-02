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

#include "sillycon/model/safetensors.h"
#include "sillycon/json.h"

#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sillycon {

namespace {

Result<DType> parse_safetensors_dtype(const std::string& s) {
    if (s == "F16") return DType::FP16;
    if (s == "BF16") return DType::BF16;
    if (s == "F32") return DType::FP32;
    if (s == "F8_E4M3") return DType::FP8_E4M3;
    if (s == "U8") return DType::UINT8;
    if (s == "U32") return DType::UINT32;
    if (s == "I32") return DType::INT32;
    return err("Unsupported safetensors dtype: " + s);
}

const char* safetensors_dtype_str(DType dt) {
    switch (dt) {
        case DType::FP16: return "F16";
        case DType::BF16: return "BF16";
        case DType::FP32: return "F32";
        case DType::FP8_E4M3: return "F8_E4M3";
        case DType::FP4_E2M1:
        case DType::MLX_AFFINE_Q4:
        case DType::UINT32: return "U32";
        case DType::UINT8: return "U8";
        case DType::INT32: return "I32";
    }
    return "F16";
}

size_t page_align_up(size_t n) {
    size_t ps = static_cast<size_t>(getpagesize());
    return (n + ps - 1) & ~(ps - 1);
}

}  // namespace

Result<void> SafeTensorsArchive::add_shard(const std::string& file_path,
                                           const std::shared_ptr<MetalDevice>& device,
                                           uint32_t shard_index) {
    int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) {
        return err("Failed to open safetensors file: " + file_path);
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 16) {
        ::close(fd);
        return err("Invalid safetensors file size: " + file_path);
    }
    size_t file_size = static_cast<size_t>(st.st_size);
    size_t map_len = page_align_up(file_size);
    void* mapped = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        return err("mmap failed for safetensors file: " + file_path);
    }

    uint64_t header_len = 0;
    std::memcpy(&header_len, mapped, sizeof(uint64_t));
    if (header_len == 0 || 8 + header_len > file_size || header_len > (size_t(64) << 20)) {
        ::munmap(mapped, map_len);
        return err("Corrupt safetensors header length in " + file_path);
    }

    std::string_view header_sv(reinterpret_cast<const char*>(mapped) + 8, static_cast<size_t>(header_len));
    auto parsed = parse_json(header_sv);
    if (!parsed || !parsed.value().is_object()) {
        ::munmap(mapped, map_len);
        return err("Invalid safetensors JSON header in " + file_path);
    }

    size_t data_base = 8 + static_cast<size_t>(header_len);
    for (const auto& [name, val] : parsed.value().as_object()) {
        if (name == "__metadata__") continue;
        if (!val.is_object()) {
            ::munmap(mapped, map_len);
            return err("Malformed tensor entry in safetensors: " + name);
        }
        const auto* dt_val = val.find("dtype");
        const auto* sh_val = val.find("shape");
        const auto* off_val = val.find("data_offsets");
        if (!dt_val || !dt_val->is_string() || !sh_val || !sh_val->is_array() ||
            !off_val || !off_val->is_array() || off_val->as_array().size() != 2) {
            ::munmap(mapped, map_len);
            return err("Incomplete tensor metadata for: " + name);
        }
        auto dt = parse_safetensors_dtype(dt_val->as_string());
        if (!dt) {
            ::munmap(mapped, map_len);
            return dt.error();
        }
        int64_t start = off_val->as_array()[0].as_int(-1);
        int64_t end = off_val->as_array()[1].as_int(-1);
        if (start < 0 || end < start || data_base + static_cast<size_t>(end) > file_size) {
            ::munmap(mapped, map_len);
            return err("Out-of-bounds tensor offsets for: " + name);
        }
        TensorMeta meta;
        meta.name = name;
        meta.dtype = dt.value();
        meta.data_offset = data_base + static_cast<size_t>(start);
        meta.byte_length = static_cast<size_t>(end - start);
        meta.shard_index = shard_index;
        for (const auto& dim : sh_val->as_array()) {
            meta.shape.push_back(static_cast<uint64_t>(dim.as_int()));
        }
        tensors_.emplace(name, std::move(meta));
    }

    auto nocopy = device->wrap_nocopy(mapped, map_len, [mapped, map_len]() {
        ::munmap(mapped, map_len);
    });
    if (nocopy) {
        shard_buffers_.push_back(std::move(nocopy.value()));
    } else {
        auto copy_buf = device->alloc_shared(file_size, true);
        if (!copy_buf) {
            ::munmap(mapped, map_len);
            return copy_buf.error();
        }
        std::memcpy(copy_buf.value().data(), mapped, file_size);
        ::munmap(mapped, map_len);
        shard_buffers_.push_back(std::move(copy_buf.value()));
        zero_copy_ = false;
    }

    total_mapped_bytes_ += file_size;
    return ok();
}

Result<std::shared_ptr<SafeTensorsArchive>> SafeTensorsArchive::open_file(
    const std::string& file_path,
    std::shared_ptr<MetalDevice> device) {
    auto archive = std::shared_ptr<SafeTensorsArchive>(new SafeTensorsArchive());
    auto res = archive->add_shard(file_path, device, 0);
    if (!res) return res.error();
    return archive;
}

Result<std::shared_ptr<SafeTensorsArchive>> SafeTensorsArchive::open_directory(
    const std::string& model_dir,
    std::shared_ptr<MetalDevice> device) {
    namespace fs = std::filesystem;
    fs::path dir(model_dir);
    if (!fs::exists(dir) || !fs::is_directory(dir)) {
        return err("Model directory does not exist: " + model_dir);
    }

    std::vector<fs::path> shard_paths;
    fs::path index_path = dir / "model.safetensors.index.json";
    if (fs::exists(index_path)) {
        std::ifstream ifs(index_path);
        std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto parsed = parse_json(content);
        if (!parsed || !parsed.value().is_object()) {
            return err("Invalid model.safetensors.index.json");
        }
        const auto* wm = parsed.value().find("weight_map");
        if (!wm || !wm->is_object()) return err("Missing weight_map in safetensors index");
        std::set<std::string> unique_files;
        for (const auto& [_, file_v] : wm->as_object()) {
            if (file_v.is_string()) unique_files.insert(file_v.as_string());
        }
        for (const auto& rel : unique_files) {
            shard_paths.push_back(dir / rel);
        }
    } else if (fs::exists(dir / "model.safetensors")) {
        shard_paths.push_back(dir / "model.safetensors");
    } else {
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                shard_paths.push_back(entry.path());
            }
        }
        std::sort(shard_paths.begin(), shard_paths.end());
    }

    if (shard_paths.empty()) {
        return err("No .safetensors files found in: " + model_dir);
    }

    auto archive = std::shared_ptr<SafeTensorsArchive>(new SafeTensorsArchive());
    for (uint32_t i = 0; i < shard_paths.size(); ++i) {
        auto res = archive->add_shard(shard_paths[i].string(), device, i);
        if (!res) return res.error();
    }
    return archive;
}

bool SafeTensorsArchive::has_tensor(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorMeta* SafeTensorsArchive::find_meta(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

Result<BufferView> SafeTensorsArchive::tensor_view(const std::string& name) const {
    const TensorMeta* meta = find_meta(name);
    if (!meta) return err("Missing tensor in safetensors archive: " + name);
    return BufferView{&shard_buffers_[meta->shard_index], meta->data_offset};
}

const uint8_t* SafeTensorsArchive::tensor_bytes(const std::string& name) const {
    const TensorMeta* meta = find_meta(name);
    if (!meta) return nullptr;
    return static_cast<const uint8_t*>(shard_buffers_[meta->shard_index].data()) + meta->data_offset;
}

Result<void> SafeTensorsArchive::write_file(
    const std::string& file_path,
    const std::vector<std::pair<TensorMeta, std::vector<uint8_t>>>& entries) {
    JsonValue::Object header;
    size_t offset = 0;
    for (const auto& [meta, bytes] : entries) {
        JsonValue::Object item;
        item["dtype"] = JsonValue(safetensors_dtype_str(meta.dtype));
        JsonValue::Array shape;
        for (uint64_t d : meta.shape) shape.emplace_back(static_cast<int64_t>(d));
        item["shape"] = JsonValue(std::move(shape));
        JsonValue::Array offs;
        offs.emplace_back(static_cast<int64_t>(offset));
        offs.emplace_back(static_cast<int64_t>(offset + bytes.size()));
        item["data_offsets"] = JsonValue(std::move(offs));
        header[meta.name] = JsonValue(std::move(item));
        offset += bytes.size();
    }

    std::string header_str = JsonValue(std::move(header)).dump();
    while ((8 + header_str.size()) % 16 != 0) header_str.push_back(' ');

    std::ofstream ofs(file_path, std::ios::binary | std::ios::trunc);
    if (!ofs) return err("Failed to open safetensors output path: " + file_path);

    uint64_t header_len = header_str.size();
    ofs.write(reinterpret_cast<const char*>(&header_len), sizeof(uint64_t));
    ofs.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
    for (const auto& [_, bytes] : entries) {
        if (!bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
    }
    if (!ofs.good()) return err("Write error while writing safetensors file");
    return ok();
}

}  // namespace sillycon
