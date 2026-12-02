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

#include "sillycon/model/gguf_file.h"

#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sillycon {

namespace {

constexpr uint32_t kGgufMagic = 0x46554747;
constexpr uint64_t kMaxStringBytes = 1ull << 24;
constexpr uint64_t kMaxArrayItems = 1ull << 26;
constexpr uint32_t kMaxDims = 4;

class Cursor {
public:
    Cursor(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    template <typename T>
    Result<T> read() {
        if (pos_ + sizeof(T) > size_) return err("GGUF truncated");
        T v;
        std::memcpy(&v, data_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    Result<std::string> read_string() {
        auto n = read<uint64_t>();
        if (!n) return n.error();
        if (n.value() > kMaxStringBytes || pos_ + n.value() > size_) return err("GGUF string out of bounds");
        std::string s(reinterpret_cast<const char*>(data_ + pos_), n.value());
        pos_ += n.value();
        return s;
    }

    Result<void> skip(uint64_t n) {
        if (pos_ + n > size_) return err("GGUF truncated");
        pos_ += n;
        return ok();
    }

    [[nodiscard]] size_t pos() const { return pos_; }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_ = 0;
};

Result<double> read_scalar(Cursor& c, uint32_t t) {
    switch (t) {
        case 0: { auto v = c.read<uint8_t>(); if (!v) return v.error(); return double(v.value()); }
        case 1: { auto v = c.read<int8_t>(); if (!v) return v.error(); return double(v.value()); }
        case 2: { auto v = c.read<uint16_t>(); if (!v) return v.error(); return double(v.value()); }
        case 3: { auto v = c.read<int16_t>(); if (!v) return v.error(); return double(v.value()); }
        case 4: { auto v = c.read<uint32_t>(); if (!v) return v.error(); return double(v.value()); }
        case 5: { auto v = c.read<int32_t>(); if (!v) return v.error(); return double(v.value()); }
        case 6: { auto v = c.read<float>(); if (!v) return v.error(); return double(v.value()); }
        case 7: { auto v = c.read<uint8_t>(); if (!v) return v.error(); return double(v.value() != 0); }
        case 10: { auto v = c.read<uint64_t>(); if (!v) return v.error(); return double(v.value()); }
        case 11: { auto v = c.read<int64_t>(); if (!v) return v.error(); return double(v.value()); }
        case 12: { auto v = c.read<double>(); if (!v) return v.error(); return v.value(); }
        default: return err("GGUF unsupported scalar type " + std::to_string(t));
    }
}

Result<GgufValue> read_value(Cursor& c, uint32_t t, bool keep_str_array) {
    GgufValue out;
    if (t == 8) {
        auto s = c.read_string();
        if (!s) return s.error();
        out.str = std::move(s.value());
        return out;
    }
    if (t != 9) {
        auto v = read_scalar(c, t);
        if (!v) return v.error();
        out.nums.push_back(v.value());
        return out;
    }
    auto et = c.read<uint32_t>();
    auto n = c.read<uint64_t>();
    if (!et || !n) return err("GGUF truncated array header");
    if (n.value() > kMaxArrayItems) return err("GGUF array too large");
    out.is_array = true;
    if (et.value() == 8) {
        if (keep_str_array) out.strs.reserve(n.value());
        for (uint64_t i = 0; i < n.value(); ++i) {
            auto s = c.read_string();
            if (!s) return s.error();
            if (keep_str_array) out.strs.push_back(std::move(s.value()));
        }
        return out;
    }
    out.nums.reserve(n.value());
    for (uint64_t i = 0; i < n.value(); ++i) {
        auto v = read_scalar(c, et.value());
        if (!v) return v.error();
        out.nums.push_back(v.value());
    }
    return out;
}

}  // namespace

Result<uint64_t> ggml_tensor_bytes(GgmlType type, uint64_t n) {
    switch (type) {
        case GgmlType::F32: return n * 4;
        case GgmlType::F16:
        case GgmlType::BF16: return n * 2;
        case GgmlType::Q8_0:
            if (n % 32) return err("Q8_0 tensor not a multiple of 32");
            return n / 32 * 34;
        case GgmlType::Q5_K:
            if (n % 256) return err("Q5_K tensor not a multiple of 256");
            return n / 256 * 176;
        case GgmlType::MXFP4:
            if (n % 32) return err("MXFP4 tensor not a multiple of 32");
            return n / 32 * 17;
        case GgmlType::NVFP4:
            if (n % 64) return err("NVFP4 tensor not a multiple of 64");
            return n / 64 * 36;
    }
    return err("unsupported ggml type " + std::to_string(uint32_t(type)));
}

GgufFile::~GgufFile() {
    if (map_) munmap(map_, size_);
}

void GgufFile::release_metadata() {
    kv_.clear();
    std::unordered_map<std::string, GgufValue>().swap(kv_);
    tensors_.clear();
    std::unordered_map<std::string, GgufTensor>().swap(tensors_);
}

Result<std::unique_ptr<GgufFile>> GgufFile::open(const std::string& path, bool load_tokenizer_arrays) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return err("cannot open " + path);
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size < 32) {
        ::close(fd);
        return err("cannot stat or file too small: " + path);
    }
    void* m = mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) return err("mmap failed: " + path);

    auto f = std::unique_ptr<GgufFile>(new GgufFile());
    f->map_ = m;
    f->size_ = size_t(st.st_size);

    Cursor c(f->data(), f->size_);
    auto magic = c.read<uint32_t>();
    auto version = c.read<uint32_t>();
    auto n_tensors = c.read<uint64_t>();
    auto n_kv = c.read<uint64_t>();
    if (!magic || !version || !n_tensors || !n_kv) return err("GGUF header truncated");
    if (magic.value() != kGgufMagic) return err("not a GGUF file");
    if (version.value() < 2 || version.value() > 3) return err("unsupported GGUF version");

    for (uint64_t i = 0; i < n_kv.value(); ++i) {
        auto key = c.read_string();
        if (!key) return key.error();
        auto t = c.read<uint32_t>();
        if (!t) return t.error();
        const bool keep_str_arr = load_tokenizer_arrays &&
            (key.value() == "tokenizer.ggml.tokens" || key.value() == "tokenizer.ggml.merges");
        if (!load_tokenizer_arrays && key.value() == "tokenizer.ggml.token_type" && t.value() == 9) {
            auto et = c.read<uint32_t>();
            auto n = c.read<uint64_t>();
            if (!et || !n) return err("GGUF truncated array header");
            static const uint8_t kElemSizes[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
            if (et.value() < 13 && kElemSizes[et.value()] > 0) {
                auto sk = c.skip(n.value() * kElemSizes[et.value()]);
                if (!sk) return sk.error();
                continue;
            }
            return err("GGUF unsupported token_type array");
        }
        auto v = read_value(c, t.value(), keep_str_arr);
        if (!v) return v.error();
        f->kv_[key.value()] = std::move(v.value());
    }

    std::vector<GgufTensor> infos;
    infos.reserve(n_tensors.value());
    for (uint64_t i = 0; i < n_tensors.value(); ++i) {
        GgufTensor info;
        auto name = c.read_string();
        auto nd = c.read<uint32_t>();
        if (!name || !nd) return err("GGUF tensor info truncated");
        if (nd.value() == 0 || nd.value() > kMaxDims) return err("GGUF tensor rank invalid: " + name.value());
        info.name = std::move(name.value());
        uint64_t n_el = 1;
        for (uint32_t d = 0; d < nd.value(); ++d) {
            auto dim = c.read<uint64_t>();
            if (!dim) return dim.error();
            info.dims.push_back(dim.value());
            n_el *= dim.value();
        }
        auto type = c.read<uint32_t>();
        auto off = c.read<uint64_t>();
        if (!type || !off) return err("GGUF tensor info truncated");
        info.type = GgmlType(type.value());
        auto bytes = ggml_tensor_bytes(info.type, n_el);
        if (!bytes) return err(info.name + ": " + bytes.error().message);
        info.size_bytes = bytes.value();
        info.file_offset = off.value();
        infos.push_back(std::move(info));
    }

    uint64_t alignment = 32;
    if (f->has("general.alignment")) {
        auto a = f->num("general.alignment");
        if (!a || a.value() <= 0) return err("invalid general.alignment");
        alignment = uint64_t(a.value());
    }
    const uint64_t data_start = (c.pos() + alignment - 1) / alignment * alignment;
    for (auto& info : infos) {
        info.file_offset += data_start;
        if (info.file_offset + info.size_bytes > f->size_) {
            return err("tensor extends past end of file (incomplete download?): " + info.name);
        }
        f->tensors_[info.name] = std::move(info);
    }
    return f;
}

Result<const GgufTensor*> GgufFile::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) return err("missing tensor " + name);
    return &it->second;
}

Result<double> GgufFile::num(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end() || it->second.nums.empty() || it->second.is_array) return err("missing numeric key " + key);
    return it->second.nums[0];
}

Result<std::vector<double>> GgufFile::arr(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end() || !it->second.is_array) return err("missing array key " + key);
    return it->second.nums;
}

Result<std::vector<std::string>> GgufFile::str_arr(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end() || !it->second.is_array) return err("missing string array key " + key);
    return it->second.strs;
}

Result<std::string> GgufFile::str(const std::string& key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return err("missing string key " + key);
    return it->second.str;
}

}  // namespace sillycon
