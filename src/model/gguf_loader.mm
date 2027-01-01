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

#include "sillycon/model/gguf_loader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <variant>

namespace sillycon {

namespace {

enum GgufValType : uint32_t {
    GGUF_TYPE_UINT8 = 0,
    GGUF_TYPE_INT8 = 1,
    GGUF_TYPE_UINT16 = 2,
    GGUF_TYPE_INT16 = 3,
    GGUF_TYPE_UINT32 = 4,
    GGUF_TYPE_INT32 = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL = 7,
    GGUF_TYPE_STRING = 8,
    GGUF_TYPE_ARRAY = 9,
    GGUF_TYPE_UINT64 = 10,
    GGUF_TYPE_INT64 = 11,
    GGUF_TYPE_FLOAT64 = 12
};

enum GgmlType : uint32_t {
    GGML_F32 = 0,
    GGML_F16 = 1,
    GGML_Q4_0 = 2,
    GGML_Q4_1 = 3,
    GGML_Q8_0 = 8,
    GGML_Q4_K = 12,
    GGML_Q5_K = 13,
    GGML_Q6_K = 14,
    GGML_BF16 = 30
};

struct GgufMetaVal {
    std::variant<int64_t, uint64_t, double, bool, std::string,
                 std::vector<std::string>, std::vector<int32_t>> v;
};

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggml_type = 0;
    uint64_t offset = 0;
};

struct GgufBacking {
    MetalBuffer buffer;
    bool zero_copy = true;
};

class BinaryReader {
public:
    BinaryReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    template <typename T>
    Result<T> read() {
        if (pos_ + sizeof(T) > size_) return err("Unexpected EOF in GGUF");
        T val{};
        std::memcpy(&val, data_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return val;
    }

    Result<std::string> read_string() {
        auto len = read<uint64_t>();
        if (!len) return len.error();
        if (len.value() > (size_t(64) << 20) || pos_ + len.value() > size_) {
            return err("Invalid string length in GGUF");
        }
        std::string s(reinterpret_cast<const char*>(data_ + pos_), static_cast<size_t>(len.value()));
        pos_ += static_cast<size_t>(len.value());
        return s;
    }

    Result<void> skip_string() {
        auto len = read<uint64_t>();
        if (!len) return len.error();
        if (len.value() > (size_t(64) << 20) || pos_ + len.value() > size_) {
            return err("Invalid string length in GGUF");
        }
        pos_ += static_cast<size_t>(len.value());
        return ok();
    }

    Result<void> skip(size_t n) {
        if (pos_ + n > size_) return err("Unexpected EOF while skipping GGUF field");
        pos_ += n;
        return ok();
    }

    [[nodiscard]] size_t pos() const { return pos_; }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_ = 0;
};

constexpr size_t gguf_scalar_byte_size(uint32_t vtype) noexcept {
    constexpr uint8_t kSizes[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    return vtype < 13u ? kSizes[vtype] : 0u;
}

Result<void> skip_gguf_array_elements(BinaryReader& r, uint32_t et, uint64_t cnt) {
    if (size_t elem_sz = gguf_scalar_byte_size(et); elem_sz > 0) {
        if (cnt > (std::numeric_limits<size_t>::max() / elem_sz)) {
            return err("GGUF array byte size overflow");
        }
        return r.skip(static_cast<size_t>(cnt) * elem_sz);
    }
    if (et == GGUF_TYPE_STRING) {
        for (uint64_t i = 0; i < cnt; ++i) {
            auto sk = r.skip_string();
            if (!sk) return sk;
        }
        return ok();
    }
    for (uint64_t i = 0; i < cnt; ++i) {
        auto sk = (et == GGUF_TYPE_ARRAY) ? [&]() -> Result<void> {
            auto inner_et = r.read<uint32_t>();
            auto inner_cnt = r.read<uint64_t>();
            if (!inner_et) return inner_et.error();
            if (!inner_cnt) return inner_cnt.error();
            return skip_gguf_array_elements(r, inner_et.value(), inner_cnt.value());
        }() : Result<void>(err("Unknown GGUF metadata value type"));
        if (!sk) return sk;
    }
    return ok();
}

Result<void> skip_gguf_value(BinaryReader& r, uint32_t vtype) {
    if (size_t sz = gguf_scalar_byte_size(vtype); sz > 0) return r.skip(sz);
    if (vtype == GGUF_TYPE_STRING) return r.skip_string();
    if (vtype == GGUF_TYPE_ARRAY) {
        auto et = r.read<uint32_t>();
        auto cnt = r.read<uint64_t>();
        if (!et) return et.error();
        if (!cnt) return cnt.error();
        return skip_gguf_array_elements(r, et.value(), cnt.value());
    }
    return err("Unknown GGUF metadata value type");
}

Result<void> parse_gguf_kv(BinaryReader& r,
                           const std::string& key,
                           uint32_t vtype,
                           std::unordered_map<std::string, GgufMetaVal>& meta) {
    if (vtype == GGUF_TYPE_UINT8) { auto x = r.read<uint8_t>(); if (!x) return x.error(); meta[key] = {static_cast<uint64_t>(x.value())}; return ok(); }
    if (vtype == GGUF_TYPE_INT8) { auto x = r.read<int8_t>(); if (!x) return x.error(); meta[key] = {static_cast<int64_t>(x.value())}; return ok(); }
    if (vtype == GGUF_TYPE_UINT16) { auto x = r.read<uint16_t>(); if (!x) return x.error(); meta[key] = {static_cast<uint64_t>(x.value())}; return ok(); }
    if (vtype == GGUF_TYPE_INT16) { auto x = r.read<int16_t>(); if (!x) return x.error(); meta[key] = {static_cast<int64_t>(x.value())}; return ok(); }
    if (vtype == GGUF_TYPE_UINT32) { auto x = r.read<uint32_t>(); if (!x) return x.error(); meta[key] = {static_cast<uint64_t>(x.value())}; return ok(); }
    if (vtype == GGUF_TYPE_INT32) { auto x = r.read<int32_t>(); if (!x) return x.error(); meta[key] = {static_cast<int64_t>(x.value())}; return ok(); }
    if (vtype == GGUF_TYPE_UINT64) { auto x = r.read<uint64_t>(); if (!x) return x.error(); meta[key] = {x.value()}; return ok(); }
    if (vtype == GGUF_TYPE_INT64) { auto x = r.read<int64_t>(); if (!x) return x.error(); meta[key] = {x.value()}; return ok(); }
    if (vtype == GGUF_TYPE_FLOAT32) { auto x = r.read<float>(); if (!x) return x.error(); meta[key] = {static_cast<double>(x.value())}; return ok(); }
    if (vtype == GGUF_TYPE_FLOAT64) { auto x = r.read<double>(); if (!x) return x.error(); meta[key] = {x.value()}; return ok(); }
    if (vtype == GGUF_TYPE_BOOL) { auto x = r.read<uint8_t>(); if (!x) return x.error(); meta[key] = {x.value() != 0}; return ok(); }
    if (vtype == GGUF_TYPE_STRING) { auto x = r.read_string(); if (!x) return x.error(); meta[key] = {std::move(x.value())}; return ok(); }
    if (vtype == GGUF_TYPE_ARRAY) {
        auto et = r.read<uint32_t>();
        auto cnt = r.read<uint64_t>();
        if (!et) return et.error();
        if (!cnt) return cnt.error();
        if (et.value() == GGUF_TYPE_STRING &&
            (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges")) {
            std::vector<std::string> arr;
            arr.reserve(static_cast<size_t>(cnt.value()));
            for (uint64_t i = 0; i < cnt.value(); ++i) {
                auto s = r.read_string();
                if (!s) return s.error();
                arr.push_back(std::move(s.value()));
            }
            meta[key] = {std::move(arr)};
            return ok();
        }
        if (et.value() == GGUF_TYPE_INT32 && key == "tokenizer.ggml.token_type") {
            std::vector<int32_t> arr;
            arr.reserve(static_cast<size_t>(cnt.value()));
            for (uint64_t i = 0; i < cnt.value(); ++i) {
                auto x = r.read<int32_t>();
                if (!x) return x.error();
                arr.push_back(x.value());
            }
            meta[key] = {std::move(arr)};
            return ok();
        }
        return skip_gguf_array_elements(r, et.value(), cnt.value());
    }
    return skip_gguf_value(r, vtype);
}

uint64_t get_u64(const std::unordered_map<std::string, GgufMetaVal>& m, const std::string& k, uint64_t def) {
    auto it = m.find(k);
    if (it == m.end()) return def;
    if (auto* u = std::get_if<uint64_t>(&it->second.v)) return *u;
    if (auto* i = std::get_if<int64_t>(&it->second.v)) return static_cast<uint64_t>(*i);
    return def;
}

double get_f64(const std::unordered_map<std::string, GgufMetaVal>& m, const std::string& k, double def) {
    auto it = m.find(k);
    if (it == m.end()) return def;
    if (auto* d = std::get_if<double>(&it->second.v)) return *d;
    if (auto* u = std::get_if<uint64_t>(&it->second.v)) return static_cast<double>(*u);
    if (auto* i = std::get_if<int64_t>(&it->second.v)) return static_cast<double>(*i);
    return def;
}

std::string get_str(const std::unordered_map<std::string, GgufMetaVal>& m, const std::string& k, const std::string& def) {
    auto it = m.find(k);
    if (it == m.end()) return def;
    if (auto* s = std::get_if<std::string>(&it->second.v)) return *s;
    return def;
}

Result<QuantMode> ggml_type_to_quant_mode(uint32_t t) {
    switch (t) {
        case GGML_F16: return QuantMode::FP16;
        case GGML_BF16: return QuantMode::BF16;
        case GGML_Q4_0: return QuantMode::GGUF_Q4_0;
        case GGML_Q4_1: return QuantMode::GGUF_Q4_1;
        case GGML_Q8_0: return QuantMode::GGUF_Q8_0;
        case GGML_Q4_K: return QuantMode::GGUF_Q4_K;
        case GGML_Q5_K: return QuantMode::GGUF_Q5_K;
        case GGML_Q6_K: return QuantMode::GGUF_Q6_K;
        default: return err("Unsupported GGUF tensor quantization type: " + std::to_string(t));
    }
}

size_t align_up(size_t n, size_t a) {
    return (n + a - 1) & ~(a - 1);
}

struct ParsedGgufHeader {
    std::unordered_map<std::string, GgufMetaVal> meta;
    std::unordered_map<std::string, GgufTensorInfo> tensors;
    size_t data_offset = 0;
    ModelConfig config;
};

Result<ParsedGgufHeader> parse_gguf_header(const uint8_t* data, size_t size) {
    BinaryReader r(data, size);
    auto magic = r.read<uint32_t>();
    if (!magic || magic.value() != 0x46554747u) return err("Invalid GGUF magic header");
    auto ver = r.read<uint32_t>();
    if (!ver || (ver.value() != 2 && ver.value() != 3)) return err("Unsupported GGUF version");
    auto n_tensors = r.read<uint64_t>();
    auto n_kv = r.read<uint64_t>();
    if (!n_tensors || !n_kv) return err("Truncated GGUF counts");

    ParsedGgufHeader out;
    for (uint64_t i = 0; i < n_kv.value(); ++i) {
        auto k = r.read_string();
        auto vt = r.read<uint32_t>();
        if (!k) return k.error();
        if (!vt) return vt.error();
        auto pv = parse_gguf_kv(r, k.value(), vt.value(), out.meta);
        if (!pv) return pv.error();
    }

    for (uint64_t i = 0; i < n_tensors.value(); ++i) {
        auto name = r.read_string();
        auto nd = r.read<uint32_t>();
        if (!name) return name.error();
        if (!nd || nd.value() > 4) return err("Invalid tensor ndims in GGUF");
        GgufTensorInfo ti;
        ti.name = std::move(name.value());
        ti.dims.resize(nd.value());
        for (uint32_t d = 0; d < nd.value(); ++d) {
            auto dv = r.read<uint64_t>();
            if (!dv) return dv.error();
            ti.dims[d] = dv.value();
        }
        auto gt = r.read<uint32_t>();
        auto off = r.read<uint64_t>();
        if (!gt || !off) return err("Truncated GGUF tensor info");
        ti.ggml_type = gt.value();
        ti.offset = off.value();
        out.tensors.emplace(ti.name, std::move(ti));
    }

    size_t alignment = static_cast<size_t>(get_u64(out.meta, "general.alignment", 32));
    out.data_offset = align_up(r.pos(), std::max<size_t>(alignment, 32));

    std::string arch = get_str(out.meta, "general.architecture", "llama");
    ModelConfig& cfg = out.config;
    cfg.model_type = arch;
    cfg.num_hidden_layers = static_cast<uint32_t>(get_u64(out.meta, arch + ".block_count", 0));
    cfg.hidden_size = static_cast<uint32_t>(get_u64(out.meta, arch + ".embedding_length", 0));
    cfg.intermediate_size = static_cast<uint32_t>(get_u64(out.meta, arch + ".feed_forward_length", 0));
    cfg.num_attention_heads = static_cast<uint32_t>(get_u64(out.meta, arch + ".attention.head_count", 0));
    cfg.num_key_value_heads = static_cast<uint32_t>(
        get_u64(out.meta, arch + ".attention.head_count_kv", cfg.num_attention_heads));
    cfg.head_dim = static_cast<uint32_t>(
        get_u64(out.meta, arch + ".attention.key_length",
                cfg.num_attention_heads > 0 ? (cfg.hidden_size / cfg.num_attention_heads) : 0));
    cfg.max_position_embeddings = static_cast<uint32_t>(get_u64(out.meta, arch + ".context_length", 8192));
    cfg.rms_norm_eps = static_cast<float>(get_f64(out.meta, arch + ".attention.layer_norm_rms_epsilon", 1e-5));
    cfg.rope_theta = static_cast<float>(get_f64(out.meta, arch + ".rope.freq_base", 10000.0));
    cfg.bos_token_id = static_cast<uint32_t>(get_u64(out.meta, "tokenizer.ggml.bos_token_id", 1));
    cfg.eos_token_id = static_cast<uint32_t>(get_u64(out.meta, "tokenizer.ggml.eos_token_id", 2));
    cfg.stop_token_ids.push_back(cfg.eos_token_id);

    auto tok_it = out.meta.find("tokenizer.ggml.tokens");
    if (tok_it != out.meta.end()) {
        if (auto* arr = std::get_if<std::vector<std::string>>(&tok_it->second.v)) {
            cfg.vocab_size = static_cast<uint32_t>(arr->size());
        }
    }
    if (cfg.vocab_size == 0) {
        auto emb = out.tensors.find("token_embd.weight");
        if (emb != out.tensors.end() && emb->second.dims.size() >= 2) {
            cfg.vocab_size = static_cast<uint32_t>(emb->second.dims[1]);
        }
    }
    if (cfg.hidden_size == 0 || cfg.num_hidden_layers == 0 || cfg.num_attention_heads == 0) {
        return err("Missing core architecture metadata in GGUF file");
    }
    return out;
}

}  // namespace

bool GgufLoader::is_gguf_path(const std::string& path) {
    namespace fs = std::filesystem;
    fs::path p(path);
    if (fs::is_regular_file(p)) {
        if (p.extension() == ".gguf") return true;
        std::ifstream ifs(p, std::ios::binary);
        char magic[4] = {};
        ifs.read(magic, 4);
        return std::memcmp(magic, "GGUF", 4) == 0;
    }
    if (fs::is_directory(p)) {
        for (const auto& entry : fs::directory_iterator(p)) {
            if (entry.is_regular_file() && entry.path().extension() == ".gguf") return true;
        }
    }
    return false;
}

Result<ModelConfig> GgufLoader::load_config(const std::string& gguf_path) {
    namespace fs = std::filesystem;
    fs::path target(gguf_path);
    if (fs::is_directory(target)) {
        for (const auto& entry : fs::directory_iterator(target)) {
            if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
                target = entry.path();
                break;
            }
        }
    }
    int fd = ::open(target.c_str(), O_RDONLY);
    if (fd < 0) return err("Failed to open GGUF file: " + target.string());
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 32) {
        ::close(fd);
        return err("Invalid GGUF file size");
    }
    size_t sz = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) return err("mmap failed on GGUF file");
    auto parsed = parse_gguf_header(reinterpret_cast<const uint8_t*>(mapped), sz);
    ::munmap(mapped, sz);
    if (!parsed) return parsed.error();
    return parsed.value().config;
}

Result<LoadedModelBundle> GgufLoader::load(const std::string& gguf_path,
                                           std::shared_ptr<MetalDevice> device) {
    namespace fs = std::filesystem;
    fs::path target(gguf_path);
    if (fs::is_directory(target)) {
        for (const auto& entry : fs::directory_iterator(target)) {
            if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
                target = entry.path();
                break;
            }
        }
    }

    int fd = ::open(target.c_str(), O_RDONLY);
    if (fd < 0) return err("Failed to open GGUF file: " + target.string());
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 32) {
        ::close(fd);
        return err("Invalid GGUF file size");
    }
    size_t file_size = static_cast<size_t>(st.st_size);
    size_t page_sz = static_cast<size_t>(getpagesize());
    size_t map_len = align_up(file_size, page_sz);
    void* mapped = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) return err("mmap failed on GGUF file: " + target.string());

    auto parsed_res = parse_gguf_header(reinterpret_cast<const uint8_t*>(mapped), file_size);
    if (!parsed_res) {
        ::munmap(mapped, map_len);
        return parsed_res.error();
    }
    auto& parsed = parsed_res.value();

    auto backing = std::make_shared<GgufBacking>();
    auto nocopy = device->wrap_nocopy(mapped, map_len, [mapped, map_len]() {
        ::munmap(mapped, map_len);
    });
    if (nocopy) {
        backing->buffer = std::move(nocopy.value());
        backing->zero_copy = true;
    } else {
        auto copy = device->alloc_shared(file_size, true);
        if (!copy) {
            ::munmap(mapped, map_len);
            return copy.error();
        }
        std::memcpy(copy.value().data(), mapped, file_size);
        ::munmap(mapped, map_len);
        backing->buffer = std::move(copy.value());
        backing->zero_copy = false;
    }

    auto weights = std::make_shared<MlxModelWeights>();
    weights->config = parsed.config;
    weights->external_archive = backing;
    const uint8_t* base_ptr = static_cast<const uint8_t*>(backing->buffer.data());

    auto load_norm = [&](const std::string& name) -> Result<BufferView> {
        auto it = parsed.tensors.find(name);
        if (it == parsed.tensors.end()) return err("Missing GGUF norm tensor: " + name);
        size_t off = parsed.data_offset + static_cast<size_t>(it->second.offset);
        if (it->second.ggml_type == GGML_F16) return BufferView{&backing->buffer, off};
        size_t count = 1;
        for (uint64_t d : it->second.dims) count *= static_cast<size_t>(d);
        auto buf = device->alloc_shared(count * 2, true);
        if (!buf) return buf.error();
        auto* dst = buf.value().as<uint16_t>();
        if (it->second.ggml_type == GGML_F32) {
            const auto* src = reinterpret_cast<const float*>(base_ptr + off);
            for (size_t i = 0; i < count; ++i) dst[i] = float_to_fp16(src[i]);
        } else if (it->second.ggml_type == GGML_BF16) {
            const auto* src = reinterpret_cast<const uint16_t*>(base_ptr + off);
            for (size_t i = 0; i < count; ++i) dst[i] = float_to_fp16(bf16_to_float(src[i]));
        } else {
            return err("Unsupported GGUF norm dtype for: " + name);
        }
        weights->converted_norm_buffers.push_back(std::move(buf.value()));
        return BufferView{&weights->converted_norm_buffers.back(), 0};
    };

    auto load_linear = [&](const std::string& name, uint32_t out_f, uint32_t in_f) -> Result<QuantLinearWeight> {
        auto it = parsed.tensors.find(name);
        if (it == parsed.tensors.end()) return err("Missing GGUF weight tensor: " + name);
        size_t off = parsed.data_offset + static_cast<size_t>(it->second.offset);
        QuantLinearWeight qlw;
        qlw.out_features = out_f;
        qlw.in_features = in_f;
        if (it->second.ggml_type == GGML_F32) {
            size_t elems = static_cast<size_t>(out_f) * in_f;
            auto buf = device->alloc_shared(elems * 2, true);
            if (!buf) return buf.error();
            const auto* src = reinterpret_cast<const float*>(base_ptr + off);
            auto* dst = buf.value().as<uint16_t>();
            for (size_t i = 0; i < elems; ++i) dst[i] = float_to_fp16(src[i]);
            weights->converted_norm_buffers.push_back(std::move(buf.value()));
            qlw.weight = BufferView{&weights->converted_norm_buffers.back(), 0};
            qlw.spec.mode = QuantMode::FP16;
            qlw.spec.bits = 16;
            return qlw;
        }
        auto qm = ggml_type_to_quant_mode(it->second.ggml_type);
        if (!qm) return qm.error();
        qlw.weight = BufferView{&backing->buffer, off};
        qlw.spec.mode = qm.value();
        qlw.spec.group_size = (qm.value() == QuantMode::GGUF_Q4_K || qm.value() == QuantMode::GGUF_Q5_K || qm.value() == QuantMode::GGUF_Q6_K) ? 256u : 32u;
        return qlw;
    };

    const auto& cfg = weights->config;
    auto emb = load_linear("token_embd.weight", cfg.vocab_size, cfg.hidden_size);
    if (!emb) return emb.error();
    weights->embed_tokens = emb.value();

    if (parsed.tensors.find("output.weight") != parsed.tensors.end()) {
        auto lm = load_linear("output.weight", cfg.vocab_size, cfg.hidden_size);
        if (!lm) return lm.error();
        weights->lm_head = lm.value();
    } else {
        weights->lm_head = weights->embed_tokens;
        weights->config.tie_word_embeddings = true;
    }

    auto fn = load_norm("output_norm.weight");
    if (!fn) return fn.error();
    weights->final_norm = fn.value();

    uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
    uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    weights->layers.resize(cfg.num_hidden_layers);

    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        std::string p = "blk." + std::to_string(l);
        auto& lw = weights->layers[l];
        auto n1 = load_norm(p + ".attn_norm.weight");
        auto n2 = load_norm(p + ".ffn_norm.weight");
        if (!n1) return n1.error();
        if (!n2) return n2.error();
        lw.input_layernorm = n1.value();
        lw.post_attention_layernorm = n2.value();

        if (parsed.tensors.find(p + ".attn_q_norm.weight") != parsed.tensors.end()) {
            auto qn = load_norm(p + ".attn_q_norm.weight");
            auto kn = load_norm(p + ".attn_k_norm.weight");
            if (!qn) return qn.error();
            if (!kn) return kn.error();
            lw.q_norm = qn.value();
            lw.k_norm = kn.value();
            weights->config.qk_norm = true;
        }

        auto qp = load_linear(p + ".attn_q.weight", q_dim, cfg.hidden_size);
        auto kp = load_linear(p + ".attn_k.weight", kv_dim, cfg.hidden_size);
        auto vp = load_linear(p + ".attn_v.weight", kv_dim, cfg.hidden_size);
        auto op = load_linear(p + ".attn_output.weight", cfg.hidden_size, q_dim);
        auto gp = load_linear(p + ".ffn_gate.weight", cfg.intermediate_size, cfg.hidden_size);
        auto up = load_linear(p + ".ffn_up.weight", cfg.intermediate_size, cfg.hidden_size);
        auto dp = load_linear(p + ".ffn_down.weight", cfg.hidden_size, cfg.intermediate_size);
        if (!qp) return qp.error();
        if (!kp) return kp.error();
        if (!vp) return vp.error();
        if (!op) return op.error();
        if (!gp) return gp.error();
        if (!up) return up.error();
        if (!dp) return dp.error();

        lw.q_proj = qp.value();
        lw.k_proj = kp.value();
        lw.v_proj = vp.value();
        lw.o_proj = op.value();
        lw.gate_proj = gp.value();
        lw.up_proj = up.value();
        lw.down_proj = dp.value();
        if (l == 0) weights->config.quant = lw.q_proj.spec;
    }

    Tokenizer tok = Tokenizer::create_byte_fallback(cfg.vocab_size);
    if (auto it = parsed.meta.find("tokenizer.ggml.tokens"); it != parsed.meta.end()) {
        if (auto* vocab = std::get_if<std::vector<std::string>>(&it->second.v)) {
            std::vector<std::string> merges;
            if (auto mit = parsed.meta.find("tokenizer.ggml.merges"); mit != parsed.meta.end()) {
                if (auto* ma = std::get_if<std::vector<std::string>>(&mit->second.v)) merges = *ma;
            }
            std::vector<int32_t> ttypes;
            if (auto tit = parsed.meta.find("tokenizer.ggml.token_type"); tit != parsed.meta.end()) {
                if (auto* ta = std::get_if<std::vector<int32_t>>(&tit->second.v)) ttypes = *ta;
            }
            uint32_t unk_id = static_cast<uint32_t>(get_u64(parsed.meta, "tokenizer.ggml.unknown_token_id", 0));
            tok = Tokenizer::from_vocab_and_merges(*vocab, merges, ttypes, cfg.bos_token_id, cfg.eos_token_id, unk_id);
        }
    }

    return LoadedModelBundle{weights, std::move(tok), "gguf", backing->zero_copy};
}

Result<LoadedModelBundle> load_any_model(const std::string& path,
                                         std::shared_ptr<MetalDevice> device) {
    if (GgufLoader::is_gguf_path(path)) {
        return GgufLoader::load(path, std::move(device));
    }
    auto w = MlxModelLoader::load(path, std::move(device));
    if (!w) return w.error();
    auto tok_res = Tokenizer::load_from_dir(path);
    Tokenizer tok = tok_res ? std::move(tok_res.value())
                            : Tokenizer::create_byte_fallback(w.value()->config.vocab_size);
    return LoadedModelBundle{w.value(), std::move(tok), "mlx", w.value()->archive->is_zero_copy()};
}

}  // namespace sillycon
