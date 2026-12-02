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
#include <fstream>
#include <random>

namespace sillycon {

namespace {

enum GgufValType : uint32_t {
    GGUF_TYPE_UINT32 = 4,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_STRING = 8,
    GGUF_TYPE_ARRAY = 9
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

uint32_t quant_mode_to_ggml_type(QuantMode m) {
    switch (m) {
        case QuantMode::FP16: return GGML_F16;
        case QuantMode::BF16: return GGML_BF16;
        case QuantMode::GGUF_Q4_0: return GGML_Q4_0;
        case QuantMode::GGUF_Q4_1: return GGML_Q4_1;
        case QuantMode::GGUF_Q8_0: return GGML_Q8_0;
        case QuantMode::GGUF_Q4_K: return GGML_Q4_K;
        case QuantMode::GGUF_Q5_K: return GGML_Q5_K;
        case QuantMode::GGUF_Q6_K: return GGML_Q6_K;
        default: return GGML_Q4_K;
    }
}

size_t align_up(size_t n, size_t a) {
    return (n + a - 1) & ~(a - 1);
}

std::vector<uint8_t> quantize_to_gguf_bytes(const std::vector<float>& w, uint32_t rows, uint32_t cols, QuantMode mode) {
    if (mode == QuantMode::FP16) {
        std::vector<uint8_t> out(rows * cols * 2);
        auto* p = reinterpret_cast<uint16_t*>(out.data());
        for (size_t i = 0; i < w.size(); ++i) p[i] = float_to_fp16(w[i]);
        return out;
    }
    if (mode == QuantMode::GGUF_Q4_0) {
        uint32_t nb = cols / 32;
        std::vector<uint8_t> out(rows * nb * 18, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t b = 0; b < nb; ++b) {
                uint8_t* dst = out.data() + (r * nb + b) * 18;
                float amax = 1e-6f;
                for (uint32_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(w[r * cols + b * 32 + j]));
                uint16_t dh = float_to_fp16(amax / 7.0f);
                float d = std::max(fp16_to_float(dh), 1e-7f);
                std::memcpy(dst, &dh, 2);
                for (uint32_t j = 0; j < 16; ++j) {
                    int lo = std::clamp<int>(static_cast<int>(std::lround(w[r * cols + b * 32 + j] / d)) + 8, 0, 15);
                    int hi = std::clamp<int>(static_cast<int>(std::lround(w[r * cols + b * 32 + j + 16] / d)) + 8, 0, 15);
                    dst[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
        return out;
    }
    if (mode == QuantMode::GGUF_Q8_0) {
        uint32_t nb = cols / 32;
        std::vector<uint8_t> out(rows * nb * 34, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t b = 0; b < nb; ++b) {
                uint8_t* dst = out.data() + (r * nb + b) * 34;
                float amax = 1e-6f;
                for (uint32_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(w[r * cols + b * 32 + j]));
                uint16_t dh = float_to_fp16(amax / 127.0f);
                float d = std::max(fp16_to_float(dh), 1e-7f);
                std::memcpy(dst, &dh, 2);
                for (uint32_t j = 0; j < 32; ++j) {
                    int8_t q = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(w[r * cols + b * 32 + j] / d)), -127, 127));
                    dst[2 + j] = static_cast<uint8_t>(q);
                }
            }
        }
        return out;
    }
    if (mode == QuantMode::GGUF_Q4_K) {
        uint32_t nsb = cols / 256;
        std::vector<uint8_t> out(rows * nsb * 144, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = out.data() + (r * nsb + sb) * 144;
                float sub_min[8], sub_scale[8];
                float max_s = 1e-6f, max_m = 1e-6f;
                for (uint32_t j = 0; j < 8; ++j) {
                    float mn = 1e30f, mx = -1e30f;
                    for (uint32_t l = 0; l < 32; ++l) {
                        float v = w[r * cols + sb * 256 + j * 32 + l];
                        mn = std::min(mn, v);
                        mx = std::max(mx, v);
                    }
                    sub_min[j] = std::max(0.0f, -mn);
                    sub_scale[j] = std::max((mx + sub_min[j]) / 15.0f, 1e-6f);
                    max_s = std::max(max_s, sub_scale[j]);
                    max_m = std::max(max_m, sub_min[j]);
                }
                uint16_t dh = float_to_fp16(max_s / 63.0f);
                uint16_t dmh = float_to_fp16(max_m / 63.0f);
                float d = std::max(fp16_to_float(dh), 1e-7f);
                float dmin = std::max(fp16_to_float(dmh), 1e-7f);
                std::memcpy(blk, &dh, 2);
                std::memcpy(blk + 2, &dmh, 2);

                uint8_t qsc[8], qm[8];
                for (uint32_t j = 0; j < 8; ++j) {
                    qsc[j] = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(sub_scale[j] / d)), 0, 63));
                    qm[j] = static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround(sub_min[j] / dmin)), 0, 63));
                }
                uint8_t* sc = blk + 4;
                for (uint32_t j = 0; j < 4; ++j) {
                    sc[j] = qsc[j] | static_cast<uint8_t>((qsc[j + 4] >> 4) << 6);
                    sc[j + 4] = qm[j] | static_cast<uint8_t>((qm[j + 4] >> 4) << 6);
                    sc[j + 8] = (qsc[j + 4] & 0xFu) | static_cast<uint8_t>((qm[j + 4] & 0xFu) << 4);
                }
                for (uint32_t c = 0; c < 4; ++c) {
                    float d1 = d * qsc[c * 2], m1 = dmin * qm[c * 2];
                    float d2 = d * qsc[c * 2 + 1], m2 = dmin * qm[c * 2 + 1];
                    for (uint32_t l = 0; l < 32; ++l) {
                        float v1 = w[r * cols + sb * 256 + c * 64 + l];
                        float v2 = w[r * cols + sb * 256 + c * 64 + 32 + l];
                        uint8_t lo = d1 > 0.0f ? static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround((v1 + m1) / d1)), 0, 15)) : 0;
                        uint8_t hi = d2 > 0.0f ? static_cast<uint8_t>(std::clamp<int>(static_cast<int>(std::lround((v2 + m2) / d2)), 0, 15)) : 0;
                        blk[16 + c * 32 + l] = lo | static_cast<uint8_t>(hi << 4);
                    }
                }
            }
        }
        return out;
    }
    uint32_t nsb = cols / 256;
    std::vector<uint8_t> out(rows * nsb * 210, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t sb = 0; sb < nsb; ++sb) {
            uint8_t* blk = out.data() + (r * nsb + sb) * 210;
            float amax = 1e-6f;
            for (uint32_t i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(w[r * cols + sb * 256 + i]));
            uint16_t dh = float_to_fp16(amax / (31.0f * 16.0f));
            float d = std::max(fp16_to_float(dh), 1e-7f);
            std::memcpy(blk + 208, &dh, 2);
            for (uint32_t s = 0; s < 16; ++s) {
                float smax = 1e-6f;
                for (uint32_t j = 0; j < 16; ++j) smax = std::max(smax, std::fabs(w[r * cols + sb * 256 + s * 16 + j]));
                int8_t isc = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(smax / (31.0f * d))), 1, 127));
                blk[192 + s] = static_cast<uint8_t>(isc);
            }
            for (uint32_t h = 0; h < 2; ++h) {
                for (uint32_t l = 0; l < 32; ++l) {
                    uint32_t is = l / 16;
                    auto q6 = [&](uint32_t quad) -> uint8_t {
                        float val = w[r * cols + sb * 256 + h * 128 + quad * 32 + l];
                        int8_t sc = static_cast<int8_t>(blk[192 + h * 8 + is + quad * 2]);
                        int q = std::clamp<int>(static_cast<int>(std::lround(val / (d * sc))) + 32, 0, 63);
                        return static_cast<uint8_t>(q);
                    };
                    uint8_t q1 = q6(0), q2 = q6(1), q3 = q6(2), q4 = q6(3);
                    blk[h * 64 + l] = (q1 & 0xFu) | static_cast<uint8_t>((q3 & 0xFu) << 4);
                    blk[h * 64 + l + 32] = (q2 & 0xFu) | static_cast<uint8_t>((q4 & 0xFu) << 4);
                    blk[128 + h * 32 + l] = static_cast<uint8_t>(((q1 >> 4) & 3u) | (((q2 >> 4) & 3u) << 2) |
                                                                 (((q3 >> 4) & 3u) << 4) | (((q4 >> 4) & 3u) << 6));
                }
            }
        }
    }
    return out;
}

}  // namespace

Result<void> GgufLoader::write_synthetic_gguf(const std::string& gguf_path,
                                              const ModelConfig& cfg,
                                              uint64_t seed) {
    std::vector<uint8_t> hdr;
    auto push_bytes = [&](const void* p, size_t n) {
        const auto* b = reinterpret_cast<const uint8_t*>(p);
        hdr.insert(hdr.end(), b, b + n);
    };
    auto push_u32 = [&](uint32_t v) { push_bytes(&v, 4); };
    auto push_u64 = [&](uint64_t v) { push_bytes(&v, 8); };
    auto push_f32 = [&](float v) { push_bytes(&v, 4); };
    auto push_str = [&](const std::string& s) {
        push_u64(s.size());
        push_bytes(s.data(), s.size());
    };
    auto kv_str = [&](const std::string& k, const std::string& v) {
        push_str(k); push_u32(GGUF_TYPE_STRING); push_str(v);
    };
    auto kv_u32 = [&](const std::string& k, uint32_t v) {
        push_str(k); push_u32(GGUF_TYPE_UINT32); push_u32(v);
    };
    auto kv_f32 = [&](const std::string& k, float v) {
        push_str(k); push_u32(GGUF_TYPE_FLOAT32); push_f32(v);
    };

    std::vector<std::string> vocab(cfg.vocab_size);
    vocab[0] = "<unk>";
    vocab[1] = "<s>";
    vocab[2] = "</s>";
    vocab[3] = "<tool_call>";
    vocab[4] = "</tool_call>";
    uint32_t idx = 5;
    for (int c = 32; c < 127 && idx < cfg.vocab_size; ++c) vocab[idx++] = std::string(1, static_cast<char>(c));
    for (; idx < cfg.vocab_size; ++idx) vocab[idx] = "tok_" + std::to_string(idx);

    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.04f);
    auto rand_mat = [&](uint32_t r, uint32_t c) {
        std::vector<float> v(static_cast<size_t>(r) * c);
        float s = 4.0f / std::sqrt(static_cast<float>(c));
        for (float& x : v) x = dist(rng) * s;
        return v;
    };
    auto ones_f32 = [&](uint32_t n) {
        std::vector<uint8_t> b(n * 4);
        auto* p = reinterpret_cast<float*>(b.data());
        for (uint32_t i = 0; i < n; ++i) p[i] = 1.0f;
        return b;
    };

    struct Entry { std::string name; std::vector<uint64_t> dims; uint32_t gtype; std::vector<uint8_t> bytes; };
    std::vector<Entry> entries;
    QuantMode qm = cfg.quant.mode;
    if (!is_gguf_block_quant(qm) && qm != QuantMode::FP16 && qm != QuantMode::BF16) {
        qm = QuantMode::GGUF_Q4_K;
    }
    uint32_t gtype = quant_mode_to_ggml_type(qm);

    entries.push_back({"token_embd.weight", {cfg.hidden_size, cfg.vocab_size}, gtype,
                       quantize_to_gguf_bytes(rand_mat(cfg.vocab_size, cfg.hidden_size), cfg.vocab_size, cfg.hidden_size, qm)});
    entries.push_back({"output.weight", {cfg.hidden_size, cfg.vocab_size}, gtype,
                       quantize_to_gguf_bytes(rand_mat(cfg.vocab_size, cfg.hidden_size), cfg.vocab_size, cfg.hidden_size, qm)});
    entries.push_back({"output_norm.weight", {cfg.hidden_size}, GGML_F32, ones_f32(cfg.hidden_size)});

    uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
    uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        std::string p = "blk." + std::to_string(l);
        entries.push_back({p + ".attn_norm.weight", {cfg.hidden_size}, GGML_F32, ones_f32(cfg.hidden_size)});
        entries.push_back({p + ".ffn_norm.weight", {cfg.hidden_size}, GGML_F32, ones_f32(cfg.hidden_size)});
        entries.push_back({p + ".attn_q.weight", {cfg.hidden_size, q_dim}, gtype, quantize_to_gguf_bytes(rand_mat(q_dim, cfg.hidden_size), q_dim, cfg.hidden_size, qm)});
        entries.push_back({p + ".attn_k.weight", {cfg.hidden_size, kv_dim}, gtype, quantize_to_gguf_bytes(rand_mat(kv_dim, cfg.hidden_size), kv_dim, cfg.hidden_size, qm)});
        entries.push_back({p + ".attn_v.weight", {cfg.hidden_size, kv_dim}, gtype, quantize_to_gguf_bytes(rand_mat(kv_dim, cfg.hidden_size), kv_dim, cfg.hidden_size, qm)});
        entries.push_back({p + ".attn_output.weight", {q_dim, cfg.hidden_size}, gtype, quantize_to_gguf_bytes(rand_mat(cfg.hidden_size, q_dim), cfg.hidden_size, q_dim, qm)});
        entries.push_back({p + ".ffn_gate.weight", {cfg.hidden_size, cfg.intermediate_size}, gtype, quantize_to_gguf_bytes(rand_mat(cfg.intermediate_size, cfg.hidden_size), cfg.intermediate_size, cfg.hidden_size, qm)});
        entries.push_back({p + ".ffn_up.weight", {cfg.hidden_size, cfg.intermediate_size}, gtype, quantize_to_gguf_bytes(rand_mat(cfg.intermediate_size, cfg.hidden_size), cfg.intermediate_size, cfg.hidden_size, qm)});
        entries.push_back({p + ".ffn_down.weight", {cfg.intermediate_size, cfg.hidden_size}, gtype, quantize_to_gguf_bytes(rand_mat(cfg.hidden_size, cfg.intermediate_size), cfg.hidden_size, cfg.intermediate_size, qm)});
    }

    const uint64_t kv_count = 13;
    push_u32(0x46554747u);
    push_u32(3u);
    push_u64(entries.size());
    push_u64(kv_count);

    std::string arch = cfg.model_type.empty() ? "llama" : cfg.model_type;
    kv_str("general.architecture", arch);
    kv_u32("general.alignment", 32);
    kv_u32(arch + ".block_count", cfg.num_hidden_layers);
    kv_u32(arch + ".embedding_length", cfg.hidden_size);
    kv_u32(arch + ".feed_forward_length", cfg.intermediate_size);
    kv_u32(arch + ".attention.head_count", cfg.num_attention_heads);
    kv_u32(arch + ".attention.head_count_kv", cfg.num_key_value_heads);
    kv_u32(arch + ".attention.key_length", cfg.head_dim);
    kv_u32(arch + ".context_length", cfg.max_position_embeddings);
    kv_f32(arch + ".attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
    kv_f32(arch + ".rope.freq_base", cfg.rope_theta);
    kv_u32("tokenizer.ggml.bos_token_id", cfg.bos_token_id);

    push_str("tokenizer.ggml.tokens");
    push_u32(GGUF_TYPE_ARRAY);
    push_u32(GGUF_TYPE_STRING);
    push_u64(vocab.size());
    for (const auto& t : vocab) push_str(t);

    uint64_t rel_off = 0;
    for (const auto& e : entries) {
        push_str(e.name);
        push_u32(static_cast<uint32_t>(e.dims.size()));
        for (uint64_t d : e.dims) push_u64(d);
        push_u32(e.gtype);
        push_u64(rel_off);
        rel_off = align_up(rel_off + e.bytes.size(), 32);
    }

    size_t padded_hdr = align_up(hdr.size(), 32);
    hdr.resize(padded_hdr, 0);

    std::ofstream ofs(gguf_path, std::ios::binary | std::ios::trunc);
    if (!ofs) return err("Failed to open GGUF output path: " + gguf_path);
    ofs.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));

    std::vector<uint8_t> zeros(32, 0);
    for (const auto& e : entries) {
        ofs.write(reinterpret_cast<const char*>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
        size_t pad = align_up(e.bytes.size(), 32) - e.bytes.size();
        if (pad > 0) ofs.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(pad));
    }
    if (!ofs.good()) return err("Write error while creating synthetic GGUF file");
    return ok();
}

}  // namespace sillycon
