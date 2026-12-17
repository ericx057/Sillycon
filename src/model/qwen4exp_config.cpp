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

#include "sillycon/model/qwen4exp.h"

#include <cmath>

namespace sillycon {

namespace {

constexpr const char* kArch = "qwen4exp";

Result<uint32_t> req_u32(const GgufFile& f, const std::string& key) {
    auto v = f.num(std::string(kArch) + "." + key);
    if (!v) return v.error();
    if (v.value() < 0 || v.value() > double(UINT32_MAX)) return err("out of range: " + key);
    return uint32_t(v.value());
}

uint32_t opt_u32(const GgufFile& f, const std::string& key, uint32_t def) {
    auto v = req_u32(f, key);
    return v ? v.value() : def;
}

float opt_f32(const GgufFile& f, const std::string& key, float def) {
    auto v = f.num(std::string(kArch) + "." + key);
    if (!v || !std::isfinite(v.value())) return def;
    return float(v.value());
}

}  // namespace

bool Qwen4ExpConfig::supports(const std::string& arch) {
    return arch == kArch;
}

Result<Qwen4ExpConfig> Qwen4ExpConfig::from_gguf(const GgufFile& f) {
    auto arch = f.str("general.architecture");
    if (!arch || arch.value() != kArch) return err("not a qwen4exp model");

    Qwen4ExpConfig c;
#define REQ(dst, key)                 \
    {                                 \
        auto r = req_u32(f, key);     \
        if (!r) return r.error();     \
        dst = r.value();              \
    }
    REQ(c.n_layer_all, "block_count");
    REQ(c.n_embd, "embedding_length");
    REQ(c.n_head, "attention.head_count");
    REQ(c.n_head_kv, "attention.head_count_kv");
    REQ(c.head_dim, "attention.key_length");
    REQ(c.n_expert, "expert_count");
    REQ(c.n_expert_used, "expert_used_count");
    REQ(c.n_ff_exp, "expert_feed_forward_length");
    REQ(c.hc_mult, "hyper_connection.count");
    REQ(c.hc_low_rank, "hyper_connection.low_rank");
    REQ(c.ssm_conv_kernel, "ssm.conv_kernel");
    REQ(c.ssm_state_size, "ssm.state_size");
    REQ(c.ssm_group_count, "ssm.group_count");
    REQ(c.ssm_dt_rank, "ssm.time_step_rank");
    REQ(c.ssm_inner_size, "ssm.inner_size");
#undef REQ

    c.nextn_predict_layers = opt_u32(f, "nextn_predict_layers", 0);
    if (c.nextn_predict_layers >= c.n_layer_all) return err("invalid nextn_predict_layers");
    c.n_layer = c.n_layer_all - c.nextn_predict_layers;
    c.n_ff_shexp = opt_u32(f, "expert_shared_feed_forward_length", c.n_ff_exp);
    c.n_rot = opt_u32(f, "rope.dimension_count", 64);
    c.rope_base = opt_f32(f, "rope.freq_base", 10000000.0f);
    c.rms_eps = opt_f32(f, "attention.layer_norm_rms_epsilon", 1e-6f);

    auto embd = f.tensor("token_embd.weight");
    if (!embd) return embd.error();
    if (embd.value()->dims.size() < 2 || embd.value()->dims[0] != c.n_embd) {
        return err("qwen4exp token_embd shape mismatch");
    }
    c.n_vocab = uint32_t(embd.value()->dims[1]);

    if (auto eos = f.num("tokenizer.ggml.eos_token_id")) {
        c.eos_token = uint32_t(eos.value());
    }

    if (auto rec = f.arr(std::string(kArch) + ".attention.recurrent_layers")) {
        if (rec.value().size() != c.n_layer_all) return err("recurrent_layers length mismatch");
        c.is_recurrent.resize(c.n_layer_all);
        for (uint32_t i = 0; i < c.n_layer_all; ++i) c.is_recurrent[i] = (rec.value()[i] != 0.0);
    } else {
        const uint32_t interval = opt_u32(f, "full_attention_interval", 4);
        c.is_recurrent.resize(c.n_layer_all, false);
        for (uint32_t i = 0; i < c.n_layer; ++i) c.is_recurrent[i] = ((i + 1) % interval != 0);
    }

    if (auto ple_layers = f.arr(std::string(kArch) + ".ple.layers"); ple_layers && !ple_layers.value().empty()) {
        c.ple_layer = uint32_t(ple_layers.value()[0]);
        c.ple_ngram_size = opt_u32(f, "ple.ngram_size", 3);
        c.ple_heads_per_ngram = opt_u32(f, "ple.heads_per_ngram", 8);
        c.ple_n_heads = (c.ple_ngram_size - 1) * c.ple_heads_per_ngram;
        c.ple_head_dim = opt_u32(f, "embedding_length_per_layer_input", 128);
        c.ple_conv_kernel = opt_u32(f, "ple.conv_kernel", 4);
        c.ple_eos_token_id = opt_u32(f, "ple.eos_token_id", c.eos_token);
        c.ple_image_token_id = opt_u32(f, "ple.image_token_id", c.ple_eos_token_id);

        auto mult = f.u64_arr(std::string(kArch) + ".ple.layer_multipliers");
        auto offs = f.u64_arr(std::string(kArch) + ".ple.head_offsets");
        auto vocs = f.u64_arr(std::string(kArch) + ".ple.head_vocab_sizes");
        if (!mult || !offs || !vocs) return err("missing PLE hash arrays");
        c.ple_multipliers = std::move(mult.value());
        c.ple_head_offsets.reserve(offs.value().size());
        for (uint64_t v : offs.value()) c.ple_head_offsets.push_back(uint32_t(v));
        c.ple_head_vocab_sizes.reserve(vocs.value().size());
        for (uint64_t v : vocs.value()) c.ple_head_vocab_sizes.push_back(uint32_t(v));
        if (c.ple_multipliers.size() < c.ple_ngram_size ||
            c.ple_head_offsets.size() < c.ple_n_heads ||
            c.ple_head_vocab_sizes.size() < c.ple_n_heads) {
            return err("PLE hash array length too short");
        }
    }

    if (c.hc_mult <= 1 || c.n_head % c.n_head_kv != 0 || c.head_dim > 256) {
        return err("unsupported qwen4exp dimensions");
    }
    if (c.ssm_state_size != 128 || c.ssm_dt_rank * c.ssm_state_size != c.ssm_inner_size) {
        return err("unsupported qwen4exp SSM dimensions");
    }
    return c;
}

}  // namespace sillycon
