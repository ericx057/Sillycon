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

#include "sillycon/metal/kernel_args.h"
#include "sillycon/model/decoder.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace sillycon {

namespace {

constexpr std::array<const char*, 6> kNormRope = {"llama", "mistral", "granite", "granitemoe", "olmoe", "phi3"};
constexpr std::array<const char*, 4> kNeoxRope = {"qwen2", "qwen3", "qwen2moe", "qwen3moe"};
constexpr float kDefaultRopeBase = 10000.0f;

bool contains(const auto& list, const std::string& s) {
    return std::any_of(list.begin(), list.end(), [&](const char* a) { return s == a; });
}

class Keys {
public:
    Keys(const GgufFile& f, std::string arch) : f_(f), prefix_(std::move(arch) + ".") {}

    Result<uint32_t> u32(const std::string& key) const {
        auto v = f_.num(prefix_ + key);
        if (!v) return v.error();
        if (v.value() < 0 || v.value() > double(UINT32_MAX)) return err("out of range: " + key);
        return uint32_t(v.value());
    }
    uint32_t u32_or(const std::string& key, uint32_t fallback) const {
        auto v = u32(key);
        return v ? v.value() : fallback;
    }
    Result<float> f32(const std::string& key) const {
        auto v = f_.num(prefix_ + key);
        if (!v) return v.error();
        if (!std::isfinite(v.value())) return err("non-finite: " + key);
        return float(v.value());
    }
    float f32_or(const std::string& key, float fallback) const {
        auto v = f32(key);
        return v ? v.value() : fallback;
    }

private:
    const GgufFile& f_;
    std::string prefix_;
};

}  // namespace

bool DecoderConfig::supports(const std::string& arch) {
    return contains(kNormRope, arch) || contains(kNeoxRope, arch);
}

Result<DecoderConfig> DecoderConfig::from_gguf(const GgufFile& f) {
    auto arch = f.str("general.architecture");
    if (!arch) return arch.error();
    if (!supports(arch.value())) return err("unsupported architecture: " + arch.value());
    DecoderConfig c;
    c.arch = arch.value();
    const Keys k(f, c.arch);

#define REQ(dst, expr)                \
    {                                 \
        auto r = expr;                \
        if (!r) return r.error();     \
        dst = r.value();              \
    }
    REQ(c.n_layer, k.u32("block_count"));
    REQ(c.n_embd, k.u32("embedding_length"));
    REQ(c.n_head, k.u32("attention.head_count"));
    REQ(c.rms_eps, k.f32("attention.layer_norm_rms_epsilon"));
#undef REQ
    c.n_head_kv = k.u32_or("attention.head_count_kv", c.n_head);
    if (c.n_head == 0 || c.n_head_kv == 0 || c.n_head % c.n_head_kv != 0) return err("invalid head counts");
    c.head_dim = k.u32_or("attention.key_length", c.n_embd / c.n_head);
    c.n_rot = k.u32_or("rope.dimension_count", c.head_dim);
    c.n_expert = k.u32_or("expert_count", 0);
    c.n_expert_used = k.u32_or("expert_used_count", 0);
    c.n_ff = c.n_expert ? k.u32_or("expert_feed_forward_length", k.u32_or("feed_forward_length", 0))
                        : k.u32_or("feed_forward_length", 0);
    c.rope_style = contains(kNeoxRope, c.arch) ? kargs::ROPE_NEOX : kargs::ROPE_NORMAL;
    c.rope_base = k.f32_or("rope.freq_base", kDefaultRopeBase);
    c.attn_scale = k.f32_or("attention.scale", 1.0f / std::sqrt(float(c.head_dim)));
    c.residual_scale = k.f32_or("residual_scale", 0.0f);
    c.embedding_scale = k.f32_or("embedding_scale", 0.0f);
    c.logit_scale = k.f32_or("logit_scale", 0.0f);
    c.expert_weights_scale = k.f32_or("expert_weights_scale", 0.0f);
    c.expert_weights_norm = k.u32_or("expert_weights_norm", 1) != 0;

    auto embd = f.tensor("token_embd.weight");
    if (!embd) return embd.error();
    if (embd.value()->dims.size() != 2 || embd.value()->dims[0] != c.n_embd) return err("token_embd shape");
    c.n_vocab = uint32_t(embd.value()->dims[1]);

    if (c.n_ff == 0) return err("feed_forward_length missing");
    if (c.head_dim % 4 != 0 || c.head_dim > kargs::kAttnMaxHeadDim) return err("unsupported head_dim");
    if (c.n_rot > c.head_dim || c.n_rot % 2 != 0) return err("invalid rope dimension");
    if (c.n_expert > kargs::kRouterMaxExperts || c.n_expert_used > kargs::kRouterMaxK) return err("too many experts");
    if (c.n_expert && (c.n_expert_used == 0 || c.n_expert_used > c.n_expert)) return err("invalid expert_used_count");
    return c;
}

}  // namespace sillycon
