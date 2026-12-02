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

#include "sillycon/model/inkling2.h"

#include <cmath>

namespace sillycon {

namespace {

constexpr const char* kArch = "inkling2_loop";

Result<uint32_t> get_u32(const GgufFile& f, const std::string& key) {
    auto v = f.num(std::string(kArch) + "." + key);
    if (!v) return v.error();
    if (v.value() < 0 || v.value() > double(UINT32_MAX)) return err("out of range: " + key);
    return uint32_t(v.value());
}

Result<float> get_f32(const GgufFile& f, const std::string& key) {
    auto v = f.num(std::string(kArch) + "." + key);
    if (!v) return v.error();
    if (!std::isfinite(v.value())) return err("non-finite: " + key);
    return float(v.value());
}

Result<uint32_t> uniform_array(const GgufFile& f, const std::string& key, uint32_t n_layer) {
    const std::string full = std::string(kArch) + "." + key;
    if (auto scalar = f.num(full)) return uint32_t(scalar.value());
    auto a = f.arr(full);
    if (!a) return a.error();
    if (a.value().size() != n_layer) return err("per-layer array has wrong length: " + key);
    for (double v : a.value()) {
        if (v != a.value()[0]) return err("non-uniform per-layer values unsupported: " + key);
    }
    return uint32_t(a.value()[0]);
}

}  // namespace

Result<Inkling2Config> Inkling2Config::from_gguf(const GgufFile& f) {
    auto arch = f.str("general.architecture");
    if (!arch || arch.value() != kArch) return err("not an inkling2_loop model");

    Inkling2Config c;
#define U32(field, key)                       \
    {                                         \
        auto v = get_u32(f, key);             \
        if (!v) return v.error();             \
        c.field = v.value();                  \
    }
#define F32(field, key)                       \
    {                                         \
        auto v = get_f32(f, key);             \
        if (!v) return v.error();             \
        c.field = v.value();                  \
    }
    U32(n_layer, "block_count");
    U32(n_embd, "embedding_length");
    U32(head_dim, "attention.key_length");
    U32(n_expert, "expert_count");
    U32(n_expert_used, "expert_used_count");
    U32(n_ff_exp, "expert_feed_forward_length");
    U32(n_vocab_padded, "vocab_size");
    U32(n_vocab, "vocab_size_unpadded");
    U32(n_rel, "attention.relative_length");
    U32(rel_extent, "attention.relative_extent");
    U32(n_swa, "attention.sliding_window");
    U32(block_size, "attn_res.block_size");
    U32(conv_len, "shortconv.l_cache");
    U32(loop_start, "loop.start");
    U32(loop_end, "loop.end");
    U32(loop_count, "loop.count");
    U32(gate_rank, "loop.gate_rank");
    U32(log_scale_floor, "attention.log_scale_floor");
    F32(rms_eps, "attention.layer_norm_rms_epsilon");
    F32(qk_clip, "attention.qk_clip");
    F32(rel_clip, "attention.relative_clip");
    F32(log_scale_alpha, "attention.log_scale_alpha");
    F32(expert_weights_scale, "expert_weights_scale");
    F32(situ_beta, "activation.situ_beta");
    F32(situ_linear_beta, "activation.situ_linear_beta");
    F32(logit_softcap, "final_logit_softcapping");
#undef U32
#undef F32

    auto nh = uniform_array(f, "attention.head_count", c.n_layer);
    auto nkv = uniform_array(f, "attention.head_count_kv", c.n_layer);
    if (!nh) return nh.error();
    if (!nkv) return nkv.error();
    c.n_head = nh.value();
    c.n_head_kv = nkv.value();

    auto pattern = f.arr(std::string(kArch) + ".attention.sliding_window_pattern");
    if (!pattern) return pattern.error();
    if (pattern.value().size() != c.n_layer) return err("sliding window pattern length mismatch");
    for (double v : pattern.value()) c.is_swa.push_back(v != 0.0);

    auto eos = f.num("tokenizer.ggml.eos_token_id");
    if (!eos) return eos.error();
    c.eos_token = uint32_t(eos.value());

    if (c.loop_count < 2 || c.loop_start == 0 || c.loop_start >= c.loop_end || c.loop_end > c.n_layer ||
        c.loop_start % c.block_size || c.loop_end % c.block_size) {
        return err("invalid loop configuration");
    }
    if (c.n_head == 0 || c.n_head_kv == 0 || c.n_head % c.n_head_kv || c.head_dim % 4 || c.head_dim > 512) {
        return err("invalid attention dimensions");
    }
    if (c.conv_len < 2 || c.conv_len > 8) return err("short conv length must be in [2, 8]");
    if (c.n_expert > 1024 || c.n_expert % 32 || c.n_expert_used > 64 || c.n_expert_used == 0) {
        return err("unsupported expert configuration");
    }
    if (c.n_embd % 64 || c.n_ff_exp % 64) return err("embedding and expert widths must be multiples of 64");
    if (c.n_vocab == 0 || c.n_vocab > c.n_vocab_padded) return err("invalid vocabulary size");
    const uint32_t max_blocks = c.n_layer / c.block_size + 1;
    if (max_blocks > 7) return err("too many residual blocks for state mix");
    return c;
}

}  // namespace sillycon
