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

#include "inkling2_impl.h"


namespace sillycon {

namespace {

constexpr uint32_t F32 = kargs::W_F32;
constexpr uint32_t BF16 = kargs::W_BF16;
constexpr uint32_t Q8_0 = kargs::W_Q8_0;
constexpr uint32_t Q5_K = kargs::W_Q5_K;
constexpr uint32_t NVFP4 = kargs::W_NVFP4;

std::string blk(uint32_t il, const char* suffix) {
    return "blk." + std::to_string(il) + "." + suffix;
}

}  // namespace

Result<void> Inkling2Runner::Impl::map_weights() {
    auto r = map_gguf_weights(device, *file);
    if (!r) return r.error();
    weight_buffers = std::move(r.value());
    return ok();
}

Result<TensorRef> Inkling2Runner::Impl::bind(const std::string& name, std::initializer_list<uint32_t> allowed,
                                             bool required) {
    return bind_tensor(*file, weight_buffers, name, allowed, required);
}

Result<void> Inkling2Runner::Impl::bind_all() {
    const auto& c = cfg;
    const uint32_t n = c.n_embd;
#define BIND(dst, name, ...)                                \
    {                                                       \
        auto r = bind(name, {__VA_ARGS__});                 \
        if (!r) return r.error();                           \
        dst = std::move(r.value());                         \
    }
#define BIND_OPT(dst, name, ...)                            \
    {                                                       \
        auto r = bind(name, {__VA_ARGS__}, false);          \
        if (!r) return r.error();                           \
        dst = std::move(r.value());                         \
    }
    BIND(w.tok_embd, "token_embd.weight", F32, BF16, Q8_0);
    BIND(w.tok_norm, "token_embd_norm.weight", F32);
    BIND(w.output, "output.weight", F32, BF16, Q8_0, Q5_K);
    BIND(w.output_norm, "output_norm.weight", F32);
    BIND(w.output_res_query, "output_res_query.weight", F32);

    w.layers.resize(c.n_layer);
    for (uint32_t il = 0; il < c.n_layer; ++il) {
        auto& L = w.layers[il];
        if (c.is_swa[il]) {
            BIND(L.attn_norm, blk(il, "attn_norm.weight"), F32);
        } else {
            BIND(L.q_norm, blk(il, "attn_q_inp_norm.weight"), F32);
            BIND(L.k_norm, blk(il, "attn_k_inp_norm.weight"), F32);
            BIND(L.v_norm, blk(il, "attn_v_inp_norm.weight"), F32);
            BIND(L.wk_taps, blk(il, "attn_k_conv_proj.weight"), F32, BF16, Q8_0);
            BIND(L.wv_taps, blk(il, "attn_v_conv_proj.weight"), F32, BF16, Q8_0);
        }
        BIND(L.wq, blk(il, "attn_q.weight"), F32, BF16, Q8_0, Q5_K);
        BIND(L.wk, blk(il, "attn_k.weight"), F32, BF16, Q8_0, Q5_K);
        BIND(L.wv, blk(il, "attn_v.weight"), F32, BF16, Q8_0, Q5_K);
        BIND(L.wo, blk(il, "attn_output.weight"), F32, BF16, Q8_0, Q5_K);
        BIND(L.wgate, blk(il, "attn_gate.weight"), F32, BF16, Q8_0, Q5_K);
        BIND(L.wrel, blk(il, "attn_rel.weight"), F32, BF16, Q8_0);
        BIND(L.wsink, blk(il, "attn_sink_proj.weight"), F32, BF16, Q8_0);
        BIND(L.q_clip, blk(il, "attn_q_clip.weight"), F32);
        BIND(L.rel_bias, blk(il, "attn_rel_bias.weight"), F32);
        BIND(L.rel_clip, blk(il, "attn_rel_clip.weight"), F32);
        BIND(L.k_conv, blk(il, "attn_k_conv.weight"), F32);
        BIND(L.v_conv, blk(il, "attn_v_conv.weight"), F32);
        BIND(L.attn_post_conv, blk(il, "attn_post_conv.weight"), F32);
        BIND(L.ffn_post_conv, blk(il, "ffn_post_conv.weight"), F32);
        BIND_OPT(L.attn_res_query, blk(il, "attn_res_query.weight"), F32);
        BIND(L.ffn_res_query, blk(il, "ffn_res_query.weight"), F32);
        BIND(L.ffn_norm, blk(il, "ffn_norm.weight"), F32);
        BIND(L.gate_inp, blk(il, "ffn_gate_inp.weight"), F32, BF16);
        BIND_OPT(L.exp_bias, blk(il, "exp_probs_b.bias"), F32);
        BIND(L.gate_up, blk(il, "ffn_gate_up_exps.weight"), F32, BF16, Q8_0, Q5_K, NVFP4);
        BIND(L.down, blk(il, "ffn_down_exps.weight"), F32, BF16, Q8_0, Q5_K, NVFP4);
        BIND_OPT(L.gate_up_scale, blk(il, "ffn_gate_up_exps.scale"), F32);
        BIND_OPT(L.down_scale, blk(il, "ffn_down_exps.scale"), F32);

        if (il > 0 && !L.attn_res_query.addr) return err(blk(il, "attn_res_query.weight") + " missing");
        if (L.rel_bias.dims.size() != 2 || L.rel_bias.dims[0] != c.n_rel) return err(blk(il, "rel_bias shape"));
        if (L.k_conv.dims.size() != 2 || L.k_conv.dims[0] != c.conv_len) return err(blk(il, "conv shape"));
        if (L.gate_up.dims.size() != 3 || L.gate_up.dims[0] != n || L.gate_up.dims[1] != 2 * c.n_ff_exp ||
            L.gate_up.dims[2] != c.n_expert) {
            return err(blk(il, "gate_up shape"));
        }
        if (L.down.dims.size() != 3 || L.down.dims[0] != c.n_ff_exp || L.down.dims[1] != n ||
            L.down.dims[2] != c.n_expert) {
            return err(blk(il, "down shape"));
        }

        if (il >= c.loop_start && il < c.loop_end) {
            static const char* names[kLoopControllers] = {"q", "k", "v", "ffn"};
            BIND(L.msg_query, blk(il, "loop_msg_query.weight"), F32);
            for (uint32_t k = 0; k < kLoopControllers; ++k) {
                const std::string base = std::string("loop_") + names[k] + "_ctrl_";
                BIND(L.ctrl_down[k], blk(il, (base + "down.weight").c_str()), F32, BF16);
                BIND(L.ctrl_gain[k], blk(il, (base + "gain.weight").c_str()), F32, BF16);
                BIND(L.ctrl_forget[k], blk(il, (base + "forget.weight").c_str()), F32, BF16);
            }
        }
    }
#undef BIND
#undef BIND_OPT
    return ok();
}

}  // namespace sillycon
