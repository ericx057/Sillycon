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

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cmath>

namespace sillycon {

namespace {

constexpr uint32_t kMaxAttnSplits = 32;
constexpr uint32_t kPositionsPerSplit = 64;
constexpr uint32_t kLayersPerSubmit = 8;
constexpr uint32_t kMinAttnGroups = 256;
constexpr uint32_t kHeadThreads = 128;
constexpr uint32_t kHeadTokPerGroup = 8;
constexpr uint32_t kEltThreads = 256;
constexpr uint32_t kMoeGroupThreads = 256;

uint32_t groups(uint32_t n, uint32_t per) { return (n + per - 1) / per; }

gpu_ptr at_tok(gpu_ptr base, uint32_t tok, uint32_t per_tok) { return base + uint64_t(tok) * per_tok * sizeof(float); }

}  // namespace

void Inkling2Runner::Impl::encode_layer(GpuEncoder& e, uint32_t slot_index, uint32_t ip, uint32_t pos, uint32_t T,
                                        PtrList& blocks, const gpu_ptr* msgs) {
    const auto& c = cfg;
    const Inkling2Slot& slot = slots[slot_index];
    const Inkling2Layer& L = w.layers[slot.phys];
    const bool swa = slot.swa;
    const uint32_t n = c.n_embd;
    const uint32_t q_dim = c.n_head * c.head_dim;
    const uint32_t kv_dim = c.n_head_kv * c.head_dim;
    const bool new_block = ip % c.block_size == 0;
    const gpu_ptr block_slot = a.blocks[ip / c.block_size];

    if (new_block) encode_norm(e, {{a.x, block_slot, 0, 0}}, 1e-6f, T);

    gpu_ptr in[3] = {a.x, a.x, a.x};
    if (L.attn_res_query.addr) {
        const uint32_t nq = swa ? 1 : 3;
        encode_mix(e, blocks, a.x, L.attn_res_query.addr, nq, a.mix, T);
        for (uint32_t j = 0; j < 3; ++j) in[j] = a.mix[swa ? 0 : j];
    }
    if (msgs) encode_controls(e, L, 0, 3, in, msgs, in, T);

    const bool hx = T > 1;
    const uint32_t xh = hx ? kargs::kGemmXHalf : 0u;
    if (swa && !msgs) {
        encode_norm(e, {{in[0], a.normed[0], L.attn_norm.addr, hx}}, c.rms_eps, T);
        in[0] = in[1] = in[2] = a.normed[0];
    } else {
        const gpu_ptr nw[3] = {swa ? L.attn_norm.addr : L.q_norm.addr, swa ? L.attn_norm.addr : L.k_norm.addr,
                               swa ? L.attn_norm.addr : L.v_norm.addr};
        encode_norm(e, {{in[0], a.normed[0], nw[0], hx}, {in[1], a.normed[1], nw[1], hx}, {in[2], a.normed[2], nw[2], hx}},
                    c.rms_eps, T);
        for (uint32_t j = 0; j < 3; ++j) in[j] = a.normed[j];
    }

    MatList proj;
    proj.push({&L.wq, in[0], a.q, q_dim, n});
    proj.push({&L.wk, in[1], a.k, kv_dim, n});
    proj.push({&L.wv, in[2], a.v, kv_dim, n});
    proj.push({&L.wrel, in[0], a.r, c.n_head * c.n_rel, n});
    proj.push({&L.wgate, in[0], a.gate, q_dim, n});
    proj.push({&L.wsink, in[0], a.sink, c.n_head, n});
    if (!swa) {
        proj.push({&L.wk_taps, in[1], a.k_taps, c.n_head_kv * c.conv_len, n});
        proj.push({&L.wv_taps, in[2], a.v_taps, c.n_head_kv * c.conv_len, n});
    }
    encode_matmul(e, proj, T, xh);

    const uint32_t lm1 = c.conv_len - 1;
    const float kv_conv_scale = 1.0f / std::sqrt(float((swa ? 1 : 2) * c.conv_len + 1));
    kargs::ConvArgs kvc{};
    kvc.n_desc = 2;
    kvc.n_tok = T;
    kvc.d[0] = {a.k, L.k_conv.addr, slot.conv_state, swa ? 0 : a.k_taps, 0, a.k, kv_dim, c.conv_len, c.head_dim,
                kv_conv_scale};
    kvc.d[1] = {a.v, L.v_conv.addr, slot.conv_state + uint64_t(kv_dim) * lm1 * 4, swa ? 0 : a.v_taps, 0, a.v,
                kv_dim, c.conv_len, c.head_dim, kv_conv_scale};
    e.dispatch_raw(Kernel::ShortConv, &kvc, offsetof(kargs::ConvArgs, d) + kvc.n_desc * sizeof(kargs::ConvDesc),
                   {groups(kv_dim, kEltThreads), 2}, {kEltThreads});

    const bool attn_half = encode_attention(e, slot, L, pos, T);
    encode_matmul(e, MatList{{Mat{&L.wo, a.attn_out, a.o, n, q_dim}}, 1}, T, attn_half ? kargs::kGemmXHalf : 0u);

    const float post_scale = 1.0f / std::sqrt(float(c.conv_len + 1));
    const uint64_t attn_state_off = uint64_t(2 * kv_dim) * lm1 * 4;
    const uint64_t ffn_state_off = uint64_t(2 * kv_dim + n) * lm1 * 4;
    kargs::ConvArgs pc{};
    pc.n_desc = 1;
    pc.n_tok = T;
    pc.d[0] = {a.o, L.attn_post_conv.addr, slot.conv_state + attn_state_off, 0, new_block ? 0 : a.x, a.x, n,
               c.conv_len, n, post_scale};
    e.dispatch_raw(Kernel::ShortConv, &pc, offsetof(kargs::ConvArgs, d) + sizeof(kargs::ConvDesc),
                   {groups(n, kEltThreads), 1}, {kEltThreads});
    if (new_block) blocks.push(block_slot);

    gpu_ptr ffn_in = a.ffn_mix;
    encode_mix(e, blocks, a.x, L.ffn_res_query.addr, 1, &a.ffn_mix, T);
    if (msgs) encode_controls(e, L, 3, 1, &a.ffn_mix, &msgs[3], &ffn_in, T);
    encode_norm(e, {{ffn_in, a.ffn_normed, L.ffn_norm.addr, hx}}, c.rms_eps, T);
    encode_moe(e, L, T, xh);

    kargs::ConvArgs fc{};
    fc.n_desc = 1;
    fc.n_tok = T;
    fc.d[0] = {a.ffn_out, L.ffn_post_conv.addr, slot.conv_state + ffn_state_off, 0, a.x, a.x, n, c.conv_len, n,
               post_scale};
    e.dispatch_raw(Kernel::ShortConv, &fc, offsetof(kargs::ConvArgs, d) + sizeof(kargs::ConvDesc),
                   {groups(n, kEltThreads), 1}, {kEltThreads});
}

bool Inkling2Runner::Impl::encode_attention(GpuEncoder& e, const Inkling2Slot& slot, const Inkling2Layer& L,
                                            uint32_t pos, uint32_t T) {
    const auto& c = cfg;
    const uint32_t q_dim = c.n_head * c.head_dim;
    const uint32_t kv_dim = c.n_head_kv * c.head_dim;
    const bool tq = slot.k_scale != 0;
    const uint32_t kv_mode = tq ? kargs::KVQ_TQ4 : kargs::KVQ_NONE;
    const uint32_t cache_tok = tq ? kv_dim / 2 : kv_dim * sizeof(uint16_t);
    const uint32_t scale_tok = c.n_head_kv * sizeof(uint16_t);
    auto desc = [&](gpu_ptr x, gpu_ptr elem, uint32_t head0, uint32_t hd, uint32_t mode, float param,
                    uint32_t x_tok) {
        kargs::HeadNormDesc d{};
        d.x = x;
        d.elem_scale = elem;
        d.head0 = head0;
        d.head_dim = hd;
        d.mode = mode;
        d.param = param;
        d.post_scale = 1.0f;
        d.pos = pos;
        d.x_tok = x_tok;
        d.ring = slot.ring;
        return d;
    };
    kargs::HeadNormArgs hn{};
    hn.n_desc = 4;
    hn.d[0] = desc(a.q, L.q_clip.addr, 0, c.head_dim, kargs::HN_L2_CLIP, c.qk_clip, q_dim);
    hn.d[1] = desc(a.k, 0, c.n_head, c.head_dim, kargs::HN_L2_CLIP, c.qk_clip, kv_dim);
    hn.d[2] = desc(a.v, 0, c.n_head + c.n_head_kv, c.head_dim, kargs::HN_RMS, c.rms_eps, kv_dim);
    hn.d[3] = desc(a.r, L.rel_clip.addr, c.n_head + 2 * c.n_head_kv, c.n_rel, kargs::HN_L2_CLIP, c.rel_clip,
                   c.n_head * c.n_rel);
    hn.d[1].cache = slot.k_cache;
    hn.d[2].cache = slot.v_cache;
    for (uint32_t i : {1u, 2u}) {
        hn.d[i].cache_tok = cache_tok;
        hn.d[i].scale_tok = scale_tok;
    }
    if (!slot.swa) {
        for (uint32_t i : {0u, 3u}) {
            hn.d[i].tau_alpha = c.log_scale_alpha;
            hn.d[i].tau_floor = float(c.log_scale_floor);
        }
    }
    if (tq) {
        hn.d[0].tq = kargs::KVQ_ROTATE;
        hn.d[1].tq = kv_mode;
        hn.d[1].cache_scale = slot.k_scale;
        hn.d[2].tq = kv_mode;
        hn.d[2].cache_scale = slot.v_scale;
    }
    const uint32_t hn_heads = 2 * c.n_head + 2 * c.n_head_kv;
    if (T > 1) {
        hn.n_tok = T;
        hn.tok_per_tg = kHeadTokPerGroup;
        const uint32_t hn_th = tq ? 64u : 32u;
        e.dispatch_raw(Kernel::HeadNorm, &hn, offsetof(kargs::HeadNormArgs, d) + hn.n_desc * sizeof(kargs::HeadNormDesc),
                       {hn_heads, groups(T, kHeadTokPerGroup)}, {hn_th});
    } else {
        e.dispatch_raw(Kernel::HeadNorm, &hn, offsetof(kargs::HeadNormArgs, d) + hn.n_desc * sizeof(kargs::HeadNormDesc),
                       {hn_heads, 1}, {kHeadThreads});
    }

    const uint32_t window = slot.swa ? c.n_swa : 0;
    const uint32_t span = window ? std::min(pos + T, window) : pos + T;
    const bool flash_ok = !tq || (c.head_dim & (c.head_dim - 1)) == 0;
    void* flash = T > 1 && flash_ok && c.n_rel <= kargs::kAttnPrefillMaxRel ? lib->attn_prefill_pipeline(c.head_dim)
                                                                            : nullptr;
    const uint32_t gqa = c.n_head / c.n_head_kv;
    const bool use_gqa = !flash && gqa > 1 && gqa <= 4 && c.head_dim <= 128;
    const uint32_t attn_heads = use_gqa ? c.n_head_kv : c.n_head;
    const uint32_t n_split = T * attn_heads >= kMinAttnGroups
                                 ? 1
                                 : std::min({kMaxAttnSplits, groups(span, kPositionsPerSplit), kPrefillChunk / T});
    const uint32_t splits = flash ? 1 : n_split;
    const bool direct_out = flash != nullptr;
    const bool out_half = flash != nullptr;
    kargs::AttnArgs at{a.q, slot.k_cache, slot.v_cache, a.partial, L.rel_bias.addr, a.r, c.n_head, c.n_head_kv,
                       c.head_dim, pos, 0, slot.ring, splits, c.n_rel, uint32_t(L.rel_bias.dims[1]),
                       1.0f / std::sqrt(float(c.head_dim)), slot.k_scale, slot.v_scale, kv_mode, window, T,
                       out_half ? 1u : 0u, direct_out ? a.sink : 0, direct_out ? a.gate : 0,
                       direct_out ? a.attn_out : 0};
    if (flash) {
        e.dispatch_pipeline(flash, &at, sizeof(at), {groups(T, kargs::kAttnPrefillBQ), c.n_head},
                            {kargs::kAttnPrefillThreads}, true, KernelLibrary::attn_prefill_tg_bytes(c.head_dim));
    } else if (use_gqa) {
        e.dispatch(Kernel::AttnDecodeGqa, at, {c.n_head_kv, n_split, T}, {kargs::kAttnThreads});
    } else {
        e.dispatch(Kernel::AttnDecode, at, {c.n_head, n_split, T}, {kargs::kAttnThreads});
    }
    if (!direct_out) {
        kargs::AttnReduceArgs ar{a.partial, a.sink, a.gate, a.attn_out, c.head_dim, splits, kv_mode, 0};
        e.dispatch(Kernel::AttnReduce, ar, {c.n_head * T}, {c.head_dim});
    }
    return out_half;
}

void Inkling2Runner::Impl::encode_moe(GpuEncoder& e, const Inkling2Layer& L, uint32_t T, uint32_t xh) {
    const auto& c = cfg;
    const uint32_t n = c.n_embd, ff = c.n_ff_exp, k = c.n_expert_used, slots_t = T * k;
    encode_matmul(e, MatList{{Mat{&L.gate_inp, a.ffn_normed, a.router_logits, c.n_expert, n}}, 1}, T, xh);
    kargs::RouterArgs ra{a.router_logits, L.exp_bias.addr, a.expert_ids, a.expert_weights, c.n_expert, k,
                         kargs::GATE_SIGMOID, 1, c.expert_weights_scale, 1e-20f};
    e.dispatch(Kernel::Router, ra, {T}, {groups(c.n_expert, 32) * 32});

    const uint64_t gu_stride = L.gate_up.bytes / c.n_expert;
    const uint64_t dn_stride = L.down.bytes / c.n_expert;
    if (T == 1) {
        kargs::GemvDesc gu{};
        gu.w = L.gate_up.addr;
        gu.x = a.ffn_normed;
        gu.y = a.gate_up;
        gu.ids = a.expert_ids;
        gu.mat_scale = L.gate_up_scale.addr;
        gu.mat_stride = gu_stride;
        gu.rows = 2 * ff;
        gu.cols = n;
        gu.type = L.gate_up.type;
        gu.n_mats = k;
        gu.x_stride = 0;
        gu.y_stride = 2 * ff;
        e.gemv({gu});

        kargs::GluArgs glu{a.gate_up, a.gate_up + ff * 4, a.act, ff, 2 * ff, kargs::GLU_SITU, c.situ_beta,
                           c.situ_linear_beta, 0, 0};
        const uint32_t glu_items = (ff & 3u) == 0u ? (ff >> 2) : ff;
        e.dispatch(Kernel::Glu, glu, {groups(glu_items, kEltThreads), slots_t}, {kEltThreads});

        kargs::GemvDesc dn{};
        dn.w = L.down.addr;
        dn.x = a.act;
        dn.y = a.expert_out;
        dn.ids = a.expert_ids;
        dn.mat_scale = L.down_scale.addr;
        dn.mat_stride = dn_stride;
        dn.rows = n;
        dn.cols = ff;
        dn.type = L.down.type;
        dn.n_mats = k;
        dn.x_stride = ff;
        dn.y_stride = n;
        e.gemv({dn});
    } else {
        const uint32_t moe_bn = (slots_t / c.n_expert <= 40u) ? kargs::kGemmBN32 : kargs::kGemmBN;
        const size_t ind0 = size_t(a.moe_indirect - pool.gpuAddress);
        const size_t ind1 = ind0 + 3 * sizeof(uint32_t);
        e.dispatch(Kernel::MoeGroup,
                   kargs::MoeGroupArgs{a.expert_ids, a.expert_off, a.row_map, slots_t, c.n_expert, a.moe_tiles,
                                       a.moe_indirect, moe_bn, groups(2 * ff, kargs::kGemmBM),
                                       groups(n, kargs::kGemmBM), 0},
                   {1}, {kMoeGroupThreads});
        e.gemm_indirect({grouped(L.gate_up, L.gate_up_scale, a.ffn_normed, a.gate_up, 2 * ff, n, T, k, false, xh)},
                        (__bridge void*)pool, ind0, moe_bn);
        kargs::GluArgs glu{a.gate_up, a.gate_up + ff * 4, a.act, ff, 2 * ff, kargs::GLU_SITU, c.situ_beta,
                           c.situ_linear_beta, xh ? 1u : 0u, 0};
        const uint32_t glu_items = (ff & 3u) == 0u ? (ff >> 2) : ff;
        e.dispatch(Kernel::Glu, glu, {groups(glu_items, kEltThreads), slots_t}, {kEltThreads});
        e.gemm_indirect({grouped(L.down, L.down_scale, a.act, a.expert_out, n, ff, T, 0, true, xh)},
                        (__bridge void*)pool, ind1, moe_bn);
    }
    kargs::WeightedSumArgs ws{a.expert_out, a.expert_weights, a.ffn_out, n, k, 0, 0.0f, 0};
    const uint32_t ws_items = (n & 3u) == 0u ? (n >> 2) : n;
    e.dispatch(Kernel::WeightedSum, ws, {groups(ws_items, kEltThreads), T}, {kEltThreads});
}

kargs::GemmDesc Inkling2Runner::Impl::grouped(const TensorRef& wt, const TensorRef& scale, gpu_ptr x, gpu_ptr y,
                                              uint32_t rows, uint32_t cols, uint32_t T, uint32_t x_div,
                                              bool y_map, uint32_t flags) const {
    kargs::GemmDesc d{};
    d.w = wt.addr;
    d.x = x;
    d.y = y;
    d.row_map = a.row_map;
    d.expert_off = a.expert_off;
    d.mat_scale = scale.addr;
    d.mat_stride = wt.bytes / cfg.n_expert;
    d.rows = rows;
    d.cols = cols;
    d.n_tok = T;
    d.x_stride = cols;
    d.y_stride = rows;
    d.type = wt.type;
    d.x_div = x_div;
    d.y_map = y_map;
    d.n_mats = cfg.n_expert;
    d.flags = flags;
    d.moe_tiles = a.moe_tiles;
    return d;
}

void Inkling2Runner::Impl::encode_forward(GpuEncoder& e, uint32_t pos, uint32_t T, bool allow_flush) {
    const auto& c = cfg;
    const uint32_t n = c.n_embd;
    e.dispatch(Kernel::GetRow, kargs::GetRowArgs{w.tok_embd.addr, a.token, a.x, w.tok_embd.type, n, 0.0f},
               {groups(n / 16, 64), T}, {64});
    encode_norm(e, {{a.x, a.x, w.tok_norm.addr, 0}}, c.rms_eps, T);

    PtrList blocks;
    uint32_t encoded = 0;
    auto layer = [&](uint32_t slot, uint32_t ip, const gpu_ptr* msgs) {
        encode_layer(e, slot, ip, pos, T, blocks, msgs);
        ++encoded;
        if (allow_flush && ((T > 1 && encoded % kLayersPerSubmit == 0) ||
                            (T == 1 && (encoded == 1 || encoded % kLayersPerSubmit == 0)))) {
            e.flush();
        }
    };
    for (uint32_t ip = 0; ip < c.loop_start; ++ip) layer(ip, ip, nullptr);

    const uint32_t nt = n * T;
    encode_copy(e, a.x, a.prelude, nt);
    const PtrList prelude_blocks = blocks;
    const uint32_t loop_len = c.loop_end - c.loop_start;
    PtrList bank;
    for (uint32_t pass = 0; pass < c.loop_count; ++pass) {
        if (pass > 0) {
            bank.n = 0;
            for (uint32_t i = prelude_blocks.n + 1; i < blocks.n; ++i) {
                const gpu_ptr dst = a.bank[bank.n];
                encode_copy(e, blocks.v[i], dst, nt);
                bank.push(dst);
            }
            encode_copy(e, a.x, a.bank_out, nt);
            encode_copy(e, a.prelude, a.x, nt);
            blocks = prelude_blocks;
        }
        for (uint32_t ip = c.loop_start; ip < c.loop_end; ++ip) {
            const uint32_t slot = pass == 0 ? ip : c.n_layer + (pass - 1) * loop_len + (ip - c.loop_start);
            if (pass == 0) {
                layer(slot, ip, nullptr);
                continue;
            }
            encode_mix(e, bank, a.bank_out, w.layers[ip].msg_query.addr, kLoopControllers, a.msg, T);
            layer(slot, ip, a.msg);
        }
    }
    for (uint32_t ip = c.loop_end; ip < c.n_layer; ++ip) layer(ip, ip, nullptr);

    PtrList last = blocks;
    for (uint32_t i = 0; i < last.n; ++i) last.v[i] = at_tok(last.v[i], T - 1, n);
    encode_mix(e, last, at_tok(a.x, T - 1, n), w.output_res_query.addr, 1, &a.ffn_mix);
}

void Inkling2Runner::Impl::encode_output_head(GpuEncoder& e) {
    const auto& c = cfg;
    const uint32_t n = c.n_embd;
    encode_norm(e, {{a.ffn_mix, a.ffn_normed, w.output_norm.addr, 0}}, c.rms_eps);
    encode_matmul(e, MatList{{Mat{&w.output, a.ffn_normed, a.logits, c.n_vocab_padded, n}}, 1}, 1);
    e.dispatch(Kernel::Argmax, kargs::ArgmaxArgs{a.logits, a.argmax, c.n_vocab}, {1}, {1024}, false);
}

Result<uint32_t> Inkling2Runner::Impl::finish(GpuEncoder& e, uint32_t last, std::vector<float>* logits,
                                              std::chrono::steady_clock::time_point wall0) {
    const auto& c = cfg;
    encode_output_head(e);

    auto gpu_ms = e.commit_and_wait(last == 0);
    if (!gpu_ms) return gpu_ms.error();
    timing.gpu_ms += gpu_ms.value();
    timing.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0).count();

    if (logits) {
        const float* lp = reinterpret_cast<const float*>(pool_host(a.logits));
        logits->resize(c.n_vocab);
        const float cap = c.logit_softcap;
        for (uint32_t i = 0; i < c.n_vocab; ++i) (*logits)[i] = cap > 0 ? cap * std::tanh(lp[i] / cap) : lp[i];
    }
    return uint32_t(*reinterpret_cast<const int32_t*>(pool_host(a.argmax)));
}

Result<uint32_t> Inkling2Runner::Impl::step_token(uint32_t token, uint32_t pos, std::vector<float>* logits) {
    const auto& c = cfg;
    if (pos >= opts.max_ctx) return err("position exceeds max_ctx");
    if (token >= c.n_vocab) return err("token id out of range");
    const auto wall0 = std::chrono::steady_clock::now();
    timing.gpu_ms = 0;
    int32_t* ids = reinterpret_cast<int32_t*>(pool_host(a.token));
    @autoreleasepool {
        std::unique_ptr<GpuEncoder> cur;
        if (pre_encoded && pre_pos == pos) {
            ids[0] = int32_t(token);
            cur = std::move(pre_encoded);
            cur->commit();
        } else {
            pre_encoded.reset();
            ids[0] = int32_t(token);
            cur = std::make_unique<GpuEncoder>(*lib);
            encode_forward(*cur, pos, 1, true);
            encode_output_head(*cur);
            cur->commit();
        }
        // Hide CPU Metal encoding latency of step pos+1 behind GPU execution of step pos.
        if (pos + 1 < opts.max_ctx) {
            pre_pos = pos + 1;
            pre_encoded = std::make_unique<GpuEncoder>(*lib);
            encode_forward(*pre_encoded, pre_pos, 1, false);
            encode_output_head(*pre_encoded);
        }
        auto gpu_ms = cur->wait(true);
        if (!gpu_ms) {
            pre_encoded.reset();
            return gpu_ms.error();
        }
        timing.gpu_ms = gpu_ms.value();
        timing.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0).count();
        if (logits) {
            const float* lp = reinterpret_cast<const float*>(pool_host(a.logits));
            logits->resize(c.n_vocab);
            const float cap = c.logit_softcap;
            for (uint32_t i = 0; i < c.n_vocab; ++i) (*logits)[i] = cap > 0 ? cap * std::tanh(lp[i] / cap) : lp[i];
        }
        return uint32_t(*reinterpret_cast<const int32_t*>(pool_host(a.argmax)));
    }
}

Result<uint32_t> Inkling2Runner::Impl::prefill_tokens(const uint32_t* tokens, size_t count, uint32_t pos,
                                                      std::vector<float>* logits) {
    const auto& c = cfg;
    if (count == 0) return err("empty prompt");
    if (uint64_t(pos) + count > opts.max_ctx) return err("position exceeds max_ctx");
    for (size_t i = 0; i < count; ++i) {
        if (tokens[i] >= c.n_vocab) return err("token id out of range");
    }
    pre_encoded.reset();
    const auto wall0 = std::chrono::steady_clock::now();
    timing.gpu_ms = 0;
    int32_t* ids = reinterpret_cast<int32_t*>(pool_host(a.token));
    @autoreleasepool {
        for (size_t off = 0; off < count; off += kPrefillChunk) {
            const uint32_t T = uint32_t(std::min<size_t>(kPrefillChunk, count - off));
            for (uint32_t i = 0; i < T; ++i) ids[i] = int32_t(tokens[off + i]);
            GpuEncoder e(*lib);
            encode_forward(e, pos, T, true);
            pos += T;
            if (off + T == count) return finish(e, T - 1, logits, wall0);
            auto gpu_ms = e.commit_and_wait();
            if (!gpu_ms) return gpu_ms.error();
            timing.gpu_ms += gpu_ms.value();
        }
    }
    return err("unreachable");
}

Result<void> Inkling2Runner::Impl::prefill_tokens_only(const uint32_t* tokens, size_t count, uint32_t pos) {
    const auto& c = cfg;
    if (count == 0) return ok();
    if (uint64_t(pos) + count > opts.max_ctx) return err("position exceeds max_ctx");
    for (size_t i = 0; i < count; ++i) {
        if (tokens[i] >= c.n_vocab) return err("token id out of range");
    }
    pre_encoded.reset();
    const auto wall0 = std::chrono::steady_clock::now();
    timing.gpu_ms = 0;
    int32_t* ids = reinterpret_cast<int32_t*>(pool_host(a.token));
    @autoreleasepool {
        for (size_t off = 0; off < count; off += kPrefillChunk) {
            const uint32_t T = uint32_t(std::min<size_t>(kPrefillChunk, count - off));
            for (uint32_t i = 0; i < T; ++i) ids[i] = int32_t(tokens[off + i]);
            GpuEncoder e(*lib);
            encode_forward(e, pos, T, true);
            pos += T;
            auto gpu_ms = e.commit_and_wait();
            if (!gpu_ms) return gpu_ms.error();
            timing.gpu_ms += gpu_ms.value();
        }
    }
    timing.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0).count();
    return ok();
}

Result<uint32_t> Inkling2Runner::step(uint32_t token, uint32_t pos, std::vector<float>* logits) {
    return impl_->step_token(token, pos, logits);
}

Result<uint32_t> Inkling2Runner::prefill(const std::vector<uint32_t>& tokens, uint32_t pos,
                                         std::vector<float>* logits) {
    return impl_->prefill_tokens(tokens.data(), tokens.size(), pos, logits);
}

Result<void> Inkling2Runner::prefill_only(const std::vector<uint32_t>& tokens, uint32_t pos) {
    return impl_->prefill_tokens_only(tokens.data(), tokens.size(), pos);
}

Inkling2Runner::Inkling2Runner() : impl_(std::make_unique<Impl>()) {}
Inkling2Runner::~Inkling2Runner() = default;

const Inkling2Config& Inkling2Runner::config() const { return impl_->cfg; }
const Inkling2Options& Inkling2Runner::options() const { return impl_->opts; }
const Inkling2StepTiming& Inkling2Runner::last_timing() const { return impl_->timing; }
PoolStats Inkling2Runner::pool_stats() const { return impl_->allocator->stats(); }
const float* Inkling2Runner::raw_logits() const {
    return reinterpret_cast<const float*>(impl_->pool_host(impl_->a.logits));
}
const float* Inkling2Runner::final_hidden() const {
    return reinterpret_cast<const float*>(impl_->pool_host(impl_->a.ffn_mix));
}

void Inkling2Runner::reset() {
    impl_->pre_encoded.reset();
    std::memset(impl_->kv.contents, 0, impl_->kv.length);
}

Inkling2StateSnapshot Inkling2Runner::snapshot_ephemeral_state(const std::vector<uint32_t>& tokens) const {
    const auto& m = *impl_;
    const auto& c = m.cfg;
    const uint64_t kv_dim = uint64_t(c.n_head_kv) * c.head_dim;
    const uint64_t conv_bytes = (2ull * kv_dim + 2ull * c.n_embd) * (c.conv_len - 1) * sizeof(float);
    const bool tq = m.opts.kv_cache == KvCacheType::TQ4;
    const auto cache_bytes = [&](uint64_t cap) {
        const uint64_t data = tq ? cap * kv_dim / 2 : cap * kv_dim * sizeof(uint16_t);
        return data + (tq ? cap * c.n_head_kv * sizeof(uint16_t) : 0);
    };

    size_t total = 0;
    for (const auto& s : m.slots) {
        total += (s.ring ? 2 * cache_bytes(s.ring) : 0) + conv_bytes;
    }

    Inkling2StateSnapshot snap;
    snap.tokens = tokens;
    snap.ephemeral_kv.resize(total);
    const auto* base = static_cast<const uint8_t*>(m.kv.contents);
    const uint64_t gpu_base = m.kv.gpuAddress;
    size_t dst_off = 0;
    for (const auto& s : m.slots) {
        if (s.ring) {
            const size_t len = size_t(2 * cache_bytes(s.ring) + conv_bytes);
            std::memcpy(snap.ephemeral_kv.data() + dst_off, base + (s.k_cache - gpu_base), len);
            dst_off += len;
        } else {
            const size_t len = size_t(conv_bytes);
            std::memcpy(snap.ephemeral_kv.data() + dst_off, base + (s.conv_state - gpu_base), len);
            dst_off += len;
        }
    }
    return snap;
}

bool Inkling2Runner::restore_ephemeral_state(const Inkling2StateSnapshot& snap) {
    auto& m = *impl_;
    m.pre_encoded.reset();
    const auto& c = m.cfg;
    const uint64_t kv_dim = uint64_t(c.n_head_kv) * c.head_dim;
    const uint64_t conv_bytes = (2ull * kv_dim + 2ull * c.n_embd) * (c.conv_len - 1) * sizeof(float);
    const bool tq = m.opts.kv_cache == KvCacheType::TQ4;
    const auto cache_bytes = [&](uint64_t cap) {
        const uint64_t data = tq ? cap * kv_dim / 2 : cap * kv_dim * sizeof(uint16_t);
        return data + (tq ? cap * c.n_head_kv * sizeof(uint16_t) : 0);
    };

    size_t expected = 0;
    for (const auto& s : m.slots) {
        expected += (s.ring ? 2 * cache_bytes(s.ring) : 0) + conv_bytes;
    }
    if (snap.ephemeral_kv.size() != expected) return false;

    auto* base = static_cast<uint8_t*>(m.kv.contents);
    const uint64_t gpu_base = m.kv.gpuAddress;
    size_t src_off = 0;
    for (const auto& s : m.slots) {
        if (s.ring) {
            const size_t len = size_t(2 * cache_bytes(s.ring) + conv_bytes);
            std::memcpy(base + (s.k_cache - gpu_base), snap.ephemeral_kv.data() + src_off, len);
            src_off += len;
        } else {
            const size_t len = size_t(conv_bytes);
            std::memcpy(base + (s.conv_state - gpu_base), snap.ephemeral_kv.data() + src_off, len);
            src_off += len;
        }
    }
    return true;
}

Inkling2FullSnapshot Inkling2Runner::snapshot_full_state(const std::vector<uint32_t>& tokens) const {
    const auto& m = *impl_;
    const auto& c = m.cfg;
    const uint32_t prefix_len = uint32_t(tokens.size());
    const uint64_t kv_dim = uint64_t(c.n_head_kv) * c.head_dim;
    const uint64_t conv_bytes = (2ull * kv_dim + 2ull * c.n_embd) * (c.conv_len - 1) * sizeof(float);
    const bool tq = m.opts.kv_cache == KvCacheType::TQ4;
    const auto data_bytes = [&](uint64_t n_pos) { return tq ? n_pos * kv_dim / 2 : n_pos * kv_dim * sizeof(uint16_t); };
    const auto scale_bytes = [&](uint64_t n_pos) { return tq ? n_pos * c.n_head_kv * sizeof(uint16_t) : 0ull; };

    Inkling2FullSnapshot snap;
    if (prefix_len == 0 || prefix_len > m.opts.max_ctx) return snap;
    snap.tokens = tokens;
    snap.prefix_len = prefix_len;
    snap.kv_cache_type = tq ? 1u : 0u;
    snap.n_slots = uint32_t(m.slots.size());

    size_t total = 0;
    for (const auto& s : m.slots) {
        const uint64_t cnt = s.ring ? std::min<uint64_t>(prefix_len, s.ring) : prefix_len;
        total += size_t(2 * (data_bytes(cnt) + scale_bytes(cnt)) + conv_bytes);
    }
    snap.data.resize(total);

    const auto* base = static_cast<const uint8_t*>(m.kv.contents);
    const uint64_t gpu_base = m.kv.gpuAddress;
    size_t off = 0;
    for (const auto& s : m.slots) {
        const uint64_t cnt = s.ring ? std::min<uint64_t>(prefix_len, s.ring) : prefix_len;
        const size_t db = size_t(data_bytes(cnt));
        const size_t sb = size_t(scale_bytes(cnt));
        const size_t cb = size_t(conv_bytes);
        std::memcpy(snap.data.data() + off, base + (s.k_cache - gpu_base), db); off += db;
        if (sb) { std::memcpy(snap.data.data() + off, base + (s.k_scale - gpu_base), sb); off += sb; }
        std::memcpy(snap.data.data() + off, base + (s.v_cache - gpu_base), db); off += db;
        if (sb) { std::memcpy(snap.data.data() + off, base + (s.v_scale - gpu_base), sb); off += sb; }
        std::memcpy(snap.data.data() + off, base + (s.conv_state - gpu_base), cb); off += cb;
    }
    return snap;
}

bool Inkling2Runner::restore_full_state(const Inkling2FullSnapshot& snap) {
    auto& m = *impl_;
    m.pre_encoded.reset();
    const auto& c = m.cfg;
    const bool tq = m.opts.kv_cache == KvCacheType::TQ4;
    if (snap.prefix_len == 0 || snap.prefix_len != snap.tokens.size() || snap.prefix_len > m.opts.max_ctx) return false;
    if (snap.kv_cache_type != (tq ? 1u : 0u) || snap.n_slots != m.slots.size()) return false;

    const uint64_t kv_dim = uint64_t(c.n_head_kv) * c.head_dim;
    const uint64_t conv_bytes = (2ull * kv_dim + 2ull * c.n_embd) * (c.conv_len - 1) * sizeof(float);
    const auto data_bytes = [&](uint64_t n_pos) { return tq ? n_pos * kv_dim / 2 : n_pos * kv_dim * sizeof(uint16_t); };
    const auto scale_bytes = [&](uint64_t n_pos) { return tq ? n_pos * c.n_head_kv * sizeof(uint16_t) : 0ull; };

    size_t expected = 0;
    for (const auto& s : m.slots) {
        const uint64_t cnt = s.ring ? std::min<uint64_t>(snap.prefix_len, s.ring) : snap.prefix_len;
        expected += size_t(2 * (data_bytes(cnt) + scale_bytes(cnt)) + conv_bytes);
    }
    if (snap.data.size() != expected) return false;

    auto* base = static_cast<uint8_t*>(m.kv.contents);
    const uint64_t gpu_base = m.kv.gpuAddress;
    size_t off = 0;
    for (const auto& s : m.slots) {
        const uint64_t cnt = s.ring ? std::min<uint64_t>(snap.prefix_len, s.ring) : snap.prefix_len;
        const size_t db = size_t(data_bytes(cnt));
        const size_t sb = size_t(scale_bytes(cnt));
        const size_t cb = size_t(conv_bytes);
        std::memcpy(base + (s.k_cache - gpu_base), snap.data.data() + off, db); off += db;
        if (sb) { std::memcpy(base + (s.k_scale - gpu_base), snap.data.data() + off, sb); off += sb; }
        std::memcpy(base + (s.v_cache - gpu_base), snap.data.data() + off, db); off += db;
        if (sb) { std::memcpy(base + (s.v_scale - gpu_base), snap.data.data() + off, sb); off += sb; }
        std::memcpy(base + (s.conv_state - gpu_base), snap.data.data() + off, cb); off += cb;
    }
    return true;
}

bool Inkling2Runner::restore_full_prefix(const Inkling2FullSnapshot& full, const Inkling2StateSnapshot& ephemeral) {
    auto& m = *impl_;
    m.pre_encoded.reset();
    const auto& c = m.cfg;
    const bool tq = m.opts.kv_cache == KvCacheType::TQ4;
    const uint32_t target_len = uint32_t(ephemeral.tokens.size());
    if (target_len == 0 || target_len > full.prefix_len || full.prefix_len != full.tokens.size() ||
        full.prefix_len > m.opts.max_ctx) {
        return false;
    }
    if (full.kv_cache_type != (tq ? 1u : 0u) || full.n_slots != m.slots.size()) return false;

    const uint64_t kv_dim = uint64_t(c.n_head_kv) * c.head_dim;
    const uint64_t conv_bytes = (2ull * kv_dim + 2ull * c.n_embd) * (c.conv_len - 1) * sizeof(float);
    const auto data_bytes = [&](uint64_t n_pos) { return tq ? n_pos * kv_dim / 2 : n_pos * kv_dim * sizeof(uint16_t); };
    const auto scale_bytes = [&](uint64_t n_pos) { return tq ? n_pos * c.n_head_kv * sizeof(uint16_t) : 0ull; };
    const auto cache_bytes = [&](uint64_t cap) { return data_bytes(cap) + scale_bytes(cap); };

    size_t expected_full = 0;
    size_t expected_ephem = 0;
    for (const auto& s : m.slots) {
        const uint64_t cnt = s.ring ? std::min<uint64_t>(full.prefix_len, s.ring) : full.prefix_len;
        expected_full += size_t(2 * (data_bytes(cnt) + scale_bytes(cnt)) + conv_bytes);
        expected_ephem += size_t((s.ring ? 2 * cache_bytes(s.ring) : 0) + conv_bytes);
    }
    if (full.data.size() != expected_full || ephemeral.ephemeral_kv.size() != expected_ephem) return false;

    auto* base = static_cast<uint8_t*>(m.kv.contents);
    const uint64_t gpu_base = m.kv.gpuAddress;
    size_t full_off = 0;
    size_t ephem_off = 0;
    for (const auto& s : m.slots) {
        const uint64_t full_cnt = s.ring ? std::min<uint64_t>(full.prefix_len, s.ring) : full.prefix_len;
        const size_t full_db = size_t(data_bytes(full_cnt));
        const size_t full_sb = size_t(scale_bytes(full_cnt));
        const size_t cb = size_t(conv_bytes);
        if (s.ring) {
            full_off += 2 * (full_db + full_sb) + cb;
            const size_t len = size_t(2 * cache_bytes(s.ring) + conv_bytes);
            std::memcpy(base + (s.k_cache - gpu_base), ephemeral.ephemeral_kv.data() + ephem_off, len);
            ephem_off += len;
        } else {
            const size_t tgt_db = size_t(data_bytes(target_len));
            const size_t tgt_sb = size_t(scale_bytes(target_len));
            std::memcpy(base + (s.k_cache - gpu_base), full.data.data() + full_off, tgt_db);
            full_off += full_db;
            if (full_sb) {
                std::memcpy(base + (s.k_scale - gpu_base), full.data.data() + full_off, tgt_sb);
                full_off += full_sb;
            }
            std::memcpy(base + (s.v_cache - gpu_base), full.data.data() + full_off, tgt_db);
            full_off += full_db;
            if (full_sb) {
                std::memcpy(base + (s.v_scale - gpu_base), full.data.data() + full_off, tgt_sb);
                full_off += full_sb;
            }
            full_off += cb;
            std::memcpy(base + (s.conv_state - gpu_base), ephemeral.ephemeral_kv.data() + ephem_off, cb);
            ephem_off += cb;
        }
    }
    return true;
}

Result<std::unique_ptr<Inkling2Runner>> Inkling2Runner::create(const std::string& path, const Inkling2Options& opts) {
    @autoreleasepool {
    if (opts.max_ctx == 0) return err("max_ctx must be positive");
    auto r = std::unique_ptr<Inkling2Runner>(new Inkling2Runner());
    auto& m = *r->impl_;
    m.opts = opts;
    auto f = GgufFile::open(path, false);
    if (!f) return f.error();
    m.file = std::move(f.value());
    auto cfg = Inkling2Config::from_gguf(*m.file);
    if (!cfg) return cfg.error();
    m.cfg = cfg.value();
    const uint32_t hd = m.cfg.head_dim;
    if (opts.kv_cache == KvCacheType::TQ4 && (hd & (hd - 1)) != 0) return err("tq4 KV cache requires power-of-2 head_dim");

    m.device = MTLCreateSystemDefaultDevice();
    if (!m.device) return err("no Metal device");
    m.queue = [m.device newCommandQueue];
    auto lib = KernelLibrary::create((__bridge void*)m.device, (__bridge void*)m.queue);
    if (!lib) return lib.error();
    m.lib = std::move(lib.value());

    if (auto s = m.map_weights(); !s) return s.error();
    if (auto s = m.bind_all(); !s) return s.error();
    m.file->release_metadata();
    if (auto s = m.allocate_runtime(); !s) return s.error();
    if (auto s = m.make_resident(); !s) return s.error();
    return r;
    }
}

}  // namespace sillycon
