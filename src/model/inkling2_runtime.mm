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
#include <cmath>
#include <cstring>

namespace sillycon {

namespace {

constexpr size_t kPoolAlign = 256;
constexpr uint32_t kMaxAttnSplits = 32;
constexpr uint32_t kReduceThreads = 1024;
constexpr uint32_t kNormThreads = 256;

}  // namespace

Result<void> Inkling2Runner::Impl::allocate_runtime() {
    const auto& c = cfg;
    const uint32_t n = c.n_embd;
    const uint32_t q_dim = c.n_head * c.head_dim;
    const uint32_t kv_dim = c.n_head_kv * c.head_dim;
    const uint32_t n_blocks = c.n_layer / c.block_size + 1;
    const uint32_t n_bank = (c.loop_end - c.loop_start) / c.block_size;

    const size_t T = kPrefillChunk;
    const size_t slots_t = T * c.n_expert_used;
    std::vector<std::pair<gpu_ptr*, size_t>> requests;
    auto req = [&](gpu_ptr* dst, size_t floats) { requests.push_back({dst, floats * sizeof(float)}); };
    auto act = [&](gpu_ptr* dst, size_t per_tok) { req(dst, per_tok * T); };
    act(&a.x, n);
    act(&a.prelude, n);
    act(&a.bank_out, n);
    req(&a.token, T);
    req(&a.argmax, 1);
    a.blocks.assign(n_blocks, 0);
    a.bank.assign(n_bank, 0);
    for (auto& b : a.blocks) act(&b, n);
    for (auto& b : a.bank) act(&b, n);
    for (uint32_t i = 0; i < 4; ++i) {
        act(&a.mix[i], n);
        act(&a.ctrl_out[i], n);
        act(&a.msg[i], n);
        act(&a.ctrl_norm[i], 2 * n);
        act(&a.ctrl_down[i], c.gate_rank);
        act(&a.ctrl_gain[i], n);
        act(&a.ctrl_forget[i], n);
    }
    for (auto& p : a.normed) act(&p, n);
    act(&a.q, q_dim);
    act(&a.k, kv_dim);
    act(&a.v, kv_dim);
    act(&a.r, c.n_head * c.n_rel);
    act(&a.gate, q_dim);
    act(&a.sink, c.n_head);
    act(&a.k_taps, c.n_head_kv * c.conv_len);
    act(&a.v_taps, c.n_head_kv * c.conv_len);
    act(&a.attn_out, q_dim);
    req(&a.partial, size_t(c.n_head) * std::max<size_t>(kMaxAttnSplits, T) * (c.head_dim + 4));
    act(&a.o, n);
    act(&a.ffn_mix, n);
    act(&a.ffn_normed, n);
    act(&a.router_logits, c.n_expert);
    req(&a.expert_ids, slots_t);
    req(&a.expert_weights, slots_t);
    req(&a.row_map, slots_t);
    req(&a.expert_off, c.n_expert + 1);
    req(&a.moe_tiles, slots_t / kargs::kGemmBN32 + c.n_expert + 1);
    req(&a.moe_indirect, 6);
    req(&a.gate_up, slots_t * 2 * c.n_ff_exp);
    req(&a.act, slots_t * c.n_ff_exp);
    req(&a.expert_out, slots_t * n);
    act(&a.ffn_out, n);
    req(&a.logits, c.n_vocab_padded);

    size_t capacity = 0;
    for (const auto& r : requests) capacity += (r.second + kPoolAlign - 1) / kPoolAlign * kPoolAlign;
    pool = [device newBufferWithLength:capacity
                               options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!pool) return err("failed to reserve activation pool");

    allocator = std::make_unique<PoolAllocator>(capacity, kPoolAlign, opts.fit_policy);
    for (const auto& r : requests) {
        auto off = allocator->alloc(r.second);
        if (!off) return off.error();
        *r.first = pool_addr(off.value());
    }

    const uint32_t n_slots = c.n_slots();
    const uint64_t conv_channels = 2ull * kv_dim + 2ull * n;
    const uint64_t conv_bytes = conv_channels * (c.conv_len - 1) * sizeof(float);
    const bool tq = opts.kv_cache == KvCacheType::TQ4;
    const auto data_bytes = [&](uint64_t cap) { return tq ? cap * kv_dim / 2 : cap * kv_dim * sizeof(uint16_t); };
    const auto cache_bytes = [&](uint64_t cap) {
        return data_bytes(cap) + (tq ? cap * c.n_head_kv * sizeof(uint16_t) : 0);
    };
    slots.resize(n_slots);
    uint64_t kv_bytes = 0;
    for (uint32_t s = 0; s < n_slots; ++s) {
        const uint32_t p = s < c.n_layer ? s : c.loop_start + (s - c.n_layer) % (c.loop_end - c.loop_start);
        slots[s].phys = p;
        slots[s].swa = c.is_swa[p];
        const uint64_t cap = slots[s].swa ? std::min<uint64_t>(uint64_t(c.n_swa) + T, opts.max_ctx) : opts.max_ctx;
        slots[s].ring = cap < opts.max_ctx ? uint32_t(cap) : 0;
        kv_bytes += 2 * cache_bytes(cap) + conv_bytes;
    }
    kv = [device newBufferWithLength:kv_bytes
                             options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!kv) return err("failed to reserve KV cache");
    uint64_t off = 0;
    for (auto& s : slots) {
        const uint64_t cap = s.ring ? s.ring : opts.max_ctx;
        s.k_cache = kv.gpuAddress + off;
        s.k_scale = tq ? s.k_cache + data_bytes(cap) : 0;
        off += cache_bytes(cap);
        s.v_cache = kv.gpuAddress + off;
        s.v_scale = tq ? s.v_cache + data_bytes(cap) : 0;
        off += cache_bytes(cap);
        s.conv_state = kv.gpuAddress + off;
        off += conv_bytes;
    }
    return ok();
}

Result<void> Inkling2Runner::Impl::make_resident() {
    auto buffers = weight_buffers;
    buffers.push_back(pool);
    buffers.push_back(kv);
    auto r = make_residency(device, queue, buffers);
    if (!r) return r.error();
    residency = r.value();
    return ok();
}

void Inkling2Runner::Impl::encode_norm(GpuEncoder& e, std::initializer_list<kargs::NormDesc> descs, float eps,
                                      uint32_t n_tok) {
    kargs::NormArgs n{};
    n.n = cfg.n_embd;
    n.eps = eps;
    for (const auto& d : descs) n.d[n.n_desc++] = d;
    const size_t len = offsetof(kargs::NormArgs, d) + n.n_desc * sizeof(kargs::NormDesc);
    e.dispatch_raw(Kernel::RmsNorm, &n, len, {n.n_desc, n_tok}, {kNormThreads});
}

void Inkling2Runner::Impl::encode_copy(GpuEncoder& e, gpu_ptr src, gpu_ptr dst, uint32_t n) {
    const uint32_t items = (n & 3u) == 0u ? (n >> 2) : n;
    e.dispatch(Kernel::Copy, kargs::CopyArgs{src, dst, n}, {(items + 255) / 256}, {256});
}

void Inkling2Runner::Impl::encode_mix(GpuEncoder& e, const PtrList& pre, gpu_ptr raw, gpu_ptr query,
                                      uint32_t nq, const gpu_ptr* outs, uint32_t n_tok) {
    kargs::MixArgs m{};
    for (uint32_t i = 0; i < pre.n; ++i) m.pre[i] = pre.v[i];
    m.n_pre = pre.n;
    m.raw = raw;
    m.query = query;
    for (uint32_t i = 0; i < nq; ++i) m.out[i] = outs[i];
    m.n = cfg.n_embd;
    m.eps = 1e-6f;
    m.score_scale = 1.0f / std::sqrt(float(cfg.n_embd));
    e.dispatch(Kernel::StateMix, m, {nq, n_tok}, {kReduceThreads});
}

void Inkling2Runner::Impl::encode_controls(GpuEncoder& e, const Inkling2Layer& L, uint32_t first, uint32_t count,
                                           const gpu_ptr* cur, const gpu_ptr* msg, gpu_ptr* out, uint32_t n_tok) {
    const uint32_t n = cfg.n_embd;
    kargs::NormArgs norm{};
    norm.n = n;
    norm.eps = 1e-6f;
    norm.y_stride = 2 * n;
    for (uint32_t j = 0; j < count; ++j) {
        norm.d[norm.n_desc++] = {cur[j], a.ctrl_norm[j], 0};
        norm.d[norm.n_desc++] = {msg[j], a.ctrl_norm[j] + n * sizeof(float), 0};
    }
    const size_t norm_len = offsetof(kargs::NormArgs, d) + norm.n_desc * sizeof(kargs::NormDesc);
    e.dispatch_raw(Kernel::RmsNorm, &norm, norm_len, {norm.n_desc, n_tok}, {kNormThreads});

    MatList down, up;
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t k = first + j;
        down.push({&L.ctrl_down[k], a.ctrl_norm[j], a.ctrl_down[j], cfg.gate_rank, 2 * n});
        up.push({&L.ctrl_gain[k], a.ctrl_down[j], a.ctrl_gain[j], n, cfg.gate_rank});
        up.push({&L.ctrl_forget[k], a.ctrl_down[j], a.ctrl_forget[j], n, cfg.gate_rank});
    }
    encode_matmul(e, down, n_tok);
    encode_matmul(e, up, n_tok);

    kargs::GatedUpdateArgs g{};
    g.n = n;
    for (uint32_t j = 0; j < count; ++j) {
        g.d[j] = {cur[j], msg[j], a.ctrl_gain[j], a.ctrl_forget[j], a.ctrl_out[first == 3 ? 3 : j]};
        out[j] = a.ctrl_out[first == 3 ? 3 : j];
    }
    const size_t gated_len = offsetof(kargs::GatedUpdateArgs, d) + count * sizeof(kargs::GatedUpdateDesc);
    e.dispatch_raw(Kernel::GatedUpdate, &g, gated_len, {(n + 255) / 256, count, n_tok}, {256});
}

void encode_matmul(GpuEncoder& e, const MatList& mats, uint32_t n_tok) {
    if (n_tok == 1) {
        kargs::GemvDesc d[MatList::kMax];
        for (uint32_t i = 0; i < mats.n; ++i) {
            const Mat& m = mats.v[i];
            d[i] = {m.w->addr, m.x, m.y, 0, 0, 0, m.rows, m.cols, m.w->type, 0, 1, 0, 0, 0};
        }
        e.gemv(d, mats.n);
        return;
    }
    kargs::GemmDesc d[MatList::kMax];
    for (uint32_t i = 0; i < mats.n; ++i) {
        const Mat& m = mats.v[i];
        d[i] = kargs::GemmDesc{};
        d[i].w = m.w->addr;
        d[i].x = m.x;
        d[i].y = m.y;
        d[i].rows = m.rows;
        d[i].cols = m.cols;
        d[i].n_tok = n_tok;
        d[i].x_stride = m.cols;
        d[i].y_stride = m.rows;
        d[i].type = m.w->type;
    }
    e.gemm(d, mats.n);
}

}  // namespace sillycon
