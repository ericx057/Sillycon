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
    a.blocks.assign(n_blocks, 0);
    a.bank.assign(n_bank, 0);

    auto run_schedule = [&](PoolAllocator& alloc, bool bind_ptrs) -> Result<size_t> {
        size_t high_water = 0;
        auto take = [&](gpu_ptr* dst, size_t floats) -> Result<size_t> {
            const size_t bytes = floats * sizeof(float);
            auto off = alloc.alloc(bytes);
            if (!off) return off.error();
            const size_t aligned = (bytes + kPoolAlign - 1) / kPoolAlign * kPoolAlign;
            high_water = std::max(high_water, off.value() + aligned);
            if (bind_ptrs && dst) *dst = pool_addr(off.value());
            return off.value();
        };
        auto take_act = [&](gpu_ptr* dst, size_t per_tok) { return take(dst, per_tok * T); };
        auto rel = [&](size_t off) { alloc.free(off); };

        // Persistent buffers across the entire forward pass
        if (auto r = take_act(&a.x, n); !r) return r.error();
        if (auto r = take_act(&a.prelude, n); !r) return r.error();
        if (auto r = take_act(&a.bank_out, n); !r) return r.error();
        if (auto r = take(&a.token, T); !r) return r.error();
        if (auto r = take(&a.argmax, 1); !r) return r.error();
        if (auto r = take(&a.logits, c.n_vocab_padded); !r) return r.error();
        for (auto& b : a.blocks) {
            if (auto r = take_act(&b, n); !r) return r.error();
        }
        for (auto& b : a.bank) {
            if (auto r = take_act(&b, n); !r) return r.error();
        }
        for (uint32_t i = 0; i < 4; ++i) {
            if (auto r = take_act(&a.msg[i], n); !r) return r.error();
        }

        // Phase 1a: Attention StateMix + Loop controllers (0..2) -> normed[0..2]
        std::vector<size_t> p1_pre, p1_norm, p1_attn;
        for (uint32_t i = 0; i < 3; ++i) {
            auto r_mix = take_act(&a.mix[i], n);
            if (!r_mix) return r_mix.error();
            p1_pre.push_back(r_mix.value());
            auto r_cn = take_act(&a.ctrl_norm[i], 2 * n);
            if (!r_cn) return r_cn.error();
            p1_pre.push_back(r_cn.value());
            if (bind_ptrs) {
                a.ctrl_gain[i] = a.ctrl_norm[i];
                a.ctrl_forget[i] = a.ctrl_norm[i] + uint64_t(T) * n * sizeof(float);
            }
            auto r_cd = take_act(&a.ctrl_down[i], c.gate_rank);
            if (!r_cd) return r_cd.error();
            p1_pre.push_back(r_cd.value());
            auto r_co = take_act(&a.ctrl_out[i], n);
            if (!r_co) return r_co.error();
            p1_pre.push_back(r_co.value());
        }
        if (bind_ptrs) {
            a.mix[3] = a.mix[0];
            a.ctrl_norm[3] = a.ctrl_norm[0];
            a.ctrl_down[3] = a.ctrl_down[0];
            a.ctrl_gain[3] = a.ctrl_gain[0];
            a.ctrl_forget[3] = a.ctrl_forget[0];
        }
        for (auto& p : a.normed) {
            auto r = take_act(&p, n);
            if (!r) return r.error();
            p1_norm.push_back(r.value());
        }
        for (size_t off : p1_pre) rel(off);

        // Phase 1b: QKV projections, Attention, Wo -> o -> x
        auto alloc_attn = [&](gpu_ptr* dst, size_t floats) -> Result<void> {
            auto r = take(dst, floats);
            if (!r) return r.error();
            p1_attn.push_back(r.value());
            return ok();
        };
        if (auto r = alloc_attn(&a.q, q_dim * T); !r) return r.error();
        if (auto r = alloc_attn(&a.k, kv_dim * T); !r) return r.error();
        if (auto r = alloc_attn(&a.v, kv_dim * T); !r) return r.error();
        if (auto r = alloc_attn(&a.r, c.n_head * c.n_rel * T); !r) return r.error();
        if (auto r = alloc_attn(&a.gate, q_dim * T); !r) return r.error();
        if (auto r = alloc_attn(&a.sink, c.n_head * T); !r) return r.error();
        if (auto r = alloc_attn(&a.k_taps, c.n_head_kv * c.conv_len * T); !r) return r.error();
        if (auto r = alloc_attn(&a.v_taps, c.n_head_kv * c.conv_len * T); !r) return r.error();
        if (auto r = alloc_attn(&a.attn_out, q_dim * T); !r) return r.error();
        if (auto r = alloc_attn(&a.partial, size_t(c.n_head) * std::max<size_t>(kMaxAttnSplits, T) * (c.head_dim + 4)); !r)
            return r.error();
        if (auto r = alloc_attn(&a.o, n * T); !r) return r.error();
        for (size_t off : p1_norm) rel(off);
        for (size_t off : p1_attn) rel(off);

        // Phase 2: FFN StateMix + Loop controller[3] + MoE FFN
        // Note: a.ffn_mix and a.ffn_normed are also used in finish() (no Phase 1/2 live there).
        std::vector<size_t> p2_ctrl, p2_moe;
        auto r_fmix = take_act(&a.ffn_mix, n);
        if (!r_fmix) return r_fmix.error();
        p2_ctrl.push_back(r_fmix.value());
        auto r_cn3 = take_act(&a.ctrl_norm[3], 2 * n);
        if (!r_cn3) return r_cn3.error();
        p2_ctrl.push_back(r_cn3.value());
        if (bind_ptrs) {
            a.ctrl_gain[3] = a.ctrl_norm[3];
            a.ctrl_forget[3] = a.ctrl_norm[3] + uint64_t(T) * n * sizeof(float);
        }
        auto r_cd3 = take_act(&a.ctrl_down[3], c.gate_rank);
        if (!r_cd3) return r_cd3.error();
        p2_ctrl.push_back(r_cd3.value());
        auto r_c3 = take_act(&a.ctrl_out[3], n);
        if (!r_c3) return r_c3.error();
        p2_ctrl.push_back(r_c3.value());
        auto r_fn = take_act(&a.ffn_normed, n);
        if (!r_fn) return r_fn.error();
        p2_moe.push_back(r_fn.value());
        for (size_t off : p2_ctrl) rel(off);

        auto alloc_moe = [&](gpu_ptr* dst, size_t floats) -> Result<void> {
            auto r = take(dst, floats);
            if (!r) return r.error();
            p2_moe.push_back(r.value());
            return ok();
        };
        if (auto r = alloc_moe(&a.router_logits, c.n_expert * T); !r) return r.error();
        if (auto r = alloc_moe(&a.expert_ids, slots_t); !r) return r.error();
        if (auto r = alloc_moe(&a.expert_weights, slots_t); !r) return r.error();
        if (auto r = alloc_moe(&a.row_map, slots_t); !r) return r.error();
        if (auto r = alloc_moe(&a.expert_off, c.n_expert + 1); !r) return r.error();
        if (auto r = alloc_moe(&a.moe_tiles, slots_t / kargs::kGemmBN32 + c.n_expert + 1); !r) return r.error();
        if (auto r = alloc_moe(&a.moe_indirect, 6); !r) return r.error();
        auto r_gu = take(&a.gate_up, slots_t * 2 * c.n_ff_exp);
        if (!r_gu) return r_gu.error();
        if (auto r = alloc_moe(&a.act, slots_t * c.n_ff_exp); !r) return r.error();
        // gate_up is dead once Glu writes act; expert_out aliases gate_up safely!
        rel(r_gu.value());
        if (auto r = alloc_moe(&a.expert_out, slots_t * n); !r) return r.error();
        if (auto r = alloc_moe(&a.ffn_out, n * T); !r) return r.error();
        for (size_t off : p2_moe) rel(off);
        return high_water;
    };

    // Dry run to compute exact tight capacity
    constexpr size_t kDryCap = 2ull << 30;
    PoolAllocator dry_alloc(kDryCap, kPoolAlign, opts.fit_policy);
    auto cap_res = run_schedule(dry_alloc, false);
    if (!cap_res) return cap_res.error();
    const size_t capacity = cap_res.value();

    pool = [device newBufferWithLength:capacity
                               options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!pool) return err("failed to reserve activation pool");

    allocator = std::make_unique<PoolAllocator>(capacity, kPoolAlign, opts.fit_policy);
    if (auto r = run_schedule(*allocator, true); !r) return r.error();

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
        const uint32_t slot_i = first == 3 ? 3 : j;
        norm.d[norm.n_desc++] = {cur[j], a.ctrl_norm[slot_i], 0, 0};
        norm.d[norm.n_desc++] = {msg[j], a.ctrl_norm[slot_i] + n * sizeof(float), 0, 0};
    }
    const size_t norm_len = offsetof(kargs::NormArgs, d) + norm.n_desc * sizeof(kargs::NormDesc);
    e.dispatch_raw(Kernel::RmsNorm, &norm, norm_len, {norm.n_desc, n_tok}, {kNormThreads});

    MatList down, up;
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t k = first + j;
        const uint32_t slot_i = first == 3 ? 3 : j;
        down.push({&L.ctrl_down[k], a.ctrl_norm[slot_i], a.ctrl_down[slot_i], cfg.gate_rank, 2 * n});
        up.push({&L.ctrl_gain[k], a.ctrl_down[slot_i], a.ctrl_gain[slot_i], n, cfg.gate_rank});
        up.push({&L.ctrl_forget[k], a.ctrl_down[slot_i], a.ctrl_forget[slot_i], n, cfg.gate_rank});
    }
    encode_matmul(e, down, n_tok);
    encode_matmul(e, up, n_tok);

    kargs::GatedUpdateArgs g{};
    g.n = n;
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t slot_i = first == 3 ? 3 : j;
        g.d[j] = {cur[j], msg[j], a.ctrl_gain[slot_i], a.ctrl_forget[slot_i], a.ctrl_out[slot_i]};
        out[j] = a.ctrl_out[slot_i];
    }
    const size_t gated_len = offsetof(kargs::GatedUpdateArgs, d) + count * sizeof(kargs::GatedUpdateDesc);
    e.dispatch_raw(Kernel::GatedUpdate, &g, gated_len, {(n + 255) / 256, count, n_tok}, {256});
}

void encode_matmul(GpuEncoder& e, const MatList& mats, uint32_t n_tok, uint32_t gemm_flags) {
    if (n_tok == 1) {
        kargs::GemvDesc d[MatList::kMax];
        for (uint32_t i = 0; i < mats.n; ++i) {
            const Mat& m = mats.v[i];
            kargs::GemvDesc gd{};
            gd.w = m.w->addr;
            gd.x = m.x;
            gd.y = m.y;
            gd.rows = m.rows;
            gd.cols = m.cols;
            gd.type = m.w->type;
            gd.n_mats = 1;
            d[i] = gd;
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
        d[i].flags = gemm_flags;
    }
    e.gemm(d, mats.n);
}

}  // namespace sillycon
