#include "inkling2_impl.h"

#include <cmath>
#include <cstring>

namespace sillycon {

namespace {

constexpr size_t kPoolAlign = 256;
constexpr uint32_t kMaxAttnSplits = 32;
constexpr uint32_t kReduceThreads = 1024;

}  // namespace

Result<void> Inkling2Runner::Impl::allocate_runtime() {
    const auto& c = cfg;
    const uint32_t n = c.n_embd;
    const uint32_t q_dim = c.n_head * c.head_dim;
    const uint32_t kv_dim = c.n_head_kv * c.head_dim;
    const uint32_t n_blocks = c.n_layer / c.block_size + 1;
    const uint32_t n_bank = (c.loop_end - c.loop_start) / c.block_size;

    std::vector<std::pair<gpu_ptr*, size_t>> requests;
    auto req = [&](gpu_ptr* dst, size_t floats) { requests.push_back({dst, floats * sizeof(float)}); };
    req(&a.x, n);
    req(&a.prelude, n);
    req(&a.bank_out, n);
    req(&a.token, 1);
    req(&a.argmax, 1);
    a.blocks.assign(n_blocks, 0);
    a.bank.assign(n_bank, 0);
    for (auto& b : a.blocks) req(&b, n);
    for (auto& b : a.bank) req(&b, n);
    for (uint32_t i = 0; i < 4; ++i) {
        req(&a.mix[i], n);
        req(&a.ctrl_out[i], n);
        req(&a.msg[i], n);
        req(&a.ctrl_norm[i], 2 * n);
        req(&a.ctrl_down[i], c.gate_rank);
        req(&a.ctrl_gain[i], n);
        req(&a.ctrl_forget[i], n);
    }
    for (auto& p : a.normed) req(&p, n);
    req(&a.q, q_dim);
    req(&a.k, kv_dim);
    req(&a.v, kv_dim);
    req(&a.r, c.n_head * c.n_rel);
    req(&a.gate, q_dim);
    req(&a.sink, c.n_head);
    req(&a.k_taps, c.n_head_kv * c.conv_len);
    req(&a.v_taps, c.n_head_kv * c.conv_len);
    req(&a.attn_out, q_dim);
    req(&a.partial, size_t(c.n_head) * kMaxAttnSplits * (c.head_dim + 4));
    req(&a.o, n);
    req(&a.ffn_mix, n);
    req(&a.ffn_normed, n);
    req(&a.router_logits, c.n_expert);
    req(&a.expert_ids, c.n_expert_used);
    req(&a.expert_weights, c.n_expert_used);
    req(&a.gate_up, size_t(c.n_expert_used) * 2 * c.n_ff_exp);
    req(&a.act, size_t(c.n_expert_used) * c.n_ff_exp);
    req(&a.expert_out, size_t(c.n_expert_used) * n);
    req(&a.ffn_out, n);
    req(&a.logits, c.n_vocab_padded);

    size_t capacity = 0;
    for (const auto& r : requests) capacity += (r.second + kPoolAlign - 1) / kPoolAlign * kPoolAlign;
    pool = [device newBufferWithLength:capacity
                               options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!pool) return err("failed to reserve activation pool");
    std::memset(pool.contents, 0, capacity);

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
        slots[s].ring = slots[s].swa ? c.n_swa : 0;
        const uint64_t cap = slots[s].swa ? std::min(c.n_swa, opts.max_ctx) : opts.max_ctx;
        if (slots[s].swa && opts.max_ctx < c.n_swa) slots[s].ring = 0;
        kv_bytes += 2 * cache_bytes(cap) + conv_bytes;
    }
    kv = [device newBufferWithLength:kv_bytes
                             options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!kv) return err("failed to reserve KV cache");
    std::memset(kv.contents, 0, kv_bytes);
    uint64_t off = 0;
    for (auto& s : slots) {
        const uint64_t cap = s.swa ? std::min(c.n_swa, opts.max_ctx) : opts.max_ctx;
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

void Inkling2Runner::Impl::encode_norm(GpuEncoder& e, std::initializer_list<kargs::NormDesc> descs, float eps) {
    kargs::NormArgs n{};
    n.n = cfg.n_embd;
    n.eps = eps;
    for (const auto& d : descs) n.d[n.n_desc++] = d;
    e.dispatch(Kernel::RmsNorm, n, {n.n_desc}, {kReduceThreads});
}

void Inkling2Runner::Impl::encode_copy(GpuEncoder& e, gpu_ptr src, gpu_ptr dst, uint32_t n) {
    e.dispatch(Kernel::Copy, kargs::CopyArgs{src, dst, n}, {(n + 255) / 256}, {256});
}

void Inkling2Runner::Impl::encode_mix(GpuEncoder& e, const PtrList& pre, gpu_ptr raw, gpu_ptr query,
                                      uint32_t nq, const gpu_ptr* outs) {
    kargs::MixArgs m{};
    for (uint32_t i = 0; i < pre.n; ++i) m.pre[i] = pre.v[i];
    m.n_pre = pre.n;
    m.raw = raw;
    m.query = query;
    for (uint32_t i = 0; i < nq; ++i) m.out[i] = outs[i];
    m.n = cfg.n_embd;
    m.eps = 1e-6f;
    m.score_scale = 1.0f / std::sqrt(float(cfg.n_embd));
    e.dispatch(Kernel::StateMix, m, {nq}, {kReduceThreads});
}

void Inkling2Runner::Impl::encode_controls(GpuEncoder& e, const Inkling2Layer& L, uint32_t first, uint32_t count,
                                           const gpu_ptr* cur, const gpu_ptr* msg, gpu_ptr* out) {
    const uint32_t n = cfg.n_embd;
    kargs::NormArgs norm{};
    norm.n = n;
    norm.eps = 1e-6f;
    for (uint32_t j = 0; j < count; ++j) {
        norm.d[norm.n_desc++] = {cur[j], a.ctrl_norm[j], 0};
        norm.d[norm.n_desc++] = {msg[j], a.ctrl_norm[j] + n * sizeof(float), 0};
    }
    e.dispatch(Kernel::RmsNorm, norm, {norm.n_desc}, {kReduceThreads});

    kargs::GemvDesc down[kLoopControllers];
    kargs::GemvDesc up[2 * kLoopControllers];
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t k = first + j;
        down[j] = {L.ctrl_down[k].addr, a.ctrl_norm[j], a.ctrl_down[j], 0, 0, 0, cfg.gate_rank, 2 * n,
                        L.ctrl_down[k].type, 0, 1, 0, 0, 0};
        up[2 * j] = {L.ctrl_gain[k].addr, a.ctrl_down[j], a.ctrl_gain[j], 0, 0, 0, n, cfg.gate_rank,
                      L.ctrl_gain[k].type, 0, 1, 0, 0, 0};
        up[2 * j + 1] = {L.ctrl_forget[k].addr, a.ctrl_down[j], a.ctrl_forget[j], 0, 0, 0, n, cfg.gate_rank,
                      L.ctrl_forget[k].type, 0, 1, 0, 0, 0};
    }
    e.gemv(down, count);
    e.gemv(up, 2 * count);

    kargs::GatedUpdateArgs g{};
    g.n = n;
    for (uint32_t j = 0; j < count; ++j) {
        g.d[j] = {cur[j], msg[j], a.ctrl_gain[j], a.ctrl_forget[j], a.ctrl_out[first == 3 ? 3 : j]};
        out[j] = a.ctrl_out[first == 3 ? 3 : j];
    }
    e.dispatch(Kernel::GatedUpdate, g, {(n + 255) / 256, count}, {256});
}

}  // namespace sillycon
