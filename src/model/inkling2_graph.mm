#include "inkling2_impl.h"

#include <chrono>
#include <cstring>
#include <cmath>

namespace sillycon {

namespace {

constexpr uint32_t kMaxAttnSplits = 32;
constexpr uint32_t kPositionsPerSplit = 64;
constexpr uint32_t kLayersPerSubmit = 8;

kargs::GemvDesc dense(const TensorRef& w, gpu_ptr x, gpu_ptr y, uint32_t rows, uint32_t cols) {
    return {w.addr, x, y, 0, 0, 0, rows, cols, w.type, 0, 1, 0, 0, 0};
}

}  // namespace

void Inkling2Runner::Impl::encode_layer(GpuEncoder& e, uint32_t slot_index, uint32_t ip, uint32_t pos,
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

    if (new_block) encode_norm(e, {{a.x, block_slot, 0}}, 1e-6f);

    gpu_ptr in[3] = {a.x, a.x, a.x};
    if (L.attn_res_query.addr) {
        const uint32_t nq = swa ? 1 : 3;
        encode_mix(e, blocks, a.x, L.attn_res_query.addr, nq, a.mix);
        for (uint32_t j = 0; j < 3; ++j) in[j] = a.mix[swa ? 0 : j];
    }
    if (msgs) encode_controls(e, L, 0, 3, in, msgs, in);

    if (swa && !msgs) {
        encode_norm(e, {{in[0], a.normed[0], L.attn_norm.addr}}, c.rms_eps);
        in[0] = in[1] = in[2] = a.normed[0];
    } else {
        const gpu_ptr nw[3] = {swa ? L.attn_norm.addr : L.q_norm.addr, swa ? L.attn_norm.addr : L.k_norm.addr,
                               swa ? L.attn_norm.addr : L.v_norm.addr};
        encode_norm(e, {{in[0], a.normed[0], nw[0]}, {in[1], a.normed[1], nw[1]}, {in[2], a.normed[2], nw[2]}},
                    c.rms_eps);
        for (uint32_t j = 0; j < 3; ++j) in[j] = a.normed[j];
    }

    kargs::GemvDesc proj[8] = {
        dense(L.wq, in[0], a.q, q_dim, n),
        dense(L.wk, in[1], a.k, kv_dim, n),
        dense(L.wv, in[2], a.v, kv_dim, n),
        dense(L.wrel, in[0], a.r, c.n_head * c.n_rel, n),
        dense(L.wgate, in[0], a.gate, q_dim, n),
        dense(L.wsink, in[0], a.sink, c.n_head, n),
    };
    size_t n_proj = 6;
    if (!swa) {
        proj[n_proj++] = dense(L.wk_taps, in[1], a.k_taps, c.n_head_kv * c.conv_len, n);
        proj[n_proj++] = dense(L.wv_taps, in[2], a.v_taps, c.n_head_kv * c.conv_len, n);
    }
    e.gemv(proj, n_proj);

    const uint32_t lm1 = c.conv_len - 1;
    const float kv_conv_scale = 1.0f / std::sqrt(float((swa ? 1 : 2) * c.conv_len + 1));
    kargs::ConvArgs kvc{};
    kvc.n_desc = 2;
    kvc.d[0] = {a.k, L.k_conv.addr, slot.conv_state, swa ? 0 : a.k_taps, 0, a.k, kv_dim, c.conv_len, c.head_dim,
                kv_conv_scale};
    kvc.d[1] = {a.v, L.v_conv.addr, slot.conv_state + uint64_t(kv_dim) * lm1 * 4, swa ? 0 : a.v_taps, 0, a.v,
                kv_dim, c.conv_len, c.head_dim, kv_conv_scale};
    e.dispatch(Kernel::ShortConv, kvc, {(kv_dim + 255) / 256, 2}, {256});

    const float tau = swa ? 1.0f
                          : 1.0f + c.log_scale_alpha *
                                       std::log(std::max(1.0f, float(pos + 1) / float(c.log_scale_floor)));
    const uint32_t cache_index = slot.ring ? pos % slot.ring : pos;
    const bool tq = slot.k_scale != 0;
    const uint64_t cache_off = tq ? uint64_t(cache_index) * kv_dim / 2 : uint64_t(cache_index) * kv_dim * sizeof(uint16_t);
    const uint64_t scale_off = uint64_t(cache_index) * c.n_head_kv * sizeof(uint16_t);
    const uint32_t kv_mode = tq ? kargs::KVQ_TQ4 : kargs::KVQ_NONE;
    kargs::HeadNormArgs hn{};
    hn.n_desc = 4;
    hn.d[0] = {a.q, L.q_clip.addr, 0, 0, c.head_dim, kargs::HN_L2_CLIP, c.qk_clip, tau, 0};
    hn.d[1] = {a.k, 0, slot.k_cache + cache_off, c.n_head, c.head_dim, kargs::HN_L2_CLIP, c.qk_clip, 1.0f, 0};
    hn.d[2] = {a.v, 0, slot.v_cache + cache_off, c.n_head + c.n_head_kv, c.head_dim, kargs::HN_RMS, c.rms_eps,
               1.0f, 0};
    hn.d[3] = {a.r, L.rel_clip.addr, 0, c.n_head + 2 * c.n_head_kv, c.n_rel, kargs::HN_L2_CLIP, c.rel_clip, tau, 0};
    if (tq) {
        hn.d[0].tq = kargs::KVQ_ROTATE;
        hn.d[1].tq = kv_mode;
        hn.d[1].cache_scale = slot.k_scale + scale_off;
        hn.d[2].tq = kv_mode;
        hn.d[2].cache_scale = slot.v_scale + scale_off;
    }
    e.dispatch(Kernel::HeadNorm, hn, {2 * c.n_head + 2 * c.n_head_kv}, {128});

    const uint32_t window = swa ? c.n_swa : UINT32_MAX;
    const uint32_t start = pos + 1 > window ? pos + 1 - window : 0;
    const uint32_t n_pos = pos - start + 1;
    const uint32_t n_split = std::min(kMaxAttnSplits, std::max(1u, (n_pos + kPositionsPerSplit - 1) / kPositionsPerSplit));
    kargs::AttnArgs at{a.q, slot.k_cache, slot.v_cache, a.partial, L.rel_bias.addr, a.r, c.n_head, c.n_head_kv,
                       c.head_dim, pos, start, slot.ring, n_split, c.n_rel, uint32_t(L.rel_bias.dims[1]),
                       1.0f / std::sqrt(float(c.head_dim)), slot.k_scale, slot.v_scale, kv_mode, 0};
    e.dispatch(Kernel::AttnDecode, at, {c.n_head, n_split}, {kargs::kAttnThreads});
    kargs::AttnReduceArgs ar{a.partial, a.sink, a.gate, a.attn_out, c.head_dim, n_split, kv_mode, 0};
    e.dispatch(Kernel::AttnReduce, ar, {c.n_head}, {c.head_dim});

    e.gemv({dense(L.wo, a.attn_out, a.o, n, q_dim)});

    const float post_scale = 1.0f / std::sqrt(float(c.conv_len + 1));
    const uint64_t attn_state_off = uint64_t(2 * kv_dim) * lm1 * 4;
    const uint64_t ffn_state_off = uint64_t(2 * kv_dim + n) * lm1 * 4;
    kargs::ConvArgs pc{};
    pc.n_desc = 1;
    pc.d[0] = {a.o, L.attn_post_conv.addr, slot.conv_state + attn_state_off, 0, new_block ? 0 : a.x, a.x, n,
               c.conv_len, n, post_scale};
    e.dispatch(Kernel::ShortConv, pc, {(n + 255) / 256, 1}, {256});
    if (new_block) blocks.push(block_slot);

    gpu_ptr ffn_in = a.ffn_mix;
    encode_mix(e, blocks, a.x, L.ffn_res_query.addr, 1, &a.ffn_mix);
    if (msgs) encode_controls(e, L, 3, 1, &a.ffn_mix, &msgs[3], &ffn_in);
    encode_norm(e, {{ffn_in, a.ffn_normed, L.ffn_norm.addr}}, c.rms_eps);

    e.gemv({dense(L.gate_inp, a.ffn_normed, a.router_logits, c.n_expert, n)});
    kargs::RouterArgs ra{a.router_logits, L.exp_bias.addr, a.expert_ids, a.expert_weights, c.n_expert,
                         c.n_expert_used, kargs::GATE_SIGMOID, 1, c.expert_weights_scale, 1e-20f};
    e.dispatch(Kernel::Router, ra, {1}, {(c.n_expert + 31) / 32 * 32});

    const uint32_t ff = c.n_ff_exp;
    const uint64_t gu_stride = L.gate_up.bytes / c.n_expert;
    const uint64_t dn_stride = L.down.bytes / c.n_expert;
    e.gemv({{L.gate_up.addr, a.ffn_normed, a.gate_up, a.expert_ids, L.gate_up_scale.addr, gu_stride, 2 * ff, n,
             L.gate_up.type, 0, c.n_expert_used, 0, 2 * ff, 0}});
    kargs::GluArgs glu{a.gate_up, a.gate_up + ff * 4, a.act, ff, 2 * ff, kargs::GLU_SITU, c.situ_beta,
                       c.situ_linear_beta};
    e.dispatch(Kernel::Glu, glu, {(ff + 255) / 256, c.n_expert_used}, {256});
    e.gemv({{L.down.addr, a.act, a.expert_out, a.expert_ids, L.down_scale.addr, dn_stride, n, ff, L.down.type, 0,
             c.n_expert_used, ff, n, 0}});
    kargs::WeightedSumArgs ws{a.expert_out, a.expert_weights, a.ffn_out, n, c.n_expert_used};
    e.dispatch(Kernel::WeightedSum, ws, {(n + 255) / 256}, {256});

    kargs::ConvArgs fc{};
    fc.n_desc = 1;
    fc.d[0] = {a.ffn_out, L.ffn_post_conv.addr, slot.conv_state + ffn_state_off, 0, a.x, a.x, n, c.conv_len, n,
               post_scale};
    e.dispatch(Kernel::ShortConv, fc, {(n + 255) / 256, 1}, {256});
}

Result<uint32_t> Inkling2Runner::step(uint32_t token, uint32_t pos, std::vector<float>* logits) {
    auto& m = *impl_;
    const auto& c = m.cfg;
    if (pos >= m.opts.max_ctx) return err("position exceeds max_ctx");
    if (token >= c.n_vocab) return err("token id out of range");
    const auto wall0 = std::chrono::steady_clock::now();

    *reinterpret_cast<int32_t*>(m.pool_host(m.a.token)) = int32_t(token);
    GpuEncoder e(*m.lib);
    const uint32_t n = c.n_embd;
    e.dispatch(Kernel::GetRow, kargs::GetRowArgs{m.w.tok_embd.addr, m.a.token, m.a.x, m.w.tok_embd.type, n},
               {(n / 16 + 63) / 64}, {64});
    m.encode_norm(e, {{m.a.x, m.a.x, m.w.tok_norm.addr}}, c.rms_eps);

    PtrList blocks;
    uint32_t encoded = 0;
    auto layer = [&](uint32_t slot, uint32_t ip, const gpu_ptr* msgs) {
        m.encode_layer(e, slot, ip, pos, blocks, msgs);
        if (++encoded % kLayersPerSubmit == 0) e.flush();
    };
    for (uint32_t ip = 0; ip < c.loop_start; ++ip) layer(ip, ip, nullptr);

    m.encode_copy(e, m.a.x, m.a.prelude, n);
    const PtrList prelude_blocks = blocks;
    const uint32_t loop_len = c.loop_end - c.loop_start;
    PtrList bank;
    for (uint32_t pass = 0; pass < c.loop_count; ++pass) {
        if (pass > 0) {
            bank.n = 0;
            for (uint32_t i = prelude_blocks.n + 1; i < blocks.n; ++i) {
                const gpu_ptr dst = m.a.bank[bank.n];
                m.encode_copy(e, blocks.v[i], dst, n);
                bank.push(dst);
            }
            m.encode_copy(e, m.a.x, m.a.bank_out, n);
            m.encode_copy(e, m.a.prelude, m.a.x, n);
            blocks = prelude_blocks;
        }
        for (uint32_t ip = c.loop_start; ip < c.loop_end; ++ip) {
            const uint32_t slot = pass == 0 ? ip : c.n_layer + (pass - 1) * loop_len + (ip - c.loop_start);
            if (pass == 0) {
                layer(slot, ip, nullptr);
                continue;
            }
            m.encode_mix(e, bank, m.a.bank_out, m.w.layers[ip].msg_query.addr, kLoopControllers, m.a.msg);
            layer(slot, ip, m.a.msg);
        }
    }
    for (uint32_t ip = c.loop_end; ip < c.n_layer; ++ip) layer(ip, ip, nullptr);

    m.encode_mix(e, blocks, m.a.x, m.w.output_res_query.addr, 1, &m.a.ffn_mix);
    m.encode_norm(e, {{m.a.ffn_mix, m.a.ffn_normed, m.w.output_norm.addr}}, c.rms_eps);
    e.gemv({dense(m.w.output, m.a.ffn_normed, m.a.logits, c.n_vocab_padded, n)});
    e.dispatch(Kernel::Argmax, kargs::ArgmaxArgs{m.a.logits, m.a.argmax, c.n_vocab}, {1}, {1024});

    auto gpu_ms = e.commit_and_wait();
    if (!gpu_ms) return gpu_ms.error();
    m.timing.gpu_ms = gpu_ms.value();
    m.timing.wall_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0).count();

    if (logits) {
        const float* lp = reinterpret_cast<const float*>(m.pool_host(m.a.logits));
        logits->resize(c.n_vocab);
        const float cap = c.logit_softcap;
        for (uint32_t i = 0; i < c.n_vocab; ++i) (*logits)[i] = cap > 0 ? cap * std::tanh(lp[i] / cap) : lp[i];
    }
    return uint32_t(*reinterpret_cast<const int32_t*>(m.pool_host(m.a.argmax)));
}

Inkling2Runner::Inkling2Runner() : impl_(std::make_unique<Impl>()) {}
Inkling2Runner::~Inkling2Runner() = default;

const Inkling2Config& Inkling2Runner::config() const { return impl_->cfg; }
const Inkling2StepTiming& Inkling2Runner::last_timing() const { return impl_->timing; }
PoolStats Inkling2Runner::pool_stats() const { return impl_->allocator->stats(); }

void Inkling2Runner::reset() {
    std::memset(impl_->kv.contents, 0, impl_->kv.length);
}

Result<std::unique_ptr<Inkling2Runner>> Inkling2Runner::create(const std::string& path, const Inkling2Options& opts) {
    if (opts.max_ctx == 0) return err("max_ctx must be positive");
    auto r = std::unique_ptr<Inkling2Runner>(new Inkling2Runner());
    auto& m = *r->impl_;
    m.opts = opts;
    auto f = GgufFile::open(path);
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
    if (auto s = m.allocate_runtime(); !s) return s.error();
    if (auto s = m.make_resident(); !s) return s.error();
    return r;
}

}  // namespace sillycon
