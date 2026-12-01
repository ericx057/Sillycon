#include "sillycon/model/decoder.h"

#include "sillycon/metal/kernel_library.h"
#include "weight_map.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace sillycon {

using kargs::gpu_ptr;

namespace {

constexpr size_t kPoolAlign = 256;
constexpr uint32_t kMaxAttnSplits = 32;
constexpr uint32_t kPositionsPerSplit = 64;
constexpr uint32_t kLayersPerSubmit = 8;
constexpr uint32_t kReduceThreads = 1024;
constexpr uint32_t kHeadThreads = 128;
constexpr uint32_t kEltThreads = 256;

std::string blk(uint32_t il, const char* suffix) { return "blk." + std::to_string(il) + "." + suffix; }

bool has_shape(const TensorRef& t, std::initializer_list<uint64_t> dims) {
    return t.dims.size() == dims.size() && std::equal(dims.begin(), dims.end(), t.dims.begin());
}

uint32_t groups(uint32_t n, uint32_t per) { return (n + per - 1) / per; }

}  // namespace

struct DecoderLayer {
    TensorRef attn_norm, wq, wk, wv, wo, bq, bk, bv, q_norm, k_norm;
    TensorRef ffn_norm, gate, up, down, gate_inp;
};

struct DecoderActs {
    gpu_ptr x, normed, q, k, v, attn_out, partial, gate, up, act;
    gpu_ptr router_logits, expert_ids, expert_weights, expert_out, logits, token, argmax;
};

struct DecoderRunner::Impl {
    DecoderConfig cfg;
    Inkling2Options opts;
    std::unique_ptr<GgufFile> file;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::unique_ptr<KernelLibrary> lib;
    std::vector<id<MTLBuffer>> weight_buffers;
    id<MTLBuffer> pool = nil;
    id<MTLBuffer> kv = nil;
    id<MTLResidencySet> residency = nil;
    std::unique_ptr<PoolAllocator> allocator;
    TensorRef tok_embd, output, output_norm, rope_freqs;
    std::vector<DecoderLayer> layers;
    std::vector<gpu_ptr> k_cache, v_cache, k_scale, v_scale;
    bool tq = false;
    DecoderActs a{};
    Inkling2StepTiming timing;

    Result<void> bind_all();
    Result<void> allocate_runtime();
    void encode_layer(GpuEncoder& e, uint32_t il, uint32_t pos);
    void encode_norm(GpuEncoder& e, gpu_ptr x, gpu_ptr y, gpu_ptr w);
    void encode_glu(GpuEncoder& e, uint32_t n_mats);
    kargs::GemvDesc dense(const TensorRef& w, gpu_ptr x, gpu_ptr y, gpu_ptr bias = 0, bool accumulate = false) const;
    kargs::GemvDesc experts(const TensorRef& w, gpu_ptr x, uint32_t x_stride, gpu_ptr y, uint32_t y_stride) const;
    kargs::HeadNormDesc head(gpu_ptr x, uint32_t head0, const TensorRef& norm, gpu_ptr cache, bool rope,
                             uint32_t pos) const;

    gpu_ptr pool_addr(size_t offset) const { return pool.gpuAddress + offset; }
    uint8_t* pool_host(gpu_ptr addr) const { return static_cast<uint8_t*>(pool.contents) + (addr - pool.gpuAddress); }
};

Result<void> DecoderRunner::Impl::bind_all() {
    const auto& c = cfg;
    const uint64_t n = c.n_embd, q_dim = uint64_t(c.n_head) * c.head_dim, kv_dim = uint64_t(c.n_head_kv) * c.head_dim;
    const std::initializer_list<uint32_t> mats = {kargs::W_F32,  kargs::W_F16,  kargs::W_BF16,
                                                  kargs::W_Q8_0, kargs::W_Q5_K, kargs::W_MXFP4, kargs::W_NVFP4};
    const std::initializer_list<uint32_t> vecs = {kargs::W_F32};
#define BIND(dst, name, types, required)                                          \
    {                                                                             \
        auto r = bind_tensor(*file, weight_buffers, name, types, required);       \
        if (!r) return r.error();                                                 \
        dst = std::move(r.value());                                               \
    }
    BIND(tok_embd, "token_embd.weight", mats, true);
    BIND(output, "output.weight", mats, false);
    BIND(output_norm, "output_norm.weight", vecs, true);
    BIND(rope_freqs, "rope_freqs.weight", vecs, false);
    if (!output.addr) output = tok_embd;
    if (!has_shape(output, {n, c.n_vocab})) return err("output shape");
    if (rope_freqs.addr && !has_shape(rope_freqs, {c.n_rot / 2})) return err("rope_freqs shape");

    layers.resize(c.n_layer);
    for (uint32_t il = 0; il < c.n_layer; ++il) {
        auto& L = layers[il];
        BIND(L.attn_norm, blk(il, "attn_norm.weight"), vecs, true);
        BIND(L.wq, blk(il, "attn_q.weight"), mats, true);
        BIND(L.wk, blk(il, "attn_k.weight"), mats, true);
        BIND(L.wv, blk(il, "attn_v.weight"), mats, true);
        BIND(L.wo, blk(il, "attn_output.weight"), mats, true);
        BIND(L.bq, blk(il, "attn_q.bias"), vecs, false);
        BIND(L.bk, blk(il, "attn_k.bias"), vecs, false);
        BIND(L.bv, blk(il, "attn_v.bias"), vecs, false);
        BIND(L.q_norm, blk(il, "attn_q_norm.weight"), vecs, false);
        BIND(L.k_norm, blk(il, "attn_k_norm.weight"), vecs, false);
        BIND(L.ffn_norm, blk(il, "ffn_norm.weight"), vecs, true);
        if (!has_shape(L.wq, {n, q_dim}) || !has_shape(L.wk, {n, kv_dim}) || !has_shape(L.wv, {n, kv_dim}) ||
            !has_shape(L.wo, {q_dim, n})) {
            return err(blk(il, "attention weight shape"));
        }
        if ((L.q_norm.addr && !has_shape(L.q_norm, {c.head_dim})) ||
            (L.k_norm.addr && !has_shape(L.k_norm, {c.head_dim}))) {
            return err(blk(il, "qk norm shape"));
        }
        if (c.n_expert == 0) {
            BIND(L.gate, blk(il, "ffn_gate.weight"), mats, true);
            BIND(L.up, blk(il, "ffn_up.weight"), mats, true);
            BIND(L.down, blk(il, "ffn_down.weight"), mats, true);
            if (!has_shape(L.gate, {n, c.n_ff}) || !has_shape(L.up, {n, c.n_ff}) || !has_shape(L.down, {c.n_ff, n})) {
                return err(blk(il, "ffn weight shape"));
            }
            continue;
        }
        BIND(L.gate_inp, blk(il, "ffn_gate_inp.weight"), mats, true);
        BIND(L.gate, blk(il, "ffn_gate_exps.weight"), mats, true);
        BIND(L.up, blk(il, "ffn_up_exps.weight"), mats, true);
        BIND(L.down, blk(il, "ffn_down_exps.weight"), mats, true);
        if (!has_shape(L.gate_inp, {n, c.n_expert}) || !has_shape(L.gate, {n, c.n_ff, c.n_expert}) ||
            !has_shape(L.up, {n, c.n_ff, c.n_expert}) || !has_shape(L.down, {c.n_ff, n, c.n_expert})) {
            return err(blk(il, "expert weight shape"));
        }
    }
#undef BIND
    return ok();
}

Result<void> DecoderRunner::Impl::allocate_runtime() {
    const auto& c = cfg;
    const uint32_t n = c.n_embd, q_dim = c.n_head * c.head_dim, kv_dim = c.n_head_kv * c.head_dim;
    const size_t ff_rows = size_t(std::max(1u, c.n_expert_used)) * c.n_ff;
    const std::pair<gpu_ptr*, size_t> requests[] = {
        {&a.x, n},
        {&a.normed, n},
        {&a.q, q_dim},
        {&a.k, kv_dim},
        {&a.v, kv_dim},
        {&a.attn_out, q_dim},
        {&a.partial, size_t(c.n_head) * kMaxAttnSplits * (c.head_dim + 4)},
        {&a.gate, ff_rows},
        {&a.up, ff_rows},
        {&a.act, ff_rows},
        {&a.router_logits, std::max(1u, c.n_expert)},
        {&a.expert_ids, std::max(1u, c.n_expert_used)},
        {&a.expert_weights, std::max(1u, c.n_expert_used)},
        {&a.expert_out, size_t(std::max(1u, c.n_expert_used)) * n},
        {&a.logits, c.n_vocab},
        {&a.token, 1},
        {&a.argmax, 1},
    };
    size_t capacity = 0;
    for (const auto& r : requests) capacity += (r.second * sizeof(float) + kPoolAlign - 1) / kPoolAlign * kPoolAlign;
    pool = [device newBufferWithLength:capacity
                               options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!pool) return err("failed to reserve activation pool");
    std::memset(pool.contents, 0, capacity);
    allocator = std::make_unique<PoolAllocator>(capacity, kPoolAlign, opts.fit_policy);
    for (const auto& r : requests) {
        auto off = allocator->alloc(r.second * sizeof(float));
        if (!off) return off.error();
        *r.first = pool_addr(off.value());
    }

    tq = opts.kv_cache == KvCacheType::TQ4;
    const uint64_t rows = uint64_t(opts.max_ctx) * c.n_head_kv;
    const uint64_t data_bytes = tq ? rows * c.head_dim / 2 : rows * c.head_dim * sizeof(uint16_t);
    const uint64_t scale_bytes = tq ? rows * sizeof(uint16_t) : 0;
    const uint64_t layer_bytes = data_bytes + scale_bytes;
    kv = [device newBufferWithLength:2 * layer_bytes * c.n_layer
                             options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!kv) return err("failed to reserve KV cache");
    std::memset(kv.contents, 0, kv.length);
    k_cache.resize(c.n_layer);
    v_cache.resize(c.n_layer);
    k_scale.resize(c.n_layer);
    v_scale.resize(c.n_layer);
    for (uint32_t il = 0; il < c.n_layer; ++il) {
        k_cache[il] = kv.gpuAddress + 2 * il * layer_bytes;
        v_cache[il] = k_cache[il] + layer_bytes;
        k_scale[il] = tq ? k_cache[il] + data_bytes : 0;
        v_scale[il] = tq ? v_cache[il] + data_bytes : 0;
    }
    return ok();
}

kargs::GemvDesc DecoderRunner::Impl::dense(const TensorRef& w, gpu_ptr x, gpu_ptr y, gpu_ptr bias,
                                           bool accumulate) const {
    kargs::GemvDesc d{};
    d.w = w.addr;
    d.x = x;
    d.y = y;
    d.rows = uint32_t(w.dims[1]);
    d.cols = uint32_t(w.dims[0]);
    d.type = w.type;
    d.n_mats = 1;
    d.bias = bias;
    d.accumulate = accumulate;
    d.out_scale = accumulate ? cfg.residual_scale : 0.0f;
    return d;
}

kargs::GemvDesc DecoderRunner::Impl::experts(const TensorRef& w, gpu_ptr x, uint32_t x_stride, gpu_ptr y,
                                             uint32_t y_stride) const {
    kargs::GemvDesc d = dense(w, x, y);
    d.ids = a.expert_ids;
    d.mat_stride = w.bytes / cfg.n_expert;
    d.n_mats = cfg.n_expert_used;
    d.x_stride = x_stride;
    d.y_stride = y_stride;
    return d;
}

kargs::HeadNormDesc DecoderRunner::Impl::head(gpu_ptr x, uint32_t head0, const TensorRef& norm, gpu_ptr cache,
                                              bool rope, uint32_t pos) const {
    kargs::HeadNormDesc d{};
    d.x = x;
    d.cache = cache;
    d.head0 = head0;
    d.head_dim = cfg.head_dim;
    d.mode = norm.addr ? kargs::HN_RMS : kargs::HN_NONE;
    d.param = cfg.rms_eps;
    d.post_scale = 1.0f;
    d.weight = norm.addr;
    d.pos = pos;
    if (rope) {
        d.rope_style = cfg.rope_style;
        d.rope_freqs = rope_freqs.addr;
        d.n_rot = cfg.n_rot;
        d.rope_base = cfg.rope_base;
    }
    return d;
}

void DecoderRunner::Impl::encode_norm(GpuEncoder& e, gpu_ptr x, gpu_ptr y, gpu_ptr w) {
    kargs::NormArgs n{};
    n.n = cfg.n_embd;
    n.eps = cfg.rms_eps;
    n.d[n.n_desc++] = {x, y, w};
    e.dispatch(Kernel::RmsNorm, n, {1}, {kReduceThreads});
}

void DecoderRunner::Impl::encode_glu(GpuEncoder& e, uint32_t n_mats) {
    const kargs::GluArgs glu{a.gate, a.up, a.act, cfg.n_ff, cfg.n_ff, kargs::GLU_SWIGLU, 0, 0};
    e.dispatch(Kernel::Glu, glu, {groups(cfg.n_ff, kEltThreads), n_mats}, {kEltThreads});
}

void DecoderRunner::Impl::encode_layer(GpuEncoder& e, uint32_t il, uint32_t pos) {
    const auto& c = cfg;
    const auto& L = layers[il];
    const uint32_t n = c.n_embd, kv_dim = c.n_head_kv * c.head_dim;

    encode_norm(e, a.x, a.normed, L.attn_norm.addr);
    e.gemv({dense(L.wq, a.normed, a.q, L.bq.addr), dense(L.wk, a.normed, a.k, L.bk.addr),
            dense(L.wv, a.normed, a.v, L.bv.addr)});

    const uint64_t cache_off = tq ? uint64_t(pos) * kv_dim / 2 : uint64_t(pos) * kv_dim * sizeof(uint16_t);
    const uint64_t scale_off = uint64_t(pos) * c.n_head_kv * sizeof(uint16_t);
    const uint32_t kv_mode = tq ? kargs::KVQ_TQ4 : kargs::KVQ_NONE;
    kargs::HeadNormArgs hn{};
    hn.n_desc = 3;
    hn.d[0] = head(a.q, 0, L.q_norm, 0, true, pos);
    hn.d[1] = head(a.k, c.n_head, L.k_norm, k_cache[il] + cache_off, true, pos);
    hn.d[2] = head(a.v, c.n_head + c.n_head_kv, TensorRef{}, v_cache[il] + cache_off, false, pos);
    if (tq) {
        hn.d[0].tq = kargs::KVQ_ROTATE;
        hn.d[1].tq = kv_mode;
        hn.d[1].cache_scale = k_scale[il] + scale_off;
        hn.d[2].tq = kv_mode;
        hn.d[2].cache_scale = v_scale[il] + scale_off;
    }
    e.dispatch(Kernel::HeadNorm, hn, {c.n_head + 2 * c.n_head_kv}, {kHeadThreads});

    const uint32_t n_split = std::min(kMaxAttnSplits, groups(pos + 1, kPositionsPerSplit));
    const kargs::AttnArgs at{a.q, k_cache[il], v_cache[il], a.partial, 0, 0, c.n_head, c.n_head_kv, c.head_dim,
                             pos, 0, 0, n_split, 0, 0, c.attn_scale, k_scale[il], v_scale[il], kv_mode, 0};
    e.dispatch(Kernel::AttnDecode, at, {c.n_head, n_split}, {kargs::kAttnThreads});
    const kargs::AttnReduceArgs ar{a.partial, 0, 0, a.attn_out, c.head_dim, n_split, kv_mode, 0};
    e.dispatch(Kernel::AttnReduce, ar, {c.n_head}, {c.head_dim});
    e.gemv({dense(L.wo, a.attn_out, a.x, 0, true)});

    encode_norm(e, a.x, a.normed, L.ffn_norm.addr);
    if (c.n_expert == 0) {
        e.gemv({dense(L.gate, a.normed, a.gate), dense(L.up, a.normed, a.up)});
        encode_glu(e, 1);
        e.gemv({dense(L.down, a.act, a.x, 0, true)});
        return;
    }
    e.gemv({dense(L.gate_inp, a.normed, a.router_logits)});
    const float w_scale = c.expert_weights_scale != 0.0f ? c.expert_weights_scale : 1.0f;
    const kargs::RouterArgs ra{a.router_logits, 0, a.expert_ids, a.expert_weights, c.n_expert, c.n_expert_used,
                               kargs::GATE_SOFTMAX, c.expert_weights_norm, w_scale, 0.0f};
    e.dispatch(Kernel::Router, ra, {1}, {groups(c.n_expert, 32) * 32});
    e.gemv({experts(L.gate, a.normed, 0, a.gate, c.n_ff), experts(L.up, a.normed, 0, a.up, c.n_ff)});
    encode_glu(e, c.n_expert_used);
    e.gemv({experts(L.down, a.act, c.n_ff, a.expert_out, n)});
    const kargs::WeightedSumArgs ws{a.expert_out, a.expert_weights, a.x, n, c.n_expert_used, a.x, c.residual_scale, 0};
    e.dispatch(Kernel::WeightedSum, ws, {groups(n, kEltThreads)}, {kEltThreads});
}

Result<uint32_t> DecoderRunner::step(uint32_t token, uint32_t pos, std::vector<float>* logits) {
    auto& m = *impl_;
    const auto& c = m.cfg;
    if (pos >= m.opts.max_ctx) return err("position exceeds max_ctx");
    if (token >= c.n_vocab) return err("token id out of range");
    const auto wall0 = std::chrono::steady_clock::now();

    *reinterpret_cast<int32_t*>(m.pool_host(m.a.token)) = int32_t(token);
    GpuEncoder e(*m.lib);
    const uint32_t n = c.n_embd;
    e.dispatch(Kernel::GetRow,
               kargs::GetRowArgs{m.tok_embd.addr, m.a.token, m.a.x, m.tok_embd.type, n, c.embedding_scale},
               {groups(n / 16, 64)}, {64});
    for (uint32_t il = 0; il < c.n_layer; ++il) {
        m.encode_layer(e, il, pos);
        if ((il + 1) % kLayersPerSubmit == 0) e.flush();
    }
    m.encode_norm(e, m.a.x, m.a.normed, m.output_norm.addr);
    e.gemv({m.dense(m.output, m.a.normed, m.a.logits)});
    e.dispatch(Kernel::Argmax, kargs::ArgmaxArgs{m.a.logits, m.a.argmax, c.n_vocab}, {1}, {kReduceThreads});

    auto gpu_ms = e.commit_and_wait();
    if (!gpu_ms) return gpu_ms.error();
    m.timing.gpu_ms = gpu_ms.value();
    m.timing.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0).count();

    if (logits) {
        const float* lp = reinterpret_cast<const float*>(m.pool_host(m.a.logits));
        const float inv = c.logit_scale != 0.0f ? 1.0f / c.logit_scale : 1.0f;
        logits->resize(c.n_vocab);
        for (uint32_t i = 0; i < c.n_vocab; ++i) (*logits)[i] = lp[i] * inv;
    }
    return uint32_t(*reinterpret_cast<const int32_t*>(m.pool_host(m.a.argmax)));
}

DecoderRunner::DecoderRunner() : impl_(std::make_unique<Impl>()) {}
DecoderRunner::~DecoderRunner() = default;

const DecoderConfig& DecoderRunner::config() const { return impl_->cfg; }
const Inkling2StepTiming& DecoderRunner::last_timing() const { return impl_->timing; }
PoolStats DecoderRunner::pool_stats() const { return impl_->allocator->stats(); }
void DecoderRunner::reset() { std::memset(impl_->kv.contents, 0, impl_->kv.length); }

Result<std::unique_ptr<DecoderRunner>> DecoderRunner::create(const std::string& path, const Inkling2Options& opts) {
    if (opts.max_ctx == 0) return err("max_ctx must be positive");
    auto r = std::unique_ptr<DecoderRunner>(new DecoderRunner());
    auto& m = *r->impl_;
    m.opts = opts;
    auto f = GgufFile::open(path);
    if (!f) return f.error();
    m.file = std::move(f.value());
    auto cfg = DecoderConfig::from_gguf(*m.file);
    if (!cfg) return cfg.error();
    m.cfg = cfg.value();
    const uint32_t hd = m.cfg.head_dim;
    if (opts.kv_cache == KvCacheType::TQ4 && (hd & (hd - 1)) != 0) return err("tq4 KV cache requires power-of-2 head_dim");
    if (m.cfg.n_embd % 16 != 0) return err("embedding length must be a multiple of 16");

    m.device = MTLCreateSystemDefaultDevice();
    if (!m.device) return err("no Metal device");
    m.queue = [m.device newCommandQueue];
    auto lib = KernelLibrary::create((__bridge void*)m.device, (__bridge void*)m.queue);
    if (!lib) return lib.error();
    m.lib = std::move(lib.value());

    auto buffers = map_gguf_weights(m.device, *m.file);
    if (!buffers) return buffers.error();
    m.weight_buffers = std::move(buffers.value());
    if (auto s = m.bind_all(); !s) return s.error();
    if (auto s = m.allocate_runtime(); !s) return s.error();
    auto resident = m.weight_buffers;
    resident.push_back(m.pool);
    resident.push_back(m.kv);
    auto set = make_residency(m.device, m.queue, resident);
    if (!set) return set.error();
    m.residency = set.value();
    return r;
}

}  // namespace sillycon
