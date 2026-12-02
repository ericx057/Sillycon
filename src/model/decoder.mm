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
constexpr uint32_t kHeadTokPerGroup = 8;
constexpr uint32_t kLayersPerSubmit = 8;
constexpr uint32_t kReduceThreads = 1024;
constexpr uint32_t kNormThreads = 256;
constexpr uint32_t kEltThreads = 256;
constexpr uint32_t kPrefillChunk = 512;
constexpr uint32_t kMinAttnGroups = 256;
constexpr uint32_t kMoeGroupThreads = 256;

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
    gpu_ptr router_logits, expert_ids, expert_weights, expert_out, row_map, expert_off, logits, token, argmax;
    gpu_ptr rope_inv_freq, moe_tiles, moe_indirect;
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
    std::unique_ptr<GpuEncoder> pending;
    uint32_t spec_pos = 0;
    uint32_t spec_token = 0;
    id<MTLSharedEvent> host_gate = nil;
    uint64_t host_seq = 0;

    ~Impl() {
        drain();
        if (residency) {
            if (queue) [queue removeResidencySet:residency];
            [residency endResidency];
            [residency removeAllAllocations];
            [residency commit];
            residency = nil;
        }
    }

    void open_gate() { host_gate.signaledValue = host_seq; }
    void drain() {
        if (!pending) return;
        open_gate();
        (void)pending->wait(true);
        pending.reset();
    }
    std::unique_ptr<GpuEncoder> encode_step(gpu_ptr token, uint32_t pos, uint64_t gate);
    Result<uint32_t> run_step(uint32_t token, uint32_t pos, std::vector<float>* logits, bool speculate);

    Result<void> bind_all();
    Result<void> allocate_runtime();
    void encode_layer(GpuEncoder& e, uint32_t il, uint32_t pos);
    void encode_layer_batch(GpuEncoder& e, uint32_t il, uint32_t pos, uint32_t n_tok);
    void encode_moe_batch(GpuEncoder& e, const DecoderLayer& L, uint32_t n_tok, uint32_t xh);
    uint32_t moe_bn(uint32_t n_tok) const {
        return n_tok * cfg.n_expert_used / cfg.n_expert <= 40u ? kargs::kGemmBN32 : kargs::kGemmBN;
    }
    bool batchable() const;
    kargs::GemmDesc gemm(const TensorRef& w, gpu_ptr x, gpu_ptr y, uint32_t n_tok, gpu_ptr bias = 0,
                         bool accumulate = false, uint32_t flags = 0) const;
    kargs::GemmDesc grouped(const TensorRef& w, gpu_ptr x, gpu_ptr y, uint32_t n_tok, uint32_t x_div,
                            bool y_map) const;
    Result<uint32_t> finish(GpuEncoder& e, gpu_ptr x_last, std::vector<float>* logits, double wall0_ms);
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
    const size_t T = kPrefillChunk;
    const size_t slots = T * std::max(1u, c.n_expert_used);
    const size_t ff_rows = slots * c.n_ff;
    const size_t splits = std::max<size_t>(kMaxAttnSplits, T);
    const std::pair<gpu_ptr*, size_t> requests[] = {
        {&a.x, T * n},
        {&a.normed, T * n},
        {&a.q, T * q_dim},
        {&a.k, T * kv_dim},
        {&a.v, T * kv_dim},
        {&a.attn_out, T * q_dim},
        {&a.partial, size_t(c.n_head) * splits * (c.head_dim + 4)},
        {&a.gate, ff_rows},
        {&a.up, ff_rows},
        {&a.act, ff_rows},
        {&a.router_logits, T * std::max(1u, c.n_expert)},
        {&a.expert_ids, slots},
        {&a.expert_weights, slots},
        {&a.expert_out, c.n_expert ? slots * n : 1},
        {&a.row_map, slots},
        {&a.expert_off, size_t(c.n_expert) + 1},
        {&a.logits, c.n_vocab},
        {&a.token, T},
        {&a.argmax, 1},
        {&a.rope_inv_freq, std::max<size_t>(1, c.n_rot / 2)},
        {&a.moe_tiles, slots / kargs::kGemmBN32 + std::max<size_t>(1, c.n_expert) + 1},
        {&a.moe_indirect, 6},
    };
    size_t capacity = 0;
    for (const auto& r : requests) capacity += (r.second * sizeof(float) + kPoolAlign - 1) / kPoolAlign * kPoolAlign;
    pool = [device newBufferWithLength:capacity
                               options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!pool) return err("failed to reserve activation pool");
    allocator = std::make_unique<PoolAllocator>(capacity, kPoolAlign, opts.fit_policy);
    for (const auto& r : requests) {
        auto off = allocator->alloc(r.second * sizeof(float));
        if (!off) return off.error();
        *r.first = pool_addr(off.value());
    }
    if (c.n_rot > 0) {
        float* inv = reinterpret_cast<float*>(pool_host(a.rope_inv_freq));
        const float* rf = nullptr;
        if (rope_freqs.addr) {
            auto tf = file->tensor("rope_freqs.weight");
            if (tf) rf = reinterpret_cast<const float*>(file->data() + tf.value()->file_offset);
        }
        const uint32_t half_rot = c.n_rot / 2;
        for (uint32_t p = 0; p < half_rot; ++p) {
            double freq = std::pow(double(c.rope_base), -2.0 * double(p) / double(c.n_rot));
            if (rf) freq /= double(rf[p]);
            inv[p] = float(freq);
        }
    }

    tq = opts.kv_cache == KvCacheType::TQ4;
    const uint64_t kv_positions = (uint64_t(opts.max_ctx) + kargs::kKvPositionAlign - 1) / kargs::kKvPositionAlign * kargs::kKvPositionAlign;
    const uint64_t rows = kv_positions * c.n_head_kv;
    const uint64_t data_bytes = tq ? rows * c.head_dim / 2 : rows * c.head_dim * sizeof(uint16_t);
    const uint64_t scale_bytes = tq ? rows * sizeof(uint16_t) : 0;
    const uint64_t layer_bytes = data_bytes + scale_bytes;
    kv = [device newBufferWithLength:2 * layer_bytes * c.n_layer
                             options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!kv) return err("failed to reserve KV cache");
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

kargs::GemmDesc DecoderRunner::Impl::gemm(const TensorRef& w, gpu_ptr x, gpu_ptr y, uint32_t n_tok, gpu_ptr bias,
                                           bool accumulate, uint32_t flags) const {
    kargs::GemmDesc d{};
    d.flags = flags;
    d.w = w.addr;
    d.x = x;
    d.y = y;
    d.rows = uint32_t(w.dims[1]);
    d.cols = uint32_t(w.dims[0]);
    d.n_tok = n_tok;
    d.x_stride = d.cols;
    d.y_stride = d.rows;
    d.type = w.type;
    d.bias = bias;
    d.accumulate = accumulate;
    d.out_scale = accumulate ? cfg.residual_scale : 0.0f;
    return d;
}

kargs::GemmDesc DecoderRunner::Impl::grouped(const TensorRef& w, gpu_ptr x, gpu_ptr y, uint32_t n_tok,
                                              uint32_t x_div, bool y_map) const {
    kargs::GemmDesc d = gemm(w, x, y, n_tok);
    d.row_map = a.row_map;
    d.expert_off = a.expert_off;
    d.mat_stride = w.bytes / cfg.n_expert;
    d.n_mats = cfg.n_expert;
    d.x_div = x_div;
    d.y_map = y_map;
    d.moe_tiles = a.moe_tiles;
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
        d.rope_freqs = a.rope_inv_freq;
        d.n_rot = cfg.n_rot;
        d.rope_base = 0.0f;
    }
    return d;
}

void DecoderRunner::Impl::encode_norm(GpuEncoder& e, gpu_ptr x, gpu_ptr y, gpu_ptr w) {
    kargs::NormArgs n{};
    n.n = cfg.n_embd;
    n.eps = cfg.rms_eps;
    n.d[n.n_desc++] = {x, y, w, 0};
    const size_t len = offsetof(kargs::NormArgs, d) + sizeof(kargs::NormDesc);
    e.dispatch_raw(Kernel::RmsNorm, &n, len, {1}, {kNormThreads});
}

void DecoderRunner::Impl::encode_glu(GpuEncoder& e, uint32_t n_mats) {
    const kargs::GluArgs glu{a.gate, a.up, a.act, cfg.n_ff, cfg.n_ff, kargs::GLU_SWIGLU, 0, 0};
    const uint32_t items = (cfg.n_ff & 3u) == 0u ? (cfg.n_ff >> 2) : cfg.n_ff;
    e.dispatch(Kernel::Glu, glu, {groups(items, kEltThreads), n_mats}, {kEltThreads});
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
    const uint32_t head_threads = std::min(128u, std::max(32u, groups(c.head_dim, 32) * 32));
    e.dispatch_raw(Kernel::HeadNorm, &hn, offsetof(kargs::HeadNormArgs, d) + hn.n_desc * sizeof(kargs::HeadNormDesc),
                   {c.n_head + 2 * c.n_head_kv}, {head_threads});

    const uint32_t n_split = std::min(kMaxAttnSplits, groups(pos + 1, kPositionsPerSplit));
    const bool use_gqa = c.head_dim <= 128 && (c.n_head / c.n_head_kv) <= 4;
    const bool direct_out = !tq && n_split == 1;
    const kargs::AttnArgs at{a.q, k_cache[il], v_cache[il], a.partial, 0, 0, c.n_head, c.n_head_kv, c.head_dim,
                             pos, 0, 0, n_split, 0, 0, c.attn_scale, k_scale[il], v_scale[il], kv_mode, 0, 1, 0,
                             0, 0, direct_out ? a.attn_out : 0};
    if (use_gqa) {
        e.dispatch(Kernel::AttnDecodeGqa, at, {c.n_head_kv, n_split}, {kargs::kAttnThreads});
    } else {
        e.dispatch(Kernel::AttnDecode, at, {c.n_head, n_split}, {kargs::kAttnThreads});
    }
    if (!direct_out) {
        const kargs::AttnReduceArgs ar{a.partial, 0, 0, a.attn_out, c.head_dim, n_split, kv_mode, 0};
        e.dispatch(Kernel::AttnReduce, ar, {c.n_head}, {c.head_dim});
    }
    e.gemv({dense(L.wo, a.attn_out, a.x, 0, true)});

    encode_norm(e, a.x, a.normed, L.ffn_norm.addr);
    if (c.n_expert == 0) {
        if (L.gate.type == L.up.type && L.gate.dims == L.up.dims) {
            auto g = dense(L.gate, a.normed, a.act);
            g.w_up = L.up.addr;
            e.gemv({g});
        } else {
            e.gemv({dense(L.gate, a.normed, a.gate), dense(L.up, a.normed, a.up)});
            encode_glu(e, 1);
        }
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
    const uint32_t ws_items = (n & 3u) == 0u ? (n >> 2) : n;
    e.dispatch(Kernel::WeightedSum, ws, {groups(ws_items, kEltThreads)}, {kEltThreads});
}

void DecoderRunner::Impl::encode_layer_batch(GpuEncoder& e, uint32_t il, uint32_t pos, uint32_t T) {
    const auto& c = cfg;
    const auto& L = layers[il];
    const uint32_t n = c.n_embd, q_dim = c.n_head * c.head_dim, kv_dim = c.n_head_kv * c.head_dim;

    const bool hx = T > kargs::kGemmBN32 && (c.n_expert == 0 || moe_bn(T) == kargs::kGemmBN);
    const uint32_t xh = hx ? kargs::kGemmXHalf : 0;
    kargs::NormArgs na{n, c.rms_eps, 1, 0, {{a.x, a.normed, L.attn_norm.addr, hx}}};
    e.dispatch_raw(Kernel::RmsNorm, &na, offsetof(kargs::NormArgs, d) + sizeof(kargs::NormDesc), {1, T}, {kNormThreads});
    e.gemm({gemm(L.wq, a.normed, a.q, T, L.bq.addr, false, xh), gemm(L.wk, a.normed, a.k, T, L.bk.addr, false, xh),
            gemm(L.wv, a.normed, a.v, T, L.bv.addr, false, xh)});

    kargs::HeadNormArgs hn{};
    hn.n_desc = 3;
    hn.d[0] = head(a.q, 0, L.q_norm, 0, true, pos);
    hn.d[1] = head(a.k, c.n_head, L.k_norm, k_cache[il], true, pos);
    hn.d[2] = head(a.v, c.n_head + c.n_head_kv, TensorRef{}, v_cache[il], false, pos);
    hn.d[0].x_tok = q_dim;
    for (uint32_t i = 1; i < 3; ++i) {
        hn.d[i].x_tok = kv_dim;
        hn.d[i].cache_tok = tq ? kv_dim / 2 : kv_dim * sizeof(uint16_t);
        hn.d[i].scale_tok = c.n_head_kv * sizeof(uint16_t);
    }
    const uint32_t kv_mode = tq ? kargs::KVQ_TQ4 : kargs::KVQ_NONE;
    if (tq) {
        hn.d[0].tq = kargs::KVQ_ROTATE;
        hn.d[1].tq = kv_mode;
        hn.d[1].cache_scale = k_scale[il];
        hn.d[2].tq = kv_mode;
        hn.d[2].cache_scale = v_scale[il];
    }
    const uint32_t head_threads = 32;
    hn.n_tok = T;
    hn.tok_per_tg = kHeadTokPerGroup;
    e.dispatch_raw(Kernel::HeadNorm, &hn, offsetof(kargs::HeadNormArgs, d) + hn.n_desc * sizeof(kargs::HeadNormDesc),
                   {c.n_head + 2 * c.n_head_kv, groups(T, kHeadTokPerGroup)}, {head_threads});

    const bool flash_ok = !tq || (c.head_dim & (c.head_dim - 1)) == 0;
    void* flash_pipeline = flash_ok ? lib->attn_prefill_pipeline(c.head_dim) : nullptr;
    const bool flash = flash_pipeline != nullptr;
    const uint32_t n_split = flash || T * c.n_head >= kMinAttnGroups
                                 ? 1
                                 : std::min({kMaxAttnSplits, groups(pos + T, kPositionsPerSplit), kPrefillChunk / T});
    const bool direct_out = flash || (!tq && n_split == 1);
    kargs::AttnArgs at{a.q, k_cache[il], v_cache[il], a.partial, 0, 0, c.n_head, c.n_head_kv, c.head_dim,
                             pos, 0, 0, n_split, 0, 0, c.attn_scale, k_scale[il], v_scale[il], kv_mode, 0, T, 0,
                             0, 0, direct_out ? a.attn_out : 0};
    const uint32_t oh = flash && hx ? kargs::kGemmXHalf : 0;
    at.out_half = oh != 0;
    if (flash) {
        e.dispatch_pipeline(flash_pipeline, &at, sizeof(at), {groups(T, kargs::kAttnPrefillBQ), c.n_head},
                            {kargs::kAttnPrefillThreads}, true, KernelLibrary::attn_prefill_tg_bytes(c.head_dim));
    } else {
        e.dispatch(Kernel::AttnDecode, at, {c.n_head, n_split, T}, {kargs::kAttnThreads});
    }
    if (!direct_out) {
        const kargs::AttnReduceArgs ar{a.partial, 0, 0, a.attn_out, c.head_dim, n_split, kv_mode, c.n_head};
        e.dispatch(Kernel::AttnReduce, ar, {c.n_head * T}, {c.head_dim});
    }
    e.gemm({gemm(L.wo, a.attn_out, a.x, T, 0, true, oh)});

    kargs::NormArgs nf{n, c.rms_eps, 1, 0, {{a.x, a.normed, L.ffn_norm.addr, hx}}};
    e.dispatch_raw(Kernel::RmsNorm, &nf, offsetof(kargs::NormArgs, d) + sizeof(kargs::NormDesc), {1, T}, {kNormThreads});
    if (c.n_expert != 0) {
        encode_moe_batch(e, L, T, xh);
        return;
    }
    const bool fuse = hx && L.gate.type == L.up.type;
    if (fuse) {
        kargs::GemmDesc g = gemm(L.gate, a.normed, a.act, T, 0, false, xh);
        g.flags |= kargs::kGemmGlu | kargs::kGemmYHalf;
        g.mat_stride = L.up.addr - L.gate.addr;
        e.gemm({g});
    } else {
    e.gemm({gemm(L.gate, a.normed, a.gate, T, 0, false, xh), gemm(L.up, a.normed, a.up, T, 0, false, xh)});
    encode_glu(e, T);
    }
    e.gemm({gemm(L.down, a.act, a.x, T, 0, true, fuse ? xh : 0)});
}

void DecoderRunner::Impl::encode_moe_batch(GpuEncoder& e, const DecoderLayer& L, uint32_t T, uint32_t xh) {
    const auto& c = cfg;
    const uint32_t slots = T * c.n_expert_used;
    e.gemm({gemm(L.gate_inp, a.normed, a.router_logits, T, 0, false, xh)});
    const float w_scale = c.expert_weights_scale != 0.0f ? c.expert_weights_scale : 1.0f;
    const kargs::RouterArgs ra{a.router_logits, 0, a.expert_ids, a.expert_weights, c.n_expert, c.n_expert_used,
                               kargs::GATE_SOFTMAX, c.expert_weights_norm, w_scale, 0.0f};
    e.dispatch(Kernel::Router, ra, {T}, {groups(c.n_expert, 32) * 32});
    const bool same_gu = L.gate.type == L.up.type;
    const uint32_t bn = moe_bn(T);
    const uint32_t rt_ff = groups(c.n_ff, kargs::kGemmBM);
    const uint32_t rt_gu = same_gu ? 2 * rt_ff : rt_ff;
    const uint32_t rt_dn = groups(c.n_embd, kargs::kGemmBM);
    e.dispatch(Kernel::MoeGroup,
               kargs::MoeGroupArgs{a.expert_ids, a.expert_off, a.row_map, slots, c.n_expert, a.moe_tiles,
                                   a.moe_indirect, bn, rt_gu, rt_dn, 0},
               {1}, {kMoeGroupThreads});
    const size_t ind0 = size_t(a.moe_indirect - pool.gpuAddress);
    const size_t ind1 = ind0 + 3 * sizeof(uint32_t);
    auto g = grouped(L.gate, a.normed, a.gate, T, c.n_expert_used, false);
    auto u = grouped(L.up, a.normed, a.up, T, c.n_expert_used, false);
    g.flags = u.flags = xh;
    if (same_gu) {
        e.gemm_indirect({g, u}, (__bridge void*)pool, ind0, bn);
    } else {
        e.gemm_indirect({g}, (__bridge void*)pool, ind0, bn);
        e.gemm_indirect({u}, (__bridge void*)pool, ind0, bn);
    }
    encode_glu(e, slots);
    e.gemm_indirect({grouped(L.down, a.act, a.expert_out, T, 0, true)}, (__bridge void*)pool, ind1, bn);
    const kargs::WeightedSumArgs ws{a.expert_out, a.expert_weights, a.x, c.n_embd, c.n_expert_used, a.x,
                                    c.residual_scale, 0};
    const uint32_t ws_items = (c.n_embd & 3u) == 0u ? (c.n_embd >> 2) : c.n_embd;
    e.dispatch(Kernel::WeightedSum, ws, {groups(ws_items, kEltThreads), T}, {kEltThreads});
}

bool DecoderRunner::Impl::batchable() const {
    auto fits = [](const TensorRef& t) { return !t.addr || t.dims[0] % kargs::kGemmBK == 0; };
    for (const auto& L : layers) {
        for (const TensorRef* t : {&L.wq, &L.wk, &L.wv, &L.wo, &L.gate, &L.up, &L.down, &L.gate_inp}) {
            if (!fits(*t)) return false;
        }
    }
    return true;
}

Result<uint32_t> DecoderRunner::Impl::finish(GpuEncoder& e, gpu_ptr x_last, std::vector<float>* logits,
                                             double wall0_ms) {
    const auto& c = cfg;
    encode_norm(e, x_last, a.normed, output_norm.addr);
    e.gemv({dense(output, a.normed, a.logits)});
    e.dispatch(Kernel::Argmax, kargs::ArgmaxArgs{a.logits, a.argmax, c.n_vocab}, {1}, {kReduceThreads}, false);
    auto gpu_ms = e.commit_and_wait();
    if (!gpu_ms) return gpu_ms.error();
    timing.gpu_ms += gpu_ms.value();
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    timing.wall_ms = std::chrono::duration<double, std::milli>(now).count() - wall0_ms;
    if (logits) {
        const float* lp = reinterpret_cast<const float*>(pool_host(a.logits));
        const float inv = c.logit_scale != 0.0f ? 1.0f / c.logit_scale : 1.0f;
        logits->resize(c.n_vocab);
        for (uint32_t i = 0; i < c.n_vocab; ++i) (*logits)[i] = lp[i] * inv;
    }
    return uint32_t(*reinterpret_cast<const int32_t*>(pool_host(a.argmax)));
}

Result<uint32_t> DecoderRunner::prefill(const std::vector<uint32_t>& tokens, uint32_t pos, std::vector<float>* logits) {
    auto& m = *impl_;
    const auto& c = m.cfg;
    if (tokens.empty()) return err("empty prompt");
    if (uint64_t(pos) + tokens.size() > m.opts.max_ctx) return err("prompt exceeds max_ctx");
    m.drain();
    for (uint32_t t : tokens) {
        if (t >= c.n_vocab) return err("token id out of range");
    }
    if (!m.batchable()) {
        Result<uint32_t> r = err("empty prompt");
        for (uint32_t t : tokens) {
            r = m.run_step(t, pos++, logits, false);
            if (!r) return r;
        }
        return r;
    }
    const double wall0 =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    m.timing.gpu_ms = 0;
    const uint32_t n = c.n_embd;
    int32_t* ids = reinterpret_cast<int32_t*>(m.pool_host(m.a.token));
    @autoreleasepool {
        for (size_t off = 0; off < tokens.size(); off += kPrefillChunk) {
            const uint32_t T = uint32_t(std::min<size_t>(kPrefillChunk, tokens.size() - off));
            for (uint32_t i = 0; i < T; ++i) ids[i] = int32_t(tokens[off + i]);
            GpuEncoder e(*m.lib);
            e.dispatch(Kernel::GetRow,
                       kargs::GetRowArgs{m.tok_embd.addr, m.a.token, m.a.x, m.tok_embd.type, n, c.embedding_scale},
                       {groups(n / 16, 64), T}, {64});
            for (uint32_t il = 0; il < c.n_layer; ++il) {
                m.encode_layer_batch(e, il, pos, T);
                if ((il + 1) % kLayersPerSubmit == 0) e.flush();
            }
            pos += T;
            if (off + T == tokens.size()) {
                return m.finish(e, m.a.x + uint64_t(T - 1) * n * sizeof(float), logits, wall0);
            }
            auto gpu_ms = e.commit_and_wait();
            if (!gpu_ms) return gpu_ms.error();
            m.timing.gpu_ms += gpu_ms.value();
        }
    }
    return err("unreachable");
}

std::unique_ptr<GpuEncoder> DecoderRunner::Impl::encode_step(gpu_ptr token, uint32_t pos, uint64_t gate) {
    const auto& c = cfg;
    auto e = std::make_unique<GpuEncoder>(*lib);
    const uint32_t n = c.n_embd;
    e->dispatch(Kernel::GetRow, kargs::GetRowArgs{tok_embd.addr, token, a.x, tok_embd.type, n, c.embedding_scale},
                {groups(n / 16, 64)}, {64});
    for (uint32_t il = 0; il < c.n_layer; ++il) {
        encode_layer(*e, il, pos);
        if (il == 0 || (il + 1) % kLayersPerSubmit == 0) e->flush();
    }
    if (gate) e->flush((__bridge void*)host_gate, gate);
    encode_norm(*e, a.x, a.normed, output_norm.addr);
    e->gemv({dense(output, a.normed, a.logits)});
    e->dispatch(Kernel::Argmax, kargs::ArgmaxArgs{a.logits, a.argmax, c.n_vocab}, {1}, {kReduceThreads}, false);
    e->commit();
    return e;
}

Result<uint32_t> DecoderRunner::Impl::run_step(uint32_t token, uint32_t pos, std::vector<float>* logits,
                                               bool speculate) {
    const auto& c = cfg;
    if (pos >= opts.max_ctx) return err("position exceeds max_ctx");
    if (token >= c.n_vocab) return err("token id out of range");
    const auto wall0 = std::chrono::steady_clock::now();

    uint32_t next = 0;
    @autoreleasepool {
        if (!(pending && spec_pos == pos && spec_token == token)) {
            drain();
            *reinterpret_cast<int32_t*>(pool_host(a.token)) = int32_t(token);
            pending = encode_step(a.token, pos, 0);
        }
        auto cur = std::move(pending);
        if (speculate && pos + 1 < opts.max_ctx) {
            spec_pos = pos + 1;
            pending = encode_step(a.argmax, spec_pos, ++host_seq);
        }
        auto gpu_ms = cur->wait(true);
        if (!gpu_ms) {
            drain();
            return gpu_ms.error();
        }
        timing.gpu_ms = gpu_ms.value();

        if (logits) {
            const float* lp = reinterpret_cast<const float*>(pool_host(a.logits));
            const float inv = c.logit_scale != 0.0f ? 1.0f / c.logit_scale : 1.0f;
            logits->resize(c.n_vocab);
            for (uint32_t i = 0; i < c.n_vocab; ++i) (*logits)[i] = lp[i] * inv;
        }
        next = uint32_t(*reinterpret_cast<const int32_t*>(pool_host(a.argmax)));
        spec_token = next;
        open_gate();
        timing.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0).count();
    }
    return next;
}

Result<uint32_t> DecoderRunner::step(uint32_t token, uint32_t pos, std::vector<float>* logits) {
    return impl_->run_step(token, pos, logits, true);
}

DecoderRunner::DecoderRunner() : impl_(std::make_unique<Impl>()) {}
DecoderRunner::~DecoderRunner() = default;

const DecoderConfig& DecoderRunner::config() const { return impl_->cfg; }
const Inkling2StepTiming& DecoderRunner::last_timing() const { return impl_->timing; }
PoolStats DecoderRunner::pool_stats() const { return impl_->allocator->stats(); }
void DecoderRunner::reset() {
    impl_->drain();
    std::memset(impl_->kv.contents, 0, impl_->kv.length);
}

Result<std::unique_ptr<DecoderRunner>> DecoderRunner::create(const std::string& path, const Inkling2Options& opts) {
    @autoreleasepool {
    if (opts.max_ctx == 0) return err("max_ctx must be positive");
    auto r = std::unique_ptr<DecoderRunner>(new DecoderRunner());
    auto& m = *r->impl_;
    m.opts = opts;
    auto f = GgufFile::open(path, false);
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
    m.host_gate = [m.device newSharedEvent];
    auto lib = KernelLibrary::create((__bridge void*)m.device, (__bridge void*)m.queue);
    if (!lib) return lib.error();
    m.lib = std::move(lib.value());

    auto buffers = map_gguf_weights(m.device, *m.file);
    if (!buffers) return buffers.error();
    m.weight_buffers = std::move(buffers.value());
    if (auto s = m.bind_all(); !s) return s.error();
    if (auto s = m.allocate_runtime(); !s) return s.error();
    m.file->release_metadata();
    auto resident = m.weight_buffers;
    resident.push_back(m.pool);
    resident.push_back(m.kv);
    auto set = make_residency(m.device, m.queue, resident);
    if (!set) return set.error();
    m.residency = set.value();
    return r;
    }
}

}  // namespace sillycon
