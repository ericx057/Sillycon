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

#include "test_framework.h"

#include "sillycon/memory/pool_allocator.h"
#include "sillycon/metal/kernel_args.h"
#include "sillycon/metal/kernel_library.h"

#import <Metal/Metal.h>

#include <cmath>
#include <cstring>
#include <memory>
#include <random>

using namespace sillycon;

namespace {

struct Gpu {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    std::unique_ptr<KernelLibrary> lib;
    std::vector<id<MTLBuffer>> buffers;

    Gpu() {
        auto l = KernelLibrary::create((__bridge void*)device, (__bridge void*)queue);
        if (!l) fprintf(stderr, "KernelLibrary::create error: %s\n", l.error().message.c_str());
        REQUIRE(l);
        lib = std::move(l.value());
    }

    template <class T>
    id<MTLBuffer> buffer(const std::vector<T>& data) {
        id<MTLBuffer> b = [device newBufferWithLength:std::max<size_t>(16, data.size() * sizeof(T))
                                              options:MTLResourceStorageModeShared];
        std::memcpy(b.contents, data.data(), data.size() * sizeof(T));
        buffers.push_back(b);
        return b;
    }

    void run(const std::function<void(GpuEncoder&)>& encode) {
        MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
        id<MTLResidencySet> set = [device newResidencySetWithDescriptor:d error:nil];
        for (id<MTLBuffer> b : buffers) [set addAllocation:b];
        [set commit];
        [queue addResidencySet:set];
        GpuEncoder e(*lib);
        encode(e);
        auto r = e.commit_and_wait();
        [queue removeResidencySet:set];
        REQUIRE(r);
    }
};

const float* host(id<MTLBuffer> b) { return static_cast<const float*>(b.contents); }

std::vector<float> random_floats(std::mt19937& rng, size_t n) {
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = u(rng);
    return v;
}

std::vector<uint8_t> quantize_q8_0(const std::vector<float>& w, std::vector<float>& dequant) {
    std::vector<uint8_t> out;
    dequant.resize(w.size());
    for (size_t b = 0; b < w.size() / 32; ++b) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(w[b * 32 + i]));
        const __fp16 d = __fp16(amax / 127.0f);
        const uint8_t* dp = reinterpret_cast<const uint8_t*>(&d);
        out.insert(out.end(), dp, dp + 2);
        for (int i = 0; i < 32; ++i) {
            const int8_t q = int8_t(std::lround(float(d) == 0 ? 0 : w[b * 32 + i] / float(d)));
            out.push_back(uint8_t(q));
            dequant[b * 32 + i] = float(q) * float(d);
        }
    }
    return out;
}

std::vector<uint8_t> random_mxfp4(std::mt19937& rng, uint32_t rows, uint32_t cols, std::vector<float>& deq) {
    const float e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    std::vector<uint8_t> w;
    for (uint32_t b = 0; b < rows * (cols / 32); ++b) {
        const uint8_t e = uint8_t(120 + rng() % 10);
        w.push_back(e);
        const float scale = std::ldexp(1.0f, int(e) - 127);
        std::vector<float> vals(32);
        for (uint32_t j = 0; j < 16; ++j) {
            const uint8_t lo = rng() & 0xF, hi = rng() & 0xF;
            w.push_back(uint8_t(lo | (hi << 4)));
            vals[j] = (lo & 8 ? -1.0f : 1.0f) * e2m1[lo & 7] * scale;
            vals[j + 16] = (hi & 8 ? -1.0f : 1.0f) * e2m1[hi & 7] * scale;
        }
        deq.insert(deq.end(), vals.begin(), vals.end());
    }
    return w;
}

void check_gemm(uint32_t type, uint32_t rows, uint32_t cols, uint32_t n_tok) {
    Gpu g;
    std::mt19937 rng(rows * 7 + n_tok);
    std::vector<float> deq;
    std::vector<uint8_t> w;
    if (type == kargs::W_F32) {
        deq = random_floats(rng, size_t(rows) * cols);
        w.resize(deq.size() * sizeof(float));
        std::memcpy(w.data(), deq.data(), w.size());
    } else {
        w = type == kargs::W_Q8_0 ? quantize_q8_0(random_floats(rng, size_t(rows) * cols), deq)
                                  : random_mxfp4(rng, rows, cols, deq);
    }
    const uint32_t x_stride = cols + 32, y_stride = rows + 8;
    const auto x = random_floats(rng, size_t(n_tok) * x_stride);
    const auto bias = random_floats(rng, rows);
    const auto y0 = random_floats(rng, size_t(n_tok) * y_stride);
    id<MTLBuffer> wb = g.buffer(w), xb = g.buffer(x), bb = g.buffer(bias), yb = g.buffer(y0);
    kargs::GemmDesc d{};
    d.w = wb.gpuAddress;
    d.x = xb.gpuAddress;
    d.y = yb.gpuAddress;
    d.bias = bb.gpuAddress;
    d.rows = rows;
    d.cols = cols;
    d.n_tok = n_tok;
    d.x_stride = x_stride;
    d.y_stride = y_stride;
    d.accumulate = 1;
    d.out_scale = 0.5f;
    d.type = type;
    g.run([&](GpuEncoder& e) { e.gemm({d}); });
    for (uint32_t t = 0; t < n_tok; ++t) {
        for (uint32_t r = 0; r < y_stride; ++r) {
            const size_t i = size_t(t) * y_stride + r;
            if (r >= rows) {
                REQUIRE(host(yb)[i] == y0[i]);
                continue;
            }
            double dot = 0;
            for (uint32_t c = 0; c < cols; ++c) dot += deq[size_t(r) * cols + c] * x[size_t(t) * x_stride + c];
            REQUIRE_NEAR(host(yb)[i], y0[i] + (dot + bias[r]) * 0.5, 1e-2 * (1 + std::fabs(dot)));
        }
    }
}

}  // namespace

TEST_CASE(gemm_q8_and_mxfp4_partial_tiles) {
    check_gemm(kargs::W_Q8_0, 100, 96, 37);
    check_gemm(kargs::W_MXFP4, 64, 128, 32);
    check_gemm(kargs::W_MXFP4, 130, 64, 5);
    check_gemm(kargs::W_F32, 32, 1024, 70);
}

TEST_CASE(moe_group_and_grouped_gemm) {
    Gpu g;
    std::mt19937 rng(11);
    const uint32_t n_expert = 5, k = 2, n_tok = 70, rows = 72, cols = 64, slots = n_tok * k;
    std::vector<float> deq;
    const auto w = quantize_q8_0(random_floats(rng, size_t(n_expert) * rows * cols), deq);
    std::vector<int32_t> ids(slots);
    for (uint32_t t = 0; t < n_tok; ++t) {
        ids[t * k] = int32_t(rng() % n_expert);
        ids[t * k + 1] = int32_t((ids[t * k] + 1 + rng() % (n_expert - 1)) % n_expert);
    }
    const auto x = random_floats(rng, size_t(n_tok) * cols);
    const auto xc = random_floats(rng, size_t(slots) * cols);
    id<MTLBuffer> wb = g.buffer(w), xb = g.buffer(x), xcb = g.buffer(xc), ib = g.buffer(ids);
    id<MTLBuffer> ob = g.buffer(std::vector<uint32_t>(n_expert + 1)), mb = g.buffer(std::vector<uint32_t>(slots));
    id<MTLBuffer> gb = g.buffer(std::vector<float>(size_t(slots) * rows));
    id<MTLBuffer> sb = g.buffer(std::vector<float>(size_t(slots) * rows));
    kargs::GemmDesc d{};
    d.w = wb.gpuAddress;
    d.row_map = mb.gpuAddress;
    d.expert_off = ob.gpuAddress;
    d.mat_stride = w.size() / n_expert;
    d.n_mats = n_expert;
    d.rows = rows;
    d.cols = cols;
    d.n_tok = n_tok;
    d.x_stride = cols;
    d.y_stride = rows;
    d.type = kargs::W_Q8_0;
    kargs::GemmDesc gather = d, scatter = d;
    gather.x = xb.gpuAddress;
    gather.y = gb.gpuAddress;
    gather.x_div = k;
    scatter.x = xcb.gpuAddress;
    scatter.y = sb.gpuAddress;
    scatter.y_map = 1;
    g.run([&](GpuEncoder& e) {
        e.dispatch(Kernel::MoeGroup, kargs::MoeGroupArgs{ib.gpuAddress, ob.gpuAddress, mb.gpuAddress, slots, n_expert},
                   {1}, {64});
        e.gemm({gather, scatter});
    });
    const auto* off = static_cast<const uint32_t*>(ob.contents);
    const auto* map = static_cast<const uint32_t*>(mb.contents);
    REQUIRE(off[0] == 0 && off[n_expert] == slots);
    std::vector<bool> seen(slots);
    for (uint32_t e = 0; e < n_expert; ++e) {
        for (uint32_t i = off[e]; i < off[e + 1]; ++i) {
            const uint32_t s = map[i];
            REQUIRE(s < slots && !seen[s] && uint32_t(ids[s]) == e);
            seen[s] = true;
            for (uint32_t r = 0; r < rows; ++r) {
                const float* wr = deq.data() + (size_t(e) * rows + r) * cols;
                double dg = 0, ds = 0;
                for (uint32_t c = 0; c < cols; ++c) {
                    dg += wr[c] * x[size_t(s / k) * cols + c];
                    ds += wr[c] * xc[size_t(i) * cols + c];
                }
                REQUIRE_NEAR(host(gb)[size_t(i) * rows + r], dg, 1e-2 * (1 + std::fabs(dg)));
                REQUIRE_NEAR(host(sb)[size_t(s) * rows + r], ds, 1e-2 * (1 + std::fabs(ds)));
            }
        }
    }
}

TEST_CASE(pool_first_fit_vs_best_fit_placement) {
    for (auto policy : {FitPolicy::FirstFit, FitPolicy::BestFit}) {
        PoolAllocator p(1024, 64, policy);
        auto a = p.alloc(256), b = p.alloc(64), c = p.alloc(128), d = p.alloc(64);
        REQUIRE(a && b && c && d);
        REQUIRE(p.free(a.value()));
        REQUIRE(p.free(c.value()));
        auto e = p.alloc(100);
        REQUIRE(e);
        REQUIRE(e.value() == (policy == FitPolicy::FirstFit ? a.value() : c.value()));
        REQUIRE(!p.free(a.value() + 1));
        REQUIRE(!p.alloc(4096));
    }
}

TEST_CASE(pool_coalesces_and_resets) {
    PoolAllocator p(512, 64, FitPolicy::FirstFit);
    auto a = p.alloc(128), b = p.alloc(128), c = p.alloc(128);
    REQUIRE(a && b && c);
    REQUIRE(p.free(b.value()));
    REQUIRE(p.free(a.value()));
    REQUIRE(p.stats().free_ranges == 2);
    REQUIRE(p.alloc(256).value() == 0);
    p.reset();
    REQUIRE(p.stats().used == 0);
    REQUIRE(p.stats().largest_free == 512);
}

TEST_CASE(gemv_q8_bias_accumulate_and_expert_ids) {
    Gpu g;
    std::mt19937 rng(7);
    const uint32_t rows = 96, cols = 256, mats = 3;
    std::vector<float> deq;
    const auto wf = random_floats(rng, size_t(mats) * rows * cols);
    const auto wq = quantize_q8_0(wf, deq);
    const auto x = random_floats(rng, cols);
    const auto bias = random_floats(rng, rows);
    const auto y0 = random_floats(rng, rows);
    const std::vector<int32_t> ids = {2, 0};
    const float out_scale = 0.5f;
    id<MTLBuffer> wb = g.buffer(wq), xb = g.buffer(x), bb = g.buffer(bias), yb = g.buffer(y0);
    id<MTLBuffer> ib = g.buffer(ids), mb = g.buffer(std::vector<float>(ids.size() * rows));

    kargs::GemvDesc acc{};
    acc.w = wb.gpuAddress;
    acc.x = xb.gpuAddress;
    acc.y = yb.gpuAddress;
    acc.rows = rows;
    acc.cols = cols;
    acc.type = kargs::W_Q8_0;
    acc.n_mats = 1;
    acc.bias = bb.gpuAddress;
    acc.accumulate = 1;
    acc.out_scale = out_scale;
    kargs::GemvDesc sel = acc;
    sel.y = mb.gpuAddress;
    sel.bias = 0;
    sel.accumulate = 0;
    sel.out_scale = 0;
    sel.ids = ib.gpuAddress;
    sel.n_mats = uint32_t(ids.size());
    sel.mat_stride = wq.size() / mats;
    sel.y_stride = rows;
    g.run([&](GpuEncoder& e) { e.gemv({acc, sel}); });

    for (uint32_t r = 0; r < rows; ++r) {
        double dot0 = 0;
        for (uint32_t c = 0; c < cols; ++c) dot0 += deq[size_t(r) * cols + c] * x[c];
        REQUIRE_NEAR(host(yb)[r], y0[r] + (dot0 + bias[r]) * out_scale, 2e-3);
        for (size_t m = 0; m < ids.size(); ++m) {
            double dot = 0;
            for (uint32_t c = 0; c < cols; ++c) dot += deq[(size_t(ids[m]) * rows + r) * cols + c] * x[c];
            REQUIRE_NEAR(host(mb)[m * rows + r], dot, 2e-3);
        }
    }
}

TEST_CASE(gemv_mxfp4_matches_dequantized_reference) {
    Gpu g;
    std::mt19937 rng(3);
    const float e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint32_t rows = 40, cols = 96, blocks = cols / 32;
    std::vector<uint8_t> w;
    std::vector<float> deq;
    for (uint32_t b = 0; b < rows * blocks; ++b) {
        const uint8_t e = uint8_t(120 + rng() % 10);
        w.push_back(e);
        const float scale = std::ldexp(1.0f, int(e) - 127);
        std::vector<float> vals(32);
        for (uint32_t j = 0; j < 16; ++j) {
            const uint8_t lo = rng() & 0xF, hi = rng() & 0xF;
            w.push_back(uint8_t(lo | (hi << 4)));
            vals[j] = (lo & 8 ? -1.0f : 1.0f) * e2m1[lo & 7] * scale;
            vals[j + 16] = (hi & 8 ? -1.0f : 1.0f) * e2m1[hi & 7] * scale;
        }
        deq.insert(deq.end(), vals.begin(), vals.end());
    }
    const auto x = random_floats(rng, cols);
    id<MTLBuffer> wb = g.buffer(w), xb = g.buffer(x), yb = g.buffer(std::vector<float>(rows));
    kargs::GemvDesc d{};
    d.w = wb.gpuAddress;
    d.x = xb.gpuAddress;
    d.y = yb.gpuAddress;
    d.rows = rows;
    d.cols = cols;
    d.type = kargs::W_MXFP4;
    d.n_mats = 1;
    g.run([&](GpuEncoder& e) { e.gemv({d}); });
    for (uint32_t r = 0; r < rows; ++r) {
        double dot = 0;
        for (uint32_t c = 0; c < cols; ++c) dot += deq[size_t(r) * cols + c] * x[c];
        REQUIRE_NEAR(host(yb)[r], dot, 1e-3 * (1 + std::fabs(dot)));
    }
}

TEST_CASE(head_norm_rms_weight_and_rope_styles) {
    Gpu g;
    std::mt19937 rng(11);
    const uint32_t hd = 64, n_heads = 2, n_rot = 48, pos = 37;
    const float base = 10000.0f, eps = 1e-6f;
    const auto x = random_floats(rng, size_t(hd) * n_heads * 2);
    const auto w = random_floats(rng, hd);
    std::vector<float> freqs(n_rot / 2);
    for (auto& f : freqs) f = 1.0f + std::fabs(random_floats(rng, 1)[0]);
    id<MTLBuffer> xb = g.buffer(x), wb = g.buffer(w), fb = g.buffer(freqs);
    id<MTLBuffer> cb = g.buffer(std::vector<__fp16>(x.size()));

    kargs::HeadNormArgs a{};
    a.n_desc = 2;
    for (uint32_t i = 0; i < 2; ++i) {
        auto& d = a.d[i];
        d.x = xb.gpuAddress + i * n_heads * hd * sizeof(float);
        d.cache = i == 1 ? cb.gpuAddress + n_heads * hd * sizeof(__fp16) : 0;
        d.head0 = i * n_heads;
        d.head_dim = hd;
        d.mode = i == 0 ? kargs::HN_RMS : kargs::HN_NONE;
        d.param = eps;
        d.post_scale = 1.0f;
        d.pos = pos;
        d.weight = i == 0 ? wb.gpuAddress : 0;
        d.rope_freqs = i == 1 ? fb.gpuAddress : 0;
        d.n_rot = n_rot;
        d.rope_base = base;
        d.rope_style = i == 0 ? kargs::ROPE_NEOX : kargs::ROPE_NORMAL;
    }
    g.run([&](GpuEncoder& e) { e.dispatch(Kernel::HeadNorm, a, {2 * n_heads}, {128}); });

    for (uint32_t i = 0; i < 2; ++i) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* in = x.data() + (i * n_heads + h) * hd;
            std::vector<double> v(in, in + hd);
            if (i == 0) {
                double ss = 0;
                for (double t : v) ss += t * t;
                const double f = 1.0 / std::sqrt(ss / hd + eps);
                for (uint32_t k = 0; k < hd; ++k) v[k] *= f * w[k];
            }
            for (uint32_t p = 0; p < n_rot / 2; ++p) {
                const uint32_t i0 = i == 0 ? p : 2 * p, i1 = i == 0 ? p + n_rot / 2 : 2 * p + 1;
                double theta = pos * std::pow(double(base), -2.0 * p / n_rot);
                if (i == 1) theta /= freqs[p];
                const double r0 = v[i0] * std::cos(theta) - v[i1] * std::sin(theta);
                v[i1] = v[i0] * std::sin(theta) + v[i1] * std::cos(theta);
                v[i0] = r0;
            }
            for (uint32_t k = 0; k < hd; ++k) {
                const size_t idx = (i * n_heads + h) * hd + k;
                REQUIRE_NEAR(host(xb)[idx], v[k], 1e-3);
                if (i == 1) REQUIRE_NEAR(float(static_cast<const __fp16*>(cb.contents)[idx]), v[k], 2e-3);
            }
        }
    }
}

TEST_CASE(tq4_kv_cache_attention_matches_float) {
    Gpu g;
    std::mt19937 rng(5);
    const uint32_t hd = 128, n_pos = 5, n_head = 4, n_kv = 2, n_split = 2, kv_dim = n_kv * hd;
    const auto q = random_floats(rng, size_t(hd) * n_head);
    const auto k = random_floats(rng, size_t(kv_dim) * n_pos);
    const auto v = random_floats(rng, size_t(kv_dim) * n_pos);
    id<MTLBuffer> qb = g.buffer(q), kb = g.buffer(k), vb = g.buffer(v);
    id<MTLBuffer> kc = g.buffer(std::vector<uint8_t>(n_pos * kv_dim / 2));
    id<MTLBuffer> vc = g.buffer(std::vector<uint8_t>(n_pos * kv_dim / 2));
    id<MTLBuffer> ks = g.buffer(std::vector<__fp16>(n_pos * n_kv)), vs = g.buffer(std::vector<__fp16>(n_pos * n_kv));
    id<MTLBuffer> part = g.buffer(std::vector<float>(n_head * n_split * (hd + 4)));
    id<MTLBuffer> out = g.buffer(std::vector<float>(n_head * hd));
    const float scale = 1.0f / std::sqrt(float(hd));

    g.run([&](GpuEncoder& e) {
        for (uint32_t p = 0; p < n_pos; ++p) {
            const bool last = p == n_pos - 1;
            kargs::HeadNormArgs a{};
            a.n_desc = last ? 3 : 2;
            for (uint32_t i = 0; i < a.n_desc; ++i) {
                auto& d = a.d[i];
                const bool is_q = i == 2;
                d.x = is_q ? qb.gpuAddress : (i == 0 ? kb : vb).gpuAddress + p * kv_dim * sizeof(float);
                d.cache = is_q ? 0 : (i == 0 ? kc : vc).gpuAddress + p * kv_dim / 2;
                d.cache_scale = is_q ? 0 : (i == 0 ? ks : vs).gpuAddress + p * n_kv * sizeof(__fp16);
                d.head0 = i * n_kv;
                d.head_dim = hd;
                d.mode = kargs::HN_NONE;
                d.post_scale = 1.0f;
                d.tq = is_q ? kargs::KVQ_ROTATE : kargs::KVQ_TQ4;
            }
            e.dispatch(Kernel::HeadNorm, a, {2 * n_kv + (last ? n_head : 0)}, {128});
        }
        const kargs::AttnArgs at{qb.gpuAddress, kc.gpuAddress, vc.gpuAddress, part.gpuAddress, 0, 0, n_head, n_kv, hd,
                                 n_pos - 1, 0, 0, n_split, 0, 0, scale, ks.gpuAddress, vs.gpuAddress, kargs::KVQ_TQ4, 0};
        e.dispatch(Kernel::AttnDecode, at, {n_head, n_split}, {kargs::kAttnThreads});
        const kargs::AttnReduceArgs ar{part.gpuAddress, 0, 0, out.gpuAddress, hd, n_split, kargs::KVQ_TQ4, 0};
        e.dispatch(Kernel::AttnReduce, ar, {n_head}, {hd});
    });

    for (uint32_t h = 0; h < n_head; ++h) {
        const uint32_t kvh = h / (n_head / n_kv);
        std::vector<double> w(n_pos);
        double m = -1e30, l = 0;
        for (uint32_t p = 0; p < n_pos; ++p) {
            double s = 0;
            for (uint32_t i = 0; i < hd; ++i) s += double(q[h * hd + i]) * k[p * kv_dim + kvh * hd + i];
            w[p] = s * scale;
            m = std::max(m, w[p]);
        }
        for (auto& x : w) l += (x = std::exp(x - m));
        double err = 0, norm = 0;
        for (uint32_t i = 0; i < hd; ++i) {
            double o = 0;
            for (uint32_t p = 0; p < n_pos; ++p) o += w[p] / l * v[p * kv_dim + kvh * hd + i];
            const double d = host(out)[h * hd + i] - o;
            err += d * d;
            norm += o * o;
        }
        REQUIRE(std::sqrt(err / norm) < 0.15);
    }
}

TEST_CASE(router_softmax_topk_normalized) {
    Gpu g;
    const std::vector<float> logits = {0.1f, 2.0f, -1.0f, 1.5f, 0.3f, 2.0f, -0.5f, 0.0f};
    const uint32_t k = 3;
    id<MTLBuffer> lb = g.buffer(logits), ib = g.buffer(std::vector<int32_t>(k)), wb = g.buffer(std::vector<float>(k));
    const kargs::RouterArgs ra{lb.gpuAddress, 0, ib.gpuAddress, wb.gpuAddress, uint32_t(logits.size()), k,
                               kargs::GATE_SOFTMAX, 1, 1.0f, 0.0f};
    g.run([&](GpuEncoder& e) { e.dispatch(Kernel::Router, ra, {1}, {32}); });
    const int32_t* ids = static_cast<const int32_t*>(ib.contents);
    REQUIRE(ids[0] == 1 && ids[1] == 5 && ids[2] == 3);
    const double e2 = std::exp(2.0), e15 = std::exp(1.5), sum = 2 * e2 + e15;
    REQUIRE_NEAR(host(wb)[0], e2 / sum, 1e-5);
    REQUIRE_NEAR(host(wb)[2], e15 / sum, 1e-5);
}

TEST_CASE(router_large_expert_count_multi_simdgroup) {
    Gpu g;
    std::mt19937 rng(42);
    const uint32_t n_expert = 128, k = 8;
    const auto logits = random_floats(rng, n_expert);
    id<MTLBuffer> lb = g.buffer(logits), ib = g.buffer(std::vector<int32_t>(k)), wb = g.buffer(std::vector<float>(k));
    const kargs::RouterArgs ra{lb.gpuAddress, 0, ib.gpuAddress, wb.gpuAddress, n_expert, k,
                               kargs::GATE_SOFTMAX, 1, 1.0f, 0.0f};
    g.run([&](GpuEncoder& e) { e.dispatch(Kernel::Router, ra, {1}, {128}); });
    std::vector<uint32_t> order(n_expert);
    for (uint32_t i = 0; i < n_expert; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    });
    const int32_t* ids = static_cast<const int32_t*>(ib.contents);
    double mx = logits[order[0]], denom = 0.0, top_sum = 0.0;
    for (float v : logits) denom += std::exp(double(v) - mx);
    for (uint32_t i = 0; i < k; ++i) {
        REQUIRE(uint32_t(ids[i]) == order[i]);
        top_sum += std::exp(double(logits[order[i]]) - mx) / denom;
    }
    for (uint32_t i = 0; i < k; ++i) {
        const double expected = (std::exp(double(logits[order[i]]) - mx) / denom) / top_sum;
        REQUIRE_NEAR(host(wb)[i], expected, 1e-5);
    }
}

TEST_CASE(attn_prefill_fused_and_decode_gqa_match_reference) {
    for (uint32_t hd : {64u, 128u}) {
        Gpu g;
        std::mt19937 rng(100 + hd);
        const uint32_t n_head = 8, n_kv = 2, T = 45, kv_dim = n_kv * hd;
        const auto q = random_floats(rng, size_t(T) * n_head * hd);
        const auto kf = random_floats(rng, size_t(T) * kv_dim);
        const auto vf = random_floats(rng, size_t(T) * kv_dim);
        std::vector<__fp16> kh(kf.size()), vh(vf.size());
        for (size_t i = 0; i < kf.size(); ++i) { kh[i] = __fp16(kf[i]); vh[i] = __fp16(vf[i]); }
        id<MTLBuffer> qb = g.buffer(q), kb = g.buffer(kh), vb = g.buffer(vh);
        id<MTLBuffer> part = g.buffer(std::vector<float>(size_t(T) * n_head * (hd + 4)));
        id<MTLBuffer> out_pre = g.buffer(std::vector<float>(size_t(T) * n_head * hd));
        id<MTLBuffer> out_dec = g.buffer(std::vector<float>(size_t(n_head) * hd));
        const float scale = 1.0f / std::sqrt(float(hd));

        void* fp = g.lib->attn_prefill_pipeline(hd);
        REQUIRE(fp != nullptr);
        kargs::AttnArgs at_pre{qb.gpuAddress, kb.gpuAddress, vb.gpuAddress, part.gpuAddress, 0, 0, n_head, n_kv, hd,
                               0, 0, 0, 1, 0, 0, scale, 0, 0, 0, 0, T, 0, 0, 0, out_pre.gpuAddress};
        const uint32_t last_pos = T - 1, n_split = 2;
        kargs::AttnArgs at_dec{qb.gpuAddress + uint64_t(last_pos) * n_head * hd * sizeof(float), kb.gpuAddress,
                               vb.gpuAddress, part.gpuAddress, 0, 0, n_head, n_kv, hd, last_pos, 0, 0, n_split, 0, 0,
                               scale, 0, 0, 0, 0, 1, 0, 0, 0, 0};
        kargs::AttnReduceArgs ar{part.gpuAddress, 0, 0, out_dec.gpuAddress, hd, n_split, 0, 0};
        g.run([&](GpuEncoder& e) {
            e.dispatch_pipeline(fp, &at_pre, sizeof(at_pre), {(T + kargs::kAttnPrefillBQ - 1) / kargs::kAttnPrefillBQ, n_head},
                                {kargs::kAttnPrefillThreads}, true, KernelLibrary::attn_prefill_tg_bytes(hd));
            e.dispatch(Kernel::AttnDecodeGqa, at_dec, {n_kv, n_split}, {kargs::kAttnThreads});
            e.dispatch(Kernel::AttnReduce, ar, {n_head}, {hd});
        });

        for (uint32_t t : {0u, 17u, T - 1}) {
            for (uint32_t h = 0; h < n_head; ++h) {
                const uint32_t kvh = h / (n_head / n_kv);
                std::vector<double> scores(t + 1);
                double mx = -1e30, sum = 0.0;
                for (uint32_t p = 0; p <= t; ++p) {
                    double s = 0.0;
                    for (uint32_t d = 0; d < hd; ++d) {
                        s += double(q[(size_t(t) * n_head + h) * hd + d]) * double(float(kh[size_t(p) * kv_dim + kvh * hd + d]));
                    }
                    scores[p] = s * scale;
                    mx = std::max(mx, scores[p]);
                }
                for (auto& sc : scores) sum += (sc = std::exp(sc - mx));
                for (uint32_t d = 0; d < hd; ++d) {
                    double ref = 0.0;
                    for (uint32_t p = 0; p <= t; ++p) {
                        ref += (scores[p] / sum) * double(float(vh[size_t(p) * kv_dim + kvh * hd + d]));
                    }
                    REQUIRE_NEAR(host(out_pre)[(size_t(t) * n_head + h) * hd + d], ref, 2e-3);
                    if (t == last_pos) {
                        REQUIRE_NEAR(host(out_dec)[size_t(h) * hd + d], ref, 2e-3);
                    }
                }
            }
        }
    }
}

TEST_CASE(attn_decode_gqa_tq4_and_rel_bias_matches_attn_decode) {
    Gpu g;
    std::mt19937 rng(99);
    const uint32_t T = 96, n_head = 12, n_kv = 4, hd = 128, n_rel = 16, rel_extent = 64, n_split = 4;
    const auto q = random_floats(rng, size_t(n_head) * hd);
    const auto rel_table = random_floats(rng, size_t(rel_extent) * n_rel);
    const auto rel_coef = random_floats(rng, size_t(n_head) * n_rel);
    std::vector<uint8_t> kq(size_t(T) * n_kv * (hd / 2));
    std::vector<uint8_t> vq(size_t(T) * n_kv * (hd / 2));
    for (auto& b : kq) b = uint8_t(rng() & 0xFFu);
    for (auto& b : vq) b = uint8_t(rng() & 0xFFu);
    std::vector<__fp16> ks(size_t(T) * n_kv), vs(size_t(T) * n_kv);
    for (size_t i = 0; i < ks.size(); ++i) {
        ks[i] = __fp16(0.5f + float(rng() % 100) / 100.0f);
        vs[i] = __fp16(0.5f + float(rng() % 100) / 100.0f);
    }

    id<MTLBuffer> qb = g.buffer(q), kb = g.buffer(kq), vb = g.buffer(vq);
    id<MTLBuffer> ksb = g.buffer(ks), vsb = g.buffer(vs);
    id<MTLBuffer> rtb = g.buffer(rel_table), rcb = g.buffer(rel_coef);
    id<MTLBuffer> part_ref = g.buffer(std::vector<float>(size_t(n_head) * n_split * (hd + 4)));
    id<MTLBuffer> part_gqa = g.buffer(std::vector<float>(size_t(n_head) * n_split * (hd + 4)));
    id<MTLBuffer> out_ref = g.buffer(std::vector<float>(size_t(n_head) * hd));
    id<MTLBuffer> out_gqa = g.buffer(std::vector<float>(size_t(n_head) * hd));

    const float scale = 1.0f / std::sqrt(float(hd));
    const uint32_t last_pos = T - 1;
    kargs::AttnArgs at_ref{qb.gpuAddress, kb.gpuAddress, vb.gpuAddress, part_ref.gpuAddress, rtb.gpuAddress,
                           rcb.gpuAddress, n_head, n_kv, hd, last_pos, 0, 0, n_split, n_rel, rel_extent, scale,
                           ksb.gpuAddress, vsb.gpuAddress, kargs::KVQ_TQ4, 0, 1, 0, 0, 0, 0};
    kargs::AttnArgs at_gqa = at_ref;
    at_gqa.partial = part_gqa.gpuAddress;
    kargs::AttnReduceArgs ar_ref{part_ref.gpuAddress, 0, 0, out_ref.gpuAddress, hd, n_split, kargs::KVQ_TQ4, 0};
    kargs::AttnReduceArgs ar_gqa{part_gqa.gpuAddress, 0, 0, out_gqa.gpuAddress, hd, n_split, kargs::KVQ_TQ4, 0};

    g.run([&](GpuEncoder& e) {
        e.dispatch(Kernel::AttnDecode, at_ref, {n_head, n_split, 1}, {kargs::kAttnThreads});
        e.dispatch(Kernel::AttnReduce, ar_ref, {n_head}, {hd});
        e.dispatch(Kernel::AttnDecodeGqa, at_gqa, {n_kv, n_split, 1}, {kargs::kAttnThreads});
        e.dispatch(Kernel::AttnReduce, ar_gqa, {n_head}, {hd});
    });

    const float* ref_ptr = host(out_ref);
    const float* gqa_ptr = host(out_gqa);
    for (uint32_t i = 0; i < n_head * hd; ++i) {
        REQUIRE_NEAR(gqa_ptr[i], ref_ptr[i], 1e-4);
    }
}

TEST_CASE(attn_prefill_tq4_matches_decode_reference) {
    for (uint32_t hd : {32u, 64u, 128u}) {
        Gpu g;
        std::mt19937 rng(300 + hd);
        const uint32_t T = 70, n_head = 6, n_kv = 2, n_rel = 16, rel_extent = 48;
        const auto q = random_floats(rng, size_t(T) * n_head * hd);
        const auto rel_table = random_floats(rng, size_t(rel_extent) * n_rel);
        const auto rel_coef = random_floats(rng, size_t(T) * n_head * n_rel);
        const auto sink = random_floats(rng, size_t(T) * n_head);
        const auto gate = random_floats(rng, size_t(T) * n_head * hd);
        std::vector<uint8_t> kq(size_t(T) * n_kv * (hd / 2));
        std::vector<uint8_t> vq(size_t(T) * n_kv * (hd / 2));
        for (auto& b : kq) b = uint8_t(rng() & 0xFFu);
        for (auto& b : vq) b = uint8_t(rng() & 0xFFu);
        std::vector<__fp16> ks(size_t(T) * n_kv), vs(size_t(T) * n_kv);
        for (size_t i = 0; i < ks.size(); ++i) {
            ks[i] = __fp16(0.4f + float(rng() % 100) / 100.0f);
            vs[i] = __fp16(0.4f + float(rng() % 100) / 100.0f);
        }

        id<MTLBuffer> qb = g.buffer(q), kb = g.buffer(kq), vb = g.buffer(vq);
        id<MTLBuffer> ksb = g.buffer(ks), vsb = g.buffer(vs);
        id<MTLBuffer> rtb = g.buffer(rel_table), rcb = g.buffer(rel_coef);
        id<MTLBuffer> sb = g.buffer(sink), gb = g.buffer(gate);
        id<MTLBuffer> part = g.buffer(std::vector<float>(size_t(T) * n_head * (hd + 4)));
        id<MTLBuffer> out_flash = g.buffer(std::vector<float>(size_t(T) * n_head * hd));
        id<MTLBuffer> out_ref = g.buffer(std::vector<float>(size_t(T) * n_head * hd));

        const float scale = 1.0f / std::sqrt(float(hd));
        void* fp = g.lib->attn_prefill_pipeline(hd);
        REQUIRE(fp != nullptr);

        kargs::AttnArgs at_fl{qb.gpuAddress, kb.gpuAddress, vb.gpuAddress, part.gpuAddress, rtb.gpuAddress,
                              rcb.gpuAddress, n_head, n_kv, hd, 0, 0, 0, 1, n_rel, rel_extent, scale,
                              ksb.gpuAddress, vsb.gpuAddress, kargs::KVQ_TQ4, 40, T, 0,
                              sb.gpuAddress, gb.gpuAddress, out_flash.gpuAddress};
        kargs::AttnArgs at_ref = at_fl;
        at_ref.sink = 0;
        at_ref.gate = 0;
        at_ref.out = 0;
        kargs::AttnReduceArgs ar{part.gpuAddress, sb.gpuAddress, gb.gpuAddress, out_ref.gpuAddress, hd, 1,
                                 kargs::KVQ_TQ4, 0};

        g.run([&](GpuEncoder& e) {
            e.dispatch_pipeline(fp, &at_fl, sizeof(at_fl),
                                {(T + kargs::kAttnPrefillBQ - 1) / kargs::kAttnPrefillBQ, n_head},
                                {kargs::kAttnPrefillThreads}, true, KernelLibrary::attn_prefill_tg_bytes(hd));
            e.dispatch(Kernel::AttnDecodeGqa, at_ref, {n_kv, 1, T}, {kargs::kAttnThreads});
            e.dispatch(Kernel::AttnReduce, ar, {n_head * T}, {hd});
        });

        const float* fl = host(out_flash);
        const float* rf = host(out_ref);
        for (size_t i = 0; i < size_t(T) * n_head * hd; ++i) {
            REQUIRE_NEAR(fl[i], rf[i], 3e-3);
        }
    }
}

TEST_CASE(moe_indirect_compact_grouped_gemm_bn32_and_bn64) {
    for (uint32_t bn : {kargs::kGemmBN32, kargs::kGemmBN}) {
        Gpu g;
        std::mt19937 rng(77 + bn);
        const uint32_t n_expert = 64, k = 4, n_tok = 90, rows = 96, cols = 64, slots = n_tok * k;
        std::vector<float> deq;
        const auto w = random_mxfp4(rng, n_expert * rows, cols, deq);
        std::vector<int32_t> ids(slots);
        for (uint32_t t = 0; t < n_tok; ++t) {
            for (uint32_t j = 0; j < k; ++j) ids[t * k + j] = int32_t(((t * 7 + j * 13) % (n_expert - 5)));
        }
        const auto x = random_floats(rng, size_t(n_tok) * cols);
        id<MTLBuffer> wb = g.buffer(w), xb = g.buffer(x), ib = g.buffer(ids);
        id<MTLBuffer> ob = g.buffer(std::vector<uint32_t>(n_expert + 1));
        id<MTLBuffer> mb = g.buffer(std::vector<uint32_t>(slots));
        id<MTLBuffer> tb = g.buffer(std::vector<uint32_t>(slots / bn + n_expert + 1));
        id<MTLBuffer> ind = g.buffer(std::vector<uint32_t>(6));
        id<MTLBuffer> yb = g.buffer(std::vector<float>(size_t(slots) * rows));
        const uint32_t rt = (rows + kargs::kGemmBM - 1) / kargs::kGemmBM;
        kargs::GemmDesc gd{};
        gd.w = wb.gpuAddress;
        gd.x = xb.gpuAddress;
        gd.y = yb.gpuAddress;
        gd.row_map = mb.gpuAddress;
        gd.expert_off = ob.gpuAddress;
        gd.moe_tiles = tb.gpuAddress;
        gd.mat_stride = w.size() / n_expert;
        gd.n_mats = n_expert;
        gd.rows = rows;
        gd.cols = cols;
        gd.n_tok = n_tok;
        gd.x_stride = cols;
        gd.y_stride = rows;
        gd.type = kargs::W_MXFP4;
        gd.x_div = k;
        g.run([&](GpuEncoder& e) {
            e.dispatch(Kernel::MoeGroup,
                       kargs::MoeGroupArgs{ib.gpuAddress, ob.gpuAddress, mb.gpuAddress, slots, n_expert,
                                           tb.gpuAddress, ind.gpuAddress, bn, rt, rt, 0},
                       {1}, {256});
            e.gemm_indirect({gd}, (__bridge void*)ind, 0, bn);
        });
        const auto* off = static_cast<const uint32_t*>(ob.contents);
        const auto* map = static_cast<const uint32_t*>(mb.contents);
        REQUIRE(off[0] == 0 && off[n_expert] == slots);
        for (uint32_t e = 0; e < n_expert; ++e) {
            for (uint32_t i = off[e]; i < off[e + 1]; ++i) {
                const uint32_t s = map[i];
                REQUIRE(uint32_t(ids[s]) == e);
                for (uint32_t r = 0; r < rows; ++r) {
                    const float* wr = deq.data() + (size_t(e) * rows + r) * cols;
                    double ref = 0.0;
                    for (uint32_t c = 0; c < cols; ++c) {
                        ref += double(float(__fp16(wr[c]))) * double(float(__fp16(x[size_t(s / k) * cols + c])));
                    }
                    REQUIRE_NEAR(host(yb)[size_t(i) * rows + r], ref, 1e-4 * (1 + std::fabs(ref)));
                }
            }
        }
    }
}

int main() { return sillycon::test::run_all(); }
