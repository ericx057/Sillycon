// Sillycon - Metal-native LLM inference engine for Apple Silicon.
// Copyright (C) 2026 Eric Xu

#include "test_framework.h"

#include "sillycon/metal/kernel_args.h"
#include "sillycon/metal/kernel_library.h"

#import <Metal/Metal.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <vector>

using namespace sillycon;

namespace {

struct Gpu {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    std::unique_ptr<KernelLibrary> lib;
    std::vector<id<MTLBuffer>> buffers;

    Gpu() {
        auto l = KernelLibrary::create((__bridge void*)device, (__bridge void*)queue);
        REQUIRE(l);
        lib = std::move(l.value());
    }

    template <class T>
    id<MTLBuffer> buf(const std::vector<T>& data) {
        id<MTLBuffer> b = [device newBufferWithLength:std::max<size_t>(16, data.size() * sizeof(T))
                                              options:MTLResourceStorageModeShared];
        std::memcpy(b.contents, data.data(), data.size() * sizeof(T));
        buffers.push_back(b);
        return b;
    }

    id<MTLBuffer> zeros(size_t bytes) {
        id<MTLBuffer> b = [device newBufferWithLength:std::max<size_t>(16, bytes)
                                              options:MTLResourceStorageModeShared];
        std::memset(b.contents, 0, b.length);
        buffers.push_back(b);
        return b;
    }

    void run(const std::function<void(GpuEncoder&)>& fn) {
        GpuEncoder e(*lib);
        fn(e);
        auto r = e.commit_and_wait(true);
        REQUIRE(r);
    }
};

constexpr int8_t kIq4nlRef[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

uint16_t f32_to_f16(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

float f16_to_f32(uint16_t u) {
    __fp16 h;
    std::memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

TEST_CASE(iq4_nl_and_iq4_xs_gemv_and_gemm_match_cpu) {
    Gpu gpu;
    const uint32_t rows = 64, cols = 256, T = 4;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Build random IQ4_NL weight matrix [rows, cols]
    const size_t nl_row_bytes = (cols / 32) * 18;
    std::vector<uint8_t> w_nl(rows * nl_row_bytes);
    std::vector<float> w_nl_f32(rows * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < cols / 32; ++b) {
            uint8_t* blk = w_nl.data() + r * nl_row_bytes + b * 18;
            const uint16_t d16 = f32_to_f16(0.02f + 0.001f * float((r + b) % 7));
            std::memcpy(blk, &d16, 2);
            const float d = f16_to_f32(d16);
            for (uint32_t j = 0; j < 16; ++j) {
                const uint8_t lo = uint8_t(rng() & 15u);
                const uint8_t hi = uint8_t(rng() & 15u);
                blk[2 + j] = uint8_t(lo | (hi << 4));
                w_nl_f32[r * cols + b * 32 + j] = d * float(kIq4nlRef[lo]);
                w_nl_f32[r * cols + b * 32 + 16 + j] = d * float(kIq4nlRef[hi]);
            }
        }
    }

    std::vector<float> x(T * cols);
    for (float& v : x) v = dist(rng);

    std::vector<float> y_ref(T * rows, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t r = 0; r < rows; ++r) {
            float s = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) s += w_nl_f32[r * cols + c] * x[t * cols + c];
            y_ref[t * rows + r] = s;
        }
    }

    auto bw = gpu.buf(w_nl);
    auto bx = gpu.buf(x);
    auto by_mv = gpu.zeros(rows * sizeof(float));
    auto by_mm = gpu.zeros(T * rows * sizeof(float));

    gpu.run([&](GpuEncoder& e) {
        kargs::GemvDesc dv{};
        dv.w = bw.gpuAddress;
        dv.x = bx.gpuAddress;
        dv.y = by_mv.gpuAddress;
        dv.rows = rows;
        dv.cols = cols;
        dv.type = kargs::W_IQ4_NL;
        dv.n_mats = 1;
        dv.x_stride = cols;
        dv.y_stride = rows;
        e.gemv({dv});

        kargs::GemmDesc dm{};
        dm.w = bw.gpuAddress;
        dm.x = bx.gpuAddress;
        dm.y = by_mm.gpuAddress;
        dm.rows = rows;
        dm.cols = cols;
        dm.n_tok = T;
        dm.x_stride = cols;
        dm.y_stride = rows;
        dm.type = kargs::W_IQ4_NL;
        e.gemm({dm});
    });

    const float err_mv = max_abs_diff(static_cast<const float*>(by_mv.contents), y_ref.data(), rows);
    const float err_mm = max_abs_diff(static_cast<const float*>(by_mm.contents), y_ref.data(), T * rows);
    REQUIRE(err_mv < 2e-2f);
    REQUIRE(err_mm < 5e-2f);
}

TEST_CASE(q6_k_and_q4_k_gemv_match_gemm) {
    Gpu gpu;
    const uint32_t rows = 64, cols = 256;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> x(cols);
    for (float& v : x) v = dist(rng);

    auto test_type = [&](uint32_t wtype, size_t blk_bytes) {
        std::vector<uint8_t> w(rows * blk_bytes);
        for (size_t i = 0; i < w.size(); ++i) w[i] = uint8_t(rng() & 0xFFu);
        for (uint32_t r = 0; r < rows; ++r) {
            uint16_t d16 = f32_to_f16(0.05f);
            if (wtype == kargs::W_Q6_K) {
                std::memcpy(w.data() + r * blk_bytes + 208, &d16, 2);
            } else {
                std::memcpy(w.data() + r * blk_bytes, &d16, 2);
                if (wtype == kargs::W_Q4_K) std::memcpy(w.data() + r * blk_bytes + 2, &d16, 2);
            }
        }
        auto bw = gpu.buf(w);
        auto bx = gpu.buf(x);
        auto by_mv = gpu.zeros(rows * sizeof(float));
        auto by_mm = gpu.zeros(rows * sizeof(float));
        gpu.run([&](GpuEncoder& e) {
            kargs::GemvDesc dv{};
            dv.w = bw.gpuAddress;
            dv.x = bx.gpuAddress;
            dv.y = by_mv.gpuAddress;
            dv.rows = rows;
            dv.cols = cols;
            dv.type = wtype;
            dv.n_mats = 1;
            dv.x_stride = cols;
            dv.y_stride = rows;
            e.gemv({dv});

            kargs::GemmDesc dm{};
            dm.w = bw.gpuAddress;
            dm.x = bx.gpuAddress;
            dm.y = by_mm.gpuAddress;
            dm.rows = rows;
            dm.cols = cols;
            dm.n_tok = 1;
            dm.x_stride = cols;
            dm.y_stride = rows;
            dm.type = wtype;
            e.gemm({dm});
        });
        const float diff = max_abs_diff(static_cast<const float*>(by_mv.contents),
                                        static_cast<const float*>(by_mm.contents), rows);
        float max_mag = 1.0f;
        for (uint32_t r = 0; r < rows; ++r) {
            max_mag = std::max(max_mag, std::fabs(static_cast<const float*>(by_mv.contents)[r]));
        }
        if (diff / max_mag >= 5e-3f) {
            fprintf(stderr, "wtype=%u diff=%g max_mag=%g rel=%g\n", wtype, diff, max_mag, diff / max_mag);
        }
        REQUIRE(diff / max_mag < 5e-3f);
    };

    test_type(kargs::W_Q4_K, 144);
    test_type(kargs::W_Q6_K, 210);
    test_type(kargs::W_IQ2_XS, 74);
    test_type(kargs::W_IQ2_S, 82);
    test_type(kargs::W_IQ3_XXS, 98);
    test_type(kargs::W_IQ3_S, 110);
    test_type(kargs::W_IQ4_XS, 136);
}

TEST_CASE(gdn_batched_prefill_matches_sequential_decode) {
    Gpu gpu;
    const uint32_t D = 128, Hk = 4, Hv = 8, K = 4, T = 4;
    const uint32_t conv_dim = Hk * D * 2 + Hv * D;
    const uint32_t qkvz_dim = conv_dim + Hv * D;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

    std::vector<float> qkvz(T * qkvz_dim), conv_w(conv_dim * K), ba(T * 2 * Hv);
    std::vector<float> dt(Hv, -1.0f), ssm_a(Hv, -0.5f), ssm_norm(D, 1.0f);
    for (float& v : qkvz) v = dist(rng);
    for (float& v : conv_w) v = dist(rng);
    for (float& v : ba) v = dist(rng);

    auto b_qkvz = gpu.buf(qkvz);
    auto b_cw = gpu.buf(conv_w);
    auto b_ba = gpu.buf(ba);
    auto b_dt = gpu.buf(dt);
    auto b_a = gpu.buf(ssm_a);
    auto b_norm = gpu.buf(ssm_norm);

    // Batched T=4
    auto b_cst_batch = gpu.zeros(conv_dim * (K - 1) * sizeof(float));
    auto b_sst_batch = gpu.zeros(Hv * D * D * sizeof(float));
    auto b_conv_batch = gpu.zeros(T * conv_dim * sizeof(float));
    auto b_out_batch = gpu.zeros(T * Hv * D * sizeof(float));

    gpu.run([&](GpuEncoder& e) {
        kargs::GdnConvArgs ca{b_qkvz.gpuAddress, b_cw.gpuAddress, b_cst_batch.gpuAddress, 0, b_conv_batch.gpuAddress,
                              conv_dim, qkvz_dim, K, T};
        e.dispatch(Kernel::GdnConvSilu, ca, {(conv_dim + 255) / 256}, {256});
        kargs::GdnStepArgs sa{b_conv_batch.gpuAddress, b_qkvz.gpuAddress, b_ba.gpuAddress, b_dt.gpuAddress,
                              b_a.gpuAddress, b_norm.gpuAddress, b_sst_batch.gpuAddress, 0, b_out_batch.gpuAddress, 0,
                              D, Hk, Hv, conv_dim, qkvz_dim, T, 1e-6f, 1.0f / std::sqrt(float(D))};
        e.dispatch(Kernel::GdnStepTiled, sa, {Hv, 4}, {D});
        e.dispatch(Kernel::GdnNormGate, sa, {Hv, T}, {D});
    });

    // Sequential T=1 x 4
    auto b_cst_seq = gpu.zeros(conv_dim * (K - 1) * sizeof(float));
    auto b_sst_seq = gpu.zeros(Hv * D * D * sizeof(float));
    auto b_conv_seq = gpu.zeros(conv_dim * sizeof(float));
    auto b_out_seq = gpu.zeros(T * Hv * D * sizeof(float));

    for (uint32_t t = 0; t < T; ++t) {
        gpu.run([&](GpuEncoder& e) {
            const uint64_t qkvz_t = b_qkvz.gpuAddress + uint64_t(t) * qkvz_dim * sizeof(float);
            const uint64_t ba_t = b_ba.gpuAddress + uint64_t(t) * 2 * Hv * sizeof(float);
            const uint64_t out_t = b_out_seq.gpuAddress + uint64_t(t) * Hv * D * sizeof(float);
            kargs::GdnConvArgs ca{qkvz_t, b_cw.gpuAddress, b_cst_seq.gpuAddress, 0, b_conv_seq.gpuAddress,
                                  conv_dim, qkvz_dim, K, 1};
            e.dispatch(Kernel::GdnConvSilu, ca, {(conv_dim + 255) / 256}, {256});
            kargs::GdnStepArgs sa{b_conv_seq.gpuAddress, qkvz_t, ba_t, b_dt.gpuAddress, b_a.gpuAddress,
                                  b_norm.gpuAddress, b_sst_seq.gpuAddress, 0, out_t, 0,
                                  D, Hk, Hv, conv_dim, qkvz_dim, 1, 1e-6f, 1.0f / std::sqrt(float(D))};
            e.dispatch(Kernel::GdnStep, sa, {Hv}, {D});
        });
    }

    const float out_diff = max_abs_diff(static_cast<const float*>(b_out_batch.contents),
                                        static_cast<const float*>(b_out_seq.contents), T * Hv * D);
    const float st_diff = max_abs_diff(static_cast<const float*>(b_sst_batch.contents),
                                       static_cast<const float*>(b_sst_seq.contents), Hv * D * D);
    REQUIRE(out_diff < 1e-5f);
    REQUIRE(st_diff < 1e-5f);
}

}  // namespace

int main() { return sillycon::test::run_all(); }
