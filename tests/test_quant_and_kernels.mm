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

#include "sillycon/metal/device.h"
#include "sillycon/metal/kernels.h"
#include "sillycon/metal/micro_compiler.h"
#include "test_framework.h"

#include <cmath>
#include <cstring>
#include <vector>

using namespace sillycon;

namespace {

void check_linear_accuracy(KernelRunner& runner,
                           MetalDevice& dev,
                           QuantMode mode,
                           uint32_t M,
                           uint32_t N,
                           uint32_t K,
                           double tol) {
    constexpr uint32_t G = 32;
    uint32_t groups_per_row = K / G;

    std::vector<float> x_f(M * K);
    std::vector<float> w_f(N * K);
    for (size_t i = 0; i < x_f.size(); ++i) x_f[i] = 0.25f * std::sin(static_cast<float>(i) * 0.13f);
    for (size_t i = 0; i < w_f.size(); ++i) w_f[i] = 0.5f * std::cos(static_cast<float>(i) * 0.07f);

    auto x_buf = dev.alloc_shared(M * K * sizeof(uint16_t)).value();
    auto y_buf = dev.alloc_shared(M * N * sizeof(uint16_t)).value();
    for (size_t i = 0; i < x_f.size(); ++i) x_buf.as<uint16_t>()[i] = float_to_fp16(x_f[i]);

    QuantLinearWeight qlw;
    qlw.out_features = N;
    qlw.in_features = K;
    qlw.spec.mode = mode;
    qlw.spec.group_size = G;

    MetalBuffer w_buf, sc_buf, b_buf;
    std::vector<float> deq_w(N * K, 0.0f);

    if (mode == QuantMode::FP16) {
        w_buf = dev.alloc_shared(N * K * sizeof(uint16_t)).value();
        for (size_t i = 0; i < w_f.size(); ++i) {
            uint16_t h = float_to_fp16(w_f[i]);
            w_buf.as<uint16_t>()[i] = h;
            deq_w[i] = fp16_to_float(h);
        }
    } else if (mode == QuantMode::BF16) {
        w_buf = dev.alloc_shared(N * K * sizeof(uint16_t)).value();
        for (size_t i = 0; i < w_f.size(); ++i) {
            uint16_t b = float_to_bf16(w_f[i]);
            w_buf.as<uint16_t>()[i] = b;
            deq_w[i] = bf16_to_float(b);
        }
    } else if (mode == QuantMode::FP8_E4M3) {
        qlw.spec.scale_format = ScaleFormat::FP16;
        w_buf = dev.alloc_shared(N * K).value();
        sc_buf = dev.alloc_shared(N * groups_per_row * sizeof(uint16_t)).value();
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t g = 0; g < groups_per_row; ++g) {
                float max_abs = 1e-6f;
                for (uint32_t j = 0; j < G; ++j) max_abs = std::max(max_abs, std::fabs(w_f[r * K + g * G + j]));
                uint16_t sh = float_to_fp16(max_abs / 240.0f);
                float sf = fp16_to_float(sh);
                sc_buf.as<uint16_t>()[r * groups_per_row + g] = sh;
                for (uint32_t j = 0; j < G; ++j) {
                    uint8_t q = float_to_fp8_e4m3(w_f[r * K + g * G + j] / sf);
                    w_buf.as<uint8_t>()[r * K + g * G + j] = q;
                    deq_w[r * K + g * G + j] = fp8_e4m3_to_float(q) * sf;
                }
            }
        }
    } else if (mode == QuantMode::FP4_E2M1) {
        qlw.spec.scale_format = ScaleFormat::E8M0;
        w_buf = dev.alloc_shared(N * (K / 8) * sizeof(uint32_t)).value();
        sc_buf = dev.alloc_shared(N * groups_per_row).value();
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t g = 0; g < groups_per_row; ++g) {
                float max_abs = 1e-6f;
                for (uint32_t j = 0; j < G; ++j) max_abs = std::max(max_abs, std::fabs(w_f[r * K + g * G + j]));
                uint8_t e8 = float_to_e8m0(max_abs);
                float sf = e8m0_to_float(e8);
                sc_buf.as<uint8_t>()[r * groups_per_row + g] = e8;
                for (uint32_t pk = 0; pk < G / 8; ++pk) {
                    uint32_t word = 0;
                    for (uint32_t sub = 0; sub < 8; ++sub) {
                        uint32_t idx = r * K + g * G + pk * 8 + sub;
                        uint8_t nib = float_to_fp4_e2m1(w_f[idx] / sf);
                        word |= (static_cast<uint32_t>(nib) << (sub * 4));
                        deq_w[idx] = fp4_e2m1_to_float(nib) * sf;
                    }
                    w_buf.as<uint32_t>()[r * (K / 8) + g * (G / 8) + pk] = word;
                }
            }
        }
    } else {
        qlw.spec.scale_format = ScaleFormat::FP16;
        qlw.spec.has_biases = true;
        w_buf = dev.alloc_shared(N * (K / 8) * sizeof(uint32_t)).value();
        sc_buf = dev.alloc_shared(N * groups_per_row * sizeof(uint16_t)).value();
        b_buf = dev.alloc_shared(N * groups_per_row * sizeof(uint16_t)).value();
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t g = 0; g < groups_per_row; ++g) {
                float mn = 1e30f, mx = -1e30f;
                for (uint32_t j = 0; j < G; ++j) {
                    float v = w_f[r * K + g * G + j];
                    mn = std::min(mn, v);
                    mx = std::max(mx, v);
                }
                uint16_t sh = float_to_fp16(std::max((mx - mn) / 15.0f, 1e-5f));
                uint16_t bh = float_to_fp16(mn);
                float sf = fp16_to_float(sh);
                float bf = fp16_to_float(bh);
                sc_buf.as<uint16_t>()[r * groups_per_row + g] = sh;
                b_buf.as<uint16_t>()[r * groups_per_row + g] = bh;
                for (uint32_t pk = 0; pk < G / 8; ++pk) {
                    uint32_t word = 0;
                    for (uint32_t sub = 0; sub < 8; ++sub) {
                        uint32_t idx = r * K + g * G + pk * 8 + sub;
                        uint8_t nib = static_cast<uint8_t>(std::clamp(std::lround((w_f[idx] - bf) / sf), 0L, 15L));
                        word |= (static_cast<uint32_t>(nib) << (sub * 4));
                        deq_w[idx] = static_cast<float>(nib) * sf + bf;
                    }
                    w_buf.as<uint32_t>()[r * (K / 8) + g * (G / 8) + pk] = word;
                }
            }
        }
    }

    qlw.weight = {&w_buf, 0};
    if (sc_buf.valid()) qlw.scales = {&sc_buf, 0};
    if (b_buf.valid()) qlw.biases = {&b_buf, 0};

    CommandBatch batch(std::shared_ptr<MetalDevice>(&dev, [](MetalDevice*) {}));
    REQUIRE(runner.encode_linear(batch, {&x_buf, 0}, qlw, {&y_buf, 0}, M).ok());
    batch.commit_and_wait();

    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double ref = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                ref += static_cast<double>(fp16_to_float(x_buf.as<uint16_t>()[m * K + k])) *
                       static_cast<double>(deq_w[n * K + k]);
            }
            float got = fp16_to_float(y_buf.as<uint16_t>()[m * N + n]);
            REQUIRE_NEAR(got, ref, tol);
        }
    }
}

}  // namespace

TEST_CASE(quant_gemv_and_tiled_gemm_all_formats) {
    auto dev = MetalDevice::create().value();
    auto comp = std::make_shared<MicroCompiler>(dev);
    KernelRunner runner(dev, comp);

    for (QuantMode mode : {QuantMode::FP16, QuantMode::BF16, QuantMode::FP8_E4M3,
                           QuantMode::FP4_E2M1, QuantMode::MLX_AFFINE_Q4}) {
        check_linear_accuracy(runner, *dev, mode, 1, 64, 128, 0.05);
        check_linear_accuracy(runner, *dev, mode, 5, 64, 128, 0.06);
        check_linear_accuracy(runner, *dev, mode, 16, 64, 128, 0.08);
    }
}

TEST_CASE(fused_rmsnorm_swiglu_probe_argmax) {
    auto dev = MetalDevice::create().value();
    auto comp = std::make_shared<MicroCompiler>(dev);
    KernelRunner runner(dev, comp);

    const uint32_t H = 64;
    auto x = dev->alloc_shared(H * 2).value();
    auto res = dev->alloc_shared(H * 2).value();
    auto w = dev->alloc_shared(H * 2).value();
    auto out = dev->alloc_shared(H * 2).value();
    double ss = 0.0;
    for (uint32_t i = 0; i < H; ++i) {
        float xv = 0.2f * static_cast<float>(i % 7) - 0.5f;
        float rv = 0.1f * static_cast<float>(i % 5);
        x.as<uint16_t>()[i] = float_to_fp16(xv);
        res.as<uint16_t>()[i] = float_to_fp16(rv);
        w.as<uint16_t>()[i] = float_to_fp16(1.5f);
        double comb = fp16_to_float(x.as<uint16_t>()[i]) + fp16_to_float(res.as<uint16_t>()[i]);
        ss += comb * comb;
    }
    double inv_rms = 1.0 / std::sqrt(ss / H + 1e-5);

    auto probe_w = dev->alloc_shared(3 * H * sizeof(float)).value();
    auto probe_b = dev->alloc_shared(3 * sizeof(float)).value();
    auto scores = dev->alloc_shared(3 * sizeof(float)).value();
    for (uint32_t c = 0; c < 3; ++c) {
        probe_b.as<float>()[c] = static_cast<float>(c) * 0.1f;
        for (uint32_t i = 0; i < H; ++i) {
            probe_w.as<float>()[c * H + i] = (c == 2) ? 1.0f : -0.25f;
        }
    }

    auto logits = dev->alloc_shared(128 * 2).value();
    auto argmax_out = dev->alloc_shared(sizeof(uint32_t)).value();
    for (uint32_t i = 0; i < 128; ++i) logits.as<uint16_t>()[i] = float_to_fp16(-1.0f);
    logits.as<uint16_t>()[73] = float_to_fp16(9.5f);

    CommandBatch batch(dev);
    REQUIRE(runner.encode_rmsnorm(batch, {&x, 0}, {&res, 0}, {&w, 0}, {&out, 0}, 1, H, 1e-5f, true).ok());
    REQUIRE(runner.encode_residual_probe(batch, {&out, 0}, {&probe_w, 0}, {&probe_b, 0}, {&scores, 0}, H, 3, 0, true).ok());
    REQUIRE(runner.encode_argmax(batch, {&logits, 0}, {&argmax_out, 0}, 1, 128).ok());
    batch.commit_and_wait();

    for (uint32_t i = 0; i < H; ++i) {
        double ref = fp16_to_float(res.as<uint16_t>()[i]) * inv_rms * 1.5;
        REQUIRE_NEAR(fp16_to_float(out.as<uint16_t>()[i]), ref, 0.02);
    }
    REQUIRE(scores.as<float>()[2] > scores.as<float>()[0]);
    REQUIRE(argmax_out.as<uint32_t>()[0] == 73u);
}

int main() {
    return sillycon::test::run_all();
}
