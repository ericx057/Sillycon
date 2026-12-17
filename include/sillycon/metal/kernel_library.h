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

#pragma once

#include "sillycon/metal/kernel_args.h"
#include "sillycon/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <vector>

namespace sillycon {

enum class Kernel : uint8_t {
    GetRow,
    AttnDecode,
    AttnDecodeGqa,
    AttnReduce,
    RmsNorm,
    HeadNorm,
    ShortConv,
    StateMix,
    Router,
    Glu,
    WeightedSum,
    GatedUpdate,
    Argmax,
    Copy,
    MoeGroup,
    HcInit,
    HcNorm,
    HcScaleSilu,
    HcPre,
    HcPost,
    HcPostNorm,
    GdnConvSilu,
    GdnStep,
    GdnStepTiled,
    GdnNormGate,
    Qwen4QkvPrep,
    PleGate,
    PleDilatedConv,
    ShexpGateAdd,
    MoeShexpCombine,
    HcUpPre,
    MtpEhConcat,
    Q6kToNvfp4,
    Count
};

struct Dim3 {
    uint32_t x = 1, y = 1, z = 1;
};

class KernelLibrary;

class GpuEncoder {
public:
    explicit GpuEncoder(const KernelLibrary& lib);
    ~GpuEncoder();
    GpuEncoder(const GpuEncoder&) = delete;
    GpuEncoder& operator=(const GpuEncoder&) = delete;

    template <typename T>
    void dispatch(Kernel k, const T& args, Dim3 groups, Dim3 threads, bool barrier = true) {
        dispatch_raw(k, &args, sizeof(T), groups, threads, barrier);
    }
    void dispatch_raw(Kernel k, const void* args, size_t len, Dim3 groups, Dim3 threads, bool barrier = true);
    void dispatch_pipeline(void* pipeline, const void* args, size_t len, Dim3 groups, Dim3 threads, bool barrier,
                           size_t tg_mem = 0);
    void dispatch_indirect(void* pipeline, const void* args, size_t len, void* indirect_buf, size_t indirect_offset,
                           Dim3 threads, bool barrier);

    void gemv(const kargs::GemvDesc* descs, size_t count, bool final_barrier = true);
    void gemv(std::initializer_list<kargs::GemvDesc> descs, bool final_barrier = true) {
        gemv(descs.begin(), descs.size(), final_barrier);
    }
    void gemv_dedup(const kargs::GemvDesc* descs, size_t count, bool final_barrier = true);
    void gemv_dedup(std::initializer_list<kargs::GemvDesc> descs, bool final_barrier = true) {
        gemv_dedup(descs.begin(), descs.size(), final_barrier);
    }
    void gemv2(const kargs::GemvDesc* descs, size_t count);
    void gemv2(std::initializer_list<kargs::GemvDesc> descs) { gemv2(descs.begin(), descs.size()); }
    void gemv3(const kargs::GemvDesc* descs, size_t count);
    void gemv3(std::initializer_list<kargs::GemvDesc> descs) { gemv3(descs.begin(), descs.size()); }
    void gemm(const kargs::GemmDesc* descs, size_t count);
    void gemm(std::initializer_list<kargs::GemmDesc> descs) { gemm(descs.begin(), descs.size()); }
    void gemm_indirect(const kargs::GemmDesc* descs, size_t count, void* indirect_buf, size_t indirect_offset,
                       uint32_t bn = kargs::kGemmBN);
    void gemm_indirect(std::initializer_list<kargs::GemmDesc> descs, void* indirect_buf, size_t indirect_offset,
                       uint32_t bn = kargs::kGemmBN) {
        gemm_indirect(descs.begin(), descs.size(), indirect_buf, indirect_offset, bn);
    }
    void flush(void* wait_event = nullptr, uint64_t wait_value = 0);
    void use_resource(void* mtl_buffer);

    void commit();
    Result<double> wait(bool spin = false);
    Result<double> commit_and_wait(bool spin = false) {
        commit();
        return wait(spin);
    }
    [[nodiscard]] uint32_t dispatch_count() const { return dispatches_; }

private:
    const KernelLibrary& lib_;
    void* cmd_ = nullptr;
    void* enc_ = nullptr;
    void* first_cmd_ = nullptr;
    void* last_pipeline_ = nullptr;
    uint32_t dispatches_ = 0;
};

class KernelLibrary {
public:
    ~KernelLibrary();
    KernelLibrary(const KernelLibrary&) = delete;
    KernelLibrary& operator=(const KernelLibrary&) = delete;

    static Result<std::unique_ptr<KernelLibrary>> create(void* mtl_device, void* mtl_queue);

    [[nodiscard]] void* pipeline(Kernel k) const { return pipelines_[size_t(k)]; }
    [[nodiscard]] void* gemv_pipeline(uint32_t weight_type) const;
    [[nodiscard]] void* gemv_dedup_pipeline(uint32_t weight_type) const;
    [[nodiscard]] void* gemv2_pipeline(uint32_t weight_type) const;
    [[nodiscard]] void* gemv3_pipeline(uint32_t weight_type) const;
    [[nodiscard]] void* gemm_pipeline(uint32_t weight_type, bool x_half = false) const;
    [[nodiscard]] void* gemm32_pipeline(uint32_t weight_type, bool x_half = false) const;
    [[nodiscard]] void* attn_prefill_pipeline(uint32_t head_dim) const;
    static size_t attn_prefill_tg_bytes(uint32_t head_dim);
    [[nodiscard]] void* queue() const { return queue_; }
    [[nodiscard]] void* event() const { return event_; }
    uint64_t next_event_value() const { return ++event_value_; }
    [[nodiscard]] uint64_t event_value() const { return event_value_; }
    [[nodiscard]] void* device() const { return device_; }

private:
    KernelLibrary() = default;
    void* device_ = nullptr;
    void* queue_ = nullptr;
    void* event_ = nullptr;
    mutable uint64_t event_value_ = 0;
    static constexpr size_t kMaxWeightType = 48;
    std::array<void*, size_t(Kernel::Count)> pipelines_{};
    std::array<void*, kMaxWeightType> gemv_pipelines_{};
    std::array<void*, kMaxWeightType> gemv_dedup_pipelines_{};
    std::array<void*, kMaxWeightType> gemv2_pipelines_{};
    std::array<void*, kMaxWeightType> gemv3_pipelines_{};
    std::array<void*, kMaxWeightType> gemm_pipelines_{};
    std::array<void*, kMaxWeightType> gemm32_pipelines_{};
    std::array<void*, kMaxWeightType> gemm32h_pipelines_{};
    std::array<void*, kMaxWeightType> gemmh_pipelines_{};
    std::array<void*, std::size(kargs::kAttnPrefillHeadDims)> attn_prefill_pipelines_{};
};

}  // namespace sillycon
