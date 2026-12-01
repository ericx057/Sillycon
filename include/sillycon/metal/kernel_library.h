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
    void dispatch(Kernel k, const T& args, Dim3 groups, Dim3 threads) {
        dispatch_raw(k, &args, sizeof(T), groups, threads);
    }
    void dispatch_raw(Kernel k, const void* args, size_t len, Dim3 groups, Dim3 threads);
    void dispatch_pipeline(void* pipeline, const void* args, size_t len, Dim3 groups, Dim3 threads, bool barrier);

    void gemv(const kargs::GemvDesc* descs, size_t count);
    void gemv(std::initializer_list<kargs::GemvDesc> descs) { gemv(descs.begin(), descs.size()); }
    void gemm(const kargs::GemmDesc* descs, size_t count);
    void gemm(std::initializer_list<kargs::GemmDesc> descs) { gemm(descs.begin(), descs.size()); }
    void flush();

    Result<double> commit_and_wait();
    [[nodiscard]] uint32_t dispatch_count() const { return dispatches_; }

private:
    const KernelLibrary& lib_;
    void* cmd_ = nullptr;
    void* enc_ = nullptr;
    void* first_cmd_ = nullptr;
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
    [[nodiscard]] void* gemm_pipeline(uint32_t weight_type) const;
    [[nodiscard]] void* attn_prefill_pipeline(uint32_t head_dim) const;
    [[nodiscard]] void* queue() const { return queue_; }
    [[nodiscard]] void* event() const { return event_; }
    uint64_t next_event_value() const { return ++event_value_; }
    [[nodiscard]] void* device() const { return device_; }

private:
    KernelLibrary() = default;
    void* device_ = nullptr;
    void* queue_ = nullptr;
    void* event_ = nullptr;
    mutable uint64_t event_value_ = 0;
    std::array<void*, size_t(Kernel::Count)> pipelines_{};
    std::array<void*, std::size(kargs::kWeightTypes)> gemv_pipelines_{};
    std::array<void*, std::size(kargs::kWeightTypes)> gemm_pipelines_{};
    std::array<void*, std::size(kargs::kAttnPrefillHeadDims)> attn_prefill_pipelines_{};
};

}  // namespace sillycon
