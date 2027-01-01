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

#include "sillycon/metal/device.h"
#include "sillycon/types.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace sillycon {

enum class KernelKind : uint8_t {
    QuantGemv = 0,
    TiledGemm = 1,
    VarlenFlashAttn = 2,
    PagedFlashDecode = 3,
    FlashDecodeReduce = 4,
    FusedRmsNormResidual = 5,
    FusedRopeKvWrite = 6,
    FusedSwiGlu = 7,
    ResidualToolProbe = 8,
    EmbeddingLookup = 9,
    ArgmaxLogits = 10,
    FusedElementwiseChain = 11,
    FusedRmsNormQkv = 12,
    FusedRmsNormGateUpSwiGlu = 13,
    SinglePassFlashDecode = 14
};

enum class EpilogueOp : uint8_t {
    None = 0,
    AddResidual = 1,
    SiLU = 2,
    BiasAdd = 3
};

enum class FusionOpKind : uint8_t {
    AddResidual = 0,
    RmsNorm = 1,
    Scale = 2,
    SiLU = 3,
    Mul = 4
};

struct KernelSpec {
    KernelKind kind = KernelKind::QuantGemv;
    QuantMode quant_mode = QuantMode::FP16;
    QuantMode quant_mode_b = QuantMode::FP16;
    QuantMode quant_mode_c = QuantMode::FP16;
    ScaleFormat scale_format = ScaleFormat::FP16;
    ScaleFormat scale_format_b = ScaleFormat::FP16;
    ScaleFormat scale_format_c = ScaleFormat::FP16;
    uint32_t group_size = 32;
    uint32_t group_size_b = 32;
    uint32_t group_size_c = 32;
    uint32_t head_dim = 64;
    uint32_t tile_m = 32;
    uint32_t tile_n = 32;
    uint32_t tile_k = 32;
    uint32_t batch_m = 1;
    uint32_t page_size = 16;
    DType kv_dtype = DType::FP16;
    EpilogueOp epilogue = EpilogueOp::None;
    bool has_bias = false;
    bool qk_norm = false;
    bool normalize_probe = true;
    std::vector<FusionOpKind> fusion_ops;

    [[nodiscard]] bool operator==(const KernelSpec& o) const noexcept {
        return kind == o.kind &&
               quant_mode == o.quant_mode &&
               quant_mode_b == o.quant_mode_b &&
               quant_mode_c == o.quant_mode_c &&
               scale_format == o.scale_format &&
               scale_format_b == o.scale_format_b &&
               scale_format_c == o.scale_format_c &&
               group_size == o.group_size &&
               group_size_b == o.group_size_b &&
               group_size_c == o.group_size_c &&
               head_dim == o.head_dim &&
               tile_m == o.tile_m &&
               tile_n == o.tile_n &&
               tile_k == o.tile_k &&
               batch_m == o.batch_m &&
               page_size == o.page_size &&
               kv_dtype == o.kv_dtype &&
               epilogue == o.epilogue &&
               has_bias == o.has_bias &&
               qk_norm == o.qk_norm &&
               normalize_probe == o.normalize_probe &&
               fusion_ops == o.fusion_ops;
    }

    [[nodiscard]] std::string cache_key() const;
    [[nodiscard]] uint64_t fast_key() const noexcept;
};

struct CompiledPipeline {
    void* pipeline_state = nullptr;
    uint32_t max_threads_per_threadgroup = 0;
    uint32_t simd_width = 32;
    std::string kernel_name;
};

struct CompilerStats {
    uint64_t compiled_kernels = 0;
    uint64_t memory_cache_hits = 0;
    uint64_t archive_cache_hits = 0;
    double total_compile_ms = 0.0;
};

class MicroCompiler {
public:
    MicroCompiler(std::shared_ptr<MetalDevice> device, std::string archive_path = "");
    ~MicroCompiler();

    MicroCompiler(const MicroCompiler&) = delete;
    MicroCompiler& operator=(const MicroCompiler&) = delete;

    Result<CompiledPipeline> get_or_compile(const KernelSpec& spec);
    Result<void*> get_or_compile_pso(const KernelSpec& spec);
    Result<CompiledPipeline> compile_custom_msl(const std::string& cache_key,
                                                const std::string& kernel_name,
                                                const std::string& msl_source);

    [[nodiscard]] std::string emit_msl(const KernelSpec& spec, std::string& out_kernel_name) const;
    [[nodiscard]] CompilerStats stats() const;
    Result<void> flush_archive() const;

private:
    struct FastPsoSlot {
        uint64_t hash = 0;  // 0 == empty
        void* pso = nullptr;
        KernelSpec spec;
    };

    void insert_fast_pso_locked(uint64_t hash, const KernelSpec& spec, void* pso);

    std::shared_ptr<MetalDevice> device_;
    std::string archive_path_;
    void* binary_archive_ = nullptr;
    std::vector<FastPsoSlot> fast_table_;
    size_t fast_count_ = 0;
    std::unordered_map<std::string, CompiledPipeline> cache_;
    CompilerStats stats_;
    mutable std::mutex mu_;
};

}  // namespace sillycon
