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

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "sillycon/metal/micro_compiler.h"
#include "msl_codegen.h"

#include <chrono>
#include <filesystem>
#include <sstream>

namespace sillycon {

namespace {

uint64_t fnv1a_64(const std::string& data) {
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned char c : data) {
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ULL;
    }
    return hash;
}

uint64_t splitmix64_mix(uint64_t& h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
    h ^= (h >> 31);
    return h;
}

}  // namespace

uint64_t KernelSpec::fast_key() const noexcept {
    uint64_t h = 0x243f6a8885a308d3ULL;
    uint64_t w0 = (static_cast<uint64_t>(kind)) |
                  (static_cast<uint64_t>(quant_mode) << 8) |
                  (static_cast<uint64_t>(quant_mode_b) << 16) |
                  (static_cast<uint64_t>(quant_mode_c) << 24) |
                  (static_cast<uint64_t>(scale_format) << 32) |
                  (static_cast<uint64_t>(scale_format_b) << 40) |
                  (static_cast<uint64_t>(scale_format_c) << 48) |
                  (static_cast<uint64_t>(kv_dtype) << 56);
    uint64_t w1 = (static_cast<uint64_t>(group_size)) |
                  (static_cast<uint64_t>(group_size_b) << 32);
    uint64_t w2 = (static_cast<uint64_t>(group_size_c)) |
                  (static_cast<uint64_t>(head_dim) << 32);
    uint64_t w3 = (static_cast<uint64_t>(tile_m)) |
                  (static_cast<uint64_t>(tile_n) << 32);
    uint64_t w4 = (static_cast<uint64_t>(tile_k)) |
                  (static_cast<uint64_t>(batch_m) << 32);
    uint64_t w5 = (static_cast<uint64_t>(page_size)) |
                  (static_cast<uint64_t>(epilogue) << 32) |
                  (static_cast<uint64_t>(has_bias ? 1u : 0u) << 40) |
                  (static_cast<uint64_t>(qk_norm ? 1u : 0u) << 41) |
                  (static_cast<uint64_t>(normalize_probe ? 1u : 0u) << 42) |
                  (static_cast<uint64_t>(fusion_ops.size()) << 48);
    splitmix64_mix(h, w0);
    splitmix64_mix(h, w1);
    splitmix64_mix(h, w2);
    splitmix64_mix(h, w3);
    splitmix64_mix(h, w4);
    splitmix64_mix(h, w5);
    for (FusionOpKind op : fusion_ops) {
        splitmix64_mix(h, static_cast<uint64_t>(op));
    }
    return h == 0 ? 1ULL : h;
}

std::string KernelSpec::cache_key() const {
    std::ostringstream ss;
    ss << static_cast<int>(kind) << ":" << static_cast<int>(quant_mode) << "."
       << static_cast<int>(quant_mode_b) << "." << static_cast<int>(quant_mode_c) << ":"
       << static_cast<int>(scale_format) << "." << static_cast<int>(scale_format_b) << "."
       << static_cast<int>(scale_format_c) << ":g" << group_size << "." << group_size_b << "."
       << group_size_c << ":hd" << head_dim
       << ":t" << tile_m << "x" << tile_n << "x" << tile_k << ":bm" << batch_m << ":pg" << page_size
       << ":kv" << static_cast<int>(kv_dtype) << ":ep" << static_cast<int>(epilogue)
       << ":b" << (has_bias ? 1 : 0) << ":qk" << (qk_norm ? 1 : 0)
       << ":np" << (normalize_probe ? 1 : 0);
    if (!fusion_ops.empty()) {
        ss << ":f";
        for (auto op : fusion_ops) ss << static_cast<int>(op);
    }
    return ss.str();
}

MicroCompiler::MicroCompiler(std::shared_ptr<MetalDevice> device, std::string archive_path)
    : device_(std::move(device)), archive_path_(std::move(archive_path)) {
    fast_table_.resize(256);
    @autoreleasepool {
        if (!archive_path_.empty() && device_) {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)device_->raw_device();
            MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
            if (std::filesystem::exists(archive_path_)) {
                desc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path_.c_str()]];
            }
            NSError* error = nil;
            id<MTLBinaryArchive> archive = [dev newBinaryArchiveWithDescriptor:desc error:&error];
            if (archive) {
                binary_archive_ = (__bridge_retained void*)archive;
            }
        }
    }
}

MicroCompiler::~MicroCompiler() {
    for (auto& [_, entry] : cache_) {
        if (entry.pipeline_state != nullptr) {
            CFRelease(entry.pipeline_state);
            entry.pipeline_state = nullptr;
        }
    }
    if (binary_archive_ != nullptr) {
        CFRelease(binary_archive_);
        binary_archive_ = nullptr;
    }
}

std::string MicroCompiler::emit_msl(const KernelSpec& spec, std::string& out_kernel_name) const {
    using namespace detail;
    switch (spec.kind) {
        case KernelKind::QuantGemv: return emit_quant_gemv_msl(spec, out_kernel_name);
        case KernelKind::TiledGemm: return emit_tiled_gemm_msl(spec, out_kernel_name);
        case KernelKind::VarlenFlashAttn: return emit_varlen_flash_attn_msl(spec, out_kernel_name);
        case KernelKind::PagedFlashDecode: return emit_paged_flash_decode_msl(spec, out_kernel_name);
        case KernelKind::FlashDecodeReduce: return emit_flash_decode_reduce_msl(spec, out_kernel_name);
        case KernelKind::FusedRmsNormResidual: return emit_fused_rmsnorm_msl(spec, out_kernel_name);
        case KernelKind::FusedRopeKvWrite: return emit_fused_rope_kv_msl(spec, out_kernel_name);
        case KernelKind::FusedSwiGlu: return emit_fused_swiglu_msl(out_kernel_name);
        case KernelKind::ResidualToolProbe: return emit_residual_tool_probe_msl(spec, out_kernel_name);
        case KernelKind::EmbeddingLookup: return emit_embedding_lookup_msl(spec, out_kernel_name);
        case KernelKind::ArgmaxLogits: return emit_argmax_msl(out_kernel_name);
        case KernelKind::FusedElementwiseChain: return emit_fused_chain_msl(spec, out_kernel_name);
        case KernelKind::FusedRmsNormQkv: return emit_fused_rmsnorm_qkv_msl(spec, out_kernel_name);
        case KernelKind::FusedRmsNormGateUpSwiGlu: return emit_fused_rmsnorm_gate_up_swiglu_msl(spec, out_kernel_name);
        case KernelKind::SinglePassFlashDecode: return emit_single_pass_flash_decode_msl(spec, out_kernel_name);
    }
    out_kernel_name = "";
    return "";
}

void MicroCompiler::insert_fast_pso_locked(uint64_t hash, const KernelSpec& spec, void* pso) {
    if ((fast_count_ + 1) * 10 >= fast_table_.size() * 7) {
        std::vector<FastPsoSlot> next(fast_table_.size() * 2);
        const size_t nmask = next.size() - 1;
        for (auto& sl : fast_table_) {
            if (sl.hash == 0) continue;
            size_t idx = static_cast<size_t>(sl.hash) & nmask;
            while (next[idx].hash != 0) idx = (idx + 1) & nmask;
            next[idx] = std::move(sl);
        }
        fast_table_.swap(next);
    }
    const size_t mask = fast_table_.size() - 1;
    size_t idx = static_cast<size_t>(hash) & mask;
    while (fast_table_[idx].hash != 0) {
        if (fast_table_[idx].hash == hash && fast_table_[idx].spec == spec) {
            fast_table_[idx].pso = pso;
            return;
        }
        idx = (idx + 1) & mask;
    }
    fast_table_[idx].hash = hash;
    fast_table_[idx].pso = pso;
    fast_table_[idx].spec = spec;
    ++fast_count_;
}

Result<void*> MicroCompiler::get_or_compile_pso(const KernelSpec& spec) {
    const uint64_t fk = spec.fast_key();
    {
        std::lock_guard<std::mutex> lock(mu_);
        const size_t mask = fast_table_.size() - 1;
        size_t idx = static_cast<size_t>(fk) & mask;
        while (fast_table_[idx].hash != 0) {
            const FastPsoSlot& sl = fast_table_[idx];
            if (sl.hash == fk && sl.spec == spec) [[likely]] {
                ++stats_.memory_cache_hits;
                return sl.pso;
            }
            idx = (idx + 1) & mask;
        }
    }
    auto cp = get_or_compile(spec);
    if (!cp) [[unlikely]] return cp.error();
    {
        std::lock_guard<std::mutex> lock(mu_);
        insert_fast_pso_locked(fk, spec, cp.value().pipeline_state);
    }
    return cp.value().pipeline_state;
}

Result<CompiledPipeline> MicroCompiler::get_or_compile(const KernelSpec& spec) {
    std::string key = spec.cache_key();
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = cache_.find(key);
        if (it != cache_.end()) {
            ++stats_.memory_cache_hits;
            return it->second;
        }
    }
    std::string kernel_name;
    std::string msl = emit_msl(spec, kernel_name);
    if (msl.empty() || kernel_name.empty()) {
        return err("Unsupported KernelSpec in MicroCompiler");
    }
    return compile_custom_msl(key, kernel_name, msl);
}

Result<CompiledPipeline> MicroCompiler::compile_custom_msl(const std::string& cache_key,
                                                           const std::string& kernel_name,
                                                           const std::string& msl_source) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = cache_.find(cache_key);
    if (it != cache_.end()) {
        ++stats_.memory_cache_hits;
        return it->second;
    }

    auto t0 = std::chrono::steady_clock::now();
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_->raw_device();
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        opts.languageVersion = MTLLanguageVersion3_2;

        NSError* error = nil;
        NSString* src = [NSString stringWithUTF8String:msl_source.c_str()];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&error];
        if (!lib) {
            std::string msg = error ? [[error localizedDescription] UTF8String] : "MSL compile failed";
            return err("MicroCompiler MSL compile error (" + kernel_name + "): " + msg);
        }

        NSString* fn_name = [NSString stringWithUTF8String:kernel_name.c_str()];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (!fn) {
            return err("MicroCompiler function not found: " + kernel_name);
        }

        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
        if (binary_archive_ != nullptr) {
            id<MTLBinaryArchive> archive = (__bridge id<MTLBinaryArchive>)binary_archive_;
            desc.binaryArchives = @[ archive ];
        }

        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc
                                                                             options:MTLPipelineOptionNone
                                                                          reflection:nil
                                                                               error:&error];
        if (!pso) {
            std::string msg = error ? [[error localizedDescription] UTF8String] : "PSO build failed";
            return err("MicroCompiler pipeline error (" + kernel_name + "): " + msg);
        }

        if (binary_archive_ != nullptr) {
            id<MTLBinaryArchive> archive = (__bridge id<MTLBinaryArchive>)binary_archive_;
            NSError* arch_err = nil;
            [archive addComputePipelineFunctionsWithDescriptor:desc error:&arch_err];
            if (!arch_err) {
                ++stats_.archive_cache_hits;
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats_.total_compile_ms += ms;
        ++stats_.compiled_kernels;

        CompiledPipeline cp;
        cp.pipeline_state = (__bridge_retained void*)pso;
        cp.max_threads_per_threadgroup = static_cast<uint32_t>(pso.maxTotalThreadsPerThreadgroup);
        cp.simd_width = static_cast<uint32_t>(pso.threadExecutionWidth);
        cp.kernel_name = kernel_name;
        (void)fnv1a_64(cache_key);
        cache_.emplace(cache_key, cp);
        return cp;
    }
}

CompilerStats MicroCompiler::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

Result<void> MicroCompiler::flush_archive() const {
    std::lock_guard<std::mutex> lock(mu_);
    if (binary_archive_ == nullptr || archive_path_.empty()) return ok();
    @autoreleasepool {
        std::filesystem::path p(archive_path_);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }
        id<MTLBinaryArchive> archive = (__bridge id<MTLBinaryArchive>)binary_archive_;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path_.c_str()]];
        NSError* error = nil;
        if (![archive serializeToURL:url error:&error]) {
            std::string msg = error ? [[error localizedDescription] UTF8String] : "archive serialize error";
            return err(msg);
        }
    }
    return ok();
}

}  // namespace sillycon
