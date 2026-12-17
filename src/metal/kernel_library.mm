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

#include "sillycon/metal/kernel_library.h"

#include "kernel_source.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <mutex>

#import <Dispatch/Dispatch.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

namespace sillycon {

namespace {

constexpr const char* kKernelNames[] = {
    "k_get_row", "k_attn_decode", "k_attn_decode_gqa", "k_attn_reduce", "k_rmsnorm", "k_head_norm", "k_short_conv",
    "k_state_mix", "k_router", "k_glu", "k_weighted_sum", "k_gated_update", "k_argmax", "k_copy",
    "k_moe_group", "k_hc_init", "k_hc_norm", "k_hc_scale_silu", "k_hc_pre", "k_hc_post", "k_hc_post_norm", "k_gdn_conv_silu",
    "k_gdn_step", "k_gdn_step_tiled", "k_gdn_norm_gate", "k_qwen4_qkv_prep", "k_ple_gate", "k_ple_dilated_conv", "k_shexp_gate_add",
    "k_moe_shexp_combine", "k_hc_up_pre", "k_mtp_eh_concat", "k_q6k_to_nvfp4",
};
static_assert(sizeof(kKernelNames) / sizeof(kKernelNames[0]) == size_t(Kernel::Count));

constexpr uint32_t kMinTiles = 80;

uint32_t gemv_rows(uint32_t type) {
    switch (type) {
        case kargs::W_MXFP4:
        case kargs::W_NVFP4:
        case kargs::W_Q4_K:
        case kargs::W_Q5_K:
        case kargs::W_Q6_K:
        case kargs::W_IQ2_XS:
        case kargs::W_IQ2_S:
        case kargs::W_IQ3_XXS:
        case kargs::W_IQ3_S:
        case kargs::W_IQ4_XS: return 8;
        case kargs::W_IQ4_NL:
        case kargs::W_Q8_0: return 4;
        default: return 4;
    }
}

uint32_t unit_elems(uint32_t type) {
    switch (type) {
        case kargs::W_F32: return 4;
        case kargs::W_MXFP4:
        case kargs::W_NVFP4:
        case kargs::W_Q4_K:
        case kargs::W_Q6_K:
        case kargs::W_IQ2_XS:
        case kargs::W_IQ2_S:
        case kargs::W_IQ3_XXS:
        case kargs::W_IQ3_S:
        case kargs::W_IQ4_NL:
        case kargs::W_IQ4_XS: return 32;
        case kargs::W_Q5_K: return 16;
        default: return 8;
    }
}

uint32_t desc_rows(const kargs::GemvDesc& d) {
    return d.w_up ? gemv_rows(d.type) / 2 : gemv_rows(d.type);
}

uint32_t lanes_per_row(uint32_t type, uint32_t rows, uint32_t n_mats, uint32_t cols) {
    const uint32_t units = cols / unit_elems(type);
    uint32_t lpr = 1;
    double best = 0.0;
    for (uint32_t l = 1; l <= 32 && l <= units; l <<= 1) {
        const double eff = double(units) / double((units + l - 1) / l * l);
        if (eff >= best) {
            best = eff;
            lpr = l;
        }
    }
    auto tiles_at_sg = [&](uint32_t l, uint32_t nt) {
        const uint32_t per_tile = (nt / l) * gemv_rows(type);
        return (rows + per_tile - 1) / per_tile * std::max(1u, n_mats);
    };
    while (lpr < kargs::kGemvThreads && lpr * 2 <= units && tiles_at_sg(lpr, 32) < kMinTiles) {
        const uint32_t next_l = lpr << 1;
        const double next_eff = double(units) / double((units + next_l - 1) / next_l * next_l);
        if (next_l > 32 && next_eff < 0.85) break;
        lpr = next_l;
    }
    return lpr;
}


}  // namespace

Result<std::unique_ptr<KernelLibrary>> KernelLibrary::create(void* mtl_device, void* mtl_queue) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion3_1;
        opts.mathMode = MTLMathModeFast;
        NSError* error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kKernelSource]
                                               options:opts
                                                 error:&error];
        if (!lib) {
            return err(std::string("Metal kernel compile failed: ") +
                       (error ? [[error localizedDescription] UTF8String] : "unknown"));
        }
        auto out = std::unique_ptr<KernelLibrary>(new KernelLibrary());
        out->device_ = mtl_device;
        out->event_ = (__bridge_retained void*)[dev newEvent];
        out->queue_ = mtl_queue;

        const size_t n_base = size_t(Kernel::Count);
        const size_t n_wt = std::size(kargs::kWeightTypes);
        const size_t n_ap = out->attn_prefill_pipelines_.size();
        const size_t total = n_base + 8 * n_wt + n_ap;
        std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::string err_msg;
        auto record_err = [&](std::string msg) {
            if (!failed.exchange(true, std::memory_order_acq_rel)) {
                std::lock_guard<std::mutex> lk(err_mu);
                err_msg = std::move(msg);
            }
        };

        KernelLibrary* raw_out = out.get();
        std::atomic<bool>* failed_ptr = &failed;
        auto* record_err_ptr = &record_err;
        dispatch_apply(total, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
            if (failed_ptr->load(std::memory_order_relaxed)) return;
            @autoreleasepool {
                NSError* local_err = nil;
                if (idx < n_base) {
                    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:kKernelNames[idx]]];
                    if (!fn) { (*record_err_ptr)(std::string("missing kernel ") + kKernelNames[idx]); return; }
                    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&local_err];
                    if (!ps) { (*record_err_ptr)(std::string("pipeline failed for ") + kKernelNames[idx]); return; }
                    raw_out->pipelines_[idx] = (__bridge_retained void*)ps;
                } else if (idx < n_base + n_wt) {
                    const size_t i = idx - n_base;
                    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                    const uint32_t type = kargs::kWeightTypes[i];
                    const uint32_t rows = gemv_rows(type);
                    [fc setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
                    [fc setConstantValue:&rows type:MTLDataTypeUInt atIndex:1];
                    id<MTLFunction> fn = [lib newFunctionWithName:@"k_gemv" constantValues:fc error:&local_err];
                    if (!fn) { (*record_err_ptr)("missing kernel k_gemv"); return; }
                    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&local_err];
                    if (!ps) { (*record_err_ptr)("gemv pipeline failed for weight type " + std::to_string(type)); return; }
                    raw_out->gemv_pipelines_[type] = (__bridge_retained void*)ps;
                } else if (idx < n_base + 2 * n_wt) {
                    const size_t i = idx - n_base - n_wt;
                    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                    const uint32_t type = kargs::kWeightTypes[i];
                    const uint32_t rows = gemv_rows(type);
                    const bool xh = false;
                    [fc setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
                    [fc setConstantValue:&rows type:MTLDataTypeUInt atIndex:1];
                    [fc setConstantValue:&xh type:MTLDataTypeBool atIndex:3];
                    id<MTLFunction> gfn = [lib newFunctionWithName:@"k_gemm" constantValues:fc error:&local_err];
                    if (!gfn) { (*record_err_ptr)("missing kernel k_gemm"); return; }
                    id<MTLComputePipelineState> gps = [dev newComputePipelineStateWithFunction:gfn error:&local_err];
                    if (!gps) { (*record_err_ptr)("gemm pipeline failed for weight type " + std::to_string(type)); return; }
                    raw_out->gemm_pipelines_[type] = (__bridge_retained void*)gps;
                } else if (idx < n_base + 3 * n_wt) {
                    const size_t i = idx - n_base - 2 * n_wt;
                    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                    const uint32_t type = kargs::kWeightTypes[i];
                    const uint32_t rows = gemv_rows(type);
                    const bool xh = false;
                    [fc setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
                    [fc setConstantValue:&rows type:MTLDataTypeUInt atIndex:1];
                    [fc setConstantValue:&xh type:MTLDataTypeBool atIndex:3];
                    id<MTLFunction> gfn = [lib newFunctionWithName:@"k_gemm_bn32" constantValues:fc error:&local_err];
                    if (!gfn) { (*record_err_ptr)("missing kernel k_gemm_bn32"); return; }
                    id<MTLComputePipelineState> gps = [dev newComputePipelineStateWithFunction:gfn error:&local_err];
                    if (!gps) { (*record_err_ptr)("gemm32 pipeline failed for weight type " + std::to_string(type)); return; }
                    raw_out->gemm32_pipelines_[type] = (__bridge_retained void*)gps;
                } else if (idx < n_base + 4 * n_wt) {
                    const size_t i = idx - n_base - 3 * n_wt;
                    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                    const uint32_t type = kargs::kWeightTypes[i];
                    const uint32_t rows = gemv_rows(type);
                    const bool xh = true;
                    [fc setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
                    [fc setConstantValue:&rows type:MTLDataTypeUInt atIndex:1];
                    [fc setConstantValue:&xh type:MTLDataTypeBool atIndex:3];
                    id<MTLFunction> gfn = [lib newFunctionWithName:@"k_gemm" constantValues:fc error:&local_err];
                    if (!gfn) { (*record_err_ptr)("missing kernel k_gemm"); return; }
                    id<MTLComputePipelineState> gps = [dev newComputePipelineStateWithFunction:gfn error:&local_err];
                    if (!gps) { (*record_err_ptr)("gemm half pipeline failed for weight type " + std::to_string(type)); return; }
                    raw_out->gemmh_pipelines_[type] = (__bridge_retained void*)gps;
                } else if (idx < n_base + 5 * n_wt) {
                    const size_t i = idx - n_base - 4 * n_wt;
                    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                    const uint32_t type = kargs::kWeightTypes[i];
                    const uint32_t rows = gemv_rows(type);
                    const bool xh = true;
                    [fc setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
                    [fc setConstantValue:&rows type:MTLDataTypeUInt atIndex:1];
                    [fc setConstantValue:&xh type:MTLDataTypeBool atIndex:3];
                    id<MTLFunction> gfn = [lib newFunctionWithName:@"k_gemm_bn32" constantValues:fc error:&local_err];
                    if (!gfn) { (*record_err_ptr)("missing kernel k_gemm_bn32"); return; }
                    id<MTLComputePipelineState> gps = [dev newComputePipelineStateWithFunction:gfn error:&local_err];
                    if (!gps) { (*record_err_ptr)("gemm32 half pipeline failed for weight type " + std::to_string(type)); return; }
                    raw_out->gemm32h_pipelines_[type] = (__bridge_retained void*)gps;
                } else if (idx < n_base + 6 * n_wt) {
                    const size_t i = idx - n_base - 5 * n_wt;
                    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                    const uint32_t type = kargs::kWeightTypes[i];
                    const uint32_t rows = gemv_rows(type);
                    [fc setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
                    [fc setConstantValue:&rows type:MTLDataTypeUInt atIndex:1];
                    id<MTLFunction> fn = [lib newFunctionWithName:@"k_gemv2" constantValues:fc error:&local_err];
                    if (!fn) { (*record_err_ptr)("missing kernel k_gemv2"); return; }
                    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&local_err];
                    if (!ps) { (*record_err_ptr)("gemv2 pipeline failed for weight type " + std::to_string(type)); return; }
                    raw_out->gemv2_pipelines_[type] = (__bridge_retained void*)ps;
                } else if (idx < n_base + 7 * n_wt) {
                    const size_t i = idx - n_base - 6 * n_wt;
                    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                    const uint32_t type = kargs::kWeightTypes[i];
                    const uint32_t rows = gemv_rows(type);
                    [fc setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
                    [fc setConstantValue:&rows type:MTLDataTypeUInt atIndex:1];
                    id<MTLFunction> fn = [lib newFunctionWithName:@"k_gemv3" constantValues:fc error:&local_err];
                    if (!fn) { (*record_err_ptr)("missing kernel k_gemv3"); return; }
                    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&local_err];
                    if (!ps) { (*record_err_ptr)("gemv3 pipeline failed for weight type " + std::to_string(type)); return; }
                    raw_out->gemv3_pipelines_[type] = (__bridge_retained void*)ps;
                } else if (idx < n_base + 8 * n_wt) {
                    const size_t i = idx - n_base - 7 * n_wt;
                    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                    const uint32_t type = kargs::kWeightTypes[i];
                    const uint32_t rows = gemv_rows(type);
                    [fc setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
                    [fc setConstantValue:&rows type:MTLDataTypeUInt atIndex:1];
                    id<MTLFunction> fn = [lib newFunctionWithName:@"k_gemv_dedup" constantValues:fc error:&local_err];
                    if (!fn) { (*record_err_ptr)("missing kernel k_gemv_dedup"); return; }
                    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&local_err];
                    if (!ps) { (*record_err_ptr)("gemv dedup pipeline failed for weight type " + std::to_string(type)); return; }
                    raw_out->gemv_dedup_pipelines_[type] = (__bridge_retained void*)ps;
                } else {
                    const size_t i = idx - n_base - 8 * n_wt;
                    MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                    const uint32_t hd = kargs::kAttnPrefillHeadDims[i];
                    [fc setConstantValue:&hd type:MTLDataTypeUInt atIndex:2];
                    id<MTLFunction> fn = [lib newFunctionWithName:@"k_attn_prefill" constantValues:fc error:&local_err];
                    if (!fn) { (*record_err_ptr)("missing kernel k_attn_prefill"); return; }
                    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&local_err];
                    if (!ps) { (*record_err_ptr)("attention prefill pipeline failed for head_dim " + std::to_string(hd)); return; }
                    raw_out->attn_prefill_pipelines_[i] = (__bridge_retained void*)ps;
                }
            }
        });
        if (failed.load(std::memory_order_acquire)) return err(err_msg);
        return out;
    }
}

KernelLibrary::~KernelLibrary() {
    if (event_) CFRelease(event_);
    for (void* p : pipelines_) {
        if (p) CFRelease(p);
    }
    for (void* p : gemv_pipelines_) {
        if (p) CFRelease(p);
    }
    for (void* p : gemv_dedup_pipelines_) {
        if (p) CFRelease(p);
    }
    for (void* p : gemv2_pipelines_) {
        if (p) CFRelease(p);
    }
    for (void* p : gemv3_pipelines_) {
        if (p) CFRelease(p);
    }
    for (void* p : gemm_pipelines_) {
        if (p) CFRelease(p);
    }
    for (void* p : gemmh_pipelines_) {
        if (p) CFRelease(p);
    }
    for (void* p : gemm32_pipelines_) {
        if (p) CFRelease(p);
    }
    for (void* p : gemm32h_pipelines_) {
        if (p) CFRelease(p);
    }
    for (void* p : attn_prefill_pipelines_) {
        if (p) CFRelease(p);
    }
}

void* KernelLibrary::gemv_pipeline(uint32_t weight_type) const {
    return weight_type < kMaxWeightType ? gemv_pipelines_[weight_type] : nullptr;
}

void* KernelLibrary::gemv_dedup_pipeline(uint32_t weight_type) const {
    return weight_type < kMaxWeightType ? gemv_dedup_pipelines_[weight_type] : nullptr;
}

void* KernelLibrary::gemv2_pipeline(uint32_t weight_type) const {
    return weight_type < kMaxWeightType ? gemv2_pipelines_[weight_type] : nullptr;
}

void* KernelLibrary::gemv3_pipeline(uint32_t weight_type) const {
    return weight_type < kMaxWeightType ? gemv3_pipelines_[weight_type] : nullptr;
}

GpuEncoder::GpuEncoder(const KernelLibrary& lib) : lib_(lib) {
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)lib.queue();
        id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
        if (lib.event_value() > 0) [cb encodeWaitForEvent:(__bridge id<MTLEvent>)lib.event() value:lib.event_value()];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        cmd_ = (__bridge_retained void*)cb;
        enc_ = (__bridge_retained void*)enc;
    }
}

GpuEncoder::~GpuEncoder() {
    if (enc_) {
        [(__bridge id<MTLComputeCommandEncoder>)enc_ endEncoding];
        CFRelease(enc_);
    }
    if (cmd_) CFRelease(cmd_);
    if (first_cmd_) CFRelease(first_cmd_);
}

void GpuEncoder::dispatch_raw(Kernel k, const void* args, size_t len, Dim3 groups, Dim3 threads, bool barrier) {
    dispatch_pipeline(lib_.pipeline(k), args, len, groups, threads, barrier);
}

void GpuEncoder::dispatch_pipeline(void* pipeline, const void* args, size_t len, Dim3 groups, Dim3 threads,
                                   bool barrier, size_t tg_mem) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_;
    if (pipeline != last_pipeline_) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pipeline];
        last_pipeline_ = pipeline;
    }
    [enc setBytes:args length:len atIndex:0];
    if (tg_mem > 0) [enc setThreadgroupMemoryLength:tg_mem atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(groups.x, groups.y, groups.z)
        threadsPerThreadgroup:MTLSizeMake(threads.x, threads.y, threads.z)];
    if (barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    ++dispatches_;
}

void GpuEncoder::dispatch_indirect(void* pipeline, const void* args, size_t len, void* indirect_buf,
                                   size_t indirect_offset, Dim3 threads, bool barrier) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_;
    if (pipeline != last_pipeline_) {
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pipeline];
        last_pipeline_ = pipeline;
    }
    [enc setBytes:args length:len atIndex:0];
    [enc dispatchThreadgroupsWithIndirectBuffer:(__bridge id<MTLBuffer>)indirect_buf
                           indirectBufferOffset:indirect_offset
                          threadsPerThreadgroup:MTLSizeMake(threads.x, threads.y, threads.z)];
    if (barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    ++dispatches_;
}



void GpuEncoder::gemv(const kargs::GemvDesc* descs, size_t count, bool final_barrier) {
    kargs::GemvArgs batch;
    batch.n_desc = 0;
    auto submit = [&](bool barrier) {
        uint32_t max_lpr = 1;
        uint32_t tiles_64 = 0;
        for (uint32_t j = 0; j < batch.n_desc; ++j) {
            max_lpr = std::max(max_lpr, batch.d[j].lanes_per_row);
            const uint32_t grid_mats = std::max(1u, batch.d[j].n_mats);
            const uint32_t per64 = std::max(1u, 64u / batch.d[j].lanes_per_row) * desc_rows(batch.d[j]);
            tiles_64 += (batch.d[j].rows + per64 - 1) / per64 * grid_mats;
        }
        uint32_t nt = kargs::kGemvThreads;
        if (max_lpr <= 32) nt = tiles_64 < kMinTiles ? 32u : 64u;
        uint32_t tiles = 0;
        for (uint32_t j = 0; j < batch.n_desc; ++j) {
            auto& dj = batch.d[j];
            dj.tile0 = tiles;
            const uint32_t grid_mats = std::max(1u, dj.n_mats);
            const uint32_t rows_per_tile = (nt / dj.lanes_per_row) * desc_rows(dj);
            tiles += (dj.rows + rows_per_tile - 1) / rows_per_tile * grid_mats;
        }
        const size_t bytes = offsetof(kargs::GemvArgs, d) + batch.n_desc * sizeof(kargs::GemvDesc);
        dispatch_pipeline(lib_.gemv_pipeline(batch.d[0].type), &batch, bytes, {tiles}, {nt}, barrier);
        batch.n_desc = 0;
    };
    for (size_t i = 0; i < count; ++i) {
        kargs::GemvDesc d = descs[i];
        if (batch.n_desc == kargs::kGemvMaxDesc || (batch.n_desc > 0 && batch.d[0].type != d.type)) submit(false);
        const uint32_t grid_mats = std::max(1u, d.n_mats);
        d.lanes_per_row = lanes_per_row(d.type, d.rows, grid_mats, d.cols);
        if (d.w_up) d.lanes_per_row = std::min(32u, d.lanes_per_row);
        batch.d[batch.n_desc++] = d;
    }
    if (batch.n_desc > 0) submit(final_barrier);
}

void GpuEncoder::gemv_dedup(const kargs::GemvDesc* descs, size_t count, bool final_barrier) {
    kargs::GemvArgs batch;
    batch.n_desc = 0;
    auto dedup_rows = [](const kargs::GemvDesc& d) {
        return desc_rows(d);
    };
    auto submit = [&](bool barrier) {
        uint32_t max_lpr = 1;
        uint32_t tiles_64 = 0;
        for (uint32_t j = 0; j < batch.n_desc; ++j) {
            max_lpr = std::max(max_lpr, batch.d[j].lanes_per_row);
            const uint32_t grid_mats = std::max(1u, batch.d[j].n_mats);
            const uint32_t per64 = std::max(1u, 64u / batch.d[j].lanes_per_row) * dedup_rows(batch.d[j]);
            tiles_64 += (batch.d[j].rows + per64 - 1) / per64 * grid_mats;
        }
        uint32_t nt = kargs::kGemvThreads;
        if (max_lpr <= 32) nt = tiles_64 < kMinTiles ? 32u : 64u;
        uint32_t tiles = 0;
        for (uint32_t j = 0; j < batch.n_desc; ++j) {
            auto& dj = batch.d[j];
            dj.tile0 = tiles;
            const uint32_t grid_mats = std::max(1u, dj.n_mats);
            const uint32_t rows_per_tile = (nt / dj.lanes_per_row) * dedup_rows(dj);
            tiles += (dj.rows + rows_per_tile - 1) / rows_per_tile * grid_mats;
        }
        const size_t bytes = offsetof(kargs::GemvArgs, d) + batch.n_desc * sizeof(kargs::GemvDesc);
        dispatch_pipeline(lib_.gemv_dedup_pipeline(batch.d[0].type), &batch, bytes, {tiles}, {nt}, barrier);
        batch.n_desc = 0;
    };
    for (size_t i = 0; i < count; ++i) {
        kargs::GemvDesc d = descs[i];
        if (batch.n_desc == kargs::kGemvMaxDesc || (batch.n_desc > 0 && batch.d[0].type != d.type)) submit(false);
        const uint32_t grid_mats = std::max(1u, d.n_mats);
        d.lanes_per_row = std::min(32u, lanes_per_row(d.type, d.rows, grid_mats, d.cols));
        batch.d[batch.n_desc++] = d;
    }
    if (batch.n_desc > 0) submit(final_barrier);
}

void GpuEncoder::gemv2(const kargs::GemvDesc* descs, size_t count) {
    kargs::GemvArgs batch;
    batch.n_desc = 0;
    auto submit = [&](bool barrier) {
        uint32_t max_lpr = 1;
        uint32_t tiles_64 = 0;
        for (uint32_t j = 0; j < batch.n_desc; ++j) {
            const auto& dj = batch.d[j];
            max_lpr = std::max(max_lpr, dj.lanes_per_row);
            const uint32_t r2 = std::max(1u, gemv_rows(dj.type) / 2);
            const uint32_t per64 = std::max(1u, 64u / dj.lanes_per_row) * r2;
            tiles_64 += (dj.rows + per64 - 1) / per64;
        }
        uint32_t nt = kargs::kGemvThreads;
        if (max_lpr <= 32) nt = tiles_64 < kMinTiles ? 32u : 64u;
        uint32_t tiles = 0;
        for (uint32_t j = 0; j < batch.n_desc; ++j) {
            auto& dj = batch.d[j];
            dj.tile0 = tiles;
            const uint32_t r2 = std::max(1u, gemv_rows(dj.type) / 2);
            const uint32_t rows_per_tile = (nt / dj.lanes_per_row) * r2;
            tiles += (dj.rows + rows_per_tile - 1) / rows_per_tile;
        }
        const size_t bytes = offsetof(kargs::GemvArgs, d) + batch.n_desc * sizeof(kargs::GemvDesc);
        dispatch_pipeline(lib_.gemv2_pipeline(batch.d[0].type), &batch, bytes, {tiles}, {nt}, barrier);
        batch.n_desc = 0;
    };
    for (size_t i = 0; i < count; ++i) {
        kargs::GemvDesc d = descs[i];
        if (batch.n_desc == kargs::kGemvMaxDesc || (batch.n_desc > 0 && batch.d[0].type != d.type)) submit(false);
        d.lanes_per_row = lanes_per_row(d.type, d.rows, 1, d.cols);
        batch.d[batch.n_desc++] = d;
    }
    if (batch.n_desc > 0) submit(true);
}

void GpuEncoder::gemv3(const kargs::GemvDesc* descs, size_t count) {
    kargs::GemvArgs batch;
    batch.n_desc = 0;
    auto submit = [&](bool barrier) {
        uint32_t max_lpr = 1;
        uint32_t tiles_64 = 0;
        for (uint32_t j = 0; j < batch.n_desc; ++j) {
            const auto& dj = batch.d[j];
            max_lpr = std::max(max_lpr, dj.lanes_per_row);
            const uint32_t r2 = std::max(1u, gemv_rows(dj.type) / 2);
            const uint32_t per64 = std::max(1u, 64u / dj.lanes_per_row) * r2;
            tiles_64 += (dj.rows + per64 - 1) / per64;
        }
        uint32_t nt = kargs::kGemvThreads;
        if (max_lpr <= 32) nt = tiles_64 < kMinTiles ? 32u : 64u;
        uint32_t tiles = 0;
        for (uint32_t j = 0; j < batch.n_desc; ++j) {
            auto& dj = batch.d[j];
            dj.tile0 = tiles;
            const uint32_t r2 = std::max(1u, gemv_rows(dj.type) / 2);
            const uint32_t rows_per_tile = (nt / dj.lanes_per_row) * r2;
            tiles += (dj.rows + rows_per_tile - 1) / rows_per_tile;
        }
        const size_t bytes = offsetof(kargs::GemvArgs, d) + batch.n_desc * sizeof(kargs::GemvDesc);
        dispatch_pipeline(lib_.gemv3_pipeline(batch.d[0].type), &batch, bytes, {tiles}, {nt}, barrier);
        batch.n_desc = 0;
    };
    for (size_t i = 0; i < count; ++i) {
        kargs::GemvDesc d = descs[i];
        if (batch.n_desc == kargs::kGemvMaxDesc || (batch.n_desc > 0 && batch.d[0].type != d.type)) submit(false);
        d.lanes_per_row = lanes_per_row(d.type, d.rows, 1, d.cols);
        batch.d[batch.n_desc++] = d;
    }
    if (batch.n_desc > 0) submit(true);
}

void* KernelLibrary::attn_prefill_pipeline(uint32_t head_dim) const {
    for (size_t i = 0; i < std::size(kargs::kAttnPrefillHeadDims); ++i) {
        if (kargs::kAttnPrefillHeadDims[i] == head_dim) return attn_prefill_pipelines_[i];
    }
    return nullptr;
}

size_t KernelLibrary::attn_prefill_tg_bytes(uint32_t head_dim) {
    return std::max(kargs::kAttnPrefillBQ, 2 * kargs::kAttnPrefillBK) * size_t(head_dim) * sizeof(uint16_t);
}

void* KernelLibrary::gemm_pipeline(uint32_t weight_type, bool x_half) const {
    if (weight_type >= kMaxWeightType) return nullptr;
    return x_half ? gemmh_pipelines_[weight_type] : gemm_pipelines_[weight_type];
}

void* KernelLibrary::gemm32_pipeline(uint32_t weight_type, bool x_half) const {
    if (weight_type >= kMaxWeightType) return nullptr;
    return x_half ? gemm32h_pipelines_[weight_type] : gemm32_pipelines_[weight_type];
}

void GpuEncoder::gemm(const kargs::GemmDesc* descs, size_t count) {
    kargs::GemmArgs batch;
    batch.n_desc = 0;
    uint32_t tiles = 0;
    auto submit = [&](bool barrier) {
        const bool use32 = batch.d[0].n_tok <= kargs::kGemmBN32 && batch.d[0].n_mats == 0;
        const size_t bytes = offsetof(kargs::GemmArgs, d) + batch.n_desc * sizeof(kargs::GemmDesc);
        const bool xh = (batch.d[0].flags & kargs::kGemmXHalf) != 0;
        void* pipe = use32 ? lib_.gemm32_pipeline(batch.d[0].type, xh) : lib_.gemm_pipeline(batch.d[0].type, xh);
        const uint32_t th = use32 ? kargs::kGemmThreads32 : kargs::kGemmThreads;
        dispatch_pipeline(pipe, &batch, bytes, {tiles}, {th}, barrier);
        batch.n_desc = 0;
        tiles = 0;
    };
    for (size_t i = 0; i < count; ++i) {
        kargs::GemmDesc d = descs[i];
        const bool cur32 = d.n_tok <= kargs::kGemmBN32 && d.n_mats == 0;
        const bool prev32 = batch.n_desc > 0 && batch.d[0].n_tok <= kargs::kGemmBN32 && batch.d[0].n_mats == 0;
        if (batch.n_desc == kargs::kGemmMaxDesc ||
            (batch.n_desc > 0 && (batch.d[0].type != d.type || cur32 != prev32 ||
                                  ((batch.d[0].flags ^ d.flags) & kargs::kGemmXHalf) != 0))) {
            submit(false);
        }
        const uint32_t bn = cur32 ? kargs::kGemmBN32 : kargs::kGemmBN;
        const uint32_t bm = (d.flags & kargs::kGemmGlu) ? kargs::kGemmBM / 2 : kargs::kGemmBM;
        d.row_tiles = (d.rows + bm - 1) / bm;
        d.tile0 = tiles;
        tiles += d.row_tiles * ((d.n_tok + bn - 1) / bn) * std::max(1u, d.n_mats);
        batch.d[batch.n_desc++] = d;
    }
    if (batch.n_desc > 0) submit(true);
}

void GpuEncoder::gemm_indirect(const kargs::GemmDesc* descs, size_t count, void* indirect_buf,
                               size_t indirect_offset, uint32_t bn) {
    const bool use32 = bn == kargs::kGemmBN32;
    kargs::GemmArgs batch{};
    uint32_t row_tiles = 0;
    auto submit = [&](bool barrier) {
        const size_t bytes = offsetof(kargs::GemmArgs, d) + batch.n_desc * sizeof(kargs::GemmDesc);
        const bool xh = (batch.d[0].flags & kargs::kGemmXHalf) != 0;
        void* pipe = use32 ? lib_.gemm32_pipeline(batch.d[0].type, xh) : lib_.gemm_pipeline(batch.d[0].type, xh);
        const uint32_t th = use32 ? kargs::kGemmThreads32 : kargs::kGemmThreads;
        dispatch_indirect(pipe, &batch, bytes, indirect_buf, indirect_offset, {th}, barrier);
        batch.n_desc = 0;
        row_tiles = 0;
    };
    for (size_t i = 0; i < count; ++i) {
        kargs::GemmDesc d = descs[i];
        if (batch.n_desc == kargs::kGemmMaxDesc ||
            (batch.n_desc > 0 && (batch.d[0].type != d.type || ((batch.d[0].flags ^ d.flags) & kargs::kGemmXHalf) != 0)))
            submit(false);
        d.row_tiles = (d.rows + kargs::kGemmBM - 1) / kargs::kGemmBM;
        d.tile0 = row_tiles;
        row_tiles += d.row_tiles;
        batch.d[batch.n_desc++] = d;
    }
    if (batch.n_desc > 0) submit(true);
}

void GpuEncoder::use_resource(void* mtl_buffer) {
    if (!mtl_buffer) return;
    [(__bridge id<MTLComputeCommandEncoder>)enc_ useResource:(__bridge id<MTLBuffer>)mtl_buffer
                                                       usage:MTLResourceUsageRead];
}

void GpuEncoder::flush(void* wait_event, uint64_t wait_value) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_;
        [enc endEncoding];
        CFRelease(enc_);
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd_;
        id<MTLEvent> ev = (__bridge id<MTLEvent>)lib_.event();
        const uint64_t value = lib_.next_event_value();
        [cb encodeSignalEvent:ev value:value];
        [cb commit];
        if (!first_cmd_) {
            first_cmd_ = cmd_;
        } else {
            CFRelease(cmd_);
        }
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)lib_.queue();
        id<MTLCommandBuffer> next = [q commandBufferWithUnretainedReferences];
        [next encodeWaitForEvent:ev value:value];
        if (wait_event) [next encodeWaitForEvent:(__bridge id<MTLEvent>)wait_event value:wait_value];
        cmd_ = (__bridge_retained void*)next;
        enc_ = (__bridge_retained void*)[next computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        last_pipeline_ = nullptr;
    }
}

void GpuEncoder::commit() {
    if (!enc_) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_;
    [enc endEncoding];
    CFRelease(enc_);
    enc_ = nullptr;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd_;
    [cb encodeSignalEvent:(__bridge id<MTLEvent>)lib_.event() value:lib_.next_event_value()];
    [cb commit];
}

Result<double> GpuEncoder::wait(bool spin) {
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd_;
    if (spin) {
        while (cb.status < MTLCommandBufferStatusCompleted) {
        }
    } else {
        [cb waitUntilCompleted];
    }
    if (cb.status != MTLCommandBufferStatusCompleted) {
        return err(std::string("GPU command buffer failed: ") +
                   (cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown"));
    }
    if (first_cmd_ && ((__bridge id<MTLCommandBuffer>)first_cmd_).status == MTLCommandBufferStatusError) {
        return err("GPU command buffer failed");
    }
    const double start = first_cmd_ ? ((__bridge id<MTLCommandBuffer>)first_cmd_).GPUStartTime : cb.GPUStartTime;
    const double end = cb.GPUEndTime;
    return (start > 0.0 && end >= start) ? (end - start) * 1000.0 : 0.0;
}

}  // namespace sillycon
