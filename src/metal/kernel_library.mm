#include "sillycon/metal/kernel_library.h"

#include "kernel_source.h"

#include <algorithm>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

namespace sillycon {

namespace {

constexpr const char* kKernelNames[] = {
    "k_get_row", "k_attn_decode", "k_attn_reduce", "k_rmsnorm", "k_head_norm", "k_short_conv",
    "k_state_mix", "k_router", "k_glu", "k_weighted_sum", "k_gated_update", "k_argmax", "k_copy",
    "k_moe_group",
};
static_assert(sizeof(kKernelNames) / sizeof(kKernelNames[0]) == size_t(Kernel::Count));

constexpr uint32_t kMinTiles = 160;

uint32_t gemv_rows(uint32_t type) {
    switch (type) {
        case kargs::W_Q8_0: return 1;
        default: return 2;
    }
}

uint32_t unit_elems(uint32_t type) {
    switch (type) {
        case kargs::W_F32: return 4;
        case kargs::W_MXFP4:
        case kargs::W_NVFP4: return 32;
        case kargs::W_Q5_K: return 16;
        default: return 8;
    }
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
    auto tiles = [&](uint32_t l) {
        const uint32_t per_tile = kargs::kGemvThreads / l * gemv_rows(type);
        return (rows + per_tile - 1) / per_tile * std::max(1u, n_mats);
    };
    while (lpr < kargs::kGemvThreads && lpr * 2 <= units && tiles(lpr) < kMinTiles) lpr <<= 1;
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
        for (size_t i = 0; i < size_t(Kernel::Count); ++i) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:kKernelNames[i]]];
            if (!fn) return err(std::string("missing kernel ") + kKernelNames[i]);
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&error];
            if (!ps) return err(std::string("pipeline failed for ") + kKernelNames[i]);
            out->pipelines_[i] = (__bridge_retained void*)ps;
        }
        for (size_t i = 0; i < out->gemv_pipelines_.size(); ++i) {
            MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
            const uint32_t type = kargs::kWeightTypes[i];
            const uint32_t rows = gemv_rows(type);
            [fc setConstantValue:&type type:MTLDataTypeUInt atIndex:0];
            [fc setConstantValue:&rows type:MTLDataTypeUInt atIndex:1];
            id<MTLFunction> fn = [lib newFunctionWithName:@"k_gemv" constantValues:fc error:&error];
            if (!fn) return err("missing kernel k_gemv");
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&error];
            if (!ps) return err("gemv pipeline failed for weight type " + std::to_string(type));
            out->gemv_pipelines_[i] = (__bridge_retained void*)ps;
            id<MTLFunction> gfn = [lib newFunctionWithName:@"k_gemm" constantValues:fc error:&error];
            if (!gfn) return err("missing kernel k_gemm");
            id<MTLComputePipelineState> gps = [dev newComputePipelineStateWithFunction:gfn error:&error];
            if (!gps) return err("gemm pipeline failed for weight type " + std::to_string(type));
            out->gemm_pipelines_[i] = (__bridge_retained void*)gps;
        }
        for (size_t i = 0; i < out->attn_prefill_pipelines_.size(); ++i) {
            MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
            const uint32_t hd = kargs::kAttnPrefillHeadDims[i];
            [fc setConstantValue:&hd type:MTLDataTypeUInt atIndex:2];
            id<MTLFunction> fn = [lib newFunctionWithName:@"k_attn_prefill" constantValues:fc error:&error];
            if (!fn) return err("missing kernel k_attn_prefill");
            id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&error];
            if (!ps) return err("attention prefill pipeline failed for head_dim " + std::to_string(hd));
            out->attn_prefill_pipelines_[i] = (__bridge_retained void*)ps;
        }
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
    for (void* p : gemm_pipelines_) {
        if (p) CFRelease(p);
    }
    for (void* p : attn_prefill_pipelines_) {
        if (p) CFRelease(p);
    }
}

void* KernelLibrary::gemv_pipeline(uint32_t weight_type) const {
    for (size_t i = 0; i < std::size(kargs::kWeightTypes); ++i) {
        if (kargs::kWeightTypes[i] == weight_type) return gemv_pipelines_[i];
    }
    return nullptr;
}

GpuEncoder::GpuEncoder(const KernelLibrary& lib) : lib_(lib) {
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)lib.queue();
    id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    cmd_ = (__bridge_retained void*)cb;
    enc_ = (__bridge_retained void*)enc;
}

GpuEncoder::~GpuEncoder() {
    if (enc_) {
        [(__bridge id<MTLComputeCommandEncoder>)enc_ endEncoding];
        CFRelease(enc_);
    }
    if (cmd_) CFRelease(cmd_);
    if (first_cmd_) CFRelease(first_cmd_);
}

void GpuEncoder::dispatch_raw(Kernel k, const void* args, size_t len, Dim3 groups, Dim3 threads) {
    dispatch_pipeline(lib_.pipeline(k), args, len, groups, threads, true);
}

void GpuEncoder::dispatch_pipeline(void* pipeline, const void* args, size_t len, Dim3 groups, Dim3 threads,
                                   bool barrier) {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pipeline];
    [enc setBytes:args length:len atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(groups.x, groups.y, groups.z)
        threadsPerThreadgroup:MTLSizeMake(threads.x, threads.y, threads.z)];
    if (barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    ++dispatches_;
}



void GpuEncoder::gemv(const kargs::GemvDesc* descs, size_t count) {
    kargs::GemvArgs batch{};
    uint32_t tiles = 0;
    auto submit = [&](bool barrier) {
        dispatch_pipeline(lib_.gemv_pipeline(batch.d[0].type), &batch, sizeof(batch), {tiles}, {kargs::kGemvThreads},
                          barrier);
        batch.n_desc = 0;
        tiles = 0;
    };
    for (size_t i = 0; i < count; ++i) {
        kargs::GemvDesc d = descs[i];
        if (batch.n_desc == kargs::kGemvMaxDesc || (batch.n_desc > 0 && batch.d[0].type != d.type)) submit(false);
        const uint32_t grid_mats = std::max(1u, d.n_mats);
        d.lanes_per_row = lanes_per_row(d.type, d.rows, grid_mats, d.cols);
        d.tile0 = tiles;
        const uint32_t rows_per_tile = kargs::kGemvThreads / d.lanes_per_row * gemv_rows(d.type);
        tiles += (d.rows + rows_per_tile - 1) / rows_per_tile * grid_mats;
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

void* KernelLibrary::gemm_pipeline(uint32_t weight_type) const {
    for (size_t i = 0; i < std::size(kargs::kWeightTypes); ++i) {
        if (kargs::kWeightTypes[i] == weight_type) return gemm_pipelines_[i];
    }
    return nullptr;
}

void GpuEncoder::gemm(const kargs::GemmDesc* descs, size_t count) {
    kargs::GemmArgs batch{};
    uint32_t tiles = 0;
    auto submit = [&](bool barrier) {
        dispatch_pipeline(lib_.gemm_pipeline(batch.d[0].type), &batch, sizeof(batch), {tiles}, {kargs::kGemmThreads},
                          barrier);
        batch.n_desc = 0;
        tiles = 0;
    };
    for (size_t i = 0; i < count; ++i) {
        kargs::GemmDesc d = descs[i];
        if (batch.n_desc == kargs::kGemmMaxDesc || (batch.n_desc > 0 && batch.d[0].type != d.type)) submit(false);
        d.row_tiles = (d.rows + kargs::kGemmBM - 1) / kargs::kGemmBM;
        d.tile0 = tiles;
        tiles += d.row_tiles * ((d.n_tok + kargs::kGemmBN - 1) / kargs::kGemmBN) * std::max(1u, d.n_mats);
        batch.d[batch.n_desc++] = d;
    }
    if (batch.n_desc > 0) submit(true);
}

void GpuEncoder::flush() {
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
    cmd_ = (__bridge_retained void*)next;
    enc_ = (__bridge_retained void*)[next computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}

Result<double> GpuEncoder::commit_and_wait() {
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_;
    [enc endEncoding];
    CFRelease(enc_);
    enc_ = nullptr;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd_;
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        return err(std::string("GPU command buffer failed: ") +
                   (cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown"));
    }
    if (first_cmd_ && ((__bridge id<MTLCommandBuffer>)first_cmd_).status == MTLCommandBufferStatusError) {
        return err("GPU command buffer failed");
    }
    const double start = first_cmd_ ? ((__bridge id<MTLCommandBuffer>)first_cmd_).GPUStartTime : cb.GPUStartTime;
    return (cb.GPUEndTime - start) * 1000.0;
}

}  // namespace sillycon
