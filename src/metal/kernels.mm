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

#include "sillycon/metal/kernels.h"

#include <cmath>
#include <cstring>

namespace sillycon {

namespace {

struct GemvParams { uint32_t M, N, K, groups_per_row; };
struct RmsNormParams { uint32_t rows, hidden; float eps; };
struct RopeKvParams { uint32_t total_tokens, num_q_heads, num_kv_heads, max_blocks_per_seq; float rope_theta, rms_eps; };
struct VarlenAttnParams { uint32_t total_q_tokens, num_q_heads, num_kv_heads, max_blocks_per_seq; float scale; };
struct FlashDecodeParams { uint32_t batch_size, num_q_heads, num_kv_heads, max_blocks_per_seq, num_splits; float scale; };
struct ReduceParams { uint32_t batch_size, num_q_heads, num_splits; };
struct SwiGluParams { uint32_t total_elems; };
struct ProbeParams { uint32_t hidden, num_classes, token_offset; };
struct EmbedParams { uint32_t num_tokens, hidden, groups_per_row; };
struct ArgmaxParams { uint32_t rows, vocab; };
struct FusedQkvParams { uint32_t M, K, q_dim, kv_dim, q_groups, k_groups, v_groups, q_tgs, k_tgs; float eps; };
struct FusedMlpParams { uint32_t M, K, inter_dim, gate_groups, up_groups; float eps; };
struct SingleDecodeParams { uint32_t batch_size, num_q_heads, num_kv_heads, max_blocks_per_seq; float scale; };

template <size_t N>
inline void bind_buffers(id<MTLComputeCommandEncoder> enc,
                         const BufferView (&views)[N],
                         void* dummy_handle) {
    __unsafe_unretained id<MTLBuffer> bufs[N];
    NSUInteger offs[N];
    for (size_t i = 0; i < N; ++i) {
        if (views[i].valid()) {
            bufs[i] = (__bridge id<MTLBuffer>)views[i].buffer->raw_handle();
            offs[i] = views[i].offset;
        } else {
            bufs[i] = (__bridge id<MTLBuffer>)dummy_handle;
            offs[i] = 0;
        }
    }
    [enc setBuffers:bufs offsets:offs withRange:NSMakeRange(0, N)];
}

}  // namespace

CommandBatch::CommandBatch(std::shared_ptr<MetalDevice> device) : device_(std::move(device)) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)device_->raw_queue();
        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        cmd_buf_ = (__bridge_retained void*)cb;
        encoder_ = (__bridge_retained void*)enc;
    }
}

CommandBatch::~CommandBatch() {
    if (!committed_ && cmd_buf_ != nullptr) {
        end_encoder();
    }
    if (encoder_ != nullptr) {
        CFRelease(encoder_);
        encoder_ = nullptr;
    }
    if (cmd_buf_ != nullptr) {
        CFRelease(cmd_buf_);
        cmd_buf_ = nullptr;
    }
}

void CommandBatch::end_encoder() {
    if (encoder_ != nullptr) {
        id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder_;
        [enc endEncoding];
        CFRelease(encoder_);
        encoder_ = nullptr;
    }
}

uint64_t CommandBatch::commit_async() {
    if (committed_ || cmd_buf_ == nullptr) return 0;
    end_encoder();
    uint64_t fence = device_->next_fence_id();
    auto dev = device_;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd_buf_;
        [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
            dev->mark_fence_completed(fence);
        }];
        [cb commit];
    }
    committed_ = true;
    return fence;
}

uint64_t CommandBatch::commit_and_wait() {
    if (committed_ || cmd_buf_ == nullptr) return 0;
    end_encoder();
    uint64_t fence = device_->next_fence_id();
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd_buf_;
    [cb commit];
    [cb waitUntilCompleted];
    double g0 = cb.GPUStartTime;
    double g1 = cb.GPUEndTime;
    if (g1 > g0) last_gpu_ms_ = (g1 - g0) * 1000.0;
    device_->mark_fence_completed(fence);
    committed_ = true;
    return fence;
}

KernelRunner::KernelRunner(std::shared_ptr<MetalDevice> device,
                           std::shared_ptr<MicroCompiler> compiler)
    : device_(std::move(device)), compiler_(std::move(compiler)) {
    auto res = device_->alloc_shared(256, true);
    if (res) {
        dummy_buf_ = std::move(res.value());
        std::memset(dummy_buf_.data(), 0, dummy_buf_.size_bytes());
    }
}

void* KernelRunner::resolve_buf(BufferView view, size_t& out_offset) const {
    if (view.valid()) {
        out_offset = view.offset;
        return view.buffer->raw_handle();
    }
    out_offset = 0;
    return dummy_buf_.raw_handle();
}

Result<void> KernelRunner::encode_linear(CommandBatch& batch,
                                         BufferView x,
                                         const QuantLinearWeight& w,
                                         BufferView y,
                                         uint32_t m,
                                         EpilogueOp epilogue,
                                         BufferView residual) {
    if (m == 0 || w.out_features == 0 || w.in_features == 0) {
        return err("Invalid dimensions for encode_linear");
    }
    bool use_tiled = (m > 8);
    KernelSpec spec;
    spec.kind = use_tiled ? KernelKind::TiledGemm : KernelKind::QuantGemv;
    spec.quant_mode = w.spec.mode;
    spec.scale_format = w.spec.scale_format;
    spec.group_size = w.spec.group_size > 0 ? w.spec.group_size : 32;
    spec.batch_m = use_tiled ? 1u : m;
    spec.epilogue = epilogue;
    spec.has_bias = w.spec.has_biases;

    auto pso_res = compiler_->get_or_compile_pso(spec);
    if (!pso_res) return pso_res.error();

    uint32_t groups_per_row = (w.in_features + spec.group_size - 1u) / spec.group_size;
    GemvParams params{m, w.out_features, w.in_features, groups_per_row};

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch.raw_encoder();
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_res.value()];
    BufferView views[6] = {x, w.weight, w.scales, w.biases, y, residual};
    bind_buffers(enc, views, dummy_buf_.raw_handle());
    [enc setBytes:&params length:sizeof(params) atIndex:6];

    if (use_tiled) {
        MTLSize grid = MTLSizeMake((w.out_features + 63u) / 64u, (m + 63u) / 64u, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        bool use_quad = (m <= 6u && (spec.quant_mode == QuantMode::FP4_E2M1 ||
                                     spec.quant_mode == QuantMode::FP8_E4M3 ||
                                     spec.quant_mode == QuantMode::FP16 ||
                                     spec.quant_mode == QuantMode::BF16));
        uint32_t tg_threads = use_quad ? 64u : 128u;
        MTLSize grid = MTLSizeMake((w.out_features + 7u) / 8u, 1, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    }
    return ok();
}

Result<void> KernelRunner::encode_fused_rmsnorm_qkv(CommandBatch& batch,
                                                    BufferView x,
                                                    BufferView norm_w,
                                                    const QuantLinearWeight& wq,
                                                    const QuantLinearWeight& wk,
                                                    const QuantLinearWeight& wv,
                                                    BufferView q_out,
                                                    BufferView k_out,
                                                    BufferView v_out,
                                                    uint32_t m,
                                                    float eps) {
    if (m == 0 || m > 8) return err("encode_fused_rmsnorm_qkv supports 1 <= m <= 8");
    KernelSpec spec;
    spec.kind = KernelKind::FusedRmsNormQkv;
    spec.quant_mode = wq.spec.mode;
    spec.quant_mode_b = wk.spec.mode;
    spec.quant_mode_c = wv.spec.mode;
    spec.scale_format = wq.spec.scale_format;
    spec.scale_format_b = wk.spec.scale_format;
    spec.scale_format_c = wv.spec.scale_format;
    spec.group_size = wq.spec.group_size > 0 ? wq.spec.group_size : 32;
    spec.group_size_b = wk.spec.group_size > 0 ? wk.spec.group_size : 32;
    spec.group_size_c = wv.spec.group_size > 0 ? wv.spec.group_size : 32;
    spec.batch_m = m;

    auto pso_res = compiler_->get_or_compile_pso(spec);
    if (!pso_res) return pso_res.error();

    bool same_quant = (spec.quant_mode == spec.quant_mode_b &&
                       spec.quant_mode == spec.quant_mode_c &&
                       spec.scale_format == spec.scale_format_b &&
                       spec.scale_format == spec.scale_format_c &&
                       spec.group_size == spec.group_size_b &&
                       spec.group_size == spec.group_size_c);
    bool use_quad = (same_quant && m <= 6u && (spec.quant_mode == QuantMode::FP4_E2M1 ||
                                               spec.quant_mode == QuantMode::FP8_E4M3 ||
                                               spec.quant_mode == QuantMode::FP16 ||
                                               spec.quant_mode == QuantMode::BF16));
    uint32_t tg_threads = use_quad ? 64u : 128u;
    uint32_t q_tgs = (wq.out_features + 7u) / 8u;
    uint32_t k_tgs = (wk.out_features + 7u) / 8u;
    uint32_t v_tgs = (wv.out_features + 7u) / 8u;
    FusedQkvParams params{
        m, wq.in_features, wq.out_features, wk.out_features,
        (wq.in_features + spec.group_size - 1u) / spec.group_size,
        (wk.in_features + spec.group_size_b - 1u) / spec.group_size_b,
        (wv.in_features + spec.group_size_c - 1u) / spec.group_size_c,
        q_tgs, k_tgs, eps
    };

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch.raw_encoder();
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_res.value()];
    BufferView views[14] = {
        x, norm_w,
        wq.weight, wq.scales, wq.biases,
        wk.weight, wk.scales, wk.biases,
        wv.weight, wv.scales, wv.biases,
        q_out, k_out, v_out
    };
    bind_buffers(enc, views, dummy_buf_.raw_handle());
    [enc setBytes:&params length:sizeof(params) atIndex:14];
    [enc dispatchThreadgroups:MTLSizeMake(q_tgs + k_tgs + v_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    return ok();
}

Result<void> KernelRunner::encode_fused_rmsnorm_gate_up_swiglu(CommandBatch& batch,
                                                               BufferView x,
                                                               BufferView norm_w,
                                                               const QuantLinearWeight& w_gate,
                                                               const QuantLinearWeight& w_up,
                                                               BufferView out,
                                                               uint32_t m,
                                                               float eps) {
    if (m == 0 || m > 8) return err("encode_fused_rmsnorm_gate_up_swiglu supports 1 <= m <= 8");
    KernelSpec spec;
    spec.kind = KernelKind::FusedRmsNormGateUpSwiGlu;
    spec.quant_mode = w_gate.spec.mode;
    spec.quant_mode_b = w_up.spec.mode;
    spec.scale_format = w_gate.spec.scale_format;
    spec.scale_format_b = w_up.spec.scale_format;
    spec.group_size = w_gate.spec.group_size > 0 ? w_gate.spec.group_size : 32;
    spec.group_size_b = w_up.spec.group_size > 0 ? w_up.spec.group_size : 32;
    spec.batch_m = m;

    auto pso_res = compiler_->get_or_compile_pso(spec);
    if (!pso_res) return pso_res.error();

    FusedMlpParams params{
        m, w_gate.in_features, w_gate.out_features,
        (w_gate.in_features + spec.group_size - 1u) / spec.group_size,
        (w_up.in_features + spec.group_size_b - 1u) / spec.group_size_b,
        eps
    };

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch.raw_encoder();
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_res.value()];
    BufferView views[9] = {
        x, norm_w,
        w_gate.weight, w_gate.scales, w_gate.biases,
        w_up.weight, w_up.scales, w_up.biases,
        out
    };
    bind_buffers(enc, views, dummy_buf_.raw_handle());
    [enc setBytes:&params length:sizeof(params) atIndex:9];
    bool same_quant = (spec.quant_mode == spec.quant_mode_b &&
                       spec.scale_format == spec.scale_format_b &&
                       spec.group_size == spec.group_size_b);
    bool use_quad = (same_quant && m <= 6u && (spec.quant_mode == QuantMode::FP4_E2M1 ||
                                               spec.quant_mode == QuantMode::FP8_E4M3 ||
                                               spec.quant_mode == QuantMode::FP16 ||
                                               spec.quant_mode == QuantMode::BF16));
    uint32_t tg_threads = use_quad ? 64u : 128u;
    [enc dispatchThreadgroups:MTLSizeMake((w_gate.out_features + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    return ok();
}

Result<void> KernelRunner::encode_single_pass_flash_decode(CommandBatch& batch,
                                                           BufferView q,
                                                           BufferView k_pool,
                                                           BufferView v_pool,
                                                           BufferView k_scales,
                                                           BufferView v_scales,
                                                           BufferView seq_lens,
                                                           BufferView block_tables,
                                                           BufferView out,
                                                           uint32_t batch_size,
                                                           uint32_t num_q_heads,
                                                           uint32_t num_kv_heads,
                                                           uint32_t head_dim,
                                                           uint32_t page_size,
                                                           uint32_t max_blocks_per_seq,
                                                           DType kv_dtype) {
    KernelSpec spec;
    spec.kind = KernelKind::SinglePassFlashDecode;
    spec.head_dim = head_dim;
    spec.page_size = page_size;
    spec.kv_dtype = kv_dtype;
    auto pso_res = compiler_->get_or_compile_pso(spec);
    if (!pso_res) return pso_res.error();

    SingleDecodeParams params{
        batch_size, num_q_heads, num_kv_heads, max_blocks_per_seq,
        1.0f / std::sqrt(static_cast<float>(head_dim))
    };

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch.raw_encoder();
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_res.value()];
    BufferView views[8] = {q, k_pool, v_pool, k_scales, v_scales, seq_lens, block_tables, out};
    bind_buffers(enc, views, dummy_buf_.raw_handle());
    [enc setBytes:&params length:sizeof(params) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(num_q_heads, batch_size, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return ok();
}

Result<void> KernelRunner::encode_rmsnorm(CommandBatch& batch,
                                          BufferView x,
                                          BufferView residual,
                                          BufferView weight,
                                          BufferView out,
                                          uint32_t rows,
                                          uint32_t hidden,
                                          float eps,
                                          bool fuse_residual) {
    KernelSpec spec;
    spec.kind = KernelKind::FusedRmsNormResidual;
    spec.epilogue = fuse_residual ? EpilogueOp::AddResidual : EpilogueOp::None;
    auto pso_res = compiler_->get_or_compile_pso(spec);
    if (!pso_res) return pso_res.error();

    RmsNormParams params{rows, hidden, eps};
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch.raw_encoder();
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_res.value()];
    BufferView views[4] = {x, residual, weight, out};
    bind_buffers(enc, views, dummy_buf_.raw_handle());
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return ok();
}

Result<void> KernelRunner::encode_rope_kv_write(CommandBatch& batch,
                                                BufferView q,
                                                BufferView k,
                                                BufferView v,
                                                BufferView q_norm_w,
                                                BufferView k_norm_w,
                                                BufferView k_pool,
                                                BufferView v_pool,
                                                BufferView k_scales,
                                                BufferView v_scales,
                                                BufferView token_seq_id,
                                                BufferView token_pos,
                                                BufferView block_tables,
                                                uint32_t total_tokens,
                                                uint32_t num_q_heads,
                                                uint32_t num_kv_heads,
                                                uint32_t head_dim,
                                                uint32_t page_size,
                                                uint32_t max_blocks_per_seq,
                                                float rope_theta,
                                                float rms_eps,
                                                DType kv_dtype,
                                                bool qk_norm) {
    KernelSpec spec;
    spec.kind = KernelKind::FusedRopeKvWrite;
    spec.head_dim = head_dim;
    spec.page_size = page_size;
    spec.kv_dtype = kv_dtype;
    spec.qk_norm = qk_norm;
    auto pso_res = compiler_->get_or_compile_pso(spec);
    if (!pso_res) return pso_res.error();

    RopeKvParams params{total_tokens, num_q_heads, num_kv_heads, max_blocks_per_seq, rope_theta, rms_eps};
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch.raw_encoder();
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_res.value()];
    BufferView views[12] = {q, k, v, q_norm_w, k_norm_w, k_pool, v_pool,
                            k_scales, v_scales, token_seq_id, token_pos, block_tables};
    bind_buffers(enc, views, dummy_buf_.raw_handle());
    [enc setBytes:&params length:sizeof(params) atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(total_tokens, num_q_heads + num_kv_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return ok();
}

Result<void> KernelRunner::encode_varlen_flash_attn(CommandBatch& batch,
                                                    BufferView q,
                                                    BufferView k_pool,
                                                    BufferView v_pool,
                                                    BufferView k_scales,
                                                    BufferView v_scales,
                                                    BufferView token_seq_id,
                                                    BufferView token_pos,
                                                    BufferView block_tables,
                                                    BufferView out,
                                                    uint32_t total_q_tokens,
                                                    uint32_t num_q_heads,
                                                    uint32_t num_kv_heads,
                                                    uint32_t head_dim,
                                                    uint32_t page_size,
                                                    uint32_t max_blocks_per_seq,
                                                    DType kv_dtype) {
    KernelSpec spec;
    spec.kind = KernelKind::VarlenFlashAttn;
    spec.head_dim = head_dim;
    spec.page_size = page_size;
    spec.kv_dtype = kv_dtype;
    auto pso_res = compiler_->get_or_compile_pso(spec);
    if (!pso_res) return pso_res.error();

    VarlenAttnParams params{
        total_q_tokens, num_q_heads, num_kv_heads, max_blocks_per_seq,
        1.0f / std::sqrt(static_cast<float>(head_dim))
    };
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch.raw_encoder();
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_res.value()];
    BufferView views[9] = {q, k_pool, v_pool, k_scales, v_scales,
                           token_seq_id, token_pos, block_tables, out};
    bind_buffers(enc, views, dummy_buf_.raw_handle());
    [enc setBytes:&params length:sizeof(params) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(total_q_tokens, num_q_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return ok();
}

Result<void> KernelRunner::encode_paged_flash_decode(CommandBatch& batch,
                                                     BufferView q,
                                                     BufferView k_pool,
                                                     BufferView v_pool,
                                                     BufferView k_scales,
                                                     BufferView v_scales,
                                                     BufferView seq_lens,
                                                     BufferView block_tables,
                                                     BufferView partial_out,
                                                     BufferView partial_m,
                                                     BufferView partial_l,
                                                     BufferView out,
                                                     uint32_t batch_size,
                                                     uint32_t num_q_heads,
                                                     uint32_t num_kv_heads,
                                                     uint32_t head_dim,
                                                     uint32_t page_size,
                                                     uint32_t max_blocks_per_seq,
                                                     uint32_t num_splits,
                                                     DType kv_dtype) {
    KernelSpec dec_spec;
    dec_spec.kind = KernelKind::PagedFlashDecode;
    dec_spec.head_dim = head_dim;
    dec_spec.page_size = page_size;
    dec_spec.kv_dtype = kv_dtype;
    auto dec_pso = compiler_->get_or_compile_pso(dec_spec);
    if (!dec_pso) return dec_pso.error();

    KernelSpec red_spec;
    red_spec.kind = KernelKind::FlashDecodeReduce;
    red_spec.head_dim = head_dim;
    auto red_pso = compiler_->get_or_compile_pso(red_spec);
    if (!red_pso) return red_pso.error();

    FlashDecodeParams dparams{
        batch_size, num_q_heads, num_kv_heads, max_blocks_per_seq, num_splits,
        1.0f / std::sqrt(static_cast<float>(head_dim))
    };
    ReduceParams rparams{batch_size, num_q_heads, num_splits};

    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch.raw_encoder();
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)dec_pso.value()];
    BufferView views[10] = {q, k_pool, v_pool, k_scales, v_scales,
                            seq_lens, block_tables, partial_out, partial_m, partial_l};
    bind_buffers(enc, views, dummy_buf_.raw_handle());
    [enc setBytes:&dparams length:sizeof(dparams) atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(num_splits, num_q_heads, batch_size)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)red_pso.value()];
    BufferView rviews[4] = {partial_out, partial_m, partial_l, out};
    bind_buffers(enc, rviews, dummy_buf_.raw_handle());
    [enc setBytes:&rparams length:sizeof(rparams) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(num_q_heads, batch_size, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return ok();
}

Result<void> KernelRunner::encode_swiglu(CommandBatch& batch,
                                         BufferView gate,
                                         BufferView up,
                                         BufferView out,
                                         uint32_t total_elems) {
    KernelSpec spec;
    spec.kind = KernelKind::FusedSwiGlu;
    auto pso_res = compiler_->get_or_compile_pso(spec);
    if (!pso_res) return pso_res.error();

    SwiGluParams params{total_elems};
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch.raw_encoder();
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_res.value()];
    BufferView views[3] = {gate, up, out};
    bind_buffers(enc, views, dummy_buf_.raw_handle());
    [enc setBytes:&params length:sizeof(params) atIndex:3];
    uint32_t tg = 256;
    [enc dispatchThreadgroups:MTLSizeMake((total_elems + tg - 1u) / tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    return ok();
}

Result<void> KernelRunner::encode_residual_probe(CommandBatch& batch,
                                                 BufferView hidden_states,
                                                 BufferView probe_weights,
                                                 BufferView probe_bias,
                                                 BufferView scores_out,
                                                 uint32_t hidden,
                                                 uint32_t num_classes,
                                                 uint32_t token_offset,
                                                 bool normalize_h) {
    KernelSpec spec;
    spec.kind = KernelKind::ResidualToolProbe;
    spec.normalize_probe = normalize_h;
    auto pso_res = compiler_->get_or_compile_pso(spec);
    if (!pso_res) return pso_res.error();

    ProbeParams params{hidden, num_classes, token_offset};
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch.raw_encoder();
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_res.value()];
    BufferView views[4] = {hidden_states, probe_weights, probe_bias, scores_out};
    bind_buffers(enc, views, dummy_buf_.raw_handle());
    [enc setBytes:&params length:sizeof(params) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(num_classes, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return ok();
}

Result<void> KernelRunner::encode_embedding(CommandBatch& batch,
                                            BufferView token_ids,
                                            const QuantLinearWeight& embed_table,
                                            BufferView out,
                                            uint32_t num_tokens) {
    KernelSpec spec;
    spec.kind = KernelKind::EmbeddingLookup;
    spec.quant_mode = embed_table.spec.mode;
    spec.scale_format = embed_table.spec.scale_format;
    spec.group_size = embed_table.spec.group_size > 0 ? embed_table.spec.group_size : 32;
    auto pso_res = compiler_->get_or_compile_pso(spec);
    if (!pso_res) return pso_res.error();

    uint32_t groups_per_row = (embed_table.in_features + spec.group_size - 1u) / spec.group_size;
    EmbedParams params{num_tokens, embed_table.in_features, groups_per_row};
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch.raw_encoder();
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_res.value()];
    BufferView views[5] = {token_ids, embed_table.weight, embed_table.scales, embed_table.biases, out};
    bind_buffers(enc, views, dummy_buf_.raw_handle());
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((embed_table.in_features + 31u) / 32u, num_tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return ok();
}

Result<void> KernelRunner::encode_argmax(CommandBatch& batch,
                                         BufferView logits,
                                         BufferView out_tokens,
                                         uint32_t rows,
                                         uint32_t vocab) {
    KernelSpec spec;
    spec.kind = KernelKind::ArgmaxLogits;
    auto pso_res = compiler_->get_or_compile_pso(spec);
    if (!pso_res) return pso_res.error();

    ArgmaxParams params{rows, vocab};
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)batch.raw_encoder();
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_res.value()];
    BufferView views[2] = {logits, out_tokens};
    bind_buffers(enc, views, dummy_buf_.raw_handle());
    [enc setBytes:&params length:sizeof(params) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return ok();
}

}  // namespace sillycon
