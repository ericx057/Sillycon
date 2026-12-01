#pragma once

#include "sillycon/memory/pool_allocator.h"
#include "sillycon/metal/kernel_library.h"
#include "sillycon/model/gguf_file.h"
#include "sillycon/model/inkling2.h"
#include "weight_map.h"

#import <Metal/Metal.h>

#include <array>
#include <memory>
#include <vector>

namespace sillycon {

using kargs::gpu_ptr;

constexpr uint32_t kLoopControllers = 4;

struct PtrList {
    std::array<gpu_ptr, kargs::kMixMaxStates> v{};
    uint32_t n = 0;
    void push(gpu_ptr p) { v[n++] = p; }
};

struct Inkling2Layer {
    TensorRef attn_norm, q_norm, k_norm, v_norm;
    TensorRef wq, wk, wv, wo, wgate, wrel, wsink, wk_taps, wv_taps;
    TensorRef q_clip, rel_bias, rel_clip, k_conv, v_conv, attn_post_conv, ffn_post_conv;
    TensorRef attn_res_query, ffn_res_query, ffn_norm, gate_inp, exp_bias;
    TensorRef gate_up, gate_up_scale, down, down_scale;
    TensorRef msg_query;
    std::array<TensorRef, kLoopControllers> ctrl_down, ctrl_gain, ctrl_forget;
};

struct Inkling2Weights {
    TensorRef tok_embd, tok_norm, output, output_norm, output_res_query;
    std::vector<Inkling2Layer> layers;
};

struct Inkling2Acts {
    gpu_ptr x, prelude, bank_out, token, argmax;
    std::vector<gpu_ptr> blocks, bank;
    gpu_ptr mix[4], ctrl_out[4], msg[4], ctrl_norm[4], ctrl_down[4], ctrl_gain[4], ctrl_forget[4], normed[3];
    gpu_ptr q, k, v, r, gate, sink, k_taps, v_taps, attn_out, partial, o, ffn_mix, ffn_normed;
    gpu_ptr router_logits, expert_ids, expert_weights, gate_up, act, expert_out, ffn_out, logits;
};

struct Inkling2Slot {
    uint32_t phys = 0;
    bool swa = false;
    uint32_t ring = 0;
    gpu_ptr k_cache = 0;
    gpu_ptr v_cache = 0;
    gpu_ptr k_scale = 0;
    gpu_ptr v_scale = 0;
    gpu_ptr conv_state = 0;
};

struct Inkling2Runner::Impl {
    Inkling2Config cfg;
    Inkling2Options opts;
    std::unique_ptr<GgufFile> file;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::unique_ptr<KernelLibrary> lib;
    std::vector<id<MTLBuffer>> weight_buffers;
    id<MTLBuffer> pool = nil;
    id<MTLBuffer> kv = nil;
    id<MTLResidencySet> residency = nil;
    std::unique_ptr<PoolAllocator> allocator;
    Inkling2Weights w;
    Inkling2Acts a{};
    std::vector<Inkling2Slot> slots;
    Inkling2StepTiming timing;

    Result<void> map_weights();
    Result<TensorRef> bind(const std::string& name, std::initializer_list<uint32_t> allowed_types, bool required = true);
    Result<void> bind_all();
    Result<void> allocate_runtime();
    Result<void> make_resident();

    gpu_ptr pool_addr(size_t offset) const { return pool.gpuAddress + offset; }
    uint8_t* pool_host(gpu_ptr addr) const { return static_cast<uint8_t*>(pool.contents) + (addr - pool.gpuAddress); }

    void encode_layer(GpuEncoder& e, uint32_t slot, uint32_t ip, uint32_t pos, PtrList& blocks,
                      const gpu_ptr* msgs);
    void encode_controls(GpuEncoder& e, const Inkling2Layer& L, uint32_t first, uint32_t count, const gpu_ptr* cur,
                         const gpu_ptr* msg, gpu_ptr* out);
    void encode_mix(GpuEncoder& e, const PtrList& pre, gpu_ptr raw, gpu_ptr query, uint32_t nq,
                    const gpu_ptr* outs);
    void encode_norm(GpuEncoder& e, std::initializer_list<kargs::NormDesc> descs, float eps);
    void encode_copy(GpuEncoder& e, gpu_ptr src, gpu_ptr dst, uint32_t n);
};

}  // namespace sillycon
