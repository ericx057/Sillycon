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

#include "sillycon/model/qwen4exp.h"

#include "sillycon/metal/kernel_library.h"
#include "weight_map.h"

#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace sillycon {

using kargs::gpu_ptr;

namespace {

constexpr size_t kPoolAlign = 256;
constexpr uint32_t kPrefillChunk = 512;
constexpr uint32_t kMtpChunk = 64;
constexpr uint32_t kMaxSpecTokens = 5;
constexpr uint32_t kMaxAttnSplits = 32;
constexpr uint32_t kPositionsPerSplit = 64;
constexpr uint32_t kLayersPerSubmit = 8;
constexpr uint32_t kEltThreads = 256;
constexpr uint32_t kMoeGroupThreads = 256;

constexpr int8_t kIq4nlHost[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            float v = float(mant) * 5.9604644775390625e-8f;
            return (sign ? -v : v);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

inline void dequant_iq4_nl_row(const uint8_t* src, float* dst, uint32_t n) {
    const uint32_t nb = n / 32;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 18;
        uint16_t d16;
        std::memcpy(&d16, blk, 2);
        const float d = fp16_to_fp32(d16);
        const uint8_t* qs = blk + 2;
        for (uint32_t j = 0; j < 16; ++j) {
            dst[j] = d * float(kIq4nlHost[qs[j] & 0xFu]);
            dst[j + 16] = d * float(kIq4nlHost[qs[j] >> 4]);
        }
        dst += 32;
    }
}

inline void dequant_q8_0_row(const uint8_t* src, float* dst, uint32_t n) {
    const uint32_t nb = n / 32;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 34;
        uint16_t d16;
        std::memcpy(&d16, blk, 2);
        const float d = fp16_to_fp32(d16);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (uint32_t j = 0; j < 32; ++j) dst[j] = d * float(qs[j]);
        dst += 32;
    }
}

std::string blk(uint32_t il, const char* suffix) { return "blk." + std::to_string(il) + "." + suffix; }
uint32_t groups(uint32_t n, uint32_t per) { return (n + per - 1) / per; }

const std::initializer_list<uint32_t> kAllMatTypes = {
    kargs::W_F32,    kargs::W_F16,    kargs::W_BF16,   kargs::W_Q8_0,   kargs::W_Q4_K,
    kargs::W_Q5_K,   kargs::W_Q6_K,   kargs::W_IQ2_XS, kargs::W_IQ2_S,  kargs::W_IQ3_XXS,
    kargs::W_IQ3_S,  kargs::W_IQ4_NL, kargs::W_IQ4_XS, kargs::W_MXFP4,  kargs::W_NVFP4,
};

}  // namespace

struct Qwen4Layer {
    bool recurrent = false;
    bool has_ple = false;
    uint32_t state_idx = 0;

    TensorRef hc_attn_norm, hc_attn_down_inject, hc_attn_up;
    TensorRef hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up;

    // Recurrent (Gated DeltaNet)
    TensorRef wqkv_z, ssm_conv1d, ssm_dt, ssm_a, ssm_ba, ssm_norm, ssm_out;

    // Full Attention
    TensorRef wq, wk, wv, wo, q_norm, k_norm;

    // PLE (layer 1)
    TensorRef ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    // MoE + Shared Expert
    TensorRef gate_inp, gate_exps, up_exps, down_exps;
    TensorRef gate_inp_shexp, gate_shexp, up_shexp, down_shexp;
    uint64_t g_stride = 0, u_stride = 0, d_stride = 0;

    // MTP NextN (blk.40)
    TensorRef nextn_eh_proj, nextn_enorm, nextn_hnorm;
    TensorRef nextn_hc_head_norm, nextn_hc_head_down, nextn_hc_head_up;
};

struct Qwen4Acts {
    gpu_ptr token, embd, res_hc, hc_xn, hc_xn_half, hc_lo_inject, hc_lo_half, hc_gate;
    gpu_ptr cur, cur_half, block_out;
    gpu_ptr qkvz, qkv_conv, ba, attn_out, attn_out_half;
    gpu_ptr q_full, q_out, attn_gate, k_in, v_in, partial;
    gpu_ptr ple_emb, ple_key, ple_val, ple_gated, ple_conv_in;
    gpu_ptr router_logits, expert_ids, expert_weights, expert_gate, expert_up, expert_act, expert_out;
    gpu_ptr row_map, expert_off, moe_tiles, moe_indirect;
    gpu_ptr shexp_gate, shexp_up, shexp_act, shexp_out;
    gpu_ptr logits, argmax, argmax_t1, rope_inv_freq;
    gpu_ptr mtp_h, mtp_eh, mtp_res_hc;
};

struct Qwen4ExpRunner::Impl {
    Qwen4ExpConfig cfg;
    Inkling2Options opts;
    std::unique_ptr<GgufFile> file;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::unique_ptr<KernelLibrary> lib;
    std::vector<id<MTLBuffer>> weight_buffers;
    id<MTLBuffer> pool = nil;
    id<MTLBuffer> ssm_buf = nil;
    id<MTLBuffer> conv_buf = nil;
    id<MTLBuffer> ple_conv_buf = nil;
    id<MTLBuffer> ssm_bak_buf = nil;
    id<MTLBuffer> conv_bak_buf = nil;
    id<MTLBuffer> ple_conv_bak_buf = nil;
    id<MTLBuffer> kv_buf = nil;
    id<MTLBuffer> draft_output_buf = nil;
    TensorRef draft_output{};
    id<MTLResidencySet> residency = nil;
    bool tight_mem = false;
    std::vector<uint32_t> layer_buf_mask;
    uint32_t head_buf_mask = 0;

    uint32_t buf_bit_for(gpu_ptr addr) const {
        if (!addr) return 0;
        for (size_t i = 0; i < weight_buffers.size() && i < 32; ++i) {
            const gpu_ptr base = weight_buffers[i].gpuAddress;
            if (addr >= base && addr < base + weight_buffers[i].length) return 1u << i;
        }
        return 0;
    }
    void use_mask(GpuEncoder& e, uint32_t mask) const {
        if (!tight_mem) return;
        for (uint32_t m = mask; m; m &= m - 1) {
            const uint32_t idx = uint32_t(__builtin_ctz(m));
            if (idx < weight_buffers.size()) e.use_resource((__bridge void*)weight_buffers[idx]);
        }
    }
    std::unique_ptr<PoolAllocator> allocator;

    TensorRef tok_embd, output, hc_head_norm, hc_head_down, hc_head_up;
    uint32_t tok_embd_buf_mask = 0;
    std::vector<Qwen4Layer> layers;
    uint32_t n_recr_layers = 0;
    uint32_t n_attn_layers = 0;
    float ssm_scale = 1.0f;

    const uint8_t* ple_table_ptr = nullptr;
    GgmlType ple_type = GgmlType::IQ4_NL;
    int ple_fd = -1;
    uint64_t ple_file_offset = 0;
    uint64_t ple_row_bytes = 0;
    std::vector<uint32_t> token_history;

    // Preallocated O(1) power-of-2 6-gram hash table for MTP draft lookup (replaces O(pos) backward scan).
    static constexpr uint32_t kNgram6Slots = 1u << 15;
    static constexpr uint32_t kNgram6Mask = kNgram6Slots - 1u;
    struct Ngram6Entry {
        uint64_t hash = 0;
        uint32_t end_pos = 0;
        uint32_t gen = 0;
    };
    std::vector<Ngram6Entry> ngram6_table;
    uint32_t ngram6_indexed_len = 0;
    uint32_t ngram6_gen = 1;

    static uint64_t hash_6gram(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, uint32_t f) noexcept {
        uint64_t h = 14695981039346656037ULL;
        const uint32_t toks[6] = {a, b, c, d, e, f};
        for (uint32_t t : toks) {
            h ^= uint64_t(t) + 0x9e3779b97f4a7c15ULL;
            h *= 1099511628211ULL;
        }
        return h == 0 ? 1ULL : h;
    }

    void reset_ngram6() {
        ngram6_indexed_len = 0;
        if (++ngram6_gen == 0u) {
            for (auto& e : ngram6_table) e.gen = 0;
            ngram6_gen = 1u;
        }
    }

    Qwen4Acts a{};
    Inkling2StepTiming timing{};

    void gpu_blit_states(bool save) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            if (lib->event_value() > 0) {
                [cb encodeWaitForEvent:(__bridge id<MTLEvent>)lib->event() value:lib->event_value()];
            }
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            if (save) {
                [blit copyFromBuffer:ssm_buf sourceOffset:0 toBuffer:ssm_bak_buf destinationOffset:0 size:ssm_buf.length];
                [blit copyFromBuffer:conv_buf sourceOffset:0 toBuffer:conv_bak_buf destinationOffset:0 size:conv_buf.length];
                [blit copyFromBuffer:ple_conv_buf sourceOffset:0 toBuffer:ple_conv_bak_buf destinationOffset:0 size:ple_conv_buf.length];
            } else {
                [blit copyFromBuffer:ssm_bak_buf sourceOffset:0 toBuffer:ssm_buf destinationOffset:0 size:ssm_buf.length];
                [blit copyFromBuffer:conv_bak_buf sourceOffset:0 toBuffer:conv_buf destinationOffset:0 size:conv_buf.length];
                [blit copyFromBuffer:ple_conv_bak_buf sourceOffset:0 toBuffer:ple_conv_buf destinationOffset:0 size:ple_conv_buf.length];
            }
            [blit endEncoding];
            [cb encodeSignalEvent:(__bridge id<MTLEvent>)lib->event() value:lib->next_event_value()];
            [cb commit];
        }
    }

    ~Impl() {
        if (residency) {
            if (queue) [queue removeResidencySet:residency];
            [residency endResidency];
            [residency removeAllAllocations];
            [residency commit];
            residency = nil;
        }
    }

    gpu_ptr pool_addr(size_t off) const { return pool.gpuAddress + off; }
    uint8_t* pool_host(gpu_ptr addr) const { return static_cast<uint8_t*>(pool.contents) + (addr - pool.gpuAddress); }

    Result<void> bind_all();
    Result<void> allocate_runtime();
    Result<void> build_draft_nvfp4();
    void fill_ple_embeddings(const uint32_t* tokens, uint32_t pos, uint32_t T, uint32_t dst_slot = 0);
    void encode_linear(GpuEncoder& e, const TensorRef& w, gpu_ptr x_f32, gpu_ptr x_half, gpu_ptr y,
                       uint32_t rows, uint32_t cols, uint32_t T, uint32_t x_stride = 0, bool accum = false) const;
    void encode_hc_mix(GpuEncoder& e, gpu_ptr res_hc, const TensorRef& w_norm, const TensorRef& w_down_inj,
                       const TensorRef& w_up, uint32_t T, bool has_inject, bool skip_norm = false) const;
    void encode_hc_combine(GpuEncoder& e, gpu_ptr res_hc, gpu_ptr block_out, uint32_t T,
                           gpu_ptr next_norm_w = 0) const;
    void encode_ple(GpuEncoder& e, const Qwen4Layer& L, uint32_t T, bool save_t0_bak = false) const;
    void encode_gdn(GpuEncoder& e, const Qwen4Layer& L, uint32_t T, bool save_t0_bak = false) const;
    void encode_full_attn(GpuEncoder& e, const Qwen4Layer& L, uint32_t pos, uint32_t T) const;
    void encode_moe_shexp(GpuEncoder& e, const Qwen4Layer& L, uint32_t T) const;
    void encode_trunk_block(GpuEncoder& e, uint32_t il, gpu_ptr res_hc, uint32_t pos, uint32_t T,
                            bool save_t0_bak = false, bool skip_attn_norm = false,
                            gpu_ptr next_norm_w = 0) const;
    void encode_mtp_kv(GpuEncoder& e, gpu_ptr tok_gpu, gpu_ptr h_gpu, uint32_t pos, uint32_t T) const;
    uint32_t mtp_q_toks[kMtpChunk]{};
    uint32_t mtp_q_pos0 = 0;
    uint32_t mtp_q_len = 0;
    std::vector<float> mtp_q_h;

    void push_mtp_q(uint32_t tok, uint32_t p, const void* h_ptr, size_t hc_bytes) {
        if (mtp_q_len == 0) mtp_q_pos0 = p;
        else if (mtp_q_pos0 + mtp_q_len != p || mtp_q_len >= kMtpChunk - 1) return;
        mtp_q_toks[mtp_q_len] = tok;
        std::memcpy(mtp_q_h.data() + size_t(mtp_q_len) * (hc_bytes / sizeof(float)), h_ptr, hc_bytes);
        ++mtp_q_len;
    }

    Result<uint32_t> run_trunk(const uint32_t* tokens, uint32_t pos, uint32_t T, std::vector<float>* logits,
                               bool compute_all_logits = false, bool save_t0_bak = false,
                               bool update_mtp_kv = false, bool skip_t0_ple = false);
    Result<uint32_t> run_mtp_draft(uint32_t token, uint32_t pos, bool compute_logits = true,
                                   bool prefetch_ple_for_next = false);
};

Result<void> Qwen4ExpRunner::Impl::bind_all() {
    const auto& c = cfg;
    const std::initializer_list<uint32_t> vecs = {kargs::W_F32};
    const std::initializer_list<uint32_t> bf16_or_f32 = {kargs::W_F16, kargs::W_BF16, kargs::W_F32};
#define BIND(dst, name, types, required)                                    \
    {                                                                       \
        auto r = bind_tensor(*file, weight_buffers, name, types, required); \
        if (!r) return r.error();                                           \
        dst = std::move(r.value());                                         \
    }
    BIND(tok_embd, "token_embd.weight", kAllMatTypes, true);
    BIND(output, "output.weight", kAllMatTypes, false);
    if (!output.addr) output = tok_embd;
    BIND(hc_head_norm, "output_hc_norm.weight", vecs, true);
    BIND(hc_head_down, "output_hc_down.weight", kAllMatTypes, true);
    BIND(hc_head_up, "output_hc_up.weight", kAllMatTypes, true);

    if (c.ple_n_heads > 0) {
        auto pt = file->tensor("per_layer_token_embd.weight");
        if (!pt) return err("missing per_layer_token_embd.weight (ensure part 2 split GGUF is present)");
        const GgmlType ptype = pt.value()->type;
        if (ptype != GgmlType::IQ4_NL && ptype != GgmlType::Q8_0) {
            return err("per_layer_token_embd.weight expected IQ4_NL or Q8_0");
        }
        ple_type = ptype;
        ple_table_ptr = file->tensor_data(*pt.value());
        if (!ple_table_ptr) return err("cannot map per_layer_token_embd.weight");
        ple_fd = file->split_fd(pt.value()->split_index);
        ple_file_offset = pt.value()->file_offset;
        ple_row_bytes = uint64_t(c.ple_head_dim / 32) * (ptype == GgmlType::Q8_0 ? 34u : 18u);
    }

    layers.resize(c.n_layer_all);
    n_recr_layers = 0;
    n_attn_layers = 0;
    for (uint32_t il = 0; il < c.n_layer_all; ++il) {
        auto& L = layers[il];
        L.recurrent = c.is_recurrent[il];
        L.has_ple = (il == c.ple_layer);
        if (L.recurrent) {
            L.state_idx = n_recr_layers++;
        } else {
            L.state_idx = n_attn_layers++;
        }

        BIND(L.hc_attn_norm, blk(il, "hc_attn_norm.weight"), vecs, true);
        BIND(L.hc_attn_down_inject, blk(il, "hc_attn_down_inject.weight"), kAllMatTypes, true);
        BIND(L.hc_attn_up, blk(il, "hc_attn_up.weight"), kAllMatTypes, true);
        BIND(L.hc_ffn_norm, blk(il, "hc_ffn_norm.weight"), vecs, true);
        BIND(L.hc_ffn_down_inject, blk(il, "hc_ffn_down_inject.weight"), kAllMatTypes, true);
        BIND(L.hc_ffn_up, blk(il, "hc_ffn_up.weight"), kAllMatTypes, true);

        if (L.recurrent) {
            BIND(L.wqkv_z, blk(il, "attn_qkv_gate.weight"), kAllMatTypes, true);
            BIND(L.ssm_conv1d, blk(il, "ssm_conv1d.weight"), vecs, true);
            BIND(L.ssm_dt, blk(il, "ssm_dt.bias"), vecs, true);
            BIND(L.ssm_a, blk(il, "ssm_a"), vecs, true);
            BIND(L.ssm_ba, blk(il, "ssm_beta_alpha.weight"), kAllMatTypes, true);
            BIND(L.ssm_norm, blk(il, "ssm_norm.weight"), vecs, true);
            BIND(L.ssm_out, blk(il, "ssm_out.weight"), kAllMatTypes, true);
        } else {
            BIND(L.wq, blk(il, "attn_q.weight"), kAllMatTypes, true);
            BIND(L.wk, blk(il, "attn_k.weight"), kAllMatTypes, true);
            BIND(L.wv, blk(il, "attn_v.weight"), kAllMatTypes, true);
            BIND(L.wo, blk(il, "attn_output.weight"), kAllMatTypes, true);
            BIND(L.q_norm, blk(il, "attn_q_norm.weight"), vecs, true);
            BIND(L.k_norm, blk(il, "attn_k_norm.weight"), vecs, true);
        }

        if (L.has_ple) {
            BIND(L.ple_key, blk(il, "ple_key.weight"), kAllMatTypes, true);
            BIND(L.ple_value, blk(il, "ple_value.weight"), kAllMatTypes, true);
            BIND(L.ple_norm_key, blk(il, "ple_norm_key.weight"), vecs, true);
            BIND(L.ple_norm_query, blk(il, "ple_norm_query.weight"), vecs, true);
            BIND(L.ple_norm_conv, blk(il, "ple_norm_conv.weight"), vecs, true);
            BIND(L.ple_conv1d, blk(il, "ple_conv1d.weight"), bf16_or_f32, true);
        }

        BIND(L.gate_inp, blk(il, "ffn_gate_inp.weight"), kAllMatTypes, true);
        BIND(L.gate_exps, blk(il, "ffn_gate_exps.weight"), kAllMatTypes, true);
        BIND(L.up_exps, blk(il, "ffn_up_exps.weight"), kAllMatTypes, true);
        BIND(L.down_exps, blk(il, "ffn_down_exps.weight"), kAllMatTypes, true);
        L.g_stride = L.gate_exps.bytes / c.n_expert;
        L.u_stride = L.up_exps.bytes / c.n_expert;
        L.d_stride = L.down_exps.bytes / c.n_expert;
        BIND(L.gate_inp_shexp, blk(il, "ffn_gate_inp_shexp.weight"), vecs, true);
        BIND(L.gate_shexp, blk(il, "ffn_gate_shexp.weight"), kAllMatTypes, true);
        BIND(L.up_shexp, blk(il, "ffn_up_shexp.weight"), kAllMatTypes, true);
        BIND(L.down_shexp, blk(il, "ffn_down_shexp.weight"), kAllMatTypes, true);

        if (il >= c.n_layer) {
            BIND(L.nextn_eh_proj, blk(il, "nextn.eh_proj.weight"), kAllMatTypes, true);
            BIND(L.nextn_enorm, blk(il, "nextn.enorm.weight"), vecs, true);
            BIND(L.nextn_hnorm, blk(il, "nextn.hnorm.weight"), vecs, true);
            BIND(L.nextn_hc_head_norm, blk(il, "nextn.hc_head_norm.weight"), vecs, true);
            BIND(L.nextn_hc_head_down, blk(il, "nextn.hc_head_down.weight"), kAllMatTypes, true);
            BIND(L.nextn_hc_head_up, blk(il, "nextn.hc_head_up.weight"), kAllMatTypes, true);
        }
    }
#undef BIND
    return ok();
}

Result<void> Qwen4ExpRunner::Impl::allocate_runtime() {
    const auto& c = cfg;
    const size_t T = kPrefillChunk;
    const size_t n = c.n_embd;
    const size_t hc_dim = size_t(c.hc_mult) * n;
    const size_t conv_dim = size_t(c.ssm_group_count) * c.ssm_state_size * 2 + c.ssm_inner_size;
    const size_t qkvz_dim = conv_dim + c.ssm_inner_size;
    const size_t q_dim = size_t(c.n_head) * c.head_dim;
    const size_t kv_dim = size_t(c.n_head_kv) * c.head_dim;
    const size_t slots = T * c.n_expert_used;
    const size_t splits = std::max<size_t>(kMaxAttnSplits, T);

    const std::pair<gpu_ptr*, size_t> reqs[] = {
        {&a.token, T},
        {&a.embd, T * n},
        {&a.res_hc, T * hc_dim},
        {&a.hc_xn, T * hc_dim},
        {&a.hc_xn_half, (T * hc_dim + 1) / 2},
        {&a.hc_lo_inject, T * (c.hc_low_rank + c.hc_mult)},
        {&a.hc_lo_half, (T * c.hc_low_rank + 1) / 2},
        {&a.hc_gate, T * hc_dim},
        {&a.cur, T * n},
        {&a.cur_half, (T * n + 1) / 2},
        {&a.block_out, T * n},
        {&a.qkvz, T * qkvz_dim},
        {&a.qkv_conv, T * conv_dim},
        {&a.ba, T * 2 * c.ssm_dt_rank},
        {&a.attn_out, T * std::max<size_t>(q_dim, c.ssm_inner_size)},
        {&a.attn_out_half, (T * std::max<size_t>(q_dim, c.ssm_inner_size) + 1) / 2},
        {&a.q_full, T * q_dim * 2},
        {&a.q_out, T * q_dim},
        {&a.attn_gate, T * q_dim},
        {&a.k_in, T * kv_dim},
        {&a.v_in, T * kv_dim},
        {&a.partial, size_t(c.n_head) * splits * (c.head_dim + 4)},
        {&a.ple_emb, T * std::max<size_t>(1, size_t(c.ple_n_heads) * c.ple_head_dim)},
        {&a.ple_key, T * hc_dim},
        {&a.ple_val, T * n},
        {&a.ple_gated, T * hc_dim},
        {&a.ple_conv_in, T * hc_dim},
        {&a.router_logits, T * c.n_expert},
        {&a.expert_ids, slots},
        {&a.expert_weights, slots},
        {&a.expert_gate, slots * c.n_ff_exp},
        {&a.expert_up, slots * c.n_ff_exp},
        {&a.expert_act, std::max<size_t>(3 * size_t(c.n_expert_used) * c.n_ff_exp, (slots * c.n_ff_exp + 1) / 2)},
        {&a.expert_out, slots * n},
        {&a.row_map, slots},
        {&a.expert_off, size_t(c.n_expert) + 1},
        {&a.moe_tiles, slots / kargs::kGemmBN32 + c.n_expert + 1},
        {&a.moe_indirect, 6},
        {&a.shexp_gate, T * c.n_ff_shexp},
        {&a.shexp_up, T * c.n_ff_shexp},
        {&a.shexp_act, std::max<size_t>(3 * size_t(c.n_ff_shexp), (T * c.n_ff_shexp + 1) / 2)},
        {&a.shexp_out, T * n},
        {&a.logits, kMaxSpecTokens * c.n_vocab},
        {&a.argmax, kMaxSpecTokens},
        {&a.argmax_t1, 1},
        {&a.rope_inv_freq, std::max<size_t>(1, c.n_rot / 2)},
        {&a.mtp_h, hc_dim},
        {&a.mtp_eh, size_t(kMtpChunk) * c.hc_mult * 2 * n},
        {&a.mtp_res_hc, size_t(kMtpChunk) * hc_dim},
    };
    size_t cap = 0;
    for (const auto& r : reqs) cap += (r.second * sizeof(float) + kPoolAlign - 1) / kPoolAlign * kPoolAlign;
    const MTLResourceOptions sh = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    pool = [device newBufferWithLength:cap options:sh];
    if (!pool) return err("failed to allocate qwen4exp activation pool");
    allocator = std::make_unique<PoolAllocator>(cap, kPoolAlign, opts.fit_policy);
    for (const auto& r : reqs) {
        auto off = allocator->alloc(r.second * sizeof(float));
        if (!off) return off.error();
        *r.first = pool_addr(off.value());
    }
    ssm_scale = 1.0f / std::sqrt(float(c.ssm_state_size));
    token_history.reserve(opts.max_ctx);
    mtp_q_h.resize(size_t(kMtpChunk) * hc_dim);

    float* inv = reinterpret_cast<float*>(pool_host(a.rope_inv_freq));
    for (uint32_t i = 0; i < c.n_rot / 2; ++i) {
        inv[i] = std::pow(c.rope_base, -float(2 * i) / float(c.n_rot));
    }

    const size_t ssm_bytes = size_t(n_recr_layers) * c.ssm_dt_rank * c.ssm_state_size * c.ssm_state_size * sizeof(float);
    const size_t conv_bytes = size_t(n_recr_layers) * conv_dim * (c.ssm_conv_kernel - 1) * sizeof(float);
    const size_t ple_conv_bytes = hc_dim * (c.ple_conv_kernel - 1) * c.ple_ngram_size * sizeof(float);
    const size_t kv_layer_bytes = size_t(opts.max_ctx) * kv_dim * sizeof(uint16_t);
    const size_t kv_total_bytes = size_t(n_attn_layers) * 2 * kv_layer_bytes;

    ssm_buf = [device newBufferWithLength:std::max<size_t>(ssm_bytes, 256) options:sh];
    conv_buf = [device newBufferWithLength:std::max<size_t>(conv_bytes, 256) options:sh];
    ple_conv_buf = [device newBufferWithLength:std::max<size_t>(ple_conv_bytes, 256) options:sh];
    ssm_bak_buf = [device newBufferWithLength:std::max<size_t>(ssm_bytes, 256) options:MTLResourceStorageModePrivate];
    conv_bak_buf = [device newBufferWithLength:std::max<size_t>(conv_bytes, 256) options:MTLResourceStorageModePrivate];
    ple_conv_bak_buf = [device newBufferWithLength:std::max<size_t>(ple_conv_bytes, 256) options:MTLResourceStorageModePrivate];
    kv_buf = [device newBufferWithLength:std::max<size_t>(kv_total_bytes, 256) options:sh];
    if (!ssm_buf || !conv_buf || !ple_conv_buf || !ssm_bak_buf || !conv_bak_buf || !ple_conv_bak_buf || !kv_buf) {
        return err("failed to allocate qwen4exp state buffers");
    }

    std::memset(ssm_buf.contents, 0, ssm_buf.length);
    std::memset(conv_buf.contents, 0, conv_buf.length);
    std::memset(ple_conv_buf.contents, 0, ple_conv_buf.length);
    std::memset(kv_buf.contents, 0, kv_buf.length);
    return ok();
}

Result<void> Qwen4ExpRunner::Impl::build_draft_nvfp4() {
    if (cfg.nextn_predict_layers == 0 || output.type != kargs::W_Q6_K || (cfg.n_embd % 64) != 0) {
        draft_output = output;
        return ok();
    }
    const uint32_t V = cfg.n_vocab;
    const uint32_t D = cfg.n_embd;
    const size_t nv_bytes = size_t(V) * (D / 64) * 36;
    draft_output_buf = [device newBufferWithLength:nv_bytes
                                           options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked];
    if (!draft_output_buf) {
        draft_output = output;
        return ok();
    }
    std::vector<id<MTLBuffer>> tmp_res = weight_buffers;
    tmp_res.push_back(draft_output_buf);
    auto tr = make_residency(device, queue, tmp_res);
    if (!tr) return tr.error();
    id<MTLResidencySet> tmp_set = tr.value();

    GpuEncoder e(*lib);
    kargs::Q6kToNvfp4Args qa{output.addr, draft_output_buf.gpuAddress, V, D};
    e.dispatch(Kernel::Q6kToNvfp4, qa, {groups(D / 64, 8), groups(V, 32)}, {8, 32});
    auto r = e.commit_and_wait(true);

    [queue removeResidencySet:tmp_set];
    [tmp_set endResidency];
    [tmp_set removeAllAllocations];
    [tmp_set commit];
    if (!r) return r.error();

    draft_output.addr = draft_output_buf.gpuAddress;
    draft_output.bytes = nv_bytes;
    draft_output.type = kargs::W_NVFP4;
    return ok();
}

void Qwen4ExpRunner::Impl::fill_ple_embeddings(const uint32_t* tokens, uint32_t pos, uint32_t T, uint32_t dst_slot) {
    if (!ple_table_ptr || cfg.ple_n_heads == 0) return;
    if (token_history.size() < pos + T) token_history.resize(pos + T, cfg.ple_eos_token_id);
    for (uint32_t t = 0; t < T; ++t) token_history[pos + t] = tokens[t];

    const uint32_t ng = cfg.ple_ngram_size;
    const uint32_t per_g = cfg.ple_heads_per_ngram;
    const uint32_t n_h = cfg.ple_n_heads;
    const uint32_t hd = cfg.ple_head_dim;
    const uint32_t eos = cfg.ple_eos_token_id;
    float* out = reinterpret_cast<float*>(pool_host(a.ple_emb)) + size_t(dst_slot) * n_h * hd;

    uint32_t row_ids[16 * kPrefillChunk];
    uint32_t ctx[8];
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t p = pos + t;
        ctx[0] = tokens[t];
        bool cut = false;
        for (uint32_t s = 1; s < ng; ++s) {
            const uint32_t prev = (cut || p < s) ? eos : token_history[p - s];
            if (prev == eos) cut = true;
            ctx[s] = cut ? eos : prev;
        }
        uint64_t mixed = uint64_t(ctx[0]) * cfg.ple_multipliers[0];
        for (uint32_t n = 2; n <= ng; ++n) {
            mixed ^= uint64_t(ctx[n - 1]) * cfg.ple_multipliers[n - 1];
            const uint32_t base = (n - 2) * per_g;
            for (uint32_t g = 0; g < per_g; ++g) {
                const uint32_t h = base + g;
                row_ids[t * n_h + h] = uint32_t(mixed % cfg.ple_head_vocab_sizes[h] + cfg.ple_head_offsets[h]);
            }
        }
    }
    const uint32_t total_rows = T * n_h;
    const uint8_t* tbl = ple_table_ptr;
    const int pfd = ple_fd;
    const uint64_t pbase = ple_file_offset;
    const uint64_t rbytes = ple_row_bytes;
    const uint32_t* rids = row_ids;
    const GgmlType ptype = ple_type;
    dispatch_apply(total_rows, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t idx) {
        auto deq = [&](const uint8_t* src) {
            if (ptype == GgmlType::Q8_0) dequant_q8_0_row(src, out + idx * hd, hd);
            else dequant_iq4_nl_row(src, out + idx * hd, hd);
        };
        if (pfd >= 0 && rbytes <= 256) {
            uint8_t raw[256];
            const ssize_t nr = ::pread(pfd, raw, size_t(rbytes), off_t(pbase + uint64_t(rids[idx]) * rbytes));
            if (nr == ssize_t(rbytes)) {
                deq(raw);
                return;
            }
        }
        deq(tbl + uint64_t(rids[idx]) * rbytes);
    });
}

void Qwen4ExpRunner::Impl::encode_linear(GpuEncoder& e, const TensorRef& w, gpu_ptr x_f32, gpu_ptr x_half, gpu_ptr y,
                                         uint32_t rows, uint32_t cols, uint32_t T, uint32_t x_stride,
                                         bool accum) const {
    if (T >= 1 && T <= 3) {
        kargs::GemvDesc d{};
        d.w = w.addr;
        d.x = x_f32;
        d.y = y;
        d.rows = rows;
        d.cols = cols;
        d.type = w.type;
        d.n_mats = 1;
        d.x_stride = x_stride ? x_stride : cols;
        d.y_stride = rows;
        d.accumulate = accum ? 1u : 0u;
        if (T == 1) e.gemv({d});
        else if (T == 2) e.gemv2({d});
        else e.gemv3({d});
    } else {
        kargs::GemmDesc d{};
        d.w = w.addr;
        d.x = x_half ? x_half : x_f32;
        d.y = y;
        d.rows = rows;
        d.cols = cols;
        d.n_tok = T;
        d.x_stride = x_stride ? x_stride : cols;
        d.y_stride = rows;
        d.accumulate = accum ? 1u : 0u;
        d.type = w.type;
        d.flags = x_half ? kargs::kGemmXHalf : 0u;
        e.gemm({d});
    }
}

void Qwen4ExpRunner::Impl::encode_hc_mix(GpuEncoder& e, gpu_ptr res_hc, const TensorRef& w_norm,
                                         const TensorRef& w_down_inj, const TensorRef& w_up, uint32_t T,
                                         bool has_inject, bool skip_norm) const {
    const auto& c = cfg;
    const uint32_t hc_dim = c.hc_mult * c.n_embd;
    const uint32_t down_rows = has_inject ? (c.hc_low_rank + c.hc_mult) : c.hc_low_rank;
    const bool use_h = T > 3;

    if (!skip_norm) {
        kargs::HcNormArgs na{res_hc, w_norm.addr, a.hc_xn, use_h ? a.hc_xn_half : 0, c.n_embd, c.hc_mult, T, c.rms_eps};
        e.dispatch(Kernel::HcNorm, na, {c.hc_mult, T}, {kEltThreads});
    }

    if (T >= 1 && T <= 3) {
        kargs::GemvDesc d{};
        d.w = w_down_inj.addr;
        d.x = a.hc_xn;
        d.y = a.hc_lo_inject;
        d.rows = down_rows;
        d.cols = hc_dim;
        d.type = w_down_inj.type;
        d.n_mats = 1;
        d.x_stride = hc_dim;
        d.y_stride = down_rows;
        d.out_scale = 1.0f / float(c.hc_mult);
        d.glu_op = 3u;
        d.glu_alpha = float(c.hc_low_rank);
        if (T == 1) e.gemv({d});
        else if (T == 2) e.gemv2({d});
        else e.gemv3({d});
    } else {
        encode_linear(e, w_down_inj, a.hc_xn, use_h ? a.hc_xn_half : 0, a.hc_lo_inject, down_rows, hc_dim, T);

        kargs::HcScaleSiluArgs sa{a.hc_lo_inject, use_h ? a.hc_lo_half : 0, c.hc_low_rank, down_rows, T,
                                  1.0f / float(c.hc_mult)};
        e.dispatch(Kernel::HcScaleSilu, sa, {groups(down_rows, kEltThreads), T}, {kEltThreads});
    }

    if (T >= 1 && T <= 3 && w_up.type == kargs::W_Q8_0 && c.hc_low_rank == 256) {
        kargs::HcUpPreArgs upa{w_up.addr, a.hc_lo_inject, a.hc_xn, a.cur, c.n_embd, c.hc_mult, c.hc_low_rank,
                               down_rows, T, 0};
        e.dispatch(Kernel::HcUpPre, upa, {groups(c.n_embd, 16)}, {128});
    } else {
        encode_linear(e, w_up, a.hc_lo_inject, use_h ? a.hc_lo_half : 0, a.hc_gate, hc_dim, c.hc_low_rank, T,
                      use_h ? c.hc_low_rank : down_rows);

        kargs::HcPreArgs pa{a.hc_xn, a.hc_gate, a.cur, use_h ? a.cur_half : 0, c.n_embd, c.hc_mult, T,
                            1.0f / float(c.hc_mult)};
        e.dispatch(Kernel::HcPre, pa, {groups(c.n_embd, kEltThreads), T}, {kEltThreads});
    }
}

void Qwen4ExpRunner::Impl::encode_hc_combine(GpuEncoder& e, gpu_ptr res_hc, gpu_ptr block_out, uint32_t T,
                                             gpu_ptr next_norm_w) const {
    const auto& c = cfg;
    const uint32_t stride = c.hc_low_rank + c.hc_mult;
    const gpu_ptr inj = a.hc_lo_inject + uint64_t(c.hc_low_rank) * sizeof(float);
    if (next_norm_w) {
        const bool use_h = T > 3;
        kargs::HcPostNormArgs pna{res_hc, block_out, inj, next_norm_w, a.hc_xn, use_h ? a.hc_xn_half : 0,
                                  c.n_embd, c.hc_mult, T, stride, c.rms_eps, 0};
        e.dispatch(Kernel::HcPostNorm, pna, {c.hc_mult, T}, {kEltThreads});
    } else {
        kargs::HcPostArgs pa{res_hc, block_out, inj, c.n_embd, c.hc_mult, T, stride};
        e.dispatch(Kernel::HcPost, pa, {groups(c.n_embd, kEltThreads), T}, {kEltThreads});
    }
}

void Qwen4ExpRunner::Impl::encode_ple(GpuEncoder& e, const Qwen4Layer& L, uint32_t T, bool save_t0_bak) const {
    const auto& c = cfg;
    const uint32_t hc_dim = c.hc_mult * c.n_embd;
    const uint32_t ple_dim = c.ple_n_heads * c.ple_head_dim;
    encode_linear(e, L.ple_key, a.ple_emb, 0, a.ple_key, hc_dim, ple_dim, T);
    encode_linear(e, L.ple_value, a.ple_emb, 0, a.ple_val, c.n_embd, ple_dim, T);

    kargs::PleGateArgs ga{a.ple_key, a.ple_val, a.res_hc, L.ple_norm_key.addr, L.ple_norm_query.addr,
                          L.ple_norm_conv.addr, a.ple_gated, a.ple_conv_in, c.n_embd, c.hc_mult, T, c.rms_eps};
    e.dispatch(Kernel::PleGate, ga, {c.hc_mult, T}, {kEltThreads});

    const gpu_ptr ple_bak = save_t0_bak ? ple_conv_bak_buf.gpuAddress : 0;
    kargs::PleConvArgs ca{a.ple_conv_in, a.ple_gated, L.ple_conv1d.addr, ple_conv_buf.gpuAddress, ple_bak,
                          a.res_hc, hc_dim, c.ple_conv_kernel, c.ple_ngram_size, T, L.ple_conv1d.type, 0u};
    e.dispatch(Kernel::PleDilatedConv, ca, {groups(hc_dim, kEltThreads)}, {kEltThreads});
}

void Qwen4ExpRunner::Impl::encode_gdn(GpuEncoder& e, const Qwen4Layer& L, uint32_t T, bool save_t0_bak) const {
    const auto& c = cfg;
    const uint32_t conv_dim = c.ssm_group_count * c.ssm_state_size * 2 + c.ssm_inner_size;
    const uint32_t qkvz_dim = conv_dim + c.ssm_inner_size;
    const bool use_h = T > 3;

    if (T >= 1 && T <= 3) {
        kargs::GemvDesc d0{};
        d0.w = L.wqkv_z.addr; d0.x = a.cur; d0.y = a.qkvz;
        d0.rows = qkvz_dim; d0.cols = c.n_embd; d0.type = L.wqkv_z.type;
        d0.n_mats = 1; d0.x_stride = c.n_embd; d0.y_stride = qkvz_dim;
        kargs::GemvDesc d1{};
        d1.w = L.ssm_ba.addr; d1.x = a.cur; d1.y = a.ba;
        d1.rows = 2 * c.ssm_dt_rank; d1.cols = c.n_embd; d1.type = L.ssm_ba.type;
        d1.n_mats = 1; d1.x_stride = c.n_embd; d1.y_stride = 2 * c.ssm_dt_rank;
        if (T == 1) e.gemv({d0, d1});
        else if (T == 2) e.gemv2({d0, d1});
        else e.gemv3({d0, d1});
    } else {
        encode_linear(e, L.wqkv_z, a.cur, use_h ? a.cur_half : 0, a.qkvz, qkvz_dim, c.n_embd, T);
        encode_linear(e, L.ssm_ba, a.cur, use_h ? a.cur_half : 0, a.ba, 2 * c.ssm_dt_rank, c.n_embd, T);
    }

    const uint64_t conv_layer_bytes = uint64_t(conv_dim) * (c.ssm_conv_kernel - 1) * sizeof(float);
    const gpu_ptr conv_st = conv_buf.gpuAddress + uint64_t(L.state_idx) * conv_layer_bytes;
    const gpu_ptr conv_bak = save_t0_bak ? (conv_bak_buf.gpuAddress + uint64_t(L.state_idx) * conv_layer_bytes) : 0;
    kargs::GdnConvArgs ca{a.qkvz, L.ssm_conv1d.addr, conv_st, conv_bak, a.qkv_conv, conv_dim, qkvz_dim,
                          c.ssm_conv_kernel, T};
    e.dispatch(Kernel::GdnConvSilu, ca, {groups(conv_dim, kEltThreads)}, {kEltThreads});

    const uint64_t ssm_layer_bytes = uint64_t(c.ssm_dt_rank) * c.ssm_state_size * c.ssm_state_size * sizeof(float);
    const gpu_ptr ssm_st = ssm_buf.gpuAddress + uint64_t(L.state_idx) * ssm_layer_bytes;
    const gpu_ptr ssm_bak = save_t0_bak ? (ssm_bak_buf.gpuAddress + uint64_t(L.state_idx) * ssm_layer_bytes) : 0;
    kargs::GdnStepArgs sa{a.qkv_conv, a.qkvz, a.ba, L.ssm_dt.addr, L.ssm_a.addr, L.ssm_norm.addr, ssm_st, ssm_bak,
                          a.attn_out, use_h ? a.attn_out_half : 0, c.ssm_state_size, c.ssm_group_count,
                          c.ssm_dt_rank, conv_dim, qkvz_dim, T, c.rms_eps, ssm_scale};
    if (T > 1 && c.ssm_state_size == 128) {
        e.dispatch(Kernel::GdnStepTiled, sa, {c.ssm_dt_rank, 4}, {c.ssm_state_size});
        e.dispatch(Kernel::GdnNormGate, sa, {c.ssm_dt_rank, T}, {c.ssm_state_size});
    } else {
        e.dispatch(Kernel::GdnStep, sa, {c.ssm_dt_rank}, {c.ssm_state_size});
    }

    encode_linear(e, L.ssm_out, a.attn_out, use_h ? a.attn_out_half : 0, a.block_out, c.n_embd, c.ssm_inner_size, T);
}

void Qwen4ExpRunner::Impl::encode_full_attn(GpuEncoder& e, const Qwen4Layer& L, uint32_t pos, uint32_t T) const {
    const auto& c = cfg;
    const uint32_t q_dim = c.n_head * c.head_dim;
    const uint32_t kv_dim = c.n_head_kv * c.head_dim;
    const bool use_h = T > 3;

    if (T >= 1 && T <= 3) {
        kargs::GemvDesc dq{}, dk{}, dv{};
        dq.w = L.wq.addr; dq.x = a.cur; dq.y = a.q_full;
        dq.rows = q_dim * 2; dq.cols = c.n_embd; dq.type = L.wq.type;
        dq.n_mats = 1; dq.x_stride = c.n_embd; dq.y_stride = q_dim * 2;
        dk.w = L.wk.addr; dk.x = a.cur; dk.y = a.k_in;
        dk.rows = kv_dim; dk.cols = c.n_embd; dk.type = L.wk.type;
        dk.n_mats = 1; dk.x_stride = c.n_embd; dk.y_stride = kv_dim;
        dv.w = L.wv.addr; dv.x = a.cur; dv.y = a.v_in;
        dv.rows = kv_dim; dv.cols = c.n_embd; dv.type = L.wv.type;
        dv.n_mats = 1; dv.x_stride = c.n_embd; dv.y_stride = kv_dim;
        if (T == 1) e.gemv({dq, dk, dv});
        else if (T == 2) e.gemv2({dq, dk, dv});
        else e.gemv3({dq, dk, dv});
    } else {
        encode_linear(e, L.wq, a.cur, use_h ? a.cur_half : 0, a.q_full, q_dim * 2, c.n_embd, T);
        encode_linear(e, L.wk, a.cur, use_h ? a.cur_half : 0, a.k_in, kv_dim, c.n_embd, T);
        encode_linear(e, L.wv, a.cur, use_h ? a.cur_half : 0, a.v_in, kv_dim, c.n_embd, T);
    }

    const uint64_t kv_layer_bytes = uint64_t(opts.max_ctx) * kv_dim * sizeof(uint16_t);
    const gpu_ptr kc = kv_buf.gpuAddress + uint64_t(L.state_idx) * 2 * kv_layer_bytes;
    const gpu_ptr vc = kc + kv_layer_bytes;

    kargs::Qwen4QkvPrepArgs pa{a.q_full, a.k_in, a.v_in, L.q_norm.addr, L.k_norm.addr, a.rope_inv_freq,
                               a.q_out, a.attn_gate, kc, vc, c.n_head, c.n_head_kv, c.head_dim,
                               c.n_rot, pos, T, c.rms_eps, 0};
    e.dispatch(Kernel::Qwen4QkvPrep, pa, {c.n_head + c.n_head_kv, T}, {c.head_dim});

    const uint32_t span = pos + T;
    const uint32_t n_split = (T * c.n_head >= 256u)
        ? 1u
        : std::min({kMaxAttnSplits, groups(span, kPositionsPerSplit), std::max(1u, kPrefillChunk / T)});
    const bool direct_out = (n_split == 1);

    kargs::AttnArgs at{};
    at.q = a.q_out;
    at.k_cache = kc;
    at.v_cache = vc;
    at.partial = a.partial;
    at.n_head = c.n_head;
    at.n_head_kv = c.n_head_kv;
    at.head_dim = c.head_dim;
    at.pos = pos;
    at.n_split = n_split;
    at.scale = 1.0f / std::sqrt(float(c.head_dim));
    at.n_tok = T;
    if (direct_out) {
        at.gate = a.attn_gate;
        at.out = a.attn_out;
    }
    e.dispatch(Kernel::AttnDecode, at, {c.n_head, n_split, T}, {kargs::kAttnThreads});
    if (!direct_out) {
        kargs::AttnReduceArgs ar{a.partial, 0, a.attn_gate, a.attn_out, c.head_dim, n_split, 0, c.n_head};
        e.dispatch(Kernel::AttnReduce, ar, {c.n_head * T}, {c.head_dim});
    }

    encode_linear(e, L.wo, a.attn_out, 0, a.block_out, c.n_embd, q_dim, T);
}

void Qwen4ExpRunner::Impl::encode_moe_shexp(GpuEncoder& e, const Qwen4Layer& L, uint32_t T) const {
    const auto& c = cfg;
    const uint32_t n = c.n_embd, ff = c.n_ff_exp, k = c.n_expert_used, slots_t = T * k;
    const bool use_h = T > 3;

    if (T >= 1 && T <= 3) {
        kargs::GemvDesc dr{}, dsg{}, dsu{};
        dr.w = L.gate_inp.addr; dr.x = a.cur; dr.y = a.router_logits;
        dr.rows = c.n_expert; dr.cols = n; dr.type = L.gate_inp.type;
        dr.n_mats = 1; dr.x_stride = n; dr.y_stride = c.n_expert;
        dsg.w = L.gate_shexp.addr; dsg.x = a.cur; dsg.y = a.shexp_gate;
        dsg.rows = c.n_ff_shexp; dsg.cols = n; dsg.type = L.gate_shexp.type;
        dsg.n_mats = 1; dsg.x_stride = n; dsg.y_stride = c.n_ff_shexp;
        dsu.w = L.up_shexp.addr; dsu.x = a.cur; dsu.y = a.shexp_up;
        dsu.rows = c.n_ff_shexp; dsu.cols = n; dsu.type = L.up_shexp.type;
        dsu.n_mats = 1; dsu.x_stride = n; dsu.y_stride = c.n_ff_shexp;
        if (T == 1) e.gemv({dr, dsg, dsu});
        else if (T == 2) e.gemv2({dr, dsg, dsu});
        else e.gemv3({dr, dsg, dsu});

        kargs::RouterArgs ra{a.router_logits, 0, a.expert_ids, a.expert_weights, c.n_expert, k,
                             kargs::GATE_SOFTMAX, 1, 1.0f, 1e-20f};
        e.dispatch(Kernel::Router, ra, {T}, {groups(c.n_expert, 32) * 32}, false);
        kargs::GluArgs sga{a.shexp_gate, a.shexp_up, a.shexp_act, c.n_ff_shexp, c.n_ff_shexp,
                           kargs::GLU_SWIGLU, 0.0f, 0.0f, 0u, 0u};
        e.dispatch(Kernel::Glu, sga, {groups(c.n_ff_shexp, kEltThreads), T}, {kEltThreads}, true);
    } else {
        encode_linear(e, L.gate_inp, a.cur, use_h ? a.cur_half : 0, a.router_logits, c.n_expert, n, T);
        kargs::RouterArgs ra{a.router_logits, 0, a.expert_ids, a.expert_weights, c.n_expert, k,
                             kargs::GATE_SOFTMAX, 1, 1.0f, 1e-20f};
        e.dispatch(Kernel::Router, ra, {T}, {groups(c.n_expert, 32) * 32});
    }

    const uint64_t g_stride = L.g_stride;
    const uint64_t u_stride = L.u_stride;
    const uint64_t d_stride = L.d_stride;

    if (T == 2) {
        if (L.gate_exps.type == L.up_exps.type) {
            kargs::GemvDesc gu{};
            gu.w = L.gate_exps.addr;
            gu.w_up = L.up_exps.addr;
            gu.x = a.cur;
            gu.y = a.expert_act;
            gu.ids = a.expert_ids;
            gu.mat_stride = g_stride;
            gu.rows = ff;
            gu.cols = n;
            gu.type = L.gate_exps.type;
            gu.n_mats = 2 * k;
            gu.x_stride = n;
            gu.y_stride = ff;
            gu.bias_stride = k;
            gu.glu_op = kargs::GLU_SWIGLU;
            e.gemv_dedup({gu});
        } else {
            kargs::GemvDesc g{};
            g.w = L.gate_exps.addr;
            g.x = a.cur;
            g.y = a.expert_gate;
            g.ids = a.expert_ids;
            g.mat_stride = g_stride;
            g.rows = ff;
            g.cols = n;
            g.type = L.gate_exps.type;
            g.n_mats = 2 * k;
            g.x_stride = n;
            g.y_stride = ff;
            g.bias_stride = k;
            kargs::GemvDesc u = g;
            u.w = L.up_exps.addr;
            u.y = a.expert_up;
            u.mat_stride = u_stride;
            u.type = L.up_exps.type;
            e.gemv_dedup({g, u});
            kargs::GluArgs ga{a.expert_gate, a.expert_up, a.expert_act, ff, ff, kargs::GLU_SWIGLU, 0.0f, 0.0f};
            e.dispatch(Kernel::Glu, ga, {groups(ff, kEltThreads), slots_t}, {kEltThreads});
        }
        kargs::GemvDesc dn{};
        dn.w = L.down_exps.addr;
        dn.x = a.expert_act;
        dn.y = a.expert_out;
        dn.ids = a.expert_ids;
        dn.mat_stride = d_stride;
        dn.rows = n;
        dn.cols = ff;
        dn.type = L.down_exps.type;
        dn.n_mats = 2 * k;
        dn.x_stride = ff;
        dn.y_stride = n;
        dn.bias_stride = k | 0x100u;
        e.gemv_dedup({dn}, false);
        encode_linear(e, L.down_shexp, a.shexp_act, 0, a.shexp_out, n, c.n_ff_shexp, T);
    } else if (T == 1 || T == 3) {
        if (L.gate_exps.type == L.up_exps.type) {
            kargs::GemvDesc gus[3]{};
            for (uint32_t t = 0; t < T; ++t) {
                auto& gu = gus[t];
                gu.w = L.gate_exps.addr;
                gu.w_up = L.up_exps.addr;
                gu.x = a.cur + uint64_t(t) * n * sizeof(float);
                gu.y = a.expert_act + uint64_t(t) * k * ff * sizeof(float);
                gu.ids = a.expert_ids + uint64_t(t) * k * sizeof(uint32_t);
                gu.mat_stride = g_stride;
                gu.rows = ff;
                gu.cols = n;
                gu.type = L.gate_exps.type;
                gu.n_mats = k;
                gu.y_stride = ff;
                gu.glu_op = kargs::GLU_SWIGLU;
            }
            e.gemv(gus, T);
        } else {
            kargs::GemvDesc gus[6]{};
            uint32_t ng = 0;
            for (uint32_t t = 0; t < T; ++t) {
                auto& g = gus[ng++];
                g.w = L.gate_exps.addr;
                g.x = a.cur + uint64_t(t) * n * sizeof(float);
                g.y = a.expert_gate + uint64_t(t) * k * ff * sizeof(float);
                g.ids = a.expert_ids + uint64_t(t) * k * sizeof(uint32_t);
                g.mat_stride = g_stride;
                g.rows = ff;
                g.cols = n;
                g.type = L.gate_exps.type;
                g.n_mats = k;
                g.y_stride = ff;
            }
            for (uint32_t t = 0; t < T; ++t) {
                auto& u = gus[ng++];
                u.w = L.up_exps.addr;
                u.x = a.cur + uint64_t(t) * n * sizeof(float);
                u.y = a.expert_up + uint64_t(t) * k * ff * sizeof(float);
                u.ids = a.expert_ids + uint64_t(t) * k * sizeof(uint32_t);
                u.mat_stride = u_stride;
                u.rows = ff;
                u.cols = n;
                u.type = L.up_exps.type;
                u.n_mats = k;
                u.y_stride = ff;
            }
            e.gemv(gus, ng);
            kargs::GluArgs ga{a.expert_gate, a.expert_up, a.expert_act, ff, ff, kargs::GLU_SWIGLU, 0.0f, 0.0f};
            e.dispatch(Kernel::Glu, ga, {groups(ff, kEltThreads), slots_t}, {kEltThreads});
        }
        kargs::GemvDesc dns[4]{};
        uint32_t nd = 0;
        for (uint32_t t = 0; t < T; ++t) {
            auto& dn = dns[nd++];
            dn.w = L.down_exps.addr;
            dn.x = a.expert_act + uint64_t(t) * k * ff * sizeof(float);
            dn.y = a.expert_out + uint64_t(t) * k * n * sizeof(float);
            dn.ids = a.expert_ids + uint64_t(t) * k * sizeof(uint32_t);
            dn.mat_stride = d_stride;
            dn.rows = n;
            dn.cols = ff;
            dn.type = L.down_exps.type;
            dn.n_mats = k;
            dn.x_stride = ff;
            dn.y_stride = n;
        }
        if (T == 1) {
            auto& dsh = dns[nd++];
            dsh.w = L.down_shexp.addr;
            dsh.x = a.shexp_act;
            dsh.y = a.shexp_out;
            dsh.rows = n;
            dsh.cols = c.n_ff_shexp;
            dsh.type = L.down_shexp.type;
            dsh.n_mats = 1;
            dsh.x_stride = c.n_ff_shexp;
            dsh.y_stride = n;
            e.gemv(dns, nd);
        } else {
            e.gemv(dns, nd, false);
            encode_linear(e, L.down_shexp, a.shexp_act, 0, a.shexp_out, n, c.n_ff_shexp, T);
        }
    } else {
        const uint32_t bn = (slots_t / c.n_expert <= 40u) ? kargs::kGemmBN32 : kargs::kGemmBN;
        kargs::MoeGroupArgs mg{a.expert_ids, a.expert_off, a.row_map, slots_t, c.n_expert, a.moe_tiles,
                               a.moe_indirect, bn, groups(ff, kargs::kGemmBM), groups(n, kargs::kGemmBM), 0};
        e.dispatch(Kernel::MoeGroup, mg, {1}, {kMoeGroupThreads});
        const size_t ind_off = size_t(a.moe_indirect - pool.gpuAddress);

        auto grouped = [&](const TensorRef& w, uint64_t mstride, gpu_ptr x, gpu_ptr y, uint32_t rows, uint32_t cols,
                           uint32_t x_div, bool y_map, uint32_t flags) {
            kargs::GemmDesc d{};
            d.w = w.addr;
            d.x = x;
            d.y = y;
            d.row_map = a.row_map;
            d.expert_off = a.expert_off;
            d.moe_tiles = a.moe_tiles;
            d.mat_stride = mstride;
            d.rows = rows;
            d.cols = cols;
            d.n_tok = slots_t;
            d.x_stride = cols;
            d.y_stride = rows;
            d.type = w.type;
            d.x_div = x_div;
            d.y_map = y_map ? 1u : 0u;
            d.n_mats = c.n_expert;
            d.flags = flags;
            return d;
        };
        const uint32_t xh = kargs::kGemmXHalf;
        e.gemm_indirect({grouped(L.gate_exps, g_stride, a.cur_half, a.expert_gate, ff, n, k, false, xh)},
                        (__bridge void*)pool, ind_off, bn);
        e.gemm_indirect({grouped(L.up_exps, u_stride, a.cur_half, a.expert_up, ff, n, k, false, xh)},
                        (__bridge void*)pool, ind_off, bn);
        kargs::GluArgs ga{a.expert_gate, a.expert_up, a.expert_act, ff, ff, kargs::GLU_SWIGLU, 0.0f, 0.0f, 1u, 0u};
        e.dispatch(Kernel::Glu, ga, {groups(ff, kEltThreads), slots_t}, {kEltThreads});
        e.gemm_indirect({grouped(L.down_exps, d_stride, a.expert_act, a.expert_out, n, ff, 0, true, xh)},
                        (__bridge void*)pool, ind_off + 3 * sizeof(uint32_t), bn);
    }

    if (T > 3) {
        encode_linear(e, L.gate_shexp, a.cur, use_h ? a.cur_half : 0, a.shexp_gate, c.n_ff_shexp, n, T);
        encode_linear(e, L.up_shexp, a.cur, use_h ? a.cur_half : 0, a.shexp_up, c.n_ff_shexp, n, T);
        kargs::GluArgs sga{a.shexp_gate, a.shexp_up, a.shexp_act, c.n_ff_shexp, c.n_ff_shexp,
                           kargs::GLU_SWIGLU, 0.0f, 0.0f, 1u, 0u};
        e.dispatch(Kernel::Glu, sga, {groups(c.n_ff_shexp, kEltThreads), T}, {kEltThreads});
        encode_linear(e, L.down_shexp, a.shexp_act, a.shexp_act, a.shexp_out, n, c.n_ff_shexp, T);
    }

    kargs::MoeShexpCombineArgs mca{a.expert_out, a.expert_weights, a.cur, L.gate_inp_shexp.addr,
                                   a.shexp_out, a.block_out, n, k, T, 0};
    e.dispatch(Kernel::MoeShexpCombine, mca, {groups(n, kEltThreads), T}, {kEltThreads});
}

void Qwen4ExpRunner::Impl::encode_trunk_block(GpuEncoder& e, uint32_t il, gpu_ptr res_hc, uint32_t pos,
                                              uint32_t T, bool save_t0_bak, bool skip_attn_norm,
                                              gpu_ptr next_norm_w) const {
    const auto& L = layers[il];
    if (L.has_ple) encode_ple(e, L, T, save_t0_bak);

    encode_hc_mix(e, res_hc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, T, true, skip_attn_norm);
    if (L.recurrent) {
        encode_gdn(e, L, T, save_t0_bak);
    } else {
        encode_full_attn(e, L, pos, T);
    }
    encode_hc_combine(e, res_hc, a.block_out, T, L.hc_ffn_norm.addr);

    encode_hc_mix(e, res_hc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, T, true, true);
    encode_moe_shexp(e, L, T);
    encode_hc_combine(e, res_hc, a.block_out, T, next_norm_w);
}

void Qwen4ExpRunner::Impl::encode_mtp_kv(GpuEncoder& e, gpu_ptr tok_gpu, gpu_ptr h_gpu, uint32_t pos,
                                         uint32_t T) const {
    if (cfg.nextn_predict_layers == 0 || T == 0) return;
    const uint32_t il = cfg.n_layer;
    const auto& L = layers[il];
    const uint32_t n = cfg.n_embd;
    use_mask(e, head_buf_mask | layer_buf_mask[il]);

    kargs::GetRowArgs gr{tok_embd.addr, tok_gpu, a.embd, tok_embd.type, n, 1.0f};
    e.dispatch(Kernel::GetRow, gr, {n / 16, T}, {16, 1});

    kargs::MtpEhConcatArgs eh{a.embd, h_gpu, L.nextn_enorm.addr, L.nextn_hnorm.addr, a.mtp_eh,
                              n, cfg.hc_mult, T, cfg.rms_eps};
    e.dispatch(Kernel::MtpEhConcat, eh, {T}, {kEltThreads});

    if (T == 2 && cfg.hc_mult <= 8) {
        kargs::GemvDesc eh_descs[8]{};
        for (uint32_t s = 0; s < cfg.hc_mult; ++s) {
            auto& d = eh_descs[s];
            d.w = L.nextn_eh_proj.addr;
            d.x = a.mtp_eh + uint64_t(s) * 2 * n * sizeof(float);
            d.y = a.mtp_res_hc + uint64_t(s) * n * sizeof(float);
            d.rows = n;
            d.cols = 2 * n;
            d.type = L.nextn_eh_proj.type;
            d.n_mats = 1;
            d.x_stride = cfg.hc_mult * 2 * n;
            d.y_stride = cfg.hc_mult * n;
        }
        e.gemv2(eh_descs, cfg.hc_mult);
    } else {
        encode_linear(e, L.nextn_eh_proj, a.mtp_eh, 0, a.mtp_res_hc, n, 2 * n, T * cfg.hc_mult);
    }
    encode_trunk_block(e, il, a.mtp_res_hc, pos, T, false);
}

Result<uint32_t> Qwen4ExpRunner::Impl::run_trunk(const uint32_t* tokens, uint32_t pos, uint32_t T,
                                                 std::vector<float>* logits, bool compute_all_logits,
                                                 bool save_t0_bak, bool update_mtp_kv, bool skip_t0_ple) {
    if (pos + T > opts.max_ctx) return err("context limit exceeded");
    const auto wall0 = std::chrono::steady_clock::now();

    int32_t* tok_dst = reinterpret_cast<int32_t*>(pool_host(a.token));
    for (uint32_t t = 0; t < T; ++t) tok_dst[t] = int32_t(tokens[t]);
    static const bool prof = (std::getenv("SILLYCON_PROFILE") != nullptr);
    static int prof_prefill_done = 0, prof_decode_done = 0, prof_t2_done = 0;
    const bool do_prof = prof && ((T > 2 && prof_prefill_done++ == 0) ||
                                  (T == 2 && prof_t2_done++ == 4) ||
                                  (T == 1 && prof_decode_done++ == 4));
    double p_hc = 0, p_gdn = 0, p_attn = 0, p_moe = 0, p_lm = 0, p_ple_gpu = 0;
    const bool overlap_ple = (!do_prof && T <= 2 && cfg.ple_n_heads > 0 && cfg.ple_layer > 0);
    double ple_ms = 0.0;
    if (!overlap_ple) {
        const auto ple_t0 = std::chrono::steady_clock::now();
        if (skip_t0_ple && T > 1) {
            fill_ple_embeddings(tokens + 1, pos + 1, T - 1, 1);
        } else {
            fill_ple_embeddings(tokens, pos, T, 0);
        }
        ple_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ple_t0).count();
    }

    GpuEncoder e(*lib);
    use_mask(e, tok_embd_buf_mask);
    kargs::GetRowArgs gr{tok_embd.addr, a.token, a.embd, tok_embd.type, cfg.n_embd, 1.0f};
    e.dispatch(Kernel::GetRow, gr, {cfg.n_embd / 16, T}, {16, 1});

    kargs::HcInitArgs hi{a.embd, a.res_hc, cfg.n_embd, cfg.hc_mult, T, 0};
    e.dispatch(Kernel::HcInit, hi, {groups(cfg.n_embd, kEltThreads), T}, {kEltThreads});

    auto sync_ms = [&]() -> double {
        auto r = e.commit_and_wait(true);
        e.~GpuEncoder();
        new (&e) GpuEncoder(*lib);
        return r ? r.value() : 0.0;
    };

    for (uint32_t il = 0; il < cfg.n_layer; ++il) {
        if (!do_prof) {
            if (overlap_ple && il == cfg.ple_layer) {
                e.flush();
                if (skip_t0_ple && T > 1) fill_ple_embeddings(tokens + 1, pos + 1, T - 1, 1);
                else fill_ple_embeddings(tokens, pos, T, 0);
            }
            const bool prev_fused = (il > 0 && !layers[il].has_ple);
            const gpu_ptr next_nw = (il + 1 < cfg.n_layer && !layers[il + 1].has_ple)
                                        ? layers[il + 1].hc_attn_norm.addr
                                        : 0;
            use_mask(e, layer_buf_mask[il]);
            encode_trunk_block(e, il, a.res_hc, pos, T, save_t0_bak, prev_fused, next_nw);
            if ((il + 1) % kLayersPerSubmit == 0 && il + 1 < cfg.n_layer) e.flush();
        } else {
            const auto& L = layers[il];
            if (L.has_ple) { encode_ple(e, L, T, save_t0_bak); p_ple_gpu += sync_ms(); }
            encode_hc_mix(e, a.res_hc, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, T, true);
            p_hc += sync_ms();
            if (L.recurrent) { encode_gdn(e, L, T, save_t0_bak); p_gdn += sync_ms(); }
            else { encode_full_attn(e, L, pos, T); p_attn += sync_ms(); }
            encode_hc_combine(e, a.res_hc, a.block_out, T);
            encode_hc_mix(e, a.res_hc, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, T, true);
            p_hc += sync_ms();
            encode_moe_shexp(e, L, T);
            p_moe += sync_ms();
            encode_hc_combine(e, a.res_hc, a.block_out, T);
            p_hc += sync_ms();
        }
    }

    const uint32_t hc_dim = cfg.hc_mult * cfg.n_embd;
    const gpu_ptr last_res = a.res_hc + uint64_t(T - 1) * hc_dim * sizeof(float);
    kargs::CopyArgs cp{last_res, a.mtp_h, hc_dim};
    e.dispatch(Kernel::Copy, cp, {groups(hc_dim, kEltThreads)}, {kEltThreads});

    if (compute_all_logits && T > 1 && T <= kMaxSpecTokens) {
        if (tight_mem) e.flush();
        use_mask(e, head_buf_mask);
        encode_hc_mix(e, a.res_hc, hc_head_norm, hc_head_down, hc_head_up, T, false);
        encode_linear(e, output, a.cur, T > 3 ? a.cur_half : 0, a.logits, cfg.n_vocab, cfg.n_embd, T);
        for (uint32_t t = 0; t < T; ++t) {
            kargs::ArgmaxArgs am{a.logits + uint64_t(t) * cfg.n_vocab * sizeof(float),
                                 a.argmax + uint64_t(t) * sizeof(uint32_t), cfg.n_vocab};
            e.dispatch(Kernel::Argmax, am, {1}, {kEltThreads}, t + 1 == T);
        }
    } else {
        if (tight_mem) e.flush();
        use_mask(e, head_buf_mask);
        encode_hc_mix(e, last_res, hc_head_norm, hc_head_down, hc_head_up, 1, false);
        encode_linear(e, output, a.cur, 0, a.logits, cfg.n_vocab, cfg.n_embd, 1);
        kargs::ArgmaxArgs am{a.logits, a.argmax, cfg.n_vocab};
        e.dispatch(Kernel::Argmax, am, {1}, {kEltThreads});
    }

    if (update_mtp_kv && T >= 2 && cfg.nextn_predict_layers > 0) {
        const uint32_t n_mtp = T - 1;
        for (uint32_t off = 0; off < n_mtp; off += kMtpChunk) {
            const uint32_t cn = std::min(kMtpChunk, n_mtp - off);
            encode_mtp_kv(e, a.token + uint64_t(off + 1) * sizeof(int32_t),
                          a.res_hc + uint64_t(off) * hc_dim * sizeof(float), pos + off, cn);
        }
    }

    auto gpu_ms = e.commit_and_wait(T <= kMaxSpecTokens || do_prof);
    if (!gpu_ms) return gpu_ms.error();
    if (do_prof) {
        p_lm = gpu_ms.value();
        std::fprintf(stderr, "[PROF T=%u pos=%u] ple_cpu=%.2f ple_gpu=%.2f hc=%.2f gdn=%.2f attn=%.2f moe=%.2f lm=%.2f sum=%.2f ms\n",
                     T, pos, ple_ms, p_ple_gpu, p_hc, p_gdn, p_attn, p_moe, p_lm,
                     ple_ms + p_ple_gpu + p_hc + p_gdn + p_attn + p_moe + p_lm);
    }
    timing.gpu_ms = gpu_ms.value();
    timing.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall0).count();

    if (logits) {
        logits->resize(cfg.n_vocab);
        std::memcpy(logits->data(), pool_host(a.logits), cfg.n_vocab * sizeof(float));
    }
    uint32_t out_tok = 0;
    std::memcpy(&out_tok, pool_host(a.argmax), sizeof(uint32_t));
    return out_tok;
}

Result<uint32_t> Qwen4ExpRunner::Impl::run_mtp_draft(uint32_t token, uint32_t pos, bool compute_logits,
                                                     bool prefetch_ple_for_next) {
    if (cfg.nextn_predict_layers == 0 || pos >= opts.max_ctx) return err("MTP unavailable");
    const uint32_t il = cfg.n_layer;
    const auto& L = layers[il];
    const uint32_t hc_dim = cfg.hc_mult * cfg.n_embd;

    GpuEncoder e(*lib);
    use_mask(e, head_buf_mask | layer_buf_mask[il]);
    if (mtp_q_len > 0 && mtp_q_pos0 + mtp_q_len == pos && compute_logits) {
        const uint32_t total = mtp_q_len + 1;
        const size_t hc_bytes = size_t(hc_dim) * sizeof(float);
        int32_t* tok_dst = reinterpret_cast<int32_t*>(pool_host(a.token));
        for (uint32_t i = 0; i < mtp_q_len; ++i) tok_dst[i] = int32_t(mtp_q_toks[i]);
        tok_dst[mtp_q_len] = int32_t(token);
        std::memcpy(pool_host(a.res_hc), mtp_q_h.data(), size_t(mtp_q_len) * hc_bytes);
        std::memcpy(pool_host(a.res_hc) + size_t(mtp_q_len) * hc_bytes, pool_host(a.mtp_h), hc_bytes);
        encode_mtp_kv(e, a.token, a.res_hc, mtp_q_pos0, total);
        mtp_q_len = 0;

        const gpu_ptr last_mtp_res = a.mtp_res_hc + uint64_t(total - 1) * hc_bytes;
        encode_hc_mix(e, last_mtp_res, L.nextn_hc_head_norm, L.nextn_hc_head_down, L.nextn_hc_head_up, 1, false);
        const gpu_ptr mtp_logits = a.logits + uint64_t(cfg.n_vocab) * sizeof(float);
        encode_linear(e, draft_output, a.cur, 0, mtp_logits, cfg.n_vocab, cfg.n_embd, 1);
        kargs::ArgmaxArgs am{mtp_logits, a.argmax_t1, cfg.n_vocab};
        e.dispatch(Kernel::Argmax, am, {1}, {kEltThreads});
    } else {
        mtp_q_len = 0;
        *reinterpret_cast<int32_t*>(pool_host(a.token)) = int32_t(token);
        kargs::GetRowArgs gr{tok_embd.addr, a.token, a.embd, tok_embd.type, cfg.n_embd, 1.0f};
        e.dispatch(Kernel::GetRow, gr, {cfg.n_embd / 16, 1}, {16, 1});

        kargs::MtpEhConcatArgs eh{a.embd, a.mtp_h, L.nextn_enorm.addr, L.nextn_hnorm.addr, a.mtp_eh,
                                  cfg.n_embd, cfg.hc_mult, 1, cfg.rms_eps};
        e.dispatch(Kernel::MtpEhConcat, eh, {1}, {kEltThreads});

        if ((cfg.hc_mult & 1u) == 0 && cfg.hc_mult <= 8) {
            kargs::GemvDesc eh_descs[4]{};
            const uint32_t pairs = cfg.hc_mult / 2;
            for (uint32_t p = 0; p < pairs; ++p) {
                auto& d = eh_descs[p];
                d.w = L.nextn_eh_proj.addr;
                d.x = a.mtp_eh + uint64_t(p * 2) * 2 * cfg.n_embd * sizeof(float);
                d.y = a.mtp_res_hc + uint64_t(p * 2) * cfg.n_embd * sizeof(float);
                d.rows = cfg.n_embd;
                d.cols = 2 * cfg.n_embd;
                d.type = L.nextn_eh_proj.type;
                d.n_mats = 1;
                d.x_stride = 2 * cfg.n_embd;
                d.y_stride = cfg.n_embd;
            }
            e.gemv2(eh_descs, pairs);
        } else {
            encode_linear(e, L.nextn_eh_proj, a.mtp_eh, 0, a.mtp_res_hc, cfg.n_embd, 2 * cfg.n_embd, cfg.hc_mult);
        }

        encode_trunk_block(e, il, a.mtp_res_hc, pos, 1, false);

        if (compute_logits) {
            encode_hc_mix(e, a.mtp_res_hc, L.nextn_hc_head_norm, L.nextn_hc_head_down, L.nextn_hc_head_up, 1, false);
            const gpu_ptr mtp_logits = a.logits + uint64_t(cfg.n_vocab) * sizeof(float);
            encode_linear(e, draft_output, a.cur, 0, mtp_logits, cfg.n_vocab, cfg.n_embd, 1);
            kargs::ArgmaxArgs am{mtp_logits, a.argmax_t1, cfg.n_vocab};
            e.dispatch(Kernel::Argmax, am, {1}, {kEltThreads});
        }
    }

    e.commit();
    if (prefetch_ple_for_next) {
        fill_ple_embeddings(&token, pos + 1, 1, 0);
    }
    auto gpu_ms = e.wait(true);
    if (!gpu_ms) return gpu_ms.error();
    if (!compute_logits) return 0u;
    uint32_t draft_tok = 0;
    std::memcpy(&draft_tok, pool_host(a.argmax_t1), sizeof(uint32_t));
    return draft_tok;
}

Qwen4ExpRunner::Qwen4ExpRunner(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Qwen4ExpRunner::~Qwen4ExpRunner() = default;

Result<std::unique_ptr<Qwen4ExpRunner>> Qwen4ExpRunner::create(const std::string& gguf_path, Inkling2Options opts) {
    @autoreleasepool {
        auto file = GgufFile::open(gguf_path, false);
        if (!file) return file.error();
        auto cfg = Qwen4ExpConfig::from_gguf(*file.value());
        if (!cfg) return cfg.error();
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return err("no Metal device available");
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) return err("failed to create Metal command queue");
        auto lib = KernelLibrary::create((__bridge void*)dev, (__bridge void*)q);
        if (!lib) return lib.error();

        auto impl = std::make_unique<Impl>();
        impl->cfg = std::move(cfg.value());
        impl->opts = opts;
        impl->file = std::move(file.value());
        impl->device = dev;
        impl->queue = q;
        impl->lib = std::move(lib.value());

        auto wb = map_gguf_weights(dev, *impl->file);
        if (!wb) return wb.error();
        impl->weight_buffers = std::move(wb.value());
        uint64_t total_w = 0;
        for (id<MTLBuffer> b : impl->weight_buffers) total_w += b.length;
        impl->tight_mem = (total_w + (1024ull << 20)) > dev.recommendedMaxWorkingSetSize;
        if (auto r = impl->bind_all(); !r) return r.error();
        if (auto r = impl->allocate_runtime(); !r) return r.error();
        if (!impl->tight_mem) {
            if (auto r = impl->build_draft_nvfp4(); !r) return r.error();
        } else {
            impl->draft_output = impl->output;
        }

        impl->tok_embd_buf_mask = impl->buf_bit_for(impl->tok_embd.addr);
        impl->head_buf_mask = impl->tok_embd_buf_mask | impl->buf_bit_for(impl->output.addr) |
                              impl->buf_bit_for(impl->hc_head_norm.addr) | impl->buf_bit_for(impl->hc_head_down.addr) |
                              impl->buf_bit_for(impl->hc_head_up.addr);
        impl->ngram6_table.assign(Impl::kNgram6Slots, Impl::Ngram6Entry{});
        impl->layer_buf_mask.assign(impl->layers.size(), 0);
        for (size_t il = 0; il < impl->layers.size(); ++il) {
            const auto& L = impl->layers[il];
            uint32_t m = 0;
            const TensorRef* refs[] = {
                &L.hc_attn_norm, &L.hc_attn_down_inject, &L.hc_attn_up,
                &L.hc_ffn_norm, &L.hc_ffn_down_inject, &L.hc_ffn_up,
                &L.wqkv_z, &L.ssm_conv1d, &L.ssm_dt, &L.ssm_a, &L.ssm_ba, &L.ssm_norm, &L.ssm_out,
                &L.wq, &L.wk, &L.wv, &L.wo, &L.q_norm, &L.k_norm,
                &L.ple_key, &L.ple_value, &L.ple_norm_key, &L.ple_norm_query, &L.ple_norm_conv, &L.ple_conv1d,
                &L.gate_inp, &L.gate_exps, &L.up_exps, &L.down_exps,
                &L.gate_inp_shexp, &L.gate_shexp, &L.up_shexp, &L.down_shexp,
                &L.nextn_eh_proj, &L.nextn_enorm, &L.nextn_hnorm,
                &L.nextn_hc_head_norm, &L.nextn_hc_head_down, &L.nextn_hc_head_up,
            };
            for (const TensorRef* r : refs) m |= impl->buf_bit_for(r->addr);
            impl->layer_buf_mask[il] = m;
        }

        std::vector<id<MTLBuffer>> all;
        if (!impl->tight_mem) all = impl->weight_buffers;
        all.push_back(impl->pool);
        all.push_back(impl->ssm_buf);
        all.push_back(impl->conv_buf);
        all.push_back(impl->ple_conv_buf);
        all.push_back(impl->ssm_bak_buf);
        all.push_back(impl->conv_bak_buf);
        all.push_back(impl->ple_conv_bak_buf);
        all.push_back(impl->kv_buf);
        if (impl->draft_output_buf) all.push_back(impl->draft_output_buf);
        auto res = make_residency(dev, q, all);
        if (!res) return res.error();
        impl->residency = res.value();
        impl->file->release_metadata();
        return std::unique_ptr<Qwen4ExpRunner>(new Qwen4ExpRunner(std::move(impl)));
    }
}

void Qwen4ExpRunner::reset() {
    std::memset(impl_->ssm_buf.contents, 0, impl_->ssm_buf.length);
    std::memset(impl_->conv_buf.contents, 0, impl_->conv_buf.length);
    std::memset(impl_->ple_conv_buf.contents, 0, impl_->ple_conv_buf.length);
    std::memset(impl_->kv_buf.contents, 0, impl_->kv_buf.length);
    impl_->token_history.clear();
    impl_->reset_ngram6();
    impl_->mtp_q_len = 0;
}

Result<uint32_t> Qwen4ExpRunner::prefill(const std::vector<uint32_t>& tokens, uint32_t pos0,
                                         std::vector<float>* logits) {
    if (tokens.empty()) return err("empty prompt");
    if (pos0 + tokens.size() > impl_->opts.max_ctx) return err("prompt exceeds context limit");
    impl_->mtp_q_len = 0;
    uint32_t last = 0;
    for (size_t off = 0; off < tokens.size(); off += kPrefillChunk) {
        if (off > 0 && impl_->cfg.nextn_predict_layers > 0) {
            auto mr = impl_->run_mtp_draft(tokens[off], pos0 + uint32_t(off) - 1, false);
            if (!mr) return mr.error();
        }
        const uint32_t n = uint32_t(std::min<size_t>(kPrefillChunk, tokens.size() - off));
        const bool is_last = (off + n == tokens.size());
        auto r = impl_->run_trunk(tokens.data() + off, pos0 + uint32_t(off), n, is_last ? logits : nullptr,
                                  false, false, true);
        if (!r) return r.error();
        last = r.value();
    }
    return last;
}

Result<uint32_t> Qwen4ExpRunner::step(uint32_t token, uint32_t pos, std::vector<float>* logits) {
    return impl_->run_trunk(&token, pos, 1, logits, false);
}

Result<std::vector<uint32_t>> Qwen4ExpRunner::step_mtp_greedy(uint32_t token, uint32_t pos) {
    if (impl_->cfg.nextn_predict_layers == 0 || pos == 0 || pos + 2 > impl_->opts.max_ctx) {
        auto r = step(token, pos, nullptr);
        if (!r) return r.error();
        return std::vector<uint32_t>{r.value()};
    }

    static const bool prof = (std::getenv("SILLYCON_PROFILE") != nullptr);
    static uint64_t mtp_steps = 0, mtp_acc = 0;
    static double sum_draft_ms = 0, sum_verify_ms = 0, sum_post_ms = 0;

    const uint32_t hc_dim = impl_->cfg.hc_mult * impl_->cfg.n_embd;
    const size_t hc_bytes = size_t(hc_dim) * sizeof(float);
    uint8_t* mtp_h_host = impl_->pool_host(impl_->a.mtp_h);

    const auto t0 = std::chrono::steady_clock::now();
    uint32_t draft_tok = 0;
    bool used_ngram = false;
    if (pos >= 6 && impl_->token_history.size() >= pos && impl_->mtp_q_len + 2 < kMtpChunk) {
        const auto& hist = impl_->token_history;
        if (impl_->ngram6_indexed_len > pos) {
            impl_->reset_ngram6();
        }
        // Incrementally index new 6-grams ending at m in [5 .. pos - 2]: O(1) amortized per step.
        if (pos >= 7) {
            const uint32_t target_end = pos - 1;
            uint32_t m_start = std::max<uint32_t>(5u, impl_->ngram6_indexed_len);
            for (uint32_t m = m_start; m < target_end; ++m) {
                const uint64_t h = Impl::hash_6gram(
                    hist[m - 5], hist[m - 4], hist[m - 3], hist[m - 2], hist[m - 1], hist[m]);
                const uint32_t slot = uint32_t((h ^ (h >> 16) ^ (h >> 32)) & Impl::kNgram6Mask);
                impl_->ngram6_table[slot] = Impl::Ngram6Entry{h, m, impl_->ngram6_gen};
            }
            impl_->ngram6_indexed_len = std::max(impl_->ngram6_indexed_len, target_end);
        }

        const uint32_t h0 = hist[pos - 5], h1 = hist[pos - 4], h2 = hist[pos - 3];
        const uint32_t h3 = hist[pos - 2], h4 = hist[pos - 1], h5 = token;
        const uint64_t qh = Impl::hash_6gram(h0, h1, h2, h3, h4, h5);
        const uint32_t qslot = uint32_t((qh ^ (qh >> 16) ^ (qh >> 32)) & Impl::kNgram6Mask);
        const auto& ent = impl_->ngram6_table[qslot];
        if (ent.gen == impl_->ngram6_gen && ent.hash == qh && ent.end_pos >= 5 && ent.end_pos + 1 < pos) {
            const uint32_t m = ent.end_pos;
            if (hist[m] == h5 && hist[m - 1] == h4 && hist[m - 2] == h3 &&
                hist[m - 3] == h2 && hist[m - 4] == h1 && hist[m - 5] == h0) {
                draft_tok = hist[m + 1];
                used_ngram = true;
            }
        }
    }
    if (used_ngram) {
        impl_->push_mtp_q(token, pos - 1, mtp_h_host, hc_bytes);
    } else {
        auto d = impl_->run_mtp_draft(token, pos - 1, true, true);
        if (!d) return d.error();
        draft_tok = d.value();
    }
    const auto t1 = std::chrono::steady_clock::now();

    const uint32_t batch[2] = {token, draft_tok};
    auto v = impl_->run_trunk(batch, pos, 2, nullptr, true, true, false, !used_ngram);
    if (!v) return v.error();
    const auto t2 = std::chrono::steady_clock::now();

    uint32_t targets[2] = {0, 0};
    std::memcpy(targets, impl_->pool_host(impl_->a.argmax), 2 * sizeof(uint32_t));

    const uint8_t* res_hc_host = impl_->pool_host(impl_->a.res_hc);

    const bool accepted = (targets[0] == draft_tok);
    if (accepted) {
        impl_->push_mtp_q(draft_tok, pos, res_hc_host, hc_bytes);
        std::memcpy(mtp_h_host, res_hc_host + hc_bytes, hc_bytes);
    } else {
        impl_->gpu_blit_states(false);
        if (impl_->token_history.size() > pos + 1) impl_->token_history.resize(pos + 1);
        std::memcpy(mtp_h_host, res_hc_host, hc_bytes);
    }
    const auto t3 = std::chrono::steady_clock::now();

    if (prof) {
        ++mtp_steps;
        if (accepted) ++mtp_acc;
        sum_draft_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        sum_verify_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        sum_post_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        if (mtp_steps % 40 == 0) {
            std::fprintf(stderr, "[MTP] steps=%llu acc=%llu (%.1f%%) avg_draft=%.2fms avg_verify=%.2fms avg_post=%.2fms\n",
                         mtp_steps, mtp_acc, 100.0 * double(mtp_acc) / double(mtp_steps),
                         sum_draft_ms / double(mtp_steps), sum_verify_ms / double(mtp_steps),
                         sum_post_ms / double(mtp_steps));
        }
    }

    if (accepted) return std::vector<uint32_t>{targets[0], targets[1]};
    return std::vector<uint32_t>{targets[0]};
}

const Qwen4ExpConfig& Qwen4ExpRunner::config() const { return impl_->cfg; }
const Inkling2StepTiming& Qwen4ExpRunner::timing() const { return impl_->timing; }
PoolStats Qwen4ExpRunner::pool_stats() const { return impl_->allocator->stats(); }
const float* Qwen4ExpRunner::raw_logits() const { return reinterpret_cast<const float*>(impl_->pool_host(impl_->a.logits)); }
bool Qwen4ExpRunner::has_mtp() const { return impl_->cfg.nextn_predict_layers > 0; }

Qwen4ExpSnapshot Qwen4ExpRunner::snapshot_state(const std::vector<uint32_t>& tokens) const {
    Qwen4ExpSnapshot snap;
    snap.tokens = tokens;
    snap.prefix_len = uint32_t(tokens.size());
    snap.ssm_states.resize(impl_->ssm_buf.length);
    snap.conv_states.resize(impl_->conv_buf.length);
    snap.ple_conv_state.resize(impl_->ple_conv_buf.length);
    std::memcpy(snap.ssm_states.data(), impl_->ssm_buf.contents, snap.ssm_states.size());
    std::memcpy(snap.conv_states.data(), impl_->conv_buf.contents, snap.conv_states.size());
    std::memcpy(snap.ple_conv_state.data(), impl_->ple_conv_buf.contents, snap.ple_conv_state.size());

    const uint32_t kv_dim = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const size_t used_per_buf = size_t(snap.prefix_len) * kv_dim * sizeof(uint16_t);
    const size_t stride_per_buf = size_t(impl_->opts.max_ctx) * kv_dim * sizeof(uint16_t);
    snap.kv_data.resize(size_t(impl_->n_attn_layers) * 2 * used_per_buf);
    const uint8_t* kv_src = static_cast<const uint8_t*>(impl_->kv_buf.contents);
    for (uint32_t i = 0; i < impl_->n_attn_layers * 2; ++i) {
        std::memcpy(snap.kv_data.data() + size_t(i) * used_per_buf, kv_src + size_t(i) * stride_per_buf, used_per_buf);
    }
    return snap;
}

bool Qwen4ExpRunner::restore_state(const Qwen4ExpSnapshot& snap) {
    if (snap.prefix_len == 0 || snap.prefix_len > impl_->opts.max_ctx) return false;
    if (snap.ssm_states.size() != impl_->ssm_buf.length ||
        snap.conv_states.size() != impl_->conv_buf.length ||
        snap.ple_conv_state.size() != impl_->ple_conv_buf.length) {
        return false;
    }
    const uint32_t kv_dim = impl_->cfg.n_head_kv * impl_->cfg.head_dim;
    const size_t used_per_buf = size_t(snap.prefix_len) * kv_dim * sizeof(uint16_t);
    const size_t stride_per_buf = size_t(impl_->opts.max_ctx) * kv_dim * sizeof(uint16_t);
    if (snap.kv_data.size() != size_t(impl_->n_attn_layers) * 2 * used_per_buf) return false;

    std::memcpy(impl_->ssm_buf.contents, snap.ssm_states.data(), snap.ssm_states.size());
    std::memcpy(impl_->conv_buf.contents, snap.conv_states.data(), snap.conv_states.size());
    std::memcpy(impl_->ple_conv_buf.contents, snap.ple_conv_state.data(), snap.ple_conv_state.size());
    uint8_t* kv_dst = static_cast<uint8_t*>(impl_->kv_buf.contents);
    for (uint32_t i = 0; i < impl_->n_attn_layers * 2; ++i) {
        std::memcpy(kv_dst + size_t(i) * stride_per_buf, snap.kv_data.data() + size_t(i) * used_per_buf, used_per_buf);
    }
    impl_->token_history = snap.tokens;
    impl_->reset_ngram6();
    impl_->mtp_q_len = 0;
    return true;
}

}  // namespace sillycon
