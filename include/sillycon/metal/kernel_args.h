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

#include <cstdint>

namespace sillycon::kargs {

using gpu_ptr = uint64_t;

constexpr uint32_t kGemvMaxDesc = 12;
constexpr uint32_t kGemvSimdgroups = 4;
constexpr uint32_t kGemvMaxRows = 8;
constexpr uint32_t kGemvThreads = 128;
constexpr uint32_t kNormMaxDesc = 8;
constexpr uint32_t kHeadNormMaxDesc = 6;
constexpr uint32_t kConvMaxDesc = 4;
constexpr uint32_t kConvMaxLen = 8;
constexpr uint32_t kMixMaxStates = 8;
constexpr uint32_t kMixMaxQueries = 4;
constexpr uint32_t kGatedMaxDesc = 4;
constexpr uint32_t kAttnMaxHeadDim = 512;
constexpr uint32_t kAttnThreads = 128;
constexpr uint32_t kRouterMaxExperts = 1024;
constexpr uint32_t kRouterMaxK = 64;

enum WeightType : uint32_t {
    W_F32 = 0,
    W_F16 = 1,
    W_Q8_0 = 8,
    W_Q4_K = 12,
    W_Q5_K = 13,
    W_Q6_K = 14,
    W_IQ2_XS = 17,
    W_IQ3_XXS = 18,
    W_IQ4_NL = 20,
    W_IQ3_S = 21,
    W_IQ2_S = 22,
    W_IQ4_XS = 23,
    W_BF16 = 30,
    W_MXFP4 = 39,
    W_NVFP4 = 40,
};
constexpr WeightType kWeightTypes[] = {
    W_F32, W_F16, W_Q8_0, W_Q4_K, W_Q5_K, W_Q6_K, W_IQ2_XS, W_IQ3_XXS,
    W_IQ4_NL, W_IQ3_S, W_IQ2_S, W_IQ4_XS, W_BF16, W_MXFP4, W_NVFP4,
};
enum HeadNormMode : uint32_t { HN_L2_CLIP = 0, HN_RMS = 1, HN_NONE = 2 };
enum KvQuant : uint32_t { KVQ_NONE = 0, KVQ_ROTATE = 1, KVQ_TQ4 = 2 };
enum RopeStyle : uint32_t { ROPE_NONE = 0, ROPE_NORMAL = 1, ROPE_NEOX = 2 };
enum GatingMode : uint32_t { GATE_SOFTMAX = 0, GATE_SIGMOID = 1 };
enum GluOp : uint32_t { GLU_SWIGLU = 0, GLU_GEGLU = 1, GLU_SITU = 2 };

struct GemvDesc {
    gpu_ptr w;
    gpu_ptr x;
    gpu_ptr y;
    gpu_ptr ids;
    gpu_ptr mat_scale;
    uint64_t mat_stride;
    uint32_t rows;
    uint32_t cols;
    uint32_t type;
    uint32_t tile0;
    uint32_t n_mats;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t lanes_per_row;
    gpu_ptr bias;
    uint32_t bias_stride;
    uint32_t accumulate;
    float out_scale;
    uint32_t glu_op = 0;
    gpu_ptr w_up = 0;
    float glu_alpha = 0.0f;
    float glu_beta = 0.0f;
};
static_assert(sizeof(GemvDesc) == 120);

constexpr uint32_t kAttnPrefillBQ = 64;
constexpr uint32_t kAttnPrefillBK = 64;
constexpr uint32_t kAttnPrefillThreads = 256;
constexpr uint32_t kAttnPrefillMaxRel = 16;
constexpr uint32_t kAttnPrefillHeadDims[] = {32, 64, 96, 128};
constexpr uint32_t kKvPositionAlign = 64;
constexpr uint32_t kGemmMaxDesc = 4;
constexpr uint32_t kGemmBM = 64;
constexpr uint32_t kGemmBN = 64;
constexpr uint32_t kGemmBN32 = 32;
constexpr uint32_t kGemmBK = 32;
constexpr uint32_t kGemmThreads = 256;
constexpr uint32_t kGemmThreads32 = 128;
constexpr uint32_t kGemmGlu = 1;
constexpr uint32_t kGemmXHalf = 2;
constexpr uint32_t kGemmYHalf = 4;

struct GemmDesc {
    gpu_ptr w;
    gpu_ptr x;
    gpu_ptr y;
    gpu_ptr bias;
    gpu_ptr row_map;
    gpu_ptr expert_off;
    gpu_ptr mat_scale;
    uint64_t mat_stride;
    uint32_t rows;
    uint32_t cols;
    uint32_t n_tok;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t accumulate;
    float out_scale;
    uint32_t tile0;
    uint32_t row_tiles;
    uint32_t type;
    uint32_t x_div;
    uint32_t y_map;
    uint32_t n_mats;
    uint32_t flags;
    gpu_ptr moe_tiles;
};
static_assert(sizeof(GemmDesc) == 128);

struct GemmArgs {
    uint32_t n_desc;
    uint32_t _pad[3];
    GemmDesc d[kGemmMaxDesc];
};

struct GemvArgs {
    uint32_t n_desc;
    uint32_t _pad[3];
    GemvDesc d[kGemvMaxDesc];
};

struct GetRowArgs {
    gpu_ptr table;
    gpu_ptr index;
    gpu_ptr out;
    uint32_t type;
    uint32_t cols;
    float scale;
};

struct AttnArgs {
    gpu_ptr q;
    gpu_ptr k_cache;
    gpu_ptr v_cache;
    gpu_ptr partial;
    gpu_ptr rel_table;
    gpu_ptr rel_coef;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t pos;
    uint32_t start;
    uint32_t ring;
    uint32_t n_split;
    uint32_t n_rel;
    uint32_t rel_extent;
    float scale;
    gpu_ptr k_scale;
    gpu_ptr v_scale;
    uint32_t kv_quant;
    uint32_t window;
    uint32_t n_tok = 0;
    uint32_t out_half = 0;
    gpu_ptr sink = 0;
    gpu_ptr gate = 0;
    gpu_ptr out = 0;
};

struct AttnReduceArgs {
    gpu_ptr partial;
    gpu_ptr sink;
    gpu_ptr gate;
    gpu_ptr out;
    uint32_t head_dim;
    uint32_t n_split;
    uint32_t kv_quant;
    uint32_t n_head;
};

struct NormDesc {
    gpu_ptr x;
    gpu_ptr y;
    gpu_ptr w;
    uint64_t y_half;
};

struct NormArgs {
    uint32_t n;
    float eps;
    uint32_t n_desc;
    uint32_t y_stride;
    NormDesc d[kNormMaxDesc];
};

struct HeadNormDesc {
    gpu_ptr x;
    gpu_ptr elem_scale;
    gpu_ptr cache;
    uint32_t head0;
    uint32_t head_dim;
    uint32_t mode;
    float param;
    float post_scale;
    uint32_t pos;
    gpu_ptr weight;
    gpu_ptr rope_freqs;
    uint32_t n_rot;
    float rope_base;
    uint32_t rope_style;
    uint32_t tq;
    gpu_ptr cache_scale;
    uint32_t x_tok;
    uint32_t cache_tok;
    uint32_t scale_tok;
    uint32_t ring;
    float tau_alpha;
    float tau_floor;
};
static_assert(sizeof(HeadNormDesc) == 112);

struct HeadNormArgs {
    uint32_t n_desc;
    uint32_t n_tok;
    uint32_t tok_per_tg;
    uint32_t _pad;
    HeadNormDesc d[kHeadNormMaxDesc];
};

struct ConvDesc {
    gpu_ptr x;
    gpu_ptr w;
    gpu_ptr state;
    gpu_ptr taps;
    gpu_ptr residual;
    gpu_ptr out;
    uint32_t channels;
    uint32_t len;
    uint32_t head_dim;
    float out_scale;
};
static_assert(sizeof(ConvDesc) == 64);

struct ConvArgs {
    uint32_t n_desc;
    uint32_t n_tok;
    uint32_t _pad[2];
    ConvDesc d[kConvMaxDesc];
};

struct MixArgs {
    gpu_ptr pre[kMixMaxStates - 1];
    gpu_ptr raw;
    gpu_ptr query;
    gpu_ptr out[kMixMaxQueries];
    uint32_t n_pre;
    uint32_t n;
    float eps;
    float score_scale;
};

struct RouterArgs {
    gpu_ptr logits;
    gpu_ptr sel_bias;
    gpu_ptr ids;
    gpu_ptr weights;
    uint32_t n_expert;
    uint32_t k;
    uint32_t mode;
    uint32_t normalize;
    float scale;
    float norm_eps;
};

struct GluArgs {
    gpu_ptr gate;
    gpu_ptr up;
    gpu_ptr out;
    uint32_t n;
    uint32_t in_stride;
    uint32_t op;
    float alpha;
    float beta;
    uint32_t out_half = 0;
    uint32_t _pad = 0;
};

struct MoeGroupArgs {
    gpu_ptr ids;
    gpu_ptr offsets;
    gpu_ptr row_map;
    uint32_t n_slots;
    uint32_t n_expert;
    gpu_ptr tiles = 0;
    gpu_ptr indirect = 0;
    uint32_t tile_bn = 0;
    uint32_t row_tiles0 = 0;
    uint32_t row_tiles1 = 0;
    uint32_t _pad = 0;
};

struct WeightedSumArgs {
    gpu_ptr y;
    gpu_ptr weights;
    gpu_ptr out;
    uint32_t n;
    uint32_t n_mats;
    gpu_ptr residual;
    float scale;
    uint32_t _pad;
};

struct GatedUpdateDesc {
    gpu_ptr cur;
    gpu_ptr msg;
    gpu_ptr gain;
    gpu_ptr forget;
    gpu_ptr out;
};

struct GatedUpdateArgs {
    uint32_t n;
    uint32_t _pad[3];
    GatedUpdateDesc d[kGatedMaxDesc];
};

struct ArgmaxArgs {
    gpu_ptr x;
    gpu_ptr out;
    uint32_t n;
};

struct CopyArgs {
    gpu_ptr x;
    gpu_ptr y;
    uint32_t n;
};

struct HcInitArgs {
    gpu_ptr embd;
    gpu_ptr res_hc;
    uint32_t n_embd;
    uint32_t hc;
    uint32_t n_tok;
    uint32_t _pad;
};

struct HcNormArgs {
    gpu_ptr x;
    gpu_ptr w;
    gpu_ptr y;
    gpu_ptr y_half;
    uint32_t n_embd;
    uint32_t hc;
    uint32_t n_tok;
    float eps;
};

struct HcScaleSiluArgs {
    gpu_ptr buf;
    gpu_ptr lo_half;
    uint32_t hc_lr;
    uint32_t stride;
    uint32_t n_tok;
    float scale;
};

struct HcPreArgs {
    gpu_ptr xn;
    gpu_ptr gate;
    gpu_ptr out;
    gpu_ptr out_half;
    uint32_t n_embd;
    uint32_t hc;
    uint32_t n_tok;
    float inv_hc;
};

struct HcPostArgs {
    gpu_ptr res_hc;
    gpu_ptr block_out;
    gpu_ptr inject;
    uint32_t n_embd;
    uint32_t hc;
    uint32_t n_tok;
    uint32_t inject_stride;
};

struct HcPostNormArgs {
    gpu_ptr res_hc;
    gpu_ptr block_out;
    gpu_ptr inject;
    gpu_ptr norm_w;
    gpu_ptr xn_out;
    gpu_ptr xn_half;
    uint32_t n_embd;
    uint32_t hc;
    uint32_t n_tok;
    uint32_t inject_stride;
    float eps;
    uint32_t _pad;
};

struct GdnConvArgs {
    gpu_ptr qkvz;
    gpu_ptr conv_w;
    gpu_ptr conv_state;
    gpu_ptr conv_state_bak;
    gpu_ptr out;
    uint32_t conv_dim;
    uint32_t qkvz_stride;
    uint32_t kernel_size;
    uint32_t n_tok;
};

struct GdnStepArgs {
    gpu_ptr qkv_conv;
    gpu_ptr qkvz;
    gpu_ptr ba;
    gpu_ptr ssm_dt;
    gpu_ptr ssm_a;
    gpu_ptr ssm_norm;
    gpu_ptr state;
    gpu_ptr state_bak;
    gpu_ptr out;
    gpu_ptr out_half;
    uint32_t head_dim;
    uint32_t n_k_heads;
    uint32_t n_v_heads;
    uint32_t conv_dim;
    uint32_t qkvz_stride;
    uint32_t n_tok;
    float eps;
    float scale;
};

struct Qwen4QkvPrepArgs {
    gpu_ptr q_full;
    gpu_ptr k_in;
    gpu_ptr v_in;
    gpu_ptr q_norm;
    gpu_ptr k_norm;
    gpu_ptr inv_freq;
    gpu_ptr q_out;
    gpu_ptr gate_out;
    gpu_ptr k_cache;
    gpu_ptr v_cache;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t n_rot;
    uint32_t pos;
    uint32_t n_tok;
    float eps;
    uint32_t _pad;
};

struct PleGateArgs {
    gpu_ptr key;
    gpu_ptr value;
    gpu_ptr hidden;
    gpu_ptr norm_key;
    gpu_ptr norm_query;
    gpu_ptr norm_conv;
    gpu_ptr gated_out;
    gpu_ptr conv_in;
    uint32_t n_embd;
    uint32_t hc;
    uint32_t n_tok;
    float eps;
};

struct PleConvArgs {
    gpu_ptr conv_in;
    gpu_ptr gated;
    gpu_ptr conv_w_bf16;
    gpu_ptr conv_state;
    gpu_ptr conv_state_bak;
    gpu_ptr res_hc;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t dilation;
    uint32_t n_tok;
    uint32_t w_type;
    uint32_t _pad;
};

struct ShexpGateAddArgs {
    gpu_ptr cur;
    gpu_ptr gate_w;
    gpu_ptr shexp_out;
    gpu_ptr moe_out;
    uint32_t n_embd;
    uint32_t n_tok;
    uint32_t _pad[2];
};

struct MoeShexpCombineArgs {
    gpu_ptr expert_out;
    gpu_ptr expert_weights;
    gpu_ptr cur;
    gpu_ptr gate_w;
    gpu_ptr shexp_out;
    gpu_ptr out;
    uint32_t n_embd;
    uint32_t n_experts;
    uint32_t n_tok;
    uint32_t _pad;
};

struct HcUpPreArgs {
    gpu_ptr w_up;
    gpu_ptr lo;
    gpu_ptr xn;
    gpu_ptr out;
    uint32_t n_embd;
    uint32_t hc;
    uint32_t hc_lr;
    uint32_t lo_stride;
    uint32_t n_tok;
    uint32_t _pad;
};

struct MtpEhConcatArgs {
    gpu_ptr embd;
    gpu_ptr h_in;
    gpu_ptr enorm;
    gpu_ptr hnorm;
    gpu_ptr eh_out;
    uint32_t n_embd;
    uint32_t hc;
    uint32_t n_tok;
    float eps;
};

struct Q6kToNvfp4Args {
    gpu_ptr w_q6k;
    gpu_ptr w_nvfp4;
    uint32_t n_vocab;
    uint32_t n_embd;
};

}  // namespace sillycon::kargs
