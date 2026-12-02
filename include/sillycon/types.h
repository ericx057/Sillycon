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

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace sillycon {

enum class DType : uint8_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
    FP8_E4M3 = 3,
    FP4_E2M1 = 4,
    MLX_AFFINE_Q4 = 5,
    UINT8 = 6,
    UINT32 = 7,
    INT32 = 8
};

enum class QuantMode : uint8_t {
    None = 0,
    FP16 = 1,
    BF16 = 2,
    FP8_E4M3 = 3,
    FP4_E2M1 = 4,
    MLX_AFFINE_Q4 = 5,
    GGUF_Q4_0 = 6,
    GGUF_Q4_1 = 7,
    GGUF_Q8_0 = 8,
    GGUF_Q4_K = 9,
    GGUF_Q5_K = 10,
    GGUF_Q6_K = 11
};

enum class ScaleFormat : uint8_t {
    FP16 = 0,
    BF16 = 1,
    FP32 = 2,
    E8M0 = 3
};

struct QuantSpec {
    QuantMode mode = QuantMode::FP16;
    uint32_t group_size = 32;
    uint32_t bits = 16;
    ScaleFormat scale_format = ScaleFormat::FP16;
    bool has_biases = false;
};

struct Error {
    std::string message;
};

template <typename T>
class Result {
public:
    Result(T value) : storage_(std::move(value)) {}
    Result(Error error) : storage_(std::move(error)) {}

    [[nodiscard]] bool ok() const { return std::holds_alternative<T>(storage_); }
    explicit operator bool() const { return ok(); }

    const T& value() const& { return std::get<T>(storage_); }
    T& value() & { return std::get<T>(storage_); }
    T&& value() && { return std::get<T>(std::move(storage_)); }

    const Error& error() const { return std::get<Error>(storage_); }

private:
    std::variant<T, Error> storage_;
};

template <>
class Result<void> {
public:
    Result() : error_(std::nullopt) {}
    Result(Error error) : error_(std::move(error)) {}

    [[nodiscard]] bool ok() const { return !error_.has_value(); }
    explicit operator bool() const { return ok(); }
    const Error& error() const { return *error_; }

private:
    std::optional<Error> error_;
};

inline Result<void> ok() { return Result<void>(); }
inline Error err(std::string msg) { return Error{std::move(msg)}; }

inline size_t dtype_element_bytes(DType dtype) {
    switch (dtype) {
        case DType::FP32:
        case DType::UINT32:
        case DType::INT32:
            return 4;
        case DType::FP16:
        case DType::BF16:
            return 2;
        case DType::FP8_E4M3:
        case DType::UINT8:
            return 1;
        case DType::FP4_E2M1:
        case DType::MLX_AFFINE_Q4:
            return 1;
    }
    return 0;
}

inline const char* dtype_name(DType dtype) {
    switch (dtype) {
        case DType::FP32: return "FP32";
        case DType::FP16: return "FP16";
        case DType::BF16: return "BF16";
        case DType::FP8_E4M3: return "FP8_E4M3";
        case DType::FP4_E2M1: return "FP4_E2M1";
        case DType::MLX_AFFINE_Q4: return "MLX_AFFINE_Q4";
        case DType::UINT8: return "UINT8";
        case DType::UINT32: return "UINT32";
        case DType::INT32: return "INT32";
    }
    return "UNKNOWN";
}

inline const char* quant_mode_name(QuantMode mode) {
    switch (mode) {
        case QuantMode::None: return "none";
        case QuantMode::FP16: return "fp16";
        case QuantMode::BF16: return "bf16";
        case QuantMode::FP8_E4M3: return "fp8";
        case QuantMode::FP4_E2M1: return "fp4";
        case QuantMode::MLX_AFFINE_Q4: return "mlx_q4";
        case QuantMode::GGUF_Q4_0: return "q4_0";
        case QuantMode::GGUF_Q4_1: return "q4_1";
        case QuantMode::GGUF_Q8_0: return "q8_0";
        case QuantMode::GGUF_Q4_K: return "q4_k";
        case QuantMode::GGUF_Q5_K: return "q5_k";
        case QuantMode::GGUF_Q6_K: return "q6_k";
    }
    return "unknown";
}

inline bool is_gguf_block_quant(QuantMode mode) {
    return mode == QuantMode::GGUF_Q4_0 || mode == QuantMode::GGUF_Q4_1 ||
           mode == QuantMode::GGUF_Q8_0 || mode == QuantMode::GGUF_Q4_K ||
           mode == QuantMode::GGUF_Q5_K || mode == QuantMode::GGUF_Q6_K;
}

inline uint16_t float_to_fp16(float value) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t rounded = (mant + (1u << (shift - 1))) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    if (exp >= 31) {
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) {
        rounded = 0;
        exp += 1;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

inline float fp16_to_float(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;

    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
}

inline uint16_t float_to_bf16(float value) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

inline float bf16_to_float(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    return std::bit_cast<float>(bits);
}

inline float fp8_e4m3_to_float(uint8_t v) {
    uint32_t sign = (v >> 7) & 1u;
    uint32_t exp = (v >> 3) & 0x0Fu;
    uint32_t mant = v & 0x07u;
    if (exp == 15 && mant == 7) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float mag = 0.0f;
    if (exp == 0) {
        mag = std::ldexp(static_cast<float>(mant), -9);
    } else {
        mag = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -mag : mag;
}

inline uint8_t float_to_fp8_e4m3(float val) {
    if (std::isnan(val)) return 0x7Fu;
    uint8_t sign = val < 0.0f ? 0x80u : 0x00u;
    float a = std::fabs(val);
    if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (a < (1.0f / 1024.0f)) return sign;
    if (a < (1.0f / 64.0f)) {
        uint32_t mant = std::min<uint32_t>(static_cast<uint32_t>(std::lround(a * 512.0f)), 7u);
        return static_cast<uint8_t>(sign | mant);
    }
    uint32_t bits = std::bit_cast<uint32_t>(a);
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 120;
    uint32_t mant = (bits >> 20) & 0x7u;
    uint32_t round_bit = (bits >> 19) & 1u;
    mant += round_bit;
    if (mant >= 8u) {
        mant = 0u;
        exp += 1;
    }
    if (exp <= 0) return sign;
    if (exp >= 15) {
        exp = 15;
        mant = std::min<uint32_t>(mant, 6u);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp) << 3) | mant);
}

inline constexpr std::array<float, 16> kFp4E2M1Lut = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float fp4_e2m1_to_float(uint8_t nibble) {
    return kFp4E2M1Lut[nibble & 0x0Fu];
}

inline uint8_t float_to_fp4_e2m1(float val) {
    uint8_t sign = val < 0.0f ? 8u : 0u;
    float a = std::fabs(val);
    uint8_t best = 0;
    float best_err = 1e30f;
    for (uint8_t i = 0; i < 8; ++i) {
        float err = std::fabs(kFp4E2M1Lut[i] - a);
        if (err < best_err) {
            best_err = err;
            best = i;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

inline float e8m0_to_float(uint8_t exp_code) {
    return std::ldexp(1.0f, static_cast<int>(exp_code) - 127);
}

inline uint8_t float_to_e8m0(float max_abs) {
    if (max_abs <= 0.0f) return 127;
    int exp = 0;
    std::frexp(max_abs / 6.0f, &exp);
    int biased = std::clamp(exp + 127, 1, 254);
    return static_cast<uint8_t>(biased);
}

struct ModelConfig {
    std::string model_type = "llama";
    uint32_t vocab_size = 32000;
    uint32_t hidden_size = 2048;
    uint32_t intermediate_size = 5632;
    uint32_t num_hidden_layers = 22;
    uint32_t num_attention_heads = 32;
    uint32_t num_key_value_heads = 4;
    uint32_t head_dim = 64;
    uint32_t max_position_embeddings = 8192;
    float rms_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool tie_word_embeddings = false;
    bool attention_bias = false;
    bool qk_norm = false;
    uint32_t bos_token_id = 1;
    uint32_t eos_token_id = 2;
    std::vector<uint32_t> stop_token_ids;
    QuantSpec quant;
};

struct SamplingParams {
    uint32_t max_tokens = 256;
    float temperature = 0.0f;
    float top_p = 0.95f;
    uint32_t top_k = 40;
    float repetition_penalty = 1.0f;
    uint64_t seed = 42;
    std::vector<uint32_t> stop_token_ids;
    bool enable_speculative = true;
    bool enable_residual_tools = true;
};

struct TelemetrySnapshot {
    uint64_t prompt_tokens = 0;
    uint64_t generated_tokens = 0;
    uint64_t skipped_tool_tokens = 0;
    uint64_t skipped_layers = 0;
    uint64_t speculative_drafted = 0;
    uint64_t speculative_accepted = 0;
    uint64_t prefix_cache_hits = 0;
    uint64_t gc_reclaimed_slots = 0;
    uint64_t gc_purged_bytes = 0;
    size_t active_slots = 0;
    size_t peak_slots = 0;
    size_t allocated_bytes = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double gpu_ms = 0.0;

    [[nodiscard]] double decode_tps() const {
        return decode_ms > 0.0 ? (static_cast<double>(generated_tokens) * 1000.0 / decode_ms) : 0.0;
    }

    [[nodiscard]] double effective_tps() const {
        return decode_ms > 0.0
            ? (static_cast<double>(generated_tokens + skipped_tool_tokens) * 1000.0 / decode_ms)
            : 0.0;
    }

    [[nodiscard]] double prefill_tps() const {
        return prefill_ms > 0.0 ? (static_cast<double>(prompt_tokens) * 1000.0 / prefill_ms) : 0.0;
    }
};

}  // namespace sillycon
