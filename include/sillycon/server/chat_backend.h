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
#include "sillycon/model/inkling2.h"
#include "sillycon/model/tokenizer.h"
#include "sillycon/runtime/engine.h"
#include "sillycon/runtime/residual_tools.h"
#include "sillycon/types.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace sillycon {

class ChatBackend {
public:
    virtual ~ChatBackend() = default;

    virtual Result<GenerationResult> generate(
        const std::string& prompt,
        const SamplingParams& params = {},
        std::function<void(const std::string& piece)> on_stream = nullptr) = 0;

    [[nodiscard]] virtual const Tokenizer& tokenizer() const = 0;
    [[nodiscard]] virtual MetalDeviceInfo device_info() const = 0;
    [[nodiscard]] virtual TelemetrySnapshot telemetry() const = 0;
    [[nodiscard]] virtual uint32_t context_limit() const = 0;
    [[nodiscard]] virtual std::string architecture() const = 0;
};

class EngineChatBackend final : public ChatBackend {
public:
    explicit EngineChatBackend(InferenceEngine& engine, uint32_t ctx_limit = 8192)
        : engine_(engine), ctx_limit_(ctx_limit) {}

    Result<GenerationResult> generate(
        const std::string& prompt,
        const SamplingParams& params = {},
        std::function<void(const std::string& piece)> on_stream = nullptr) override {
        return engine_.generate(prompt, params, std::move(on_stream));
    }

    [[nodiscard]] const Tokenizer& tokenizer() const override { return engine_.tokenizer(); }
    [[nodiscard]] MetalDeviceInfo device_info() const override { return engine_.device_info(); }
    [[nodiscard]] TelemetrySnapshot telemetry() const override { return engine_.telemetry(); }
    [[nodiscard]] uint32_t context_limit() const override { return ctx_limit_; }
    [[nodiscard]] std::string architecture() const override { return engine_.model_config().model_type; }

private:
    InferenceEngine& engine_;
    uint32_t ctx_limit_;
};

struct DirectGgufInfo {
    std::string arch;
    uint32_t n_layer = 0;
    uint32_t n_embd = 0;
    uint32_t n_ff = 0;
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t context_length = 8192;
};

class DirectGgufBackend final : public ChatBackend {
public:
    ~DirectGgufBackend() override;
    DirectGgufBackend(const DirectGgufBackend&) = delete;
    DirectGgufBackend& operator=(const DirectGgufBackend&) = delete;

    static Result<DirectGgufInfo> inspect(const std::string& gguf_path);
    static Result<std::unique_ptr<DirectGgufBackend>> create(
        const std::string& gguf_path,
        const Inkling2Options& opts = {});

    Result<GenerationResult> generate(
        const std::string& prompt,
        const SamplingParams& params = {},
        std::function<void(const std::string& piece)> on_stream = nullptr) override;

    [[nodiscard]] const Tokenizer& tokenizer() const override { return tokenizer_; }
    [[nodiscard]] MetalDeviceInfo device_info() const override { return device_info_; }
    [[nodiscard]] TelemetrySnapshot telemetry() const override;
    [[nodiscard]] uint32_t context_limit() const override { return max_ctx_; }
    [[nodiscard]] std::string architecture() const override { return arch_; }

    void set_residual_tool_router(std::shared_ptr<ResidualToolRouter> router);
    [[nodiscard]] std::shared_ptr<ResidualToolRouter> residual_tool_router() const;

private:
    DirectGgufBackend() = default;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Tokenizer tokenizer_;
    MetalDeviceInfo device_info_;
    std::string arch_;
    uint32_t max_ctx_ = 4096;
};

}  // namespace sillycon
