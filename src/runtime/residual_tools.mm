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

#include "sillycon/runtime/residual_tools.h"
#include "sillycon/model/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace sillycon {

namespace {

void l2_normalize(std::vector<float>& v) {
    double norm = 0.0;
    for (float x : v) norm += static_cast<double>(x) * x;
    float inv = norm > 1e-12 ? static_cast<float>(1.0 / std::sqrt(norm)) : 0.0f;
    for (float& x : v) x *= inv;
}

std::vector<float> softmax_scores(const std::vector<float>& s) {
    if (s.empty()) return {};
    float mx = *std::max_element(s.begin(), s.end());
    std::vector<float> p(s.size(), 0.0f);
    double sum = 0.0;
    for (size_t i = 0; i < s.size(); ++i) {
        p[i] = std::exp(s[i] - mx);
        sum += p[i];
    }
    if (sum > 0.0) {
        float inv = static_cast<float>(1.0 / sum);
        for (float& v : p) v *= inv;
    }
    return p;
}

}  // namespace

ResidualToolRouter::ResidualToolRouter(std::shared_ptr<MetalDevice> device,
                                       uint32_t hidden_size,
                                       ResidualToolConfig cfg)
    : device_(std::move(device)), hidden_size_(hidden_size), cfg_(cfg) {}

void ResidualToolRouter::register_tool(ToolDefinition tool, const Tokenizer* tokenizer) {
    if (tool.fast_prefix_text.empty()) {
        tool.fast_prefix_text = "<tool_call>{\"name\":\"" + tool.name + "\",\"arguments\":{";
    }
    if (tokenizer != nullptr && tool.fast_prefix_tokens.empty()) {
        tool.fast_prefix_tokens = tokenizer->encode(tool.fast_prefix_text, false);
    }
    tools_.push_back(std::move(tool));
    ready_ = false;
}

void ResidualToolRouter::clear_tools() {
    tools_.clear();
    ready_ = false;
}

Result<void> ResidualToolRouter::upload_probe_buffers() {
    size_t w_bytes = weights_host_.size() * sizeof(float);
    size_t b_bytes = bias_host_.size() * sizeof(float);
    if (w_bytes == 0 || b_bytes == 0) return err("Empty probe weights");
    if (!device_) {
        ready_ = true;
        return ok();
    }

    auto wb = device_->alloc_shared(w_bytes, true);
    if (!wb) return wb.error();
    auto bb = device_->alloc_shared(b_bytes, true);
    if (!bb) return bb.error();

    std::memcpy(wb.value().data(), weights_host_.data(), w_bytes);
    std::memcpy(bb.value().data(), bias_host_.data(), b_bytes);
    weights_buf_ = std::move(wb.value());
    bias_buf_ = std::move(bb.value());
    ready_ = true;
    return ok();
}

Result<void> ResidualToolRouter::set_probe_weights(const std::vector<float>& weights_row_major,
                                                   const std::vector<float>& bias) {
    uint32_t num_classes = static_cast<uint32_t>(tools_.size() + 1);
    if (weights_row_major.size() != static_cast<size_t>(num_classes) * hidden_size_ ||
        bias.size() != num_classes) {
        return err("Probe weight dimensions do not match (num_tools + 1, hidden_size)");
    }
    weights_host_ = weights_row_major;
    bias_host_ = bias;
    return upload_probe_buffers();
}

Result<void> ResidualToolRouter::calibrate(TransformerRunner& runner,
                                           const Tokenizer& tokenizer,
                                           const std::vector<std::string>& negative_examples) {
    if (tools_.empty()) return err("Cannot calibrate ResidualToolRouter with zero tools");

    const auto& mcfg = runner.config();
    if (cfg_.tap_layer >= mcfg.num_hidden_layers) {
        cfg_.tap_layer = (mcfg.num_hidden_layers * 2u) / 3u;
    }

    KvCacheConfig kv_cfg;
    kv_cfg.num_layers = cfg_.tap_layer + 1u;
    kv_cfg.num_kv_heads = mcfg.num_key_value_heads;
    kv_cfg.head_dim = mcfg.head_dim;
    kv_cfg.page_size = 16;
    kv_cfg.max_pages = 64;
    kv_cfg.enable_prefix_cache = false;
    auto kv = PagedKVCache::create(device_, kv_cfg);
    if (!kv) return kv.error();

    uint64_t next_seq = 1;
    auto extract_residual = [&](const std::string& text) -> Result<std::vector<float>> {
        auto toks = tokenizer.encode(text, true);
        if (toks.empty()) toks.push_back(tokenizer.bos_id());
        uint64_t sid = next_seq++;
        auto m = kv.value()->match_prefix_and_allocate(sid, toks, sid);
        if (!m) return m.error();

        VarlenBatchInput batch;
        batch.token_ids = toks;
        batch.token_seq_local_id.assign(toks.size(), 0);
        for (uint32_t i = 0; i < toks.size(); ++i) batch.token_positions.push_back(i);
        batch.seq_ids = {sid};
        batch.seq_kv_lens = {static_cast<uint32_t>(toks.size())};

        auto out = runner.forward(batch, *kv.value(), nullptr, static_cast<int32_t>(cfg_.tap_layer));
        kv.value()->release_sequence(sid, out ? out.value().fence_id : 0);
        kv.value()->gc_collect(out ? out.value().fence_id : UINT64_MAX, true);
        if (!out) return out.error();
        auto vec = std::move(out.value().tapped_residual_f32);
        if (cfg_.normalize_residual) l2_normalize(vec);
        return vec;
    };

    uint32_t num_classes = static_cast<uint32_t>(tools_.size() + 1);
    std::vector<std::vector<float>> centroids(num_classes, std::vector<float>(hidden_size_, 0.0f));
    std::vector<uint32_t> counts(num_classes, 0);

    std::vector<std::string> negs = negative_examples;
    if (negs.empty()) {
        negs = {"Hello, how are you?", "Explain the concept clearly.", "Thank you for the summary."};
    }
    for (const auto& text : negs) {
        auto h = extract_residual(text);
        if (!h) return h.error();
        for (uint32_t d = 0; d < hidden_size_; ++d) centroids[0][d] += h.value()[d];
        ++counts[0];
    }

    for (size_t t = 0; t < tools_.size(); ++t) {
        auto examples = tools_[t].trigger_examples;
        if (examples.empty()) {
            examples.push_back(tools_[t].name + ": " + tools_[t].description);
        }
        for (const auto& text : examples) {
            auto h = extract_residual(text);
            if (!h) return h.error();
            for (uint32_t d = 0; d < hidden_size_; ++d) centroids[t + 1][d] += h.value()[d];
            ++counts[t + 1];
        }
    }

    std::vector<float> global_mean(hidden_size_, 0.0f);
    for (uint32_t c = 0; c < num_classes; ++c) {
        if (counts[c] > 0) {
            float inv = 1.0f / static_cast<float>(counts[c]);
            for (uint32_t d = 0; d < hidden_size_; ++d) {
                centroids[c][d] *= inv;
                global_mean[d] += centroids[c][d];
            }
        }
    }
    for (uint32_t d = 0; d < hidden_size_; ++d) global_mean[d] /= static_cast<float>(num_classes);

    weights_host_.assign(static_cast<size_t>(num_classes) * hidden_size_, 0.0f);
    bias_host_.assign(num_classes, 0.0f);
    const float temp_gain = 6.0f / (1.0f + cfg_.ridge_lambda);

    for (uint32_t c = 0; c < num_classes; ++c) {
        std::vector<float> dir(hidden_size_);
        for (uint32_t d = 0; d < hidden_size_; ++d) {
            dir[d] = centroids[c][d] - global_mean[d];
        }
        l2_normalize(dir);
        for (uint32_t d = 0; d < hidden_size_; ++d) {
            weights_host_[c * hidden_size_ + d] = dir[d] * temp_gain;
        }
        bias_host_[c] = (c == 0) ? 0.1f : 0.0f;
    }

    return upload_probe_buffers();
}

Result<void> ResidualToolRouter::save_probe_safetensors(const std::string& path) const {
    if (!ready_) return err("Probe not calibrated");
    uint32_t num_classes = static_cast<uint32_t>(tools_.size() + 1);
    std::vector<uint8_t> wb(weights_host_.size() * sizeof(float));
    std::vector<uint8_t> bb(bias_host_.size() * sizeof(float));
    std::memcpy(wb.data(), weights_host_.data(), wb.size());
    std::memcpy(bb.data(), bias_host_.data(), bb.size());
    std::vector<std::pair<TensorMeta, std::vector<uint8_t>>> entries = {
        {TensorMeta{"probe.weight", DType::FP32, {num_classes, hidden_size_}, 0, wb.size(), 0}, std::move(wb)},
        {TensorMeta{"probe.bias", DType::FP32, {num_classes}, 0, bb.size(), 0}, std::move(bb)}
    };
    return SafeTensorsArchive::write_file(path, entries);
}

Result<void> ResidualToolRouter::load_probe_safetensors(const std::string& path) {
    auto arch = SafeTensorsArchive::open_file(path, device_);
    if (!arch) return arch.error();
    const auto* wm = arch.value()->find_meta("probe.weight");
    const auto* bm = arch.value()->find_meta("probe.bias");
    if (!wm || !bm || wm->dtype != DType::FP32 || bm->dtype != DType::FP32) {
        return err("Invalid probe safetensors file");
    }
    const auto* wp = reinterpret_cast<const float*>(arch.value()->tensor_bytes("probe.weight"));
    const auto* bp = reinterpret_cast<const float*>(arch.value()->tensor_bytes("probe.bias"));
    std::vector<float> wv(wp, wp + wm->byte_length / sizeof(float));
    std::vector<float> bv(bp, bp + bm->byte_length / sizeof(float));
    return set_probe_weights(wv, bv);
}

ToolRouteDecision ResidualToolRouter::evaluate_scores(const std::vector<float>& scores) const {
    ToolRouteDecision dec;
    if (!ready_ || scores.size() != tools_.size() + 1) return dec;

    auto probs = softmax_scores(scores);
    uint32_t best_cls = 0;
    float best_prob = probs[0];
    for (uint32_t c = 1; c < probs.size(); ++c) {
        if (probs[c] > best_prob) {
            best_prob = probs[c];
            best_cls = c;
        }
    }
    if (best_cls == 0) return dec;

    float margin = best_prob - probs[0];
    if (margin < cfg_.min_margin) return dec;

    const auto& tool = tools_[best_cls - 1];
    dec.tool_index = static_cast<int32_t>(best_cls - 1);
    dec.tool_name = tool.name;
    dec.confidence = best_prob;
    dec.margin_over_none = margin;

    if (tool.is_parameterless && best_prob >= cfg_.early_exit_threshold) {
        dec.action = ToolRouteAction::DirectEarlyExitDispatch;
        dec.arguments_json = tool.default_args_json;
        dec.skip_prefix_tokens = tool.fast_prefix_tokens;
    } else if (best_prob >= cfg_.fast_path_threshold) {
        dec.action = ToolRouteAction::SkipBoilerplateFastPath;
        dec.skip_prefix_tokens = tool.fast_prefix_tokens;
    }
    return dec;
}

ToolRouteDecision ResidualToolRouter::evaluate_residual(const float* residual, uint32_t dim) const {
    if (!ready_ || !residual || dim != hidden_size_ || tools_.empty()) return {};
    const uint32_t num_classes = static_cast<uint32_t>(tools_.size() + 1);
    float inv_norm = 1.0f;
    if (cfg_.normalize_residual) {
        double norm2 = 0.0;
        for (uint32_t d = 0; d < dim; ++d) norm2 += static_cast<double>(residual[d]) * residual[d];
        inv_norm = norm2 > 1e-12 ? static_cast<float>(1.0 / std::sqrt(norm2)) : 0.0f;
    }
    std::vector<float> scores(num_classes, 0.0f);
    for (uint32_t c = 0; c < num_classes; ++c) {
        const float* w = weights_host_.data() + static_cast<size_t>(c) * dim;
        double acc = 0.0;
        for (uint32_t d = 0; d < dim; ++d) acc += static_cast<double>(w[d]) * residual[d];
        scores[c] = bias_host_[c] + static_cast<float>(acc * inv_norm);
    }
    return evaluate_scores(scores);
}

ResidualTapHook ResidualToolRouter::make_tap_hook(uint32_t token_offset) const {
    ResidualTapHook hook;
    hook.tap_layer = cfg_.tap_layer;
    hook.token_offset = token_offset;
    hook.probe_weights = &weights_buf_;
    hook.probe_bias = &bias_buf_;
    hook.num_classes = static_cast<uint32_t>(tools_.size() + 1);
    hook.normalize_h = cfg_.normalize_residual;
    hook.should_early_exit = [this](const float* scores, uint32_t n) {
        std::vector<float> sv(scores, scores + n);
        auto dec = this->evaluate_scores(sv);
        return dec.action == ToolRouteAction::DirectEarlyExitDispatch;
    };
    return hook;
}

}  // namespace sillycon
