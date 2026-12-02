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

#include "sillycon/server/chat_backend.h"
#include "sillycon/model/decoder.h"
#include "sillycon/model/gguf_file.h"
#include "sillycon/model/inkling2.h"
#include "sillycon/runtime/speculative.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <random>
#include <type_traits>
#include <vector>

namespace sillycon {

namespace {

Tokenizer build_gguf_tokenizer(const GgufFile& f, uint32_t vocab_fallback, std::vector<uint32_t>& stop_ids, bool& add_bos) {
    uint32_t bos = 1;
    uint32_t eos = 2;
    uint32_t unk = 0;
    if (auto v = f.num("tokenizer.ggml.bos_token_id")) bos = static_cast<uint32_t>(v.value());
    if (auto v = f.num("tokenizer.ggml.eos_token_id")) eos = static_cast<uint32_t>(v.value());
    if (auto v = f.num("tokenizer.ggml.unknown_token_id")) unk = static_cast<uint32_t>(v.value());
    if (auto v = f.num("tokenizer.ggml.add_bos_token")) add_bos = (v.value() != 0.0);
    else add_bos = true;

    stop_ids.clear();
    stop_ids.push_back(eos);
    if (auto v = f.num("tokenizer.ggml.eot_token_id")) {
        uint32_t eot = static_cast<uint32_t>(v.value());
        if (eot != eos) stop_ids.push_back(eot);
    }

    auto tokens_res = f.str_arr("tokenizer.ggml.tokens");
    if (!tokens_res || tokens_res.value().empty()) {
        return Tokenizer::create_byte_fallback(vocab_fallback);
    }

    std::vector<std::string> merges;
    if (auto m = f.str_arr("tokenizer.ggml.merges")) merges = std::move(m.value());

    std::vector<int32_t> token_types;
    if (auto tt = f.arr("tokenizer.ggml.token_type")) {
        token_types.reserve(tt.value().size());
        for (double d : tt.value()) token_types.push_back(static_cast<int32_t>(d));
    }

    return Tokenizer::from_vocab_and_merges(
        std::move(tokens_res.value()), merges, token_types, bos, eos, unk);
}

size_t common_prefix_len(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

uint32_t sample_from_raw_logits(
    const float* raw,
    uint32_t n_vocab,
    float softcap,
    const SamplingParams& params,
    std::mt19937_64& rng) {
    if (!raw || n_vocab == 0) return 0;
    const uint32_t k = (params.top_k > 0 && params.top_k < n_vocab)
        ? params.top_k
        : std::min<uint32_t>(n_vocab, 64u);

    struct Cand {
        float val;
        uint32_t id;
    };
    auto min_cmp = [](const Cand& a, const Cand& b) { return a.val > b.val; };
    thread_local std::vector<Cand> heap;
    heap.clear();
    heap.reserve(k);
    for (uint32_t i = 0; i < k; ++i) heap.push_back({raw[i], i});
    std::make_heap(heap.begin(), heap.end(), min_cmp);

    float threshold = heap.front().val;
    for (uint32_t i = k; i < n_vocab; ++i) {
        const float v = raw[i];
        if (v > threshold) [[unlikely]] {
            std::pop_heap(heap.begin(), heap.end(), min_cmp);
            heap.back() = {v, i};
            std::push_heap(heap.begin(), heap.end(), min_cmp);
            threshold = heap.front().val;
        }
    }
    std::sort(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) { return a.val > b.val; });

    if (softcap > 0.0f) {
        for (auto& c : heap) c.val = softcap * std::tanh(c.val / softcap);
    }

    const float max_v = heap[0].val;
    const float inv_t = 1.0f / params.temperature;
    thread_local std::vector<float> weights;
    weights.resize(k);
    double total = 0.0;
    for (uint32_t i = 0; i < k; ++i) {
        const float e = std::exp((heap[i].val - max_v) * inv_t);
        weights[i] = e;
        total += e;
    }
    if (total <= 0.0) return heap[0].id;

    const float inv_total = static_cast<float>(1.0 / total);
    float cum = 0.0f;
    uint32_t keep = 0;
    for (uint32_t i = 0; i < k; ++i) {
        weights[i] *= inv_total;
        cum += weights[i];
        keep = i + 1;
        if (cum >= params.top_p) break;
    }
    double norm = 0.0;
    for (uint32_t i = 0; i < keep; ++i) norm += weights[i];
    std::uniform_real_distribution<double> dist(0.0, norm);
    const double r = dist(rng);
    double acc = 0.0;
    for (uint32_t i = 0; i < keep; ++i) {
        acc += weights[i];
        if (r <= acc) return heap[i].id;
    }
    return heap[keep - 1].id;
}

template <class Runner>
Result<GenerationResult> run_generation(
    Runner& runner,
    const Tokenizer& tokenizer,
    const std::vector<uint32_t>& stop_ids,
    bool add_bos,
    uint32_t max_ctx,
    uint64_t req_id,
    const std::string& prompt,
    const SamplingParams& params,
    std::vector<uint32_t>& cached_tokens,
    Inkling2StateSnapshot* prefill_snap,
    const std::function<void(const std::string& piece)>& on_stream) {
    auto prompt_tokens = tokenizer.encode(prompt, add_bos);
    if (prompt_tokens.empty()) prompt_tokens.push_back(tokenizer.bos_id());
    if (prompt_tokens.size() >= max_ctx) {
        return err("Prompt length (" + std::to_string(prompt_tokens.size()) +
                   " tokens) exceeds server context window (--ctx " + std::to_string(max_ctx) + ")");
    }

    auto is_stop = [&](uint32_t tok) {
        for (uint32_t s : stop_ids) {
            if (tok == s) return true;
        }
        for (uint32_t s : params.stop_token_ids) {
            if (tok == s) return true;
        }
        return false;
    };

    size_t reuse = 0;
    if constexpr (std::is_same_v<Runner, Inkling2Runner>) {
        const size_t live_common = common_prefix_len(cached_tokens, prompt_tokens);
        if (!cached_tokens.empty() && live_common == cached_tokens.size() && live_common < prompt_tokens.size()) {
            reuse = live_common;
        } else if (prefill_snap && !prefill_snap->tokens.empty()) {
            const size_t snap_common = common_prefix_len(prefill_snap->tokens, prompt_tokens);
            if (snap_common == prefill_snap->tokens.size() && snap_common < prompt_tokens.size() &&
                runner.restore_ephemeral_state(*prefill_snap)) {
                reuse = snap_common;
            }
        }
        if (reuse == 0) {
            runner.reset();
            cached_tokens.clear();
            if (prefill_snap) {
                prefill_snap->tokens.clear();
                prefill_snap->ephemeral_kv.clear();
            }
        }
    } else {
        const size_t live_common = common_prefix_len(cached_tokens, prompt_tokens);
        reuse = std::min(live_common, prompt_tokens.size() - 1);
        if (reuse == 0) {
            runner.reset();
            cached_tokens.clear();
        }
    }

    GenerationResult result;
    result.request_id = req_id;
    result.telemetry.prompt_tokens = prompt_tokens.size();
    if (reuse > 0) result.telemetry.prefix_cache_hits = 1;

    const bool sample_logits = params.temperature > 1e-5f;
    const bool zero_copy_sample = sample_logits && std::is_same_v<Runner, Inkling2Runner>;
    std::vector<float> logits;
    std::vector<float>* lp = (sample_logits && !zero_copy_sample) ? &logits : nullptr;
    std::mt19937_64 rng(params.seed);

    auto pick_token = [&](uint32_t argmax_tok) -> uint32_t {
        if (!sample_logits) return argmax_tok;
        if constexpr (std::is_same_v<Runner, Inkling2Runner>) {
            return sample_from_raw_logits(
                runner.raw_logits(), runner.config().n_vocab, runner.config().logit_softcap, params, rng);
        } else {
            return SpeculativeDecoder::sample_from_logits(logits, params, rng);
        }
    };

    std::vector<uint32_t> delta_tokens(prompt_tokens.begin() + static_cast<std::ptrdiff_t>(reuse), prompt_tokens.end());

    auto t_pre0 = std::chrono::steady_clock::now();
    auto pre_res = runner.prefill(delta_tokens, static_cast<uint32_t>(reuse), lp);
    if (!pre_res) {
        runner.reset();
        cached_tokens.clear();
        return pre_res.error();
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    result.telemetry.prefill_ms =
        std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    result.telemetry.gpu_ms += runner.last_timing().gpu_ms;

    cached_tokens = prompt_tokens;
    if constexpr (std::is_same_v<Runner, Inkling2Runner>) {
        if (prefill_snap) {
            *prefill_snap = runner.snapshot_ephemeral_state(prompt_tokens);
        }
    }

    uint32_t next_tok = pick_token(pre_res.value());

    uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());
    uint32_t max_gen = std::min<uint32_t>(
        params.max_tokens,
        max_ctx > pos ? (max_ctx - pos) : 0u);

    auto t_dec0 = std::chrono::steady_clock::now();
    for (uint32_t step = 0; step < max_gen; ++step) {
        if (is_stop(next_tok)) {
            result.finish_reason = "stop";
            break;
        }
        result.token_ids.push_back(next_tok);
        std::string piece = tokenizer.decode_token(next_tok);
        result.text += piece;
        if (on_stream) on_stream(piece);
        ++result.telemetry.generated_tokens;

        if (step + 1 >= max_gen) {
            result.finish_reason = "length";
            break;
        }

        auto step_res = runner.step(next_tok, pos++, lp);
        if (!step_res) {
            runner.reset();
            cached_tokens.clear();
            return step_res.error();
        }
        cached_tokens.push_back(next_tok);
        result.telemetry.gpu_ms += runner.last_timing().gpu_ms;
        next_tok = pick_token(step_res.value());
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    result.telemetry.decode_ms =
        std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    std::fprintf(stderr,
                 "[sillycon] req=%llu prompt=%zu (cached=%zu, prefill=%.0fms) gen=%llu (%.1f tok/s)\n",
                 static_cast<unsigned long long>(req_id),
                 prompt_tokens.size(),
                 reuse,
                 result.telemetry.prefill_ms,
                 static_cast<unsigned long long>(result.telemetry.generated_tokens),
                 result.telemetry.decode_tps());
    return result;
}

}  // namespace

struct DirectGgufBackend::Impl {
    std::unique_ptr<Inkling2Runner> inkling2;
    std::unique_ptr<DecoderRunner> decoder;
    std::vector<uint32_t> stop_ids;
    std::vector<uint32_t> cached_tokens;
    Inkling2StateSnapshot prefill_snap;
    bool add_bos = true;
    uint64_t next_req_id = 1;
    TelemetrySnapshot cumulative;
    mutable std::mutex mu;
};

DirectGgufBackend::~DirectGgufBackend() = default;

Result<DirectGgufInfo> DirectGgufBackend::inspect(const std::string& gguf_path) {
    auto f = GgufFile::open(gguf_path);
    if (!f) return f.error();
    auto arch_res = f.value()->str("general.architecture");
    if (!arch_res) return arch_res.error();

    DirectGgufInfo info;
    info.arch = arch_res.value();
    if (auto ctx = f.value()->num(info.arch + ".context_length"); ctx && ctx.value() > 0) {
        info.context_length = static_cast<uint32_t>(std::min<double>(ctx.value(), 1048576.0));
    }

    if (info.arch == "inkling2_loop") {
        auto cfg = Inkling2Config::from_gguf(*f.value());
        if (!cfg) return cfg.error();
        info.n_layer = cfg.value().n_layer;
        info.n_embd = cfg.value().n_embd;
        info.n_ff = cfg.value().n_ff_exp;
        info.n_head = cfg.value().n_head;
        info.n_head_kv = cfg.value().n_head_kv;
        info.head_dim = cfg.value().head_dim;
        info.n_expert = cfg.value().n_expert;
        info.n_expert_used = cfg.value().n_expert_used;
        return info;
    }

    if (DecoderConfig::supports(info.arch)) {
        auto cfg = DecoderConfig::from_gguf(*f.value());
        if (!cfg) return cfg.error();
        info.n_layer = cfg.value().n_layer;
        info.n_embd = cfg.value().n_embd;
        info.n_ff = cfg.value().n_ff;
        info.n_head = cfg.value().n_head;
        info.n_head_kv = cfg.value().n_head_kv;
        info.head_dim = cfg.value().head_dim;
        info.n_expert = cfg.value().n_expert;
        info.n_expert_used = cfg.value().n_expert_used;
        return info;
    }

    return err("Unsupported direct GGUF architecture: " + info.arch);
}

Result<std::unique_ptr<DirectGgufBackend>> DirectGgufBackend::create(
    const std::string& gguf_path,
    const Inkling2Options& opts) {
    auto f = GgufFile::open(gguf_path);
    if (!f) return f.error();
    auto arch_res = f.value()->str("general.architecture");
    if (!arch_res) return arch_res.error();
    const std::string arch = arch_res.value();

    auto backend = std::unique_ptr<DirectGgufBackend>(new DirectGgufBackend());
    backend->impl_ = std::make_unique<Impl>();
    backend->arch_ = arch;
    backend->max_ctx_ = opts.max_ctx;

    uint32_t vocab_fallback = 32000;
    if (arch == "inkling2_loop") {
        auto cfg = Inkling2Config::from_gguf(*f.value());
        if (!cfg) return cfg.error();
        vocab_fallback = cfg.value().n_vocab;
    } else if (DecoderConfig::supports(arch)) {
        auto cfg = DecoderConfig::from_gguf(*f.value());
        if (!cfg) return cfg.error();
        vocab_fallback = cfg.value().n_vocab;
    } else {
        return err("Unsupported direct GGUF architecture: " + arch);
    }

    backend->tokenizer_ = build_gguf_tokenizer(
        *f.value(), vocab_fallback, backend->impl_->stop_ids, backend->impl_->add_bos);
    f.value().reset();

    if (auto dev = MetalDevice::create()) {
        backend->device_info_ = dev.value()->info();
    }

    if (arch == "inkling2_loop") {
        auto r = Inkling2Runner::create(gguf_path, opts);
        if (!r) return r.error();
        backend->impl_->inkling2 = std::move(r.value());
    } else {
        auto r = DecoderRunner::create(gguf_path, opts);
        if (!r) return r.error();
        backend->impl_->decoder = std::move(r.value());
    }

    return backend;
}

Result<GenerationResult> DirectGgufBackend::generate(
    const std::string& prompt,
    const SamplingParams& params,
    std::function<void(const std::string& piece)> on_stream) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    uint64_t req_id = impl_->next_req_id++;

    Result<GenerationResult> res = impl_->inkling2
        ? run_generation(*impl_->inkling2, tokenizer_, impl_->stop_ids, impl_->add_bos, max_ctx_, req_id, prompt, params,
                         impl_->cached_tokens, &impl_->prefill_snap, on_stream)
        : run_generation(*impl_->decoder, tokenizer_, impl_->stop_ids, impl_->add_bos, max_ctx_, req_id, prompt, params,
                         impl_->cached_tokens, nullptr, on_stream);

    if (res) {
        const auto& t = res.value().telemetry;
        impl_->cumulative.prompt_tokens += t.prompt_tokens;
        impl_->cumulative.generated_tokens += t.generated_tokens;
        impl_->cumulative.prefix_cache_hits += t.prefix_cache_hits;
        impl_->cumulative.prefill_ms += t.prefill_ms;
        impl_->cumulative.decode_ms += t.decode_ms;
        impl_->cumulative.gpu_ms += t.gpu_ms;
    }
    return res;
}

TelemetrySnapshot DirectGgufBackend::telemetry() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->cumulative;
}

}  // namespace sillycon
