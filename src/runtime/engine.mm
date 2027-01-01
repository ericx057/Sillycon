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

#include "sillycon/runtime/engine.h"
#include "sillycon/model/gguf_loader.h"

#include <algorithm>
#include <chrono>
#include <random>

namespace sillycon {

Result<std::unique_ptr<InferenceEngine>> InferenceEngine::create(const EngineConfig& config) {
    if (config.model_dir.empty()) return err("EngineConfig.model_dir is required");

    auto dev_res = MetalDevice::create();
    if (!dev_res) return dev_res.error();
    auto dev = dev_res.value();

    auto comp = std::make_shared<MicroCompiler>(dev, config.kernel_cache_path);
    auto kernels = std::make_shared<KernelRunner>(dev, comp);

    auto bundle_res = load_any_model(config.model_dir, dev);
    if (!bundle_res) return bundle_res.error();
    auto weights = bundle_res.value().weights;
    Tokenizer tokenizer = std::move(bundle_res.value().tokenizer);

    auto runner_res = TransformerRunner::create(dev, kernels, weights,
                                                config.max_batch_tokens, config.max_batch_seqs);
    if (!runner_res) return runner_res.error();

    KvCacheConfig kv_cfg;
    kv_cfg.num_layers = weights->config.num_hidden_layers;
    kv_cfg.num_kv_heads = weights->config.num_key_value_heads;
    kv_cfg.head_dim = weights->config.head_dim;
    kv_cfg.page_size = config.kv_page_size;
    kv_cfg.max_pages = config.kv_max_pages;
    kv_cfg.kv_dtype = config.kv_dtype;
    kv_cfg.enable_prefix_cache = config.enable_prefix_cache;
    auto kv_res = PagedKVCache::create(dev, kv_cfg);
    if (!kv_res) return kv_res.error();

    auto engine = std::unique_ptr<InferenceEngine>(new InferenceEngine());
    engine->cfg_ = config;
    engine->device_ = dev;
    engine->compiler_ = comp;
    engine->kernels_ = kernels;
    engine->weights_ = weights;
    engine->transformer_ = std::shared_ptr<TransformerRunner>(std::move(runner_res.value()));
    engine->kv_cache_ = std::move(kv_res.value());
    engine->tokenizer_ = std::move(tokenizer);

    if (!config.draft_model_dir.empty()) {
        auto db = load_any_model(config.draft_model_dir, dev);
        if (!db) return db.error();
        auto dw_weights = db.value().weights;
        auto dr = TransformerRunner::create(dev, kernels, dw_weights, 128, 4);
        if (!dr) return dr.error();
        KvCacheConfig dkv_cfg = kv_cfg;
        dkv_cfg.num_layers = dw_weights->config.num_hidden_layers;
        dkv_cfg.num_kv_heads = dw_weights->config.num_key_value_heads;
        dkv_cfg.head_dim = dw_weights->config.head_dim;
        dkv_cfg.max_pages = std::min<uint32_t>(config.kv_max_pages, 256);
        auto dkv = PagedKVCache::create(dev, dkv_cfg);
        if (!dkv) return dkv.error();
        engine->draft_weights_ = dw_weights;
        engine->draft_transformer_ = std::shared_ptr<TransformerRunner>(std::move(dr.value()));
        engine->draft_kv_ = std::shared_ptr<PagedKVCache>(std::move(dkv.value()));
    }

    SpeculativeConfig scfg;
    scfg.max_draft_tokens = config.max_draft_tokens;
    engine->speculative_ = std::make_unique<SpeculativeDecoder>(
        scfg, engine->draft_transformer_, engine->draft_kv_);

    ResidualToolConfig rcfg = config.residual_tools;
    if (rcfg.tap_layer == 0 && weights->config.num_hidden_layers > 2) {
        rcfg.tap_layer = (weights->config.num_hidden_layers * 2u) / 3u;
    }
    engine->tool_router_ = std::make_unique<ResidualToolRouter>(dev, weights->config.hidden_size, rcfg);

    return engine;
}

void InferenceEngine::register_tool(ToolDefinition tool) {
    std::lock_guard<std::mutex> lock(mu_);
    tool_router_->register_tool(std::move(tool), &tokenizer_);
}

Result<void> InferenceEngine::calibrate_tools(const std::vector<std::string>& negative_examples) {
    std::lock_guard<std::mutex> lock(mu_);
    return tool_router_->calibrate(*transformer_, tokenizer_, negative_examples);
}

Result<void> InferenceEngine::load_tool_probe(const std::string& path) {
    std::lock_guard<std::mutex> lock(mu_);
    return tool_router_->load_probe_safetensors(path);
}

Result<void> InferenceEngine::save_tool_probe(const std::string& path) const {
    std::lock_guard<std::mutex> lock(mu_);
    return tool_router_->save_probe_safetensors(path);
}

bool InferenceEngine::is_stop_token(uint32_t token_id, const SamplingParams& params) const {
    if (token_id == weights_->config.eos_token_id) return true;
    for (uint32_t s : weights_->config.stop_token_ids) {
        if (s == token_id) return true;
    }
    for (uint32_t s : params.stop_token_ids) {
        if (s == token_id) return true;
    }
    return false;
}

Result<GenerationResult> InferenceEngine::run_single_optimized(
    const std::vector<uint32_t>& prompt_tokens,
    const SamplingParams& params,
    std::function<void(const std::string& piece)> on_stream) {
    uint64_t seq_id = next_req_id_++;
    uint64_t ep = ++epoch_;

    auto matched_res = kv_cache_->match_prefix_and_allocate(seq_id, prompt_tokens, ep);
    if (!matched_res) return matched_res.error();
    uint32_t prefill_offset = matched_res.value();
    if (prefill_offset >= prompt_tokens.size() && !prompt_tokens.empty()) {
        prefill_offset = static_cast<uint32_t>(prompt_tokens.size() - 1);
    }

    GenerationResult result;
    result.request_id = seq_id;
    result.telemetry.prompt_tokens = prompt_tokens.size();
    result.telemetry.prefix_cache_hits = kv_cache_->prefix_cache_hits();

    std::vector<uint32_t> history = prompt_tokens;
    std::mt19937_64 rng(params.seed);
    uint64_t last_fence = 0;

    struct SeqGuard {
        PagedKVCache* main_kv;
        PagedKVCache* draft_kv;
        uint64_t seq_id;
        uint64_t& fence;
        bool released = false;
        void release() {
            if (released) return;
            released = true;
            main_kv->release_sequence(seq_id, fence);
            if (draft_kv) draft_kv->release_sequence(seq_id, fence);
            main_kv->gc_collect(fence, false);
            if (draft_kv) draft_kv->gc_collect(fence, false);
        }
        ~SeqGuard() { release(); }
    } seq_guard{kv_cache_.get(), draft_kv_.get(), seq_id, last_fence};

    auto t_prefill_start = std::chrono::steady_clock::now();
    bool use_tools = params.enable_residual_tools && tool_router_->is_ready();

    while (prefill_offset < prompt_tokens.size()) {
        uint32_t take = std::min<uint32_t>(
            static_cast<uint32_t>(prompt_tokens.size() - prefill_offset),
            cfg_.max_prefill_tokens_per_step);
        bool is_last_chunk = (prefill_offset + take >= prompt_tokens.size());

        VarlenBatchInput pre;
        for (uint32_t i = 0; i < take; ++i) {
            pre.token_ids.push_back(prompt_tokens[prefill_offset + i]);
            pre.token_seq_local_id.push_back(0);
            pre.token_positions.push_back(prefill_offset + i);
        }
        pre.seq_ids = {seq_id};
        pre.seq_kv_lens = {prefill_offset + take};
        pre.logit_token_indices = {take - 1};
        pre.compute_argmax_only = (params.temperature <= 1e-5f);

        ResidualTapHook tap_hook;
        const ResidualTapHook* hook_ptr = nullptr;
        if (is_last_chunk && use_tools) {
            tap_hook = tool_router_->make_tap_hook(take - 1);
            hook_ptr = &tap_hook;
        }

        auto fwd = transformer_->forward(pre, *kv_cache_, hook_ptr);
        if (!fwd) {
            kv_cache_->release_sequence(seq_id, last_fence);
            return fwd.error();
        }
        last_fence = fwd.value().fence_id;
        prefill_offset += take;

        if (is_last_chunk) {
            auto t_prefill_end = std::chrono::steady_clock::now();
            result.telemetry.prefill_ms =
                std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

            if (use_tools && !fwd.value().probe_scores.empty()) {
                auto decision = tool_router_->evaluate_scores(fwd.value().probe_scores);
                if (decision.action == ToolRouteAction::DirectEarlyExitDispatch) {
                    ToolCallEvent ev;
                    ev.tool_name = decision.tool_name;
                    ev.arguments_json = decision.arguments_json;
                    ev.confidence = decision.confidence;
                    ev.early_exited = fwd.value().early_exited;
                    ev.skipped_tokens = static_cast<uint32_t>(decision.skip_prefix_tokens.size()) + 4u;
                    ev.skipped_layers = fwd.value().layers_skipped;
                    result.tool_calls.push_back(ev);
                    result.finish_reason = "tool_calls";
                    result.telemetry.skipped_tool_tokens += ev.skipped_tokens;
                    result.telemetry.skipped_layers += ev.skipped_layers;

                    kv_cache_->release_sequence(seq_id, last_fence);
                    kv_cache_->gc_collect(last_fence, false);
                    auto ast = kv_cache_->allocator_stats();
                    auto gst = kv_cache_->gc_stats();
                    result.telemetry.active_slots = ast.active_slots;
                    result.telemetry.peak_slots = ast.peak_slots;
                    result.telemetry.allocated_bytes = ast.resident_bytes;
                    result.telemetry.gc_reclaimed_slots = gst.reclaimed_slots;
                    result.telemetry.gc_purged_bytes = gst.purged_bytes;
                    return result;
                }
                if (decision.action == ToolRouteAction::SkipBoilerplateFastPath &&
                    !decision.skip_prefix_tokens.empty()) {
                    kv_cache_->commit_tokens(seq_id, history);
                    uint32_t start_pos = static_cast<uint32_t>(history.size());
                    auto cap = kv_cache_->ensure_capacity(
                        seq_id, start_pos + static_cast<uint32_t>(decision.skip_prefix_tokens.size()), ++epoch_);
                    if (cap) {
                        VarlenBatchInput skip_batch;
                        for (uint32_t i = 0; i < decision.skip_prefix_tokens.size(); ++i) {
                            uint32_t tid = decision.skip_prefix_tokens[i];
                            skip_batch.token_ids.push_back(tid);
                            skip_batch.token_seq_local_id.push_back(0);
                            skip_batch.token_positions.push_back(start_pos + i);
                            history.push_back(tid);
                            result.token_ids.push_back(tid);
                            std::string piece = tokenizer_.decode_token(tid);
                            result.text += piece;
                            if (on_stream) on_stream(piece);
                        }
                        skip_batch.seq_ids = {seq_id};
                        skip_batch.seq_kv_lens = {static_cast<uint32_t>(history.size())};
                        skip_batch.logit_token_indices = {static_cast<uint32_t>(decision.skip_prefix_tokens.size() - 1)};
                        skip_batch.compute_argmax_only = (params.temperature <= 1e-5f);
                        auto skip_fwd = transformer_->forward(skip_batch, *kv_cache_);
                        if (skip_fwd) {
                            last_fence = skip_fwd.value().fence_id;
                            kv_cache_->commit_tokens(seq_id, history);
                            result.telemetry.skipped_tool_tokens += decision.skip_prefix_tokens.size();
                            ToolCallEvent ev;
                            ev.tool_name = decision.tool_name;
                            ev.arguments_json = "{}";
                            ev.confidence = decision.confidence;
                            ev.early_exited = false;
                            ev.skipped_tokens = static_cast<uint32_t>(decision.skip_prefix_tokens.size());
                            result.tool_calls.push_back(ev);
                            break;
                        }
                    }
                }
            }

            kv_cache_->commit_tokens(seq_id, history);
            uint32_t first_tok = (params.temperature <= 1e-5f)
                ? fwd.value().argmax_tokens[0]
                : SpeculativeDecoder::sample_from_logits(fwd.value().logits_f32[0], params, rng);
            if (is_stop_token(first_tok, params)) {
                kv_cache_->release_sequence(seq_id, last_fence);
                kv_cache_->gc_collect(last_fence, false);
                return result;
            }
            history.push_back(first_tok);
            result.token_ids.push_back(first_tok);
            std::string piece = tokenizer_.decode_token(first_tok);
            result.text += piece;
            if (on_stream) on_stream(piece);
            ++result.telemetry.generated_tokens;
        }
    }

    VarlenBatchInput dec;
    dec.token_ids.resize(1);
    dec.token_seq_local_id = {0};
    dec.token_positions.resize(1);
    dec.seq_ids = {seq_id};
    dec.seq_kv_lens.resize(1);
    dec.all_single_token_decode = true;
    dec.compute_argmax_only = (params.temperature <= 1e-5f);
    dec.logit_token_indices = {0};

    auto t_decode_start = std::chrono::steady_clock::now();
    while (result.telemetry.generated_tokens < params.max_tokens) {
        if (params.enable_speculative) {
            auto sres = speculative_->step(seq_id, history, *transformer_, *kv_cache_, params, rng, ++epoch_);
            if (!sres) {
                kv_cache_->release_sequence(seq_id, last_fence);
                return sres.error();
            }
            last_fence = sres.value().fence_id;
            result.telemetry.gpu_ms += sres.value().gpu_ms;
            result.telemetry.speculative_drafted += sres.value().drafted_count;
            result.telemetry.speculative_accepted += sres.value().accepted_from_draft;

            bool stopped = false;
            for (uint32_t tok : sres.value().accepted_tokens) {
                if (result.telemetry.generated_tokens >= params.max_tokens) {
                    result.finish_reason = "length";
                    stopped = true;
                    break;
                }
                if (is_stop_token(tok, params)) {
                    result.finish_reason = "stop";
                    stopped = true;
                    break;
                }
                history.push_back(tok);
                result.token_ids.push_back(tok);
                std::string piece = tokenizer_.decode_token(tok);
                result.text += piece;
                if (on_stream) on_stream(piece);
                ++result.telemetry.generated_tokens;
            }
            kv_cache_->commit_tokens(seq_id, history);
            if (stopped) break;
        } else {
            uint32_t pos = static_cast<uint32_t>(history.size() - 1);
            auto cap = kv_cache_->ensure_capacity(seq_id, pos + 1, ++epoch_);
            if (!cap) {
                kv_cache_->release_sequence(seq_id, last_fence);
                return cap.error();
            }
            dec.token_ids[0] = history.back();
            dec.token_positions[0] = pos;
            dec.seq_kv_lens[0] = pos + 1;
            auto fwd = transformer_->forward(dec, *kv_cache_);
            if (!fwd) {
                kv_cache_->release_sequence(seq_id, last_fence);
                return fwd.error();
            }
            last_fence = fwd.value().fence_id;
            result.telemetry.gpu_ms += fwd.value().gpu_ms;
            uint32_t next_tok = (params.temperature <= 1e-5f)
                ? fwd.value().argmax_tokens[0]
                : SpeculativeDecoder::sample_from_logits(fwd.value().logits_f32[0], params, rng);
            if (is_stop_token(next_tok, params)) {
                result.finish_reason = "stop";
                break;
            }
            history.push_back(next_tok);
            result.token_ids.push_back(next_tok);
            std::string piece = tokenizer_.decode_token(next_tok);
            result.text += piece;
            if (on_stream) on_stream(piece);
            ++result.telemetry.generated_tokens;
            kv_cache_->commit_tokens(seq_id, history);
        }
    }
    if (result.telemetry.generated_tokens >= params.max_tokens) {
        result.finish_reason = "length";
    }

    auto t_decode_end = std::chrono::steady_clock::now();
    result.telemetry.decode_ms =
        std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();

    seq_guard.release();

    auto ast = kv_cache_->allocator_stats();
    auto gst = kv_cache_->gc_stats();
    result.telemetry.active_slots = ast.active_slots;
    result.telemetry.peak_slots = ast.peak_slots;
    result.telemetry.allocated_bytes = ast.resident_bytes;
    result.telemetry.gc_reclaimed_slots = gst.reclaimed_slots;
    result.telemetry.gc_purged_bytes = gst.purged_bytes;

    cumulative_.prompt_tokens += result.telemetry.prompt_tokens;
    cumulative_.generated_tokens += result.telemetry.generated_tokens;
    cumulative_.skipped_tool_tokens += result.telemetry.skipped_tool_tokens;
    cumulative_.skipped_layers += result.telemetry.skipped_layers;
    cumulative_.speculative_drafted += result.telemetry.speculative_drafted;
    cumulative_.speculative_accepted += result.telemetry.speculative_accepted;
    cumulative_.prefill_ms += result.telemetry.prefill_ms;
    cumulative_.decode_ms += result.telemetry.decode_ms;

    return result;
}

Result<GenerationResult> InferenceEngine::generate(
    const std::string& prompt,
    const SamplingParams& params,
    std::function<void(const std::string& piece)> on_stream) {
    std::lock_guard<std::mutex> lock(mu_);
    auto tokens = tokenizer_.encode(prompt, true);
    if (tokens.empty()) tokens.push_back(tokenizer_.bos_id());
    return run_single_optimized(tokens, params, std::move(on_stream));
}

Result<std::vector<GenerationResult>> InferenceEngine::generate_batch(
    const std::vector<std::string>& prompts,
    const SamplingParams& params) {
    if (prompts.empty()) return std::vector<GenerationResult>{};
    std::lock_guard<std::mutex> lock(mu_);

    SchedulerConfig scfg;
    scfg.max_active_seqs = cfg_.max_batch_seqs;
    scfg.max_prefill_tokens_per_step = cfg_.max_prefill_tokens_per_step;
    scfg.max_batch_tokens = cfg_.max_batch_tokens;
    scfg.max_queued_requests = std::max<uint32_t>(256u, static_cast<uint32_t>(prompts.size()));
    ContinuousBatchScheduler scheduler(scfg);

    const uint64_t base_req_id = next_req_id_;
    for (size_t i = 0; i < prompts.size(); ++i) {
        GenerationRequest req;
        req.request_id = next_req_id_++;
        req.prompt_tokens = tokenizer_.encode(prompts[i], true);
        if (req.prompt_tokens.empty()) req.prompt_tokens.push_back(tokenizer_.bos_id());
        req.params = params;
        auto enq = scheduler.enqueue(std::move(req));
        if (!enq) return enq.error();
    }

    std::vector<GenerationResult> results(prompts.size());
    std::mt19937_64 rng(params.seed);
    double batch_prefill_ms = 0.0;
    double batch_decode_ms = 0.0;
    double batch_gpu_ms = 0.0;
    uint64_t last_fence = 0;

    struct BatchGuard {
        ContinuousBatchScheduler& sched;
        PagedKVCache& kv;
        uint64_t& fence;
        ~BatchGuard() {
            for (const auto& seq : sched.active_sequences()) {
                kv.release_sequence(seq.request.request_id, fence);
            }
            kv.gc_collect(fence, false);
        }
    } batch_guard{scheduler, *kv_cache_, last_fence};

    std::vector<size_t> active_indices;
    std::vector<bool> emits;
    active_indices.reserve(cfg_.max_batch_seqs);
    emits.reserve(cfg_.max_batch_seqs);

    VarlenBatchInput batch;
    batch.token_ids.reserve(cfg_.max_batch_tokens);
    batch.token_seq_local_id.reserve(cfg_.max_batch_tokens);
    batch.token_positions.reserve(cfg_.max_batch_tokens);
    batch.seq_ids.reserve(cfg_.max_batch_seqs);
    batch.seq_kv_lens.reserve(cfg_.max_batch_seqs);
    batch.logit_token_indices.reserve(cfg_.max_batch_seqs);

    while (scheduler.has_work()) {
        auto t_step0 = std::chrono::steady_clock::now();
        scheduler.admit_waiting(*kv_cache_, ++epoch_);
        scheduler.build_next_step_batch_into(batch, active_indices, emits, *kv_cache_, ++epoch_);
        if (batch.token_ids.empty()) [[unlikely]] break;

        batch.compute_argmax_only = (params.temperature <= 1e-5f);
        auto fwd = transformer_->forward(batch, *kv_cache_);
        if (!fwd) [[unlikely]] return fwd.error();
        last_fence = fwd.value().fence_id;
        batch_gpu_ms += fwd.value().gpu_ms;

        size_t logit_cursor = 0;
        auto& active = scheduler.active_sequences();
        for (size_t i = 0; i < active_indices.size(); ++i) {
            auto& seq = active[active_indices[i]];
            if (!emits[i]) continue;
            uint32_t next_tok = (params.temperature <= 1e-5f)
                ? fwd.value().argmax_tokens[logit_cursor]
                : SpeculativeDecoder::sample_from_logits(fwd.value().logits_f32[logit_cursor], seq.request.params, rng);
            ++logit_cursor;

            if (is_stop_token(next_tok, seq.request.params)) {
                seq.phase = RequestPhase::Finished;
                seq.finish_reason = "stop";
            } else {
                seq.all_tokens.push_back(next_tok);
                seq.generated_tokens.push_back(next_tok);
                kv_cache_->commit_tokens(seq.request.request_id, seq.all_tokens);
                if (seq.generated_tokens.size() >= seq.request.params.max_tokens) {
                    seq.phase = RequestPhase::Finished;
                    seq.finish_reason = "length";
                }
            }
        }

        auto finished = scheduler.collect_finished(*kv_cache_, last_fence);
        kv_cache_->gc_collect(last_fence, false);
        auto t_step1 = std::chrono::steady_clock::now();
        double step_ms = std::chrono::duration<double, std::milli>(t_step1 - t_step0).count();
        if (batch.all_single_token_decode) {
            batch_decode_ms += step_ms;
        } else {
            batch_prefill_ms += step_ms;
        }
        for (auto& done : finished) {
            const size_t out_i = static_cast<size_t>(done.request.request_id - base_req_id);
            results[out_i].request_id = done.request.request_id;
            results[out_i].token_ids = std::move(done.generated_tokens);
            results[out_i].text = tokenizer_.decode(results[out_i].token_ids);
            results[out_i].finish_reason = done.finish_reason;
            results[out_i].telemetry.prompt_tokens = done.request.prompt_tokens.size();
            results[out_i].telemetry.generated_tokens = results[out_i].token_ids.size();
            cumulative_.prompt_tokens += results[out_i].telemetry.prompt_tokens;
            cumulative_.generated_tokens += results[out_i].telemetry.generated_tokens;
        }
    }

    cumulative_.prefill_ms += batch_prefill_ms;
    cumulative_.decode_ms += batch_decode_ms;
    cumulative_.gpu_ms += batch_gpu_ms;
    for (auto& r : results) {
        r.telemetry.prefill_ms = batch_prefill_ms;
        r.telemetry.decode_ms = batch_decode_ms > 0.0 ? batch_decode_ms : batch_prefill_ms;
        r.telemetry.gpu_ms = batch_gpu_ms;
        r.telemetry.prefix_cache_hits = kv_cache_->prefix_cache_hits();
    }
    return results;
}

TelemetrySnapshot InferenceEngine::telemetry() const {
    std::lock_guard<std::mutex> lock(mu_);
    TelemetrySnapshot snap = cumulative_;
    auto ast = kv_cache_->allocator_stats();
    auto gst = kv_cache_->gc_stats();
    snap.prefix_cache_hits = kv_cache_->prefix_cache_hits();
    snap.active_slots = ast.active_slots;
    snap.peak_slots = ast.peak_slots;
    snap.allocated_bytes = ast.resident_bytes;
    snap.gc_reclaimed_slots = gst.reclaimed_slots;
    snap.gc_purged_bytes = gst.purged_bytes;
    return snap;
}

}  // namespace sillycon
