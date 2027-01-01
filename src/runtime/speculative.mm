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

#include "sillycon/runtime/speculative.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace sillycon {

namespace {

void softmax_temperature_into(const std::vector<float>& logits,
                              float temperature,
                              std::vector<float>& probs) {
    probs.resize(logits.size());
    if (logits.empty()) [[unlikely]] return;
    float inv_t = temperature > 1e-6f ? (1.0f / temperature) : 1.0f;
    float max_v = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        float e = std::exp((logits[i] - max_v) * inv_t);
        probs[i] = e;
        sum += e;
    }
    if (sum > 0.0) [[likely]] {
        float inv = static_cast<float>(1.0 / sum);
        for (float& p : probs) p *= inv;
    }
}

}  // namespace

uint64_t SpeculativeDecoder::hash_ngram(const uint32_t* ptr, uint32_t n) noexcept {
    uint64_t h = 14695981039346656037ULL ^ (static_cast<uint64_t>(n) << 56);
    for (uint32_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(ptr[i]) + 0x9e3779b97f4a7c15ULL;
        h *= 1099511628211ULL;
    }
    return h;
}

SpeculativeDecoder::SpeculativeDecoder(SpeculativeConfig cfg,
                                       std::shared_ptr<TransformerRunner> draft_model,
                                       std::shared_ptr<PagedKVCache> draft_kv)
    : cfg_(cfg),
      active_draft_len_(cfg.adaptive_draft_len && !draft_model
                            ? std::min<uint32_t>(cfg.max_draft_tokens, 5u)
                            : cfg.max_draft_tokens),
      draft_model_(std::move(draft_model)),
      draft_kv_(std::move(draft_kv)) {
    verify_buf_.token_ids.reserve(16);
    verify_buf_.token_seq_local_id.reserve(16);
    verify_buf_.token_positions.reserve(16);
    verify_buf_.seq_ids.reserve(1);
    verify_buf_.seq_kv_lens.reserve(1);
    verify_buf_.logit_token_indices.reserve(16);
}

void SpeculativeDecoder::index_history_incremental(uint64_t seq_id,
                                                   const std::vector<uint32_t>& history) {
    if (seq_id != ngram_seq_id_ || history.size() < ngram_indexed_len_) [[unlikely]] {
        ngram_seq_id_ = seq_id;
        ngram_indexed_len_ = 0;
        if (++ngram_gen_ == 0u) [[unlikely]] {
            for (auto& e : ngram_table_) { e.deep_gen = 0; e.latest_gen = 0; }
            ngram_gen_ = 1;
        }
    }
    uint32_t min_n = cfg_.ngram_min;
    uint32_t max_n = std::min<uint32_t>(cfg_.ngram_max, 4u);
    size_t len = history.size();
    if (len <= min_n) return;

    size_t tail_guard = std::max<size_t>(cfg_.max_draft_tokens, 1u);
    size_t deep_start = (ngram_indexed_len_ > tail_guard) ? (ngram_indexed_len_ - tail_guard) : min_n;
    size_t start_end = std::max<size_t>(deep_start, min_n);
    for (size_t end = start_end; end < len; ++end) {
        bool is_deep = (end + tail_guard <= len);
        for (uint32_t n = min_n; n <= max_n; ++n) {
            if (end < n) continue;
            size_t pos = end - n;
            uint64_t h = hash_ngram(history.data() + pos, n);
            uint32_t slot = static_cast<uint32_t>((h ^ (h >> 16) ^ (h >> 32)) & kNgramTableMask);
            NgramEntry& ent = ngram_table_[slot];
            if (ent.hash != h || ent.latest_gen != ngram_gen_) {
                ent.hash = h;
                ent.latest_pos = static_cast<uint32_t>(pos);
                ent.latest_gen = ngram_gen_;
                if (is_deep) {
                    ent.deep_pos = static_cast<uint32_t>(pos);
                    ent.deep_gen = ngram_gen_;
                } else {
                    ent.deep_gen = 0;
                }
            } else {
                ent.latest_pos = static_cast<uint32_t>(pos);
                if (is_deep) {
                    ent.deep_pos = static_cast<uint32_t>(pos);
                    ent.deep_gen = ngram_gen_;
                }
            }
        }
    }
    ngram_indexed_len_ = len;
}

uint32_t SpeculativeDecoder::propose_ngram_fast(const std::vector<uint32_t>& history,
                                                uint32_t* out_draft,
                                                uint32_t max_len) const {
    if (!cfg_.allow_ngram_lookup || history.size() < cfg_.ngram_min + 1 || max_len == 0) [[unlikely]] {
        return 0;
    }
    uint32_t max_n = std::min<uint32_t>(std::min<uint32_t>(cfg_.ngram_max, 4u),
                                        static_cast<uint32_t>(history.size() - 1));
    uint32_t best_start = 0;
    uint32_t best_avail = 0;
    const uint32_t* hdata = history.data();
    size_t hlen = history.size();

    auto try_pos = [&](uint32_t cand, uint32_t n, size_t tail_start) -> bool {
        if (cand + n > tail_start) return false;
        for (uint32_t j = 0; j < n; ++j) {
            if (hdata[cand + j] != hdata[tail_start + j]) [[unlikely]] return false;
        }
        uint32_t start = cand + n;
        uint32_t avail = static_cast<uint32_t>(hlen - start);
        if (avail >= max_len) [[likely]] {
            for (uint32_t k = 0; k < max_len; ++k) out_draft[k] = hdata[start + k];
            return true;
        }
        if (avail > best_avail) {
            best_avail = avail;
            best_start = start;
        }
        return false;
    };

    for (uint32_t n = max_n; n >= cfg_.ngram_min; --n) {
        size_t tail_start = hlen - n;
        uint64_t h = hash_ngram(hdata + tail_start, n);
        uint32_t slot = static_cast<uint32_t>((h ^ (h >> 16) ^ (h >> 32)) & kNgramTableMask);
        const NgramEntry& ent = ngram_table_[slot];
        if (ent.hash == h) [[likely]] {
            if (ent.deep_gen == ngram_gen_ && try_pos(ent.deep_pos, n, tail_start)) [[likely]] {
                return max_len;
            }
            if (ent.latest_gen == ngram_gen_ && try_pos(ent.latest_pos, n, tail_start)) {
                return max_len;
            }
        }
    }
    if (best_avail > 0) {
        uint32_t take = std::min(best_avail, max_len);
        for (uint32_t k = 0; k < take; ++k) out_draft[k] = hdata[best_start + k];
        return take;
    }
    return 0;
}

std::vector<uint32_t> SpeculativeDecoder::propose_ngram(const std::vector<uint32_t>& history) const {
    uint32_t target_len = cfg_.adaptive_draft_len ? active_draft_len_ : cfg_.max_draft_tokens;
    if (!cfg_.allow_ngram_lookup || history.size() < cfg_.ngram_min + 1 || target_len == 0) {
        return {};
    }
    uint32_t max_n = std::min<uint32_t>(cfg_.ngram_max, static_cast<uint32_t>(history.size() - 1));
    std::vector<uint32_t> best_short;
    for (uint32_t n = max_n; n >= cfg_.ngram_min; --n) {
        size_t tail_start = history.size() - n;
        for (size_t pos = tail_start; pos > 0; --pos) {
            size_t cand = pos - 1;
            if (cand + n > tail_start) continue;
            bool match = true;
            for (uint32_t j = 0; j < n; ++j) {
                if (history[cand + j] != history[tail_start + j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                size_t start = cand + n;
                size_t avail = history.size() - start;
                if (avail >= target_len) {
                    return std::vector<uint32_t>(
                        history.begin() + static_cast<std::ptrdiff_t>(start),
                        history.begin() + static_cast<std::ptrdiff_t>(start + target_len));
                }
                if (avail > best_short.size()) {
                    best_short.assign(
                        history.begin() + static_cast<std::ptrdiff_t>(start),
                        history.begin() + static_cast<std::ptrdiff_t>(history.size()));
                }
            }
        }
    }
    return best_short;
}

uint32_t SpeculativeDecoder::sample_from_logits(const std::vector<float>& logits,
                                                const SamplingParams& params,
                                                std::mt19937_64& rng,
                                                float* out_prob) {
    if (logits.empty()) [[unlikely]] return 0;
    if (params.temperature <= 1e-5f) [[likely]] {
        auto it = std::max_element(logits.begin(), logits.end());
        uint32_t tok = static_cast<uint32_t>(std::distance(logits.begin(), it));
        if (out_prob) *out_prob = 1.0f;
        return tok;
    }

    struct Cand {
        float val;
        uint32_t id;
    };
    auto min_cmp = [](const Cand& a, const Cand& b) noexcept { return a.val > b.val; };
    auto sift_down = [](Cand* h, uint32_t sz, uint32_t i) noexcept {
        while (true) {
            uint32_t l = (i << 1) + 1u;
            if (l >= sz) break;
            uint32_t r = l + 1u;
            uint32_t sm = (r < sz && h[r].val < h[l].val) ? r : l;
            if (h[i].val <= h[sm].val) break;
            std::swap(h[i], h[sm]);
            i = sm;
        }
    };

    const float* lp = logits.data();
    const uint32_t n = static_cast<uint32_t>(logits.size());
    const float inv_t = 1.0f / params.temperature;

    // O(V + k log k) top-k min-heap path (works for both out_prob == nullptr and out_prob != nullptr).
    if (params.top_k > 0 && params.top_k < n) {
        const uint32_t k = params.top_k;
        thread_local std::vector<Cand> heap;
        heap.clear();
        heap.reserve(k);
        for (uint32_t i = 0; i < k; ++i) heap.push_back({lp[i], i});
        std::make_heap(heap.begin(), heap.end(), min_cmp);
        float threshold = heap.front().val;
        for (uint32_t i = k; i < n; ++i) {
            if (lp[i] > threshold) [[unlikely]] {
                heap[0] = {lp[i], i};
                sift_down(heap.data(), k, 0u);
                threshold = heap.front().val;
            }
        }
        std::sort_heap(heap.begin(), heap.end(), min_cmp);

        const float max_v = heap[0].val;
        thread_local std::vector<float> weights;
        weights.resize(k);
        double total = 0.0;
        for (uint32_t i = 0; i < k; ++i) {
            float e = std::exp((heap[i].val - max_v) * inv_t);
            weights[i] = e;
            total += e;
        }
        if (total <= 0.0) {
            if (out_prob) *out_prob = 1.0f;
            return heap[0].id;
        }
        double full_sum = total;
        if (out_prob) {
            full_sum = 0.0;
            for (uint32_t i = 0; i < n; ++i) full_sum += std::exp((lp[i] - max_v) * inv_t);
        }
        const double inv_total = 1.0 / total;
        double cum = 0.0;
        uint32_t keep = 0;
        for (uint32_t i = 0; i < k; ++i) {
            const double p_rel = weights[i] * inv_total;
            weights[i] = static_cast<float>(p_rel);
            cum += p_rel;
            keep = i + 1;
            if (cum >= params.top_p) break;
        }
        std::uniform_real_distribution<double> dist(0.0, cum);
        double r = dist(rng);
        double acc = 0.0;
        uint32_t chosen_idx = keep - 1;
        for (uint32_t i = 0; i < keep; ++i) {
            acc += weights[i];
            if (r <= acc) { chosen_idx = i; break; }
        }
        if (out_prob) {
            *out_prob = static_cast<float>(std::exp((heap[chosen_idx].val - max_v) * inv_t) / full_sum);
        }
        return heap[chosen_idx].id;
    }

    // top_k == 0 (pure top-p): O(V) top-256 nucleus fast-path avoids O(V log V) full-vocab sort.
    thread_local std::vector<float> probs;
    softmax_temperature_into(logits, params.temperature, probs);
    constexpr uint32_t kFastCap = 256u;
    if (n > kFastCap && params.top_p < 1.0f) {
        thread_local std::vector<Cand> top;
        top.clear();
        top.reserve(kFastCap);
        for (uint32_t i = 0; i < kFastCap; ++i) top.push_back({probs[i], i});
        std::make_heap(top.begin(), top.end(), min_cmp);
        float threshold = top.front().val;
        const float* pp = probs.data();
        for (uint32_t i = kFastCap; i < n; ++i) {
            if (pp[i] > threshold) [[unlikely]] {
                top[0] = {pp[i], i};
                sift_down(top.data(), kFastCap, 0u);
                threshold = top.front().val;
            }
        }
        double fast_sum = 0.0;
        for (const auto& c : top) fast_sum += c.val;
        if (fast_sum >= params.top_p) [[likely]] {
            std::sort_heap(top.begin(), top.end(), min_cmp);
            double cum = 0.0;
            size_t keep = 0;
            for (; keep < kFastCap; ++keep) {
                cum += top[keep].val;
                if (cum >= params.top_p && keep > 0) {
                    ++keep;
                    break;
                }
            }
            size_t n_keep = std::max<size_t>(keep, 1);
            double total = 0.0;
            for (size_t i = 0; i < n_keep; ++i) total += top[i].val;
            std::uniform_real_distribution<double> dist(0.0, total);
            double r = dist(rng);
            double acc = 0.0;
            for (size_t i = 0; i < n_keep; ++i) {
                acc += top[i].val;
                if (r <= acc) {
                    if (out_prob) *out_prob = top[i].val;
                    return top[i].id;
                }
            }
            if (out_prob) *out_prob = top[n_keep - 1].val;
            return top[n_keep - 1].id;
        }
    }

    // Exact fallback for ultra-flat distributions or top_p == 1.0.
    thread_local std::vector<uint32_t> idx;
    idx.resize(probs.size());
    std::iota(idx.begin(), idx.end(), 0u);
    auto cmp = [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; };
    std::sort(idx.begin(), idx.end(), cmp);

    float cum = 0.0f;
    size_t keep = 0;
    for (; keep < idx.size(); ++keep) {
        cum += probs[idx[keep]];
        if (cum >= params.top_p && keep > 0) {
            ++keep;
            break;
        }
    }
    size_t n_keep = std::max<size_t>(keep, 1);
    float total = 0.0f;
    for (size_t i = 0; i < n_keep; ++i) total += probs[idx[i]];

    std::uniform_real_distribution<float> dist(0.0f, total);
    float r = dist(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < n_keep; ++i) {
        uint32_t id = idx[i];
        acc += probs[id];
        if (r <= acc) {
            if (out_prob) *out_prob = probs[id];
            return id;
        }
    }
    uint32_t chosen = idx[n_keep - 1];
    if (out_prob) *out_prob = probs[chosen];
    return chosen;
}

Result<std::vector<std::pair<uint32_t, float>>> SpeculativeDecoder::propose_with_draft_model(
    uint64_t seq_id,
    const std::vector<uint32_t>& history,
    const SamplingParams& params,
    std::mt19937_64& rng,
    uint64_t epoch) {
    if (!draft_model_ || !draft_kv_) return std::vector<std::pair<uint32_t, float>>{};

    const auto* st = draft_kv_->get_sequence(seq_id);
    uint32_t synced = 0;
    if (!st) {
        auto m = draft_kv_->match_prefix_and_allocate(seq_id, history, epoch);
        if (!m) return m.error();
        synced = m.value();
    } else {
        if (st->seq_len > history.size()) {
            draft_kv_->rollback_sequence(seq_id, static_cast<uint32_t>(history.size()), 0);
        }
        synced = draft_kv_->get_sequence(seq_id)->seq_len;
        auto cap = draft_kv_->ensure_capacity(seq_id, static_cast<uint32_t>(history.size() + cfg_.max_draft_tokens), epoch);
        if (!cap) return cap.error();
    }

    thread_local std::vector<uint32_t> cur;
    cur.assign(history.begin(), history.end());
    cur.reserve(history.size() + cfg_.max_draft_tokens);
    std::vector<std::pair<uint32_t, float>> drafts;
    drafts.reserve(cfg_.max_draft_tokens);

    bool greedy = (params.temperature <= 1e-5f);
    if (synced < cur.size()) {
        VarlenBatchInput pre;
        const size_t n_pre = cur.size() - synced;
        pre.token_ids.reserve(n_pre);
        pre.token_seq_local_id.assign(n_pre, 0);
        pre.token_positions.reserve(n_pre);
        for (uint32_t p = synced; p < cur.size(); ++p) {
            pre.token_ids.push_back(cur[p]);
            pre.token_positions.push_back(p);
        }
        pre.seq_ids = {seq_id};
        pre.seq_kv_lens = {static_cast<uint32_t>(cur.size())};
        pre.logit_token_indices = {static_cast<uint32_t>(pre.token_ids.size() - 1)};
        pre.compute_argmax_only = greedy;
        auto res = draft_model_->forward(pre, *draft_kv_);
        if (!res) return res.error();
        draft_kv_->commit_tokens(seq_id, cur);

        float prob = 1.0f;
        uint32_t tok = greedy
            ? res.value().argmax_tokens[0]
            : sample_from_logits(res.value().logits_f32[0], params, rng, &prob);
        drafts.emplace_back(tok, prob);
        cur.push_back(tok);
    }

    // Reuse a single pre-sized VarlenBatchInput across all draft steps (zero per-step allocations).
    VarlenBatchInput dec;
    dec.token_ids.resize(1);
    dec.token_seq_local_id = {0};
    dec.token_positions.resize(1);
    dec.seq_ids = {seq_id};
    dec.seq_kv_lens.resize(1);
    dec.all_single_token_decode = true;
    dec.compute_argmax_only = greedy;
    dec.logit_token_indices = {0};

    while (drafts.size() < cfg_.max_draft_tokens) {
        uint32_t pos = static_cast<uint32_t>(cur.size() - 1);
        auto cap = draft_kv_->ensure_capacity(seq_id, pos + 1, epoch);
        if (!cap) break;

        dec.token_ids[0] = cur.back();
        dec.token_positions[0] = pos;
        dec.seq_kv_lens[0] = pos + 1;
        auto res = draft_model_->forward(dec, *draft_kv_);
        if (!res) return res.error();
        draft_kv_->commit_tokens(seq_id, cur);

        float prob = 1.0f;
        uint32_t tok = greedy
            ? res.value().argmax_tokens[0]
            : sample_from_logits(res.value().logits_f32[0], params, rng, &prob);
        drafts.emplace_back(tok, prob);
        cur.push_back(tok);
    }

    return drafts;
}

Result<SpeculativeStepResult> SpeculativeDecoder::step(uint64_t seq_id,
                                                       const std::vector<uint32_t>& history,
                                                       TransformerRunner& target_model,
                                                       PagedKVCache& target_kv,
                                                       const SamplingParams& params,
                                                       std::mt19937_64& rng,
                                                       uint64_t epoch) {
    if (history.empty()) [[unlikely]] return err("Empty history in SpeculativeDecoder::step");

    uint32_t draft_toks[16];
    float draft_probs[16];
    uint32_t num_drafts = 0;

    if (draft_model_ && draft_kv_) [[unlikely]] {
        auto d = propose_with_draft_model(seq_id, history, params, rng, epoch);
        if (d) {
            for (const auto& kv : d.value()) {
                if (num_drafts >= 16u) break;
                draft_toks[num_drafts] = kv.first;
                draft_probs[num_drafts] = kv.second;
                ++num_drafts;
            }
        }
    }
    if (num_drafts == 0 && cfg_.allow_ngram_lookup) [[likely]] {
        uint32_t target_len = std::min<uint32_t>(
            cfg_.adaptive_draft_len ? active_draft_len_ : cfg_.max_draft_tokens, 16u);
        index_history_incremental(seq_id, history);
        num_drafts = propose_ngram_fast(history, draft_toks, target_len);
        for (uint32_t i = 0; i < num_drafts; ++i) draft_probs[i] = 1.0f;
    }

    uint32_t base_pos = static_cast<uint32_t>(history.size() - 1);
    uint32_t verify_len = 1u + num_drafts;
    auto cap = target_kv.ensure_capacity(seq_id, base_pos + verify_len, epoch);
    if (!cap) [[unlikely]] return cap.error();

    verify_buf_.seq_ids.assign(1, seq_id);
    verify_buf_.seq_kv_lens.assign(1, base_pos + verify_len);
    verify_buf_.all_single_token_decode = (verify_len == 1);
    bool greedy = (params.temperature <= 1e-5f);
    verify_buf_.compute_argmax_only = greedy;

    verify_buf_.token_ids.clear();
    verify_buf_.token_seq_local_id.clear();
    verify_buf_.token_positions.clear();
    verify_buf_.logit_token_indices.clear();

    verify_buf_.token_ids.push_back(history.back());
    verify_buf_.token_seq_local_id.push_back(0);
    verify_buf_.token_positions.push_back(base_pos);
    verify_buf_.logit_token_indices.push_back(0);

    for (uint32_t i = 0; i < num_drafts; ++i) {
        verify_buf_.token_ids.push_back(draft_toks[i]);
        verify_buf_.token_seq_local_id.push_back(0);
        verify_buf_.token_positions.push_back(base_pos + 1u + i);
        verify_buf_.logit_token_indices.push_back(1u + i);
    }

    auto fwd = target_model.forward(verify_buf_, target_kv);
    if (!fwd) [[unlikely]] return fwd.error();

    SpeculativeStepResult out;
    out.drafted_count = num_drafts;
    out.fence_id = fwd.value().fence_id;
    out.gpu_ms = fwd.value().gpu_ms;
    out.accepted_tokens.reserve(verify_len);

    thread_local std::vector<float> p_scratch;
    bool all_accepted = true;
    for (uint32_t i = 0; i < num_drafts; ++i) {
        uint32_t draft_tok = draft_toks[i];
        if (greedy) [[likely]] {
            uint32_t target_tok = fwd.value().argmax_tokens[i];
            if (target_tok == draft_tok) [[likely]] {
                out.accepted_tokens.push_back(draft_tok);
                ++out.accepted_from_draft;
            } else {
                out.accepted_tokens.push_back(target_tok);
                all_accepted = false;
                break;
            }
        } else {
            softmax_temperature_into(fwd.value().logits_f32[i], params.temperature, p_scratch);
            float q_prob = std::max(draft_probs[i], 1e-6f);
            float p_prob = draft_tok < p_scratch.size() ? p_scratch[draft_tok] : 0.0f;
            float accept_prob = std::min(1.0f, p_prob / q_prob);
            std::uniform_real_distribution<float> u(0.0f, 1.0f);
            if (u(rng) < accept_prob) {
                out.accepted_tokens.push_back(draft_tok);
                ++out.accepted_from_draft;
            } else {
                uint32_t resampled = sample_from_logits(fwd.value().logits_f32[i], params, rng);
                out.accepted_tokens.push_back(resampled);
                all_accepted = false;
                break;
            }
        }
    }

    if (all_accepted) [[likely]] {
        uint32_t bonus = greedy
            ? fwd.value().argmax_tokens[num_drafts]
            : sample_from_logits(fwd.value().logits_f32[num_drafts], params, rng);
        out.accepted_tokens.push_back(bonus);
    }

    if (cfg_.adaptive_draft_len && num_drafts > 0) [[likely]] {
        if (all_accepted && num_drafts >= active_draft_len_) [[likely]] {
            active_draft_len_ = std::min<uint32_t>(active_draft_len_ + 1u, cfg_.max_draft_tokens);
        } else if (!all_accepted) {
            active_draft_len_ = std::max<uint32_t>(
                2u, std::min<uint32_t>(cfg_.max_draft_tokens, out.accepted_from_draft + 1u));
        }
    }

    uint32_t new_kv_len = base_pos + 1u + out.accepted_from_draft;
    if (new_kv_len < base_pos + verify_len) [[unlikely]] {
        target_kv.rollback_sequence(seq_id, new_kv_len, out.fence_id);
        if (draft_kv_) {
            draft_kv_->rollback_sequence(seq_id, new_kv_len, out.fence_id);
        }
    }

    return out;
}

}  // namespace sillycon
