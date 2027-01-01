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

#include "sillycon/runtime/scheduler.h"

#include <algorithm>

namespace sillycon {

ContinuousBatchScheduler::ContinuousBatchScheduler(SchedulerConfig cfg)
    : cfg_(cfg), waiting_(cfg.max_queued_requests) {
    active_.reserve(cfg_.max_active_seqs);
}

Result<uint64_t> ContinuousBatchScheduler::enqueue(GenerationRequest req) {
    if (waiting_.full()) {
        return err("Request ring buffer full");
    }
    if (req.request_id == 0) req.request_id = next_seq_id_++;
    uint64_t id = req.request_id;
    waiting_.try_push(std::move(req));
    return id;
}

void ContinuousBatchScheduler::admit_waiting(PagedKVCache& kv_cache, uint64_t epoch) {
    while (!waiting_.empty() && active_.size() < cfg_.max_active_seqs) {
        GenerationRequest* front = waiting_.peek_front();
        if (!front) break;

        auto matched = kv_cache.match_prefix_and_allocate(front->request_id, front->prompt_tokens, epoch);
        if (!matched) {
            break;
        }

        ActiveSequence seq;
        seq.all_tokens = front->prompt_tokens;
        seq.request = std::move(*front);
        waiting_.pop_front();

        seq.prefill_offset = matched.value();
        if (seq.prefill_offset >= seq.all_tokens.size() && !seq.all_tokens.empty()) {
            seq.prefill_offset = static_cast<uint32_t>(seq.all_tokens.size() - 1);
        }
        seq.phase = RequestPhase::Prefilling;
        active_.push_back(std::move(seq));
    }
}

bool ContinuousBatchScheduler::has_work() const {
    return !waiting_.empty() || !active_.empty();
}

void ContinuousBatchScheduler::build_next_step_batch_into(
    VarlenBatchInput& batch,
    std::vector<size_t>& out_active_indices,
    std::vector<bool>& out_emits_token,
    PagedKVCache& kv_cache,
    uint64_t epoch) {
    out_active_indices.clear();
    out_emits_token.clear();

    batch.token_ids.clear();
    batch.token_seq_local_id.clear();
    batch.token_positions.clear();
    batch.seq_ids.clear();
    batch.seq_kv_lens.clear();
    batch.logit_token_indices.clear();
    batch.compute_argmax_only = false;
    uint32_t prefill_budget = cfg_.max_prefill_tokens_per_step;
    bool all_decode = true;

    for (size_t idx = 0; idx < active_.size(); ++idx) {
        auto& seq = active_[idx];
        if (seq.phase == RequestPhase::Finished) continue;

        if (seq.phase == RequestPhase::Prefilling) {
            if (prefill_budget == 0) continue;
            uint32_t remaining = static_cast<uint32_t>(seq.all_tokens.size()) - seq.prefill_offset;
            uint32_t take = std::min(remaining, prefill_budget);
            if (take == 0) continue;
            if (batch.token_ids.size() + take > cfg_.max_batch_tokens) break;

            uint32_t local_id = static_cast<uint32_t>(batch.seq_ids.size());
            batch.seq_ids.push_back(seq.request.request_id);
            for (uint32_t i = 0; i < take; ++i) {
                uint32_t pos = seq.prefill_offset + i;
                batch.token_ids.push_back(seq.all_tokens[pos]);
                batch.token_seq_local_id.push_back(local_id);
                batch.token_positions.push_back(pos);
            }
            seq.prefill_offset += take;
            batch.seq_kv_lens.push_back(seq.prefill_offset);
            prefill_budget -= take;

            bool finished_prefill = (seq.prefill_offset >= seq.all_tokens.size());
            out_active_indices.push_back(idx);
            out_emits_token.push_back(finished_prefill);
            if (finished_prefill) {
                batch.logit_token_indices.push_back(static_cast<uint32_t>(batch.token_ids.size() - 1));
                seq.phase = RequestPhase::Decoding;
            }
            if (take > 1) all_decode = false;
        } else if (seq.phase == RequestPhase::Decoding) {
            if (batch.token_ids.size() + 1 > cfg_.max_batch_tokens) break;
            uint32_t pos = static_cast<uint32_t>(seq.all_tokens.size() - 1);
            if (!kv_cache.ensure_capacity(seq.request.request_id, pos + 1, epoch)) continue;

            uint32_t local_id = static_cast<uint32_t>(batch.seq_ids.size());
            batch.seq_ids.push_back(seq.request.request_id);
            batch.token_ids.push_back(seq.all_tokens.back());
            batch.token_seq_local_id.push_back(local_id);
            batch.token_positions.push_back(pos);
            batch.seq_kv_lens.push_back(pos + 1);
            batch.logit_token_indices.push_back(static_cast<uint32_t>(batch.token_ids.size() - 1));
            out_active_indices.push_back(idx);
            out_emits_token.push_back(true);
        }
    }

    batch.all_single_token_decode = all_decode && (batch.token_ids.size() == batch.seq_ids.size());
}

VarlenBatchInput ContinuousBatchScheduler::build_next_step_batch(
    std::vector<size_t>& out_active_indices,
    std::vector<bool>& out_emits_token,
    PagedKVCache& kv_cache,
    uint64_t epoch) {
    VarlenBatchInput batch;
    const size_t est_seqs = active_.size();
    batch.seq_ids.reserve(est_seqs);
    batch.seq_kv_lens.reserve(est_seqs);
    batch.logit_token_indices.reserve(est_seqs);
    build_next_step_batch_into(batch, out_active_indices, out_emits_token, kv_cache, epoch);
    return batch;
}

std::vector<ActiveSequence> ContinuousBatchScheduler::collect_finished(
    PagedKVCache& kv_cache,
    uint64_t retire_fence) {
    bool any_finished = false;
    for (const auto& seq : active_) {
        if (seq.phase == RequestPhase::Finished) [[unlikely]] {
            any_finished = true;
            break;
        }
    }
    if (!any_finished) [[likely]] return {};
    std::vector<ActiveSequence> done;
    size_t keep = 0;
    for (size_t i = 0; i < active_.size(); ++i) {
        if (active_[i].phase == RequestPhase::Finished) {
            kv_cache.release_sequence(active_[i].request.request_id, retire_fence);
            done.push_back(std::move(active_[i]));
        } else {
            if (keep != i) active_[keep] = std::move(active_[i]);
            ++keep;
        }
    }
    active_.resize(keep);
    return done;
}

}  // namespace sillycon
