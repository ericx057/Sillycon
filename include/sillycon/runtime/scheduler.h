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

#include "sillycon/model/transformer.h"
#include "sillycon/runtime/kv_cache.h"
#include "sillycon/runtime/ring_buffer.h"
#include "sillycon/types.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace sillycon {

struct ToolCallEvent {
    std::string tool_name;
    std::string arguments_json;
    float confidence = 0.0f;
    bool early_exited = false;
    uint32_t skipped_tokens = 0;
    uint32_t skipped_layers = 0;
};

struct GenerationRequest {
    uint64_t request_id = 0;
    std::vector<uint32_t> prompt_tokens;
    SamplingParams params;
    std::function<void(uint32_t token_id)> on_token;
    std::function<void(const ToolCallEvent& event)> on_tool_call;
};

enum class RequestPhase : uint8_t {
    Waiting = 0,
    Prefilling = 1,
    Decoding = 2,
    Finished = 3
};

struct ActiveSequence {
    GenerationRequest request;
    RequestPhase phase = RequestPhase::Waiting;
    std::vector<uint32_t> all_tokens;
    std::vector<uint32_t> generated_tokens;
    std::vector<ToolCallEvent> tool_calls;
    uint32_t prefill_offset = 0;
    uint32_t skipped_tool_tokens = 0;
    uint32_t skipped_layers = 0;
    bool fast_path_active = false;
    std::string finish_reason;
};

struct SchedulerConfig {
    uint32_t max_active_seqs = 16;
    uint32_t max_prefill_tokens_per_step = 256;
    uint32_t max_batch_tokens = 512;
    uint32_t max_queued_requests = 256;
};

class ContinuousBatchScheduler {
public:
    explicit ContinuousBatchScheduler(SchedulerConfig cfg = {});

    Result<uint64_t> enqueue(GenerationRequest req);
    void admit_waiting(PagedKVCache& kv_cache, uint64_t epoch);
    [[nodiscard]] bool has_work() const;

    VarlenBatchInput build_next_step_batch(std::vector<size_t>& out_active_indices,
                                           std::vector<bool>& out_emits_token,
                                           PagedKVCache& kv_cache,
                                           uint64_t epoch);
    void build_next_step_batch_into(VarlenBatchInput& batch,
                                    std::vector<size_t>& out_active_indices,
                                    std::vector<bool>& out_emits_token,
                                    PagedKVCache& kv_cache,
                                    uint64_t epoch);

    std::vector<ActiveSequence> collect_finished(PagedKVCache& kv_cache, uint64_t retire_fence);
    std::vector<ActiveSequence>& active_sequences() { return active_; }
    [[nodiscard]] size_t waiting_count() const { return waiting_.size(); }
    [[nodiscard]] size_t waiting_capacity() const { return waiting_.capacity(); }
    [[nodiscard]] size_t active_count() const { return active_.size(); }

private:
    SchedulerConfig cfg_;
    uint64_t next_seq_id_ = 1;
    RingBuffer<GenerationRequest> waiting_;
    std::vector<ActiveSequence> active_;
};

}  // namespace sillycon
