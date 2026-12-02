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

#include "sillycon/memory/jit_gc.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <queue>
#include <utility>

namespace sillycon {

JitGarbageCollector::JitGarbageCollector(FirstSlotAllocator& allocator, uint64_t purge_grace_epochs)
    : allocator_(allocator), purge_grace_epochs_(purge_grace_epochs), pending_(4096) {}

void JitGarbageCollector::defer_free(uint32_t slot_id, uint64_t retire_fence) {
    std::lock_guard<std::mutex> lock(mu_);
    PendingSlot item{slot_id, retire_fence};
    if (!pending_.try_push(item)) [[unlikely]] {
        overflow_.push_back(item);
    }
    stats_.pending_retirements = pending_.size() + overflow_.size();
}

size_t JitGarbageCollector::collect(uint64_t completed_fence, bool aggressive_purge) {
    std::lock_guard<std::mutex> lock(mu_);
    ++epoch_;
    ++stats_.collection_cycles;

    size_t reclaimed_now = 0;
    size_t count = pending_.size();
    for (size_t i = 0; i < count; ++i) {
        PendingSlot item{};
        if (!pending_.try_pop(item)) [[unlikely]] break;
        if (item.retire_fence <= completed_fence) [[likely]] {
            if (allocator_.free_slot(item.slot_id, epoch_)) [[likely]] {
                ++reclaimed_now;
                ++stats_.reclaimed_slots;
            }
        } else {
            pending_.try_push(item);
        }
    }
    if (!overflow_.empty()) [[unlikely]] {
        size_t keep = 0;
        for (size_t i = 0; i < overflow_.size(); ++i) {
            const auto& item = overflow_[i];
            if (item.retire_fence <= completed_fence) {
                if (allocator_.free_slot(item.slot_id, epoch_)) {
                    ++reclaimed_now;
                    ++stats_.reclaimed_slots;
                }
            } else if (!pending_.try_push(item)) {
                overflow_[keep++] = item;
            }
        }
        overflow_.resize(keep);
    }
    stats_.pending_retirements = pending_.size() + overflow_.size();

    uint64_t grace = aggressive_purge ? 0 : purge_grace_epochs_;
    size_t purged = allocator_.purge_idle_tail_slabs(epoch_, grace);
    stats_.purged_bytes += purged;
    return reclaimed_now;
}

void JitGarbageCollector::advance_epoch() {
    std::lock_guard<std::mutex> lock(mu_);
    ++epoch_;
}

GcStats JitGarbageCollector::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return stats_;
}

ActivationSlotPlan JitGarbageCollector::plan_activation_slots(
    const std::vector<TensorLifetime>& lifetimes) {
    ActivationSlotPlan plan;
    if (lifetimes.empty()) [[unlikely]] return plan;

    uint32_t max_id = 0;
    for (const auto& lt : lifetimes) {
        max_id = std::max(max_id, lt.tensor_id);
        plan.max_slot_bytes = std::max(plan.max_slot_bytes, lt.bytes);
    }
    plan.tensor_to_slot.assign(max_id + 1, UINT32_MAX);

    std::vector<TensorLifetime> sorted = lifetimes;
    std::sort(sorted.begin(), sorted.end(), [](const TensorLifetime& a, const TensorLifetime& b) {
        if (a.first_op != b.first_op) return a.first_op < b.first_op;
        return a.last_op < b.last_op;
    });

    using EndSlot = std::pair<uint32_t, uint32_t>;
    std::priority_queue<EndSlot, std::vector<EndSlot>, std::greater<EndSlot>> busy;
    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> free_slots;
    uint32_t next_slot = 0;

    for (const auto& lt : sorted) {
        while (!busy.empty() && busy.top().first < lt.first_op) {
            free_slots.push(busy.top().second);
            busy.pop();
        }
        uint32_t chosen = 0;
        if (!free_slots.empty()) {
            chosen = free_slots.top();
            free_slots.pop();
        } else {
            chosen = next_slot++;
        }
        busy.emplace(lt.last_op, chosen);
        plan.tensor_to_slot[lt.tensor_id] = chosen;
    }

    plan.total_slots_needed = next_slot;
    return plan;
}

}  // namespace sillycon
