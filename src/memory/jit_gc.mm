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

namespace {
struct FenceGreater {
    template <typename T>
    bool operator()(const T& a, const T& b) const noexcept {
        return a.retire_fence > b.retire_fence;
    }
};
}  // namespace

JitGarbageCollector::JitGarbageCollector(FirstSlotAllocator& allocator, uint64_t purge_grace_epochs)
    : allocator_(allocator), purge_grace_epochs_(purge_grace_epochs), pending_(4096) {}

void JitGarbageCollector::defer_free(uint32_t slot_id, uint64_t retire_fence) {
    std::lock_guard<std::mutex> lock(mu_);
    PendingSlot item{slot_id, retire_fence};
    if (ring_monotonic_ && heap_.empty() &&
        (pending_.empty() || retire_fence >= last_ring_fence_) &&
        pending_.try_push(item)) [[likely]] {
        last_ring_fence_ = retire_fence;
    } else {
        // Out-of-order fence or ring full: transition remaining ring items into O(log P) min-heap.
        if (!pending_.empty()) {
            PendingSlot tmp{};
            while (pending_.try_pop(tmp)) {
                heap_.push_back(tmp);
                std::push_heap(heap_.begin(), heap_.end(), FenceGreater{});
            }
        }
        ring_monotonic_ = false;
        heap_.push_back(item);
        std::push_heap(heap_.begin(), heap_.end(), FenceGreater{});
    }
    stats_.pending_retirements = pending_.size() + heap_.size();
}

size_t JitGarbageCollector::collect(uint64_t completed_fence, bool aggressive_purge) {
    std::lock_guard<std::mutex> lock(mu_);
    ++epoch_;
    ++stats_.collection_cycles;

    reclaim_scratch_.clear();
    // O(K) monotonic FIFO fast-path (O(1) when front fence > completed_fence).
    while (const PendingSlot* front = pending_.peek_front()) {
        if (front->retire_fence > completed_fence) break;
        reclaim_scratch_.push_back(front->slot_id);
        pending_.pop_front();
    }
    // O(K log P) min-heap path for out-of-order or overflow retirements.
    while (!heap_.empty() && heap_.front().retire_fence <= completed_fence) {
        reclaim_scratch_.push_back(heap_.front().slot_id);
        std::pop_heap(heap_.begin(), heap_.end(), FenceGreater{});
        heap_.pop_back();
    }
    if (heap_.empty() && pending_.empty()) {
        ring_monotonic_ = true;
        last_ring_fence_ = 0;
    }

    size_t reclaimed_now = 0;
    if (!reclaim_scratch_.empty()) {
        reclaimed_now = allocator_.free_slots_batch(reclaim_scratch_.data(), reclaim_scratch_.size(), epoch_);
        stats_.reclaimed_slots += reclaimed_now;
    }
    stats_.pending_retirements = pending_.size() + heap_.size();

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
