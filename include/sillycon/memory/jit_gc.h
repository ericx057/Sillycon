#pragma once

#include "sillycon/memory/first_slot_allocator.h"
#include "sillycon/runtime/ring_buffer.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace sillycon {

struct TensorLifetime {
    uint32_t tensor_id = 0;
    uint32_t first_op = 0;
    uint32_t last_op = 0;
    size_t bytes = 0;
};

struct ActivationSlotPlan {
    std::vector<uint32_t> tensor_to_slot;
    uint32_t total_slots_needed = 0;
    size_t max_slot_bytes = 0;
};

struct GcStats {
    uint64_t reclaimed_slots = 0;
    uint64_t purged_bytes = 0;
    uint64_t pending_retirements = 0;
    uint64_t collection_cycles = 0;
};

class JitGarbageCollector {
public:
    JitGarbageCollector(FirstSlotAllocator& allocator, uint64_t purge_grace_epochs = 2);

    void defer_free(uint32_t slot_id, uint64_t retire_fence);
    size_t collect(uint64_t completed_fence, bool aggressive_purge = false);
    void advance_epoch();

    [[nodiscard]] GcStats stats() const;

    static ActivationSlotPlan plan_activation_slots(const std::vector<TensorLifetime>& lifetimes);

private:
    struct PendingSlot {
        uint32_t slot_id;
        uint64_t retire_fence;
    };

    FirstSlotAllocator& allocator_;
    uint64_t purge_grace_epochs_;
    uint64_t epoch_ = 0;
    RingBuffer<PendingSlot> pending_;
    std::vector<PendingSlot> overflow_;
    GcStats stats_;
    mutable std::mutex mu_;
};

}  // namespace sillycon
