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
#include "sillycon/types.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace sillycon {

struct SlotHandle {
    uint32_t slot_id = UINT32_MAX;
    uint32_t slab_index = UINT32_MAX;
    size_t byte_offset = 0;
    size_t byte_size = 0;
    const MetalBuffer* buffer = nullptr;
    void* cpu_ptr = nullptr;

    [[nodiscard]] bool valid() const { return slot_id != UINT32_MAX && buffer != nullptr; }
};

struct AllocatorStats {
    size_t slot_bytes = 0;
    size_t total_slots = 0;
    size_t active_slots = 0;
    size_t peak_slots = 0;
    size_t slab_count = 0;
    size_t purged_slabs = 0;
    size_t resident_bytes = 0;
    size_t budget_bytes = 0;
    uint32_t high_water_slot = 0;
};

class FirstSlotAllocator {
public:
    FirstSlotAllocator(std::shared_ptr<MetalDevice> device,
                       size_t slot_bytes,
                       uint32_t slots_per_slab,
                       size_t max_budget_bytes);

    Result<SlotHandle> allocate_first_slot(uint64_t epoch = 0);
    Result<std::vector<SlotHandle>> allocate_contiguous(uint32_t count, uint64_t epoch = 0);
    bool free_slot(uint32_t slot_id, uint64_t epoch = 0);
    size_t free_slots_batch(const uint32_t* slot_ids, size_t count, uint64_t epoch = 0);
    size_t purge_idle_tail_slabs(uint64_t current_epoch, uint64_t grace_epochs);

    [[nodiscard]] SlotHandle resolve(uint32_t slot_id) const;
    [[nodiscard]] AllocatorStats stats() const;
    [[nodiscard]] size_t slot_bytes() const { return slot_bytes_; }
    [[nodiscard]] uint32_t slots_per_slab() const { return slots_per_slab_; }

private:
    struct Slab {
        MetalBuffer buffer;
        std::vector<uint64_t> bitmap;
        // L1 summary bitmasks: bit w == 1 iff bitmap[w] has a free bit / has a used bit.
        std::vector<uint64_t> nonfull_l1;
        std::vector<uint64_t> nonempty_l1;
        uint32_t active_count = 0;
        uint64_t last_active_epoch = 0;
        bool purged = false;
    };

    Result<void> grow_slab_locked(uint64_t epoch);
    Result<void> ensure_slab_resident_locked(Slab& slab, uint64_t epoch);
    SlotHandle make_handle_locked(uint32_t slab_idx, uint32_t local_slot) const;
    bool free_slot_locked(uint32_t slot_id, uint64_t epoch);
    void set_slab_nonfull_bit(uint32_t slab_idx, bool has_free);
    void update_word_summaries(Slab& slab, uint32_t w) const noexcept;
    uint32_t find_first_nonfull_slab_locked() const noexcept;

    std::shared_ptr<MetalDevice> device_;
    size_t slot_bytes_;
    uint32_t slots_per_slab_;
    uint64_t last_word_valid_mask_;
    size_t slab_bytes_;
    size_t max_budget_bytes_;
    size_t active_slots_ = 0;
    size_t peak_slots_ = 0;
    size_t purged_slabs_ = 0;
    std::vector<uint64_t> nonfull_slabs_;
    std::deque<Slab> slabs_;
    mutable std::mutex mu_;
};

}  // namespace sillycon
