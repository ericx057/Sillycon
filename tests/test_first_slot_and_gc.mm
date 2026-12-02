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

#include "sillycon/memory/first_slot_allocator.h"
#include "sillycon/memory/jit_gc.h"
#include "sillycon/metal/device.h"
#include "test_framework.h"

using namespace sillycon;

TEST_CASE(first_slot_always_returns_lowest_index) {
    auto dev = MetalDevice::create();
    REQUIRE(dev.ok());

    FirstSlotAllocator alloc(dev.value(), 4096, 64, 4096 * 128);
    std::vector<SlotHandle> slots;
    for (uint32_t i = 0; i < 8; ++i) {
        auto h = alloc.allocate_first_slot(1);
        REQUIRE(h.ok());
        REQUIRE(h.value().slot_id == i);
        slots.push_back(h.value());
    }

    REQUIRE(alloc.free_slot(5, 2));
    REQUIRE(alloc.free_slot(2, 2));

    auto r1 = alloc.allocate_first_slot(3);
    REQUIRE(r1.ok());
    REQUIRE(r1.value().slot_id == 2);

    auto r2 = alloc.allocate_first_slot(3);
    REQUIRE(r2.ok());
    REQUIRE(r2.value().slot_id == 5);
}

TEST_CASE(jit_gc_fence_reclamation_and_tail_purging) {
    auto dev = MetalDevice::create();
    REQUIRE(dev.ok());

    FirstSlotAllocator alloc(dev.value(), 4096, 64, 4096 * 256);
    JitGarbageCollector gc(alloc, 1);

    std::vector<uint32_t> second_slab_ids;
    for (uint32_t i = 0; i < 70; ++i) {
        auto h = alloc.allocate_first_slot(1);
        REQUIRE(h.ok());
        if (i >= 64) second_slab_ids.push_back(h.value().slot_id);
    }
    REQUIRE(alloc.stats().slab_count == 2);

    for (uint32_t id : second_slab_ids) {
        gc.defer_free(id, 10);
    }

    REQUIRE(gc.collect(5) == 0);
    REQUIRE(alloc.stats().active_slots == 70);

    size_t reclaimed = gc.collect(10, true);
    REQUIRE(reclaimed == second_slab_ids.size());
    REQUIRE(alloc.stats().active_slots == 64);
    REQUIRE(alloc.stats().purged_slabs == 1);
    REQUIRE(gc.stats().purged_bytes == 4096 * 64);

    auto reactivated = alloc.allocate_first_slot(20);
    REQUIRE(reactivated.ok());
    REQUIRE(reactivated.value().slot_id == 64);
    REQUIRE(alloc.stats().purged_slabs == 0);
}

TEST_CASE(static_graph_liveness_first_slot_planner) {
    std::vector<TensorLifetime> lts = {
        {0, 0, 2, 1024},
        {1, 1, 3, 1024},
        {2, 3, 5, 1024},
        {3, 4, 6, 1024},
        {4, 6, 8, 1024},
    };
    auto plan = JitGarbageCollector::plan_activation_slots(lts);
    REQUIRE(plan.total_slots_needed == 2);
    REQUIRE(plan.tensor_to_slot[0] == 0);
    REQUIRE(plan.tensor_to_slot[1] == 1);
    REQUIRE(plan.tensor_to_slot[2] == 0);
    REQUIRE(plan.tensor_to_slot[3] == 1);
    REQUIRE(plan.tensor_to_slot[4] == 0);
}

int main() {
    return sillycon::test::run_all();
}
