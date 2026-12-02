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

#include "sillycon/runtime/ring_buffer.h"
#include "sillycon/runtime/scheduler.h"
#include "test_framework.h"

using namespace sillycon;

namespace {

struct LifetimeTracker {
    static inline int alive = 0;
    int id = 0;

    explicit LifetimeTracker(int v) : id(v) { ++alive; }
    LifetimeTracker(LifetimeTracker&& other) noexcept : id(other.id) {
        other.id = -1;
        ++alive;
    }
    LifetimeTracker& operator=(LifetimeTracker&& other) noexcept {
        id = other.id;
        other.id = -1;
        return *this;
    }
    ~LifetimeTracker() { --alive; }
};

}  // namespace

TEST_CASE(ring_buffer_wraparound_backpressure_and_destructor_hygiene) {
    LifetimeTracker::alive = 0;
    {
        RingBuffer<LifetimeTracker> rb(4);
        REQUIRE(rb.capacity() == 4);
        REQUIRE(rb.empty());

        for (int i = 0; i < 4; ++i) {
            REQUIRE(rb.try_push(LifetimeTracker(i)));
        }
        REQUIRE(rb.full());
        REQUIRE(!rb.try_push(LifetimeTracker(99)));
        REQUIRE(LifetimeTracker::alive == 4);

        for (int round = 0; round < 20; ++round) {
            REQUIRE(rb.peek_front()->id == round);
            LifetimeTracker out(-1);
            REQUIRE(rb.try_pop(out));
            REQUIRE(out.id == round);
            REQUIRE(rb.try_push(LifetimeTracker(round + 4)));
        }
        REQUIRE(rb.size() == 4);
        REQUIRE(LifetimeTracker::alive == 4);
    }
    REQUIRE(LifetimeTracker::alive == 0);
}

TEST_CASE(scheduler_request_ring_buffer_enforces_bounded_capacity) {
    SchedulerConfig cfg;
    cfg.max_queued_requests = 4;
    ContinuousBatchScheduler sched(cfg);
    REQUIRE(sched.waiting_capacity() == 4);

    for (uint32_t i = 0; i < 4; ++i) {
        GenerationRequest req;
        req.prompt_tokens = {1, i + 10};
        auto res = sched.enqueue(std::move(req));
        REQUIRE(res.ok());
    }
    REQUIRE(sched.waiting_count() == 4);

    GenerationRequest overflow;
    overflow.prompt_tokens = {1, 99};
    auto rej = sched.enqueue(std::move(overflow));
    REQUIRE(!rej.ok());
}

int main() {
    return sillycon::test::run_all();
}
