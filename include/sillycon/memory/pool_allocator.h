#pragma once

#include "sillycon/types.h"

#include <cstddef>
#include <cstdint>
#include <map>

namespace sillycon {

enum class FitPolicy : uint8_t { FirstFit, BestFit };

struct PoolStats {
    size_t capacity = 0;
    size_t used = 0;
    size_t free_bytes = 0;
    size_t largest_free = 0;
    size_t free_ranges = 0;
    double external_fragmentation = 0.0;
    size_t internal_waste = 0;
};

class PoolAllocator {
public:
    PoolAllocator(size_t capacity, size_t alignment, FitPolicy policy);

    Result<size_t> alloc(size_t bytes);
    Result<void> free(size_t offset);
    void reset();

    [[nodiscard]] PoolStats stats() const;
    [[nodiscard]] FitPolicy policy() const { return policy_; }

private:
    struct Live {
        size_t size;
        size_t requested;
    };

    size_t capacity_;
    size_t alignment_;
    FitPolicy policy_;
    std::map<size_t, size_t> free_;
    std::map<size_t, Live> live_;
};

}  // namespace sillycon
