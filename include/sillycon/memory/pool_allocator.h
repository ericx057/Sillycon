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

#include "sillycon/types.h"

#include <cstddef>
#include <cstdint>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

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
    static constexpr uint32_t kNull = 0u;

    struct Live {
        size_t size;
        size_t requested;
    };

    // Max-size-augmented AVL node indexed in `nodes_` (index 0 is sentinel).
    struct FreeNode {
        size_t offset = 0;
        size_t size = 0;
        size_t max_size = 0;
        uint32_t left = kNull;
        uint32_t right = kNull;
        int32_t height = 0;
    };

    uint32_t alloc_node(size_t offset, size_t size);
    void recycle_node(uint32_t idx);
    void pull(uint32_t u) noexcept;
    uint32_t rot_right(uint32_t y) noexcept;
    uint32_t rot_left(uint32_t x) noexcept;
    uint32_t balance(uint32_t u) noexcept;
    uint32_t insert_rec(uint32_t u, size_t offset, size_t size);
    uint32_t extract_min(uint32_t u, uint32_t& out_min) noexcept;
    uint32_t erase_rec(uint32_t u, size_t offset, bool& erased) noexcept;

    void insert_free(size_t offset, size_t size);
    void erase_free(size_t offset, size_t size);
    void shrink_free_front(size_t offset, size_t new_offset, size_t old_size, size_t new_size);
    void shrink_rec(uint32_t u, size_t offset, size_t new_offset, size_t new_size) noexcept;
    [[nodiscard]] uint32_t find_first_fit(size_t size) const noexcept;
    [[nodiscard]] uint32_t find_pred(size_t offset) const noexcept;
    [[nodiscard]] uint32_t find_succ(size_t offset) const noexcept;

    size_t capacity_;
    size_t alignment_;
    bool align_is_pow2_;
    FitPolicy policy_;

    std::vector<FreeNode> nodes_;
    std::vector<uint32_t> recycled_;
    uint32_t root_ = kNull;
    size_t free_ranges_ = 0;
    size_t free_bytes_ = 0;
    size_t internal_waste_ = 0;

    // BestFit secondary index keyed by (size, offset) for O(log F) smallest-size, lowest-offset lookup.
    std::set<std::pair<size_t, size_t>> free_by_size_;
    std::unordered_map<size_t, Live> live_;
};

}  // namespace sillycon
