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

    // Flat open-addressed hash table slot for live allocations (zero per-alloc heap churn).
    struct LiveSlot {
        size_t offset = 0;
        size_t size = 0;
        size_t requested = 0;
        uint8_t used = 0;
    };

    // Dual intrusive AVL node in `nodes_` arena (index 0 is sentinel):
    // - Offset-ordered max-size-augmented AVL (off_left/off_right/off_height/max_size)
    // - Size-ordered (size, offset) AVL for O(log F) zero-alloc BestFit (sz_left/sz_right/sz_height)
    struct FreeNode {
        size_t offset = 0;
        size_t size = 0;
        size_t max_size = 0;
        uint32_t off_left = kNull;
        uint32_t off_right = kNull;
        uint32_t sz_left = kNull;
        uint32_t sz_right = kNull;
        int32_t off_height = 0;
        int32_t sz_height = 0;
    };

    // Arena management
    uint32_t alloc_node(size_t offset, size_t size);
    void recycle_node(uint32_t idx);

    // Offset-AVL operations
    void off_pull(uint32_t u) noexcept;
    uint32_t off_rot_right(uint32_t y) noexcept;
    uint32_t off_rot_left(uint32_t x) noexcept;
    uint32_t off_balance(uint32_t u) noexcept;
    uint32_t off_insert_rec(uint32_t u, uint32_t node_idx) noexcept;
    uint32_t off_extract_min(uint32_t u, uint32_t& out_min) noexcept;
    uint32_t off_erase_rec(uint32_t u, size_t offset, uint32_t& erased_idx) noexcept;
    void off_shrink_rec(uint32_t u, size_t offset, size_t new_offset, size_t new_size) noexcept;
    [[nodiscard]] uint32_t off_leftmost(uint32_t u) const noexcept;
    [[nodiscard]] uint32_t find_first_fit(size_t size) const noexcept;
    [[nodiscard]] uint32_t find_pred(size_t offset) const noexcept;
    [[nodiscard]] uint32_t find_succ(size_t offset) const noexcept;

    // Size-AVL operations (BestFit only, keyed by (size, offset))
    void sz_pull(uint32_t u) noexcept;
    uint32_t sz_rot_right(uint32_t y) noexcept;
    uint32_t sz_rot_left(uint32_t x) noexcept;
    uint32_t sz_balance(uint32_t u) noexcept;
    uint32_t sz_insert_rec(uint32_t u, uint32_t node_idx) noexcept;
    uint32_t sz_extract_min(uint32_t u, uint32_t& out_min) noexcept;
    uint32_t sz_erase_rec(uint32_t u, size_t size, size_t offset) noexcept;
    [[nodiscard]] uint32_t find_best_fit(size_t size) const noexcept;

    // Combined free-range ops
    void insert_free(size_t offset, size_t size);
    void erase_free(size_t offset, size_t size);
    void shrink_free_front(size_t offset, size_t new_offset, size_t old_size, size_t new_size);

    // Open-addressed live map ops (O(1) expected, backward-shift delete)
    static size_t hash_offset(size_t offset) noexcept;
    void live_grow();
    void live_insert(size_t offset, size_t size, size_t requested);
    bool live_erase(size_t offset, size_t& out_size, size_t& out_requested) noexcept;

    size_t capacity_;
    size_t alignment_;
    bool align_is_pow2_;
    FitPolicy policy_;

    std::vector<FreeNode> nodes_;
    std::vector<uint32_t> recycled_;
    uint32_t off_root_ = kNull;
    uint32_t sz_root_ = kNull;
    uint32_t first_node_ = kNull;  // O(1) cache of leftmost (lowest-offset) free node
    size_t free_ranges_ = 0;
    size_t free_bytes_ = 0;
    size_t internal_waste_ = 0;

    std::vector<LiveSlot> live_table_;
    size_t live_count_ = 0;
};

}  // namespace sillycon
