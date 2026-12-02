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

#include "sillycon/memory/pool_allocator.h"

#include <algorithm>

namespace sillycon {

PoolAllocator::PoolAllocator(size_t capacity, size_t alignment, FitPolicy policy)
    : capacity_(capacity), alignment_(alignment ? alignment : 1), policy_(policy) {
    reset();
}

void PoolAllocator::reset() {
    free_.clear();
    live_.clear();
    if (capacity_) free_[0] = capacity_;
}

Result<size_t> PoolAllocator::alloc(size_t bytes) {
    if (bytes == 0) return err("pool: zero-byte allocation");
    const size_t size = (bytes + alignment_ - 1) / alignment_ * alignment_;
    auto chosen = free_.end();
    for (auto it = free_.begin(); it != free_.end(); ++it) {
        if (it->second < size) continue;
        if (policy_ == FitPolicy::FirstFit) {
            chosen = it;
            break;
        }
        if (chosen == free_.end() || it->second < chosen->second) chosen = it;
        if (chosen->second == size) break;
    }
    if (chosen == free_.end()) return err("pool: out of memory for " + std::to_string(bytes) + " bytes");
    const size_t offset = chosen->first;
    const size_t remaining = chosen->second - size;
    free_.erase(chosen);
    if (remaining) free_[offset + size] = remaining;
    live_[offset] = Live{size, bytes};
    return offset;
}

Result<void> PoolAllocator::free(size_t offset) {
    auto it = live_.find(offset);
    if (it == live_.end()) return err("pool: free of unknown offset");
    size_t start = offset;
    size_t size = it->second.size;
    live_.erase(it);

    auto next = free_.lower_bound(start);
    if (next != free_.end() && start + size == next->first) {
        size += next->second;
        next = free_.erase(next);
    }
    if (next != free_.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == start) {
            start = prev->first;
            size += prev->second;
            free_.erase(prev);
        }
    }
    free_[start] = size;
    return ok();
}

PoolStats PoolAllocator::stats() const {
    PoolStats s;
    s.capacity = capacity_;
    for (const auto& [off, len] : free_) {
        s.free_bytes += len;
        s.largest_free = std::max(s.largest_free, len);
    }
    for (const auto& [off, live] : live_) s.internal_waste += live.size - live.requested;
    s.free_ranges = free_.size();
    s.used = capacity_ - s.free_bytes;
    s.external_fragmentation = s.free_bytes ? 1.0 - double(s.largest_free) / double(s.free_bytes) : 0.0;
    return s;
}

}  // namespace sillycon
