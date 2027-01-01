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
    : capacity_(capacity),
      alignment_(alignment ? alignment : 1),
      align_is_pow2_((alignment_ & (alignment_ - 1)) == 0),
      policy_(policy) {
    reset();
}

uint32_t PoolAllocator::alloc_node(size_t offset, size_t size) {
    uint32_t idx;
    if (!recycled_.empty()) {
        idx = recycled_.back();
        recycled_.pop_back();
    } else {
        idx = static_cast<uint32_t>(nodes_.size());
        nodes_.emplace_back();
    }
    FreeNode& n = nodes_[idx];
    n.offset = offset;
    n.size = size;
    n.max_size = size;
    n.left = kNull;
    n.right = kNull;
    n.height = 1;
    return idx;
}

void PoolAllocator::recycle_node(uint32_t idx) {
    recycled_.push_back(idx);
}

void PoolAllocator::pull(uint32_t u) noexcept {
    FreeNode& n = nodes_[u];
    const FreeNode& l = nodes_[n.left];
    const FreeNode& r = nodes_[n.right];
    n.height = 1 + std::max(l.height, r.height);
    n.max_size = std::max(n.size, std::max(l.max_size, r.max_size));
}

uint32_t PoolAllocator::rot_right(uint32_t y) noexcept {
    const uint32_t x = nodes_[y].left;
    const uint32_t t2 = nodes_[x].right;
    nodes_[x].right = y;
    nodes_[y].left = t2;
    pull(y);
    pull(x);
    return x;
}

uint32_t PoolAllocator::rot_left(uint32_t x) noexcept {
    const uint32_t y = nodes_[x].right;
    const uint32_t t2 = nodes_[y].left;
    nodes_[y].left = x;
    nodes_[x].right = t2;
    pull(x);
    pull(y);
    return y;
}

uint32_t PoolAllocator::balance(uint32_t u) noexcept {
    pull(u);
    const int32_t bf = nodes_[nodes_[u].left].height - nodes_[nodes_[u].right].height;
    if (bf > 1) {
        const uint32_t l = nodes_[u].left;
        if (nodes_[nodes_[l].left].height < nodes_[nodes_[l].right].height) {
            nodes_[u].left = rot_left(l);
        }
        return rot_right(u);
    }
    if (bf < -1) {
        const uint32_t r = nodes_[u].right;
        if (nodes_[nodes_[r].right].height < nodes_[nodes_[r].left].height) {
            nodes_[u].right = rot_right(r);
        }
        return rot_left(u);
    }
    return u;
}

uint32_t PoolAllocator::insert_rec(uint32_t u, size_t offset, size_t size) {
    if (u == kNull) return alloc_node(offset, size);
    if (offset < nodes_[u].offset) {
        const uint32_t nl = insert_rec(nodes_[u].left, offset, size);
        nodes_[u].left = nl;
    } else if (offset > nodes_[u].offset) {
        const uint32_t nr = insert_rec(nodes_[u].right, offset, size);
        nodes_[u].right = nr;
    } else {
        nodes_[u].size = size;
    }
    return balance(u);
}

uint32_t PoolAllocator::extract_min(uint32_t u, uint32_t& out_min) noexcept {
    if (nodes_[u].left == kNull) {
        out_min = u;
        return nodes_[u].right;
    }
    nodes_[u].left = extract_min(nodes_[u].left, out_min);
    return balance(u);
}

uint32_t PoolAllocator::erase_rec(uint32_t u, size_t offset, bool& erased) noexcept {
    if (u == kNull) return kNull;
    if (offset < nodes_[u].offset) {
        nodes_[u].left = erase_rec(nodes_[u].left, offset, erased);
        return balance(u);
    }
    if (offset > nodes_[u].offset) {
        nodes_[u].right = erase_rec(nodes_[u].right, offset, erased);
        return balance(u);
    }
    erased = true;
    const uint32_t l = nodes_[u].left;
    const uint32_t r = nodes_[u].right;
    recycle_node(u);
    if (l == kNull) return r;
    if (r == kNull) return l;
    uint32_t succ = kNull;
    const uint32_t new_r = extract_min(r, succ);
    nodes_[succ].left = l;
    nodes_[succ].right = new_r;
    return balance(succ);
}

void PoolAllocator::insert_free(size_t offset, size_t size) {
    root_ = insert_rec(root_, offset, size);
    ++free_ranges_;
    free_bytes_ += size;
    if (policy_ == FitPolicy::BestFit) {
        free_by_size_.emplace(size, offset);
    }
}

void PoolAllocator::erase_free(size_t offset, size_t size) {
    bool erased = false;
    root_ = erase_rec(root_, offset, erased);
    if (erased) {
        --free_ranges_;
        free_bytes_ -= size;
        if (policy_ == FitPolicy::BestFit) {
            free_by_size_.erase({size, offset});
        }
    }
}

void PoolAllocator::shrink_rec(uint32_t u, size_t offset, size_t new_offset, size_t new_size) noexcept {
    if (offset < nodes_[u].offset) {
        shrink_rec(nodes_[u].left, offset, new_offset, new_size);
    } else if (offset > nodes_[u].offset) {
        shrink_rec(nodes_[u].right, offset, new_offset, new_size);
    } else {
        nodes_[u].offset = new_offset;
        nodes_[u].size = new_size;
    }
    pull(u);
}

void PoolAllocator::shrink_free_front(size_t offset, size_t new_offset, size_t old_size, size_t new_size) {
    shrink_rec(root_, offset, new_offset, new_size);
    free_bytes_ -= (old_size - new_size);
    if (policy_ == FitPolicy::BestFit) {
        free_by_size_.erase({old_size, offset});
        free_by_size_.emplace(new_size, new_offset);
    }
}

uint32_t PoolAllocator::find_first_fit(size_t size) const noexcept {
    uint32_t u = root_;
    if (u == kNull || nodes_[u].max_size < size) return kNull;
    while (u != kNull) {
        const uint32_t l = nodes_[u].left;
        if (l != kNull && nodes_[l].max_size >= size) {
            u = l;
        } else if (nodes_[u].size >= size) {
            return u;
        } else {
            u = nodes_[u].right;
        }
    }
    return kNull;
}

uint32_t PoolAllocator::find_pred(size_t offset) const noexcept {
    uint32_t u = root_;
    uint32_t pred = kNull;
    while (u != kNull) {
        if (nodes_[u].offset < offset) {
            pred = u;
            u = nodes_[u].right;
        } else {
            u = nodes_[u].left;
        }
    }
    return pred;
}

uint32_t PoolAllocator::find_succ(size_t offset) const noexcept {
    uint32_t u = root_;
    uint32_t succ = kNull;
    while (u != kNull) {
        if (nodes_[u].offset > offset) {
            succ = u;
            u = nodes_[u].left;
        } else {
            u = nodes_[u].right;
        }
    }
    return succ;
}

void PoolAllocator::reset() {
    nodes_.clear();
    nodes_.emplace_back();  // sentinel at index 0 (height=0, max_size=0)
    recycled_.clear();
    root_ = kNull;
    free_ranges_ = 0;
    free_bytes_ = 0;
    internal_waste_ = 0;
    free_by_size_.clear();
    live_.clear();
    if (capacity_) insert_free(0, capacity_);
}

Result<size_t> PoolAllocator::alloc(size_t bytes) {
    if (bytes == 0) return err("pool: zero-byte allocation");
    if (bytes > capacity_) return err("pool: out of memory for " + std::to_string(bytes) + " bytes");
    const size_t rem = align_is_pow2_ ? (bytes & (alignment_ - 1)) : (bytes % alignment_);
    const size_t pad = rem ? (alignment_ - rem) : 0;
    if (pad > capacity_ - bytes) return err("pool: out of memory for " + std::to_string(bytes) + " bytes");
    const size_t size = bytes + pad;

    if (root_ == kNull || nodes_[root_].max_size < size) {
        return err("pool: out of memory for " + std::to_string(bytes) + " bytes");
    }

    size_t offset = 0;
    size_t block_size = 0;
    if (policy_ == FitPolicy::FirstFit) {
        const uint32_t u = find_first_fit(size);
        if (u == kNull) return err("pool: out of memory for " + std::to_string(bytes) + " bytes");
        offset = nodes_[u].offset;
        block_size = nodes_[u].size;
    } else {
        auto it = free_by_size_.lower_bound({size, 0});
        if (it == free_by_size_.end()) return err("pool: out of memory for " + std::to_string(bytes) + " bytes");
        block_size = it->first;
        offset = it->second;
    }

    const size_t remaining = block_size - size;
    if (remaining) {
        shrink_free_front(offset, offset + size, block_size, remaining);
    } else {
        erase_free(offset, block_size);
    }
    live_.emplace(offset, Live{size, bytes});
    internal_waste_ += (size - bytes);
    return offset;
}

Result<void> PoolAllocator::free(size_t offset) {
    auto it = live_.find(offset);
    if (it == live_.end()) return err("pool: free of unknown offset");
    size_t start = offset;
    size_t size = it->second.size;
    internal_waste_ -= (it->second.size - it->second.requested);
    live_.erase(it);

    const uint32_t succ = find_succ(start);
    if (succ != kNull && start + size == nodes_[succ].offset) {
        const size_t succ_off = nodes_[succ].offset;
        const size_t succ_sz = nodes_[succ].size;
        erase_free(succ_off, succ_sz);
        size += succ_sz;
    }
    const uint32_t pred = find_pred(start);
    if (pred != kNull && nodes_[pred].offset + nodes_[pred].size == start) {
        const size_t pred_off = nodes_[pred].offset;
        const size_t pred_sz = nodes_[pred].size;
        erase_free(pred_off, pred_sz);
        start = pred_off;
        size += pred_sz;
    }
    insert_free(start, size);
    return ok();
}

PoolStats PoolAllocator::stats() const {
    PoolStats s;
    s.capacity = capacity_;
    s.free_bytes = free_bytes_;
    s.largest_free = nodes_[root_].max_size;
    s.free_ranges = free_ranges_;
    s.used = capacity_ - free_bytes_;
    s.internal_waste = internal_waste_;
    s.external_fragmentation = s.free_bytes ? 1.0 - double(s.largest_free) / double(s.free_bytes) : 0.0;
    return s;
}

}  // namespace sillycon
