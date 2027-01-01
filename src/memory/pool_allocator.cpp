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
    n.off_left = kNull;
    n.off_right = kNull;
    n.sz_left = kNull;
    n.sz_right = kNull;
    n.off_height = 1;
    n.sz_height = 1;
    return idx;
}

void PoolAllocator::recycle_node(uint32_t idx) {
    recycled_.push_back(idx);
}

// --- Offset-ordered Max-Size-Augmented AVL ---

void PoolAllocator::off_pull(uint32_t u) noexcept {
    FreeNode& n = nodes_[u];
    const FreeNode& l = nodes_[n.off_left];
    const FreeNode& r = nodes_[n.off_right];
    n.off_height = 1 + std::max(l.off_height, r.off_height);
    n.max_size = std::max(n.size, std::max(l.max_size, r.max_size));
}

uint32_t PoolAllocator::off_rot_right(uint32_t y) noexcept {
    const uint32_t x = nodes_[y].off_left;
    const uint32_t t2 = nodes_[x].off_right;
    nodes_[x].off_right = y;
    nodes_[y].off_left = t2;
    off_pull(y);
    off_pull(x);
    return x;
}

uint32_t PoolAllocator::off_rot_left(uint32_t x) noexcept {
    const uint32_t y = nodes_[x].off_right;
    const uint32_t t2 = nodes_[y].off_left;
    nodes_[y].off_left = x;
    nodes_[x].off_right = t2;
    off_pull(x);
    off_pull(y);
    return y;
}

uint32_t PoolAllocator::off_balance(uint32_t u) noexcept {
    off_pull(u);
    const int32_t bf = nodes_[nodes_[u].off_left].off_height - nodes_[nodes_[u].off_right].off_height;
    if (bf > 1) {
        const uint32_t l = nodes_[u].off_left;
        if (nodes_[nodes_[l].off_left].off_height < nodes_[nodes_[l].off_right].off_height) {
            nodes_[u].off_left = off_rot_left(l);
        }
        return off_rot_right(u);
    }
    if (bf < -1) {
        const uint32_t r = nodes_[u].off_right;
        if (nodes_[nodes_[r].off_right].off_height < nodes_[nodes_[r].off_left].off_height) {
            nodes_[u].off_right = off_rot_right(r);
        }
        return off_rot_left(u);
    }
    return u;
}

uint32_t PoolAllocator::off_insert_rec(uint32_t u, uint32_t node_idx) noexcept {
    if (u == kNull) return node_idx;
    if (nodes_[node_idx].offset < nodes_[u].offset) {
        nodes_[u].off_left = off_insert_rec(nodes_[u].off_left, node_idx);
    } else {
        nodes_[u].off_right = off_insert_rec(nodes_[u].off_right, node_idx);
    }
    return off_balance(u);
}

uint32_t PoolAllocator::off_extract_min(uint32_t u, uint32_t& out_min) noexcept {
    if (nodes_[u].off_left == kNull) {
        out_min = u;
        return nodes_[u].off_right;
    }
    nodes_[u].off_left = off_extract_min(nodes_[u].off_left, out_min);
    return off_balance(u);
}

uint32_t PoolAllocator::off_erase_rec(uint32_t u, size_t offset, uint32_t& erased_idx) noexcept {
    if (u == kNull) return kNull;
    if (offset < nodes_[u].offset) {
        nodes_[u].off_left = off_erase_rec(nodes_[u].off_left, offset, erased_idx);
        return off_balance(u);
    }
    if (offset > nodes_[u].offset) {
        nodes_[u].off_right = off_erase_rec(nodes_[u].off_right, offset, erased_idx);
        return off_balance(u);
    }
    erased_idx = u;
    const uint32_t l = nodes_[u].off_left;
    const uint32_t r = nodes_[u].off_right;
    nodes_[u].off_left = kNull;
    nodes_[u].off_right = kNull;
    if (l == kNull) return r;
    if (r == kNull) return l;
    uint32_t succ = kNull;
    const uint32_t new_r = off_extract_min(r, succ);
    nodes_[succ].off_left = l;
    nodes_[succ].off_right = new_r;
    return off_balance(succ);
}

void PoolAllocator::off_shrink_rec(uint32_t u, size_t offset, size_t new_offset, size_t new_size) noexcept {
    if (offset < nodes_[u].offset) {
        off_shrink_rec(nodes_[u].off_left, offset, new_offset, new_size);
    } else if (offset > nodes_[u].offset) {
        off_shrink_rec(nodes_[u].off_right, offset, new_offset, new_size);
    } else {
        nodes_[u].offset = new_offset;
        nodes_[u].size = new_size;
    }
    off_pull(u);
}

uint32_t PoolAllocator::off_leftmost(uint32_t u) const noexcept {
    if (u == kNull) return kNull;
    while (nodes_[u].off_left != kNull) u = nodes_[u].off_left;
    return u;
}

uint32_t PoolAllocator::find_first_fit(size_t size) const noexcept {
    if (first_node_ != kNull && nodes_[first_node_].size >= size) {
        return first_node_;
    }
    uint32_t u = off_root_;
    if (u == kNull || nodes_[u].max_size < size) return kNull;
    while (u != kNull) {
        const uint32_t l = nodes_[u].off_left;
        if (l != kNull && nodes_[l].max_size >= size) {
            u = l;
        } else if (nodes_[u].size >= size) {
            return u;
        } else {
            u = nodes_[u].off_right;
        }
    }
    return kNull;
}

uint32_t PoolAllocator::find_pred(size_t offset) const noexcept {
    uint32_t u = off_root_;
    uint32_t pred = kNull;
    while (u != kNull) {
        if (nodes_[u].offset < offset) {
            pred = u;
            u = nodes_[u].off_right;
        } else {
            u = nodes_[u].off_left;
        }
    }
    return pred;
}

uint32_t PoolAllocator::find_succ(size_t offset) const noexcept {
    uint32_t u = off_root_;
    uint32_t succ = kNull;
    while (u != kNull) {
        if (nodes_[u].offset > offset) {
            succ = u;
            u = nodes_[u].off_left;
        } else {
            u = nodes_[u].off_right;
        }
    }
    return succ;
}

// --- Size-ordered (size, offset) Intrusive AVL for Zero-Alloc BestFit ---

void PoolAllocator::sz_pull(uint32_t u) noexcept {
    FreeNode& n = nodes_[u];
    n.sz_height = 1 + std::max(nodes_[n.sz_left].sz_height, nodes_[n.sz_right].sz_height);
}

uint32_t PoolAllocator::sz_rot_right(uint32_t y) noexcept {
    const uint32_t x = nodes_[y].sz_left;
    const uint32_t t2 = nodes_[x].sz_right;
    nodes_[x].sz_right = y;
    nodes_[y].sz_left = t2;
    sz_pull(y);
    sz_pull(x);
    return x;
}

uint32_t PoolAllocator::sz_rot_left(uint32_t x) noexcept {
    const uint32_t y = nodes_[x].sz_right;
    const uint32_t t2 = nodes_[y].sz_left;
    nodes_[y].sz_left = x;
    nodes_[x].sz_right = t2;
    sz_pull(x);
    sz_pull(y);
    return y;
}

uint32_t PoolAllocator::sz_balance(uint32_t u) noexcept {
    sz_pull(u);
    const int32_t bf = nodes_[nodes_[u].sz_left].sz_height - nodes_[nodes_[u].sz_right].sz_height;
    if (bf > 1) {
        const uint32_t l = nodes_[u].sz_left;
        if (nodes_[nodes_[l].sz_left].sz_height < nodes_[nodes_[l].sz_right].sz_height) {
            nodes_[u].sz_left = sz_rot_left(l);
        }
        return sz_rot_right(u);
    }
    if (bf < -1) {
        const uint32_t r = nodes_[u].sz_right;
        if (nodes_[nodes_[r].sz_right].sz_height < nodes_[nodes_[r].sz_left].sz_height) {
            nodes_[u].sz_right = sz_rot_right(r);
        }
        return sz_rot_left(u);
    }
    return u;
}

uint32_t PoolAllocator::sz_insert_rec(uint32_t u, uint32_t node_idx) noexcept {
    if (u == kNull) return node_idx;
    const size_t ns = nodes_[node_idx].size;
    const size_t no = nodes_[node_idx].offset;
    const size_t us = nodes_[u].size;
    const size_t uo = nodes_[u].offset;
    if (ns < us || (ns == us && no < uo)) {
        nodes_[u].sz_left = sz_insert_rec(nodes_[u].sz_left, node_idx);
    } else {
        nodes_[u].sz_right = sz_insert_rec(nodes_[u].sz_right, node_idx);
    }
    return sz_balance(u);
}

uint32_t PoolAllocator::sz_extract_min(uint32_t u, uint32_t& out_min) noexcept {
    if (nodes_[u].sz_left == kNull) {
        out_min = u;
        return nodes_[u].sz_right;
    }
    nodes_[u].sz_left = sz_extract_min(nodes_[u].sz_left, out_min);
    return sz_balance(u);
}

uint32_t PoolAllocator::sz_erase_rec(uint32_t u, size_t size, size_t offset) noexcept {
    if (u == kNull) return kNull;
    const size_t us = nodes_[u].size;
    const size_t uo = nodes_[u].offset;
    if (size < us || (size == us && offset < uo)) {
        nodes_[u].sz_left = sz_erase_rec(nodes_[u].sz_left, size, offset);
        return sz_balance(u);
    }
    if (size > us || (size == us && offset > uo)) {
        nodes_[u].sz_right = sz_erase_rec(nodes_[u].sz_right, size, offset);
        return sz_balance(u);
    }
    const uint32_t l = nodes_[u].sz_left;
    const uint32_t r = nodes_[u].sz_right;
    nodes_[u].sz_left = kNull;
    nodes_[u].sz_right = kNull;
    nodes_[u].sz_height = 1;
    if (l == kNull) return r;
    if (r == kNull) return l;
    uint32_t succ = kNull;
    const uint32_t new_r = sz_extract_min(r, succ);
    nodes_[succ].sz_left = l;
    nodes_[succ].sz_right = new_r;
    return sz_balance(succ);
}

uint32_t PoolAllocator::find_best_fit(size_t size) const noexcept {
    uint32_t u = sz_root_;
    uint32_t best = kNull;
    while (u != kNull) {
        if (nodes_[u].size >= size) {
            best = u;
            u = nodes_[u].sz_left;
        } else {
            u = nodes_[u].sz_right;
        }
    }
    return best;
}

// --- Combined Free-Range Operations ---

void PoolAllocator::insert_free(size_t offset, size_t size) {
    const uint32_t idx = alloc_node(offset, size);
    off_root_ = off_insert_rec(off_root_, idx);
    if (first_node_ == kNull || offset < nodes_[first_node_].offset) {
        first_node_ = idx;
    }
    if (policy_ == FitPolicy::BestFit) {
        sz_root_ = sz_insert_rec(sz_root_, idx);
    }
    ++free_ranges_;
    free_bytes_ += size;
}

void PoolAllocator::erase_free(size_t offset, size_t size) {
    if (policy_ == FitPolicy::BestFit) {
        sz_root_ = sz_erase_rec(sz_root_, size, offset);
    }
    uint32_t erased_idx = kNull;
    off_root_ = off_erase_rec(off_root_, offset, erased_idx);
    if (erased_idx != kNull) {
        if (erased_idx == first_node_) {
            first_node_ = off_leftmost(off_root_);
        }
        recycle_node(erased_idx);
        --free_ranges_;
        free_bytes_ -= size;
    }
}

void PoolAllocator::shrink_free_front(size_t offset, size_t new_offset, size_t old_size, size_t new_size) {
    if (policy_ == FitPolicy::BestFit) {
        // Unlink from size-AVL before updating key, update in-place in offset-AVL, then re-link in size-AVL.
        sz_root_ = sz_erase_rec(sz_root_, old_size, offset);
        // Locate node while updating offset-AVL
        off_shrink_rec(off_root_, offset, new_offset, new_size);
        // Find node index in offset-AVL (O(log F)) and re-insert into size-AVL (zero alloc!)
        uint32_t u = off_root_;
        while (u != kNull && nodes_[u].offset != new_offset) {
            u = (new_offset < nodes_[u].offset) ? nodes_[u].off_left : nodes_[u].off_right;
        }
        if (u != kNull) {
            nodes_[u].sz_left = kNull;
            nodes_[u].sz_right = kNull;
            nodes_[u].sz_height = 1;
            sz_root_ = sz_insert_rec(sz_root_, u);
        }
    } else {
        off_shrink_rec(off_root_, offset, new_offset, new_size);
    }
    free_bytes_ -= (old_size - new_size);
}

// --- Open-Addressed Power-of-2 Live Map (O(1) expected, backward-shift delete) ---

size_t PoolAllocator::hash_offset(size_t offset) noexcept {
    uint64_t x = static_cast<uint64_t>(offset);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return static_cast<size_t>(x ^ (x >> 31));
}

void PoolAllocator::live_grow() {
    const size_t new_cap = live_table_.empty() ? 64u : (live_table_.size() << 1);
    std::vector<LiveSlot> next(new_cap);
    const size_t mask = new_cap - 1;
    for (const auto& s : live_table_) {
        if (!s.used) continue;
        size_t idx = hash_offset(s.offset) & mask;
        while (next[idx].used) idx = (idx + 1) & mask;
        next[idx] = s;
    }
    live_table_.swap(next);
}

void PoolAllocator::live_insert(size_t offset, size_t size, size_t requested) {
    if ((live_count_ + 1) * 2 >= live_table_.size()) {
        live_grow();
    }
    const size_t mask = live_table_.size() - 1;
    size_t idx = hash_offset(offset) & mask;
    while (live_table_[idx].used) {
        if (live_table_[idx].offset == offset) {
            live_table_[idx].size = size;
            live_table_[idx].requested = requested;
            return;
        }
        idx = (idx + 1) & mask;
    }
    live_table_[idx] = LiveSlot{offset, size, requested, 1};
    ++live_count_;
}

bool PoolAllocator::live_erase(size_t offset, size_t& out_size, size_t& out_requested) noexcept {
    if (live_count_ == 0 || live_table_.empty()) return false;
    const size_t mask = live_table_.size() - 1;
    size_t idx = hash_offset(offset) & mask;
    while (live_table_[idx].used) {
        if (live_table_[idx].offset == offset) {
            out_size = live_table_[idx].size;
            out_requested = live_table_[idx].requested;
            // Backward-shift deletion preserves probe chains without tombstones.
            size_t hole = idx;
            size_t cur = (hole + 1) & mask;
            while (live_table_[cur].used) {
                const size_t home = hash_offset(live_table_[cur].offset) & mask;
                const size_t dist_cur = (cur - home) & mask;
                const size_t dist_hole = (hole - home) & mask;
                if (dist_hole < dist_cur) {
                    live_table_[hole] = live_table_[cur];
                    hole = cur;
                }
                cur = (cur + 1) & mask;
            }
            live_table_[hole].used = 0;
            --live_count_;
            return true;
        }
        idx = (idx + 1) & mask;
    }
    return false;
}

void PoolAllocator::reset() {
    nodes_.clear();
    nodes_.emplace_back();  // sentinel at index 0 (heights=0, max_size=0)
    recycled_.clear();
    off_root_ = kNull;
    sz_root_ = kNull;
    first_node_ = kNull;
    free_ranges_ = 0;
    free_bytes_ = 0;
    internal_waste_ = 0;
    live_table_.assign(64, LiveSlot{});
    live_count_ = 0;
    if (capacity_) insert_free(0, capacity_);
}

Result<size_t> PoolAllocator::alloc(size_t bytes) {
    if (bytes == 0) return err("pool: zero-byte allocation");
    if (bytes > capacity_) return err("pool: out of memory for " + std::to_string(bytes) + " bytes");
    const size_t rem = align_is_pow2_ ? (bytes & (alignment_ - 1)) : (bytes % alignment_);
    const size_t pad = rem ? (alignment_ - rem) : 0;
    if (pad > capacity_ - bytes) return err("pool: out of memory for " + std::to_string(bytes) + " bytes");
    const size_t size = bytes + pad;

    if (off_root_ == kNull || nodes_[off_root_].max_size < size) {
        return err("pool: out of memory for " + std::to_string(bytes) + " bytes");
    }

    const uint32_t u = (policy_ == FitPolicy::FirstFit) ? find_first_fit(size) : find_best_fit(size);
    if (u == kNull) return err("pool: out of memory for " + std::to_string(bytes) + " bytes");
    const size_t offset = nodes_[u].offset;
    const size_t block_size = nodes_[u].size;

    const size_t remaining = block_size - size;
    if (remaining) {
        shrink_free_front(offset, offset + size, block_size, remaining);
    } else {
        erase_free(offset, block_size);
    }
    live_insert(offset, size, bytes);
    internal_waste_ += (size - bytes);
    return offset;
}

Result<void> PoolAllocator::free(size_t offset) {
    size_t size = 0;
    size_t requested = 0;
    if (!live_erase(offset, size, requested)) {
        return err("pool: free of unknown offset");
    }
    size_t start = offset;
    internal_waste_ -= (size - requested);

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
    s.largest_free = nodes_[off_root_].max_size;
    s.free_ranges = free_ranges_;
    s.used = capacity_ - free_bytes_;
    s.internal_waste = internal_waste_;
    s.external_fragmentation = s.free_bytes ? 1.0 - double(s.largest_free) / double(s.free_bytes) : 0.0;
    return s;
}

}  // namespace sillycon
