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

#include <algorithm>
#include <bit>
#include <cstring>

namespace sillycon {

namespace {

size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}

}  // namespace

FirstSlotAllocator::FirstSlotAllocator(std::shared_ptr<MetalDevice> device,
                                       size_t slot_bytes,
                                       uint32_t slots_per_slab,
                                       size_t max_budget_bytes)
    : device_(std::move(device)),
      slot_bytes_(align_up(std::max<size_t>(slot_bytes, 256), 256)),
      slots_per_slab_(std::max<uint32_t>(slots_per_slab, 64)),
      slab_bytes_(slot_bytes_ * slots_per_slab_),
      max_budget_bytes_(max_budget_bytes) {
    if (max_budget_bytes_ == 0 && device_) {
        size_t rec = device_->info().recommended_max_working_set_bytes;
        max_budget_bytes_ = rec > 0 ? (rec * 85) / 100 : (size_t(4) << 30);
    }
    if (max_budget_bytes_ < slab_bytes_) {
        max_budget_bytes_ = slab_bytes_;
    }
}

Result<void> FirstSlotAllocator::grow_slab_locked(uint64_t epoch) {
    size_t next_total = (slabs_.size() + 1) * slab_bytes_;
    if (next_total > max_budget_bytes_) {
        return err("FirstSlotAllocator unified memory budget exceeded");
    }
    auto buf = device_->alloc_shared(slab_bytes_, true);
    if (!buf) return buf.error();

    Slab slab;
    slab.buffer = std::move(buf.value());
    uint32_t words = (slots_per_slab_ + 63u) / 64u;
    slab.bitmap.assign(words, 0ULL);
    uint32_t tail_bits = slots_per_slab_ % 64u;
    if (tail_bits != 0) {
        slab.bitmap.back() = ~((1ULL << tail_bits) - 1ULL);
    }
    slab.last_active_epoch = epoch;
    slabs_.push_back(std::move(slab));
    return ok();
}

Result<void> FirstSlotAllocator::ensure_slab_resident_locked(Slab& slab, uint64_t epoch) {
    if (!slab.purged) return ok();
    bool preserved = device_->set_purgeable(slab.buffer, PurgeableState::NonVolatile);
    if (!preserved) {
        auto fresh = device_->alloc_shared(slab_bytes_, true);
        if (!fresh) return fresh.error();
        slab.buffer = std::move(fresh.value());
    }
    slab.purged = false;
    slab.last_active_epoch = epoch;
    return ok();
}

SlotHandle FirstSlotAllocator::make_handle_locked(uint32_t slab_idx, uint32_t local_slot) const {
    const Slab& slab = slabs_[slab_idx];
    size_t offset = static_cast<size_t>(local_slot) * slot_bytes_;
    SlotHandle handle;
    handle.slot_id = slab_idx * slots_per_slab_ + local_slot;
    handle.slab_index = slab_idx;
    handle.byte_offset = offset;
    handle.byte_size = slot_bytes_;
    handle.buffer = &slab.buffer;
    handle.cpu_ptr = static_cast<uint8_t*>(slab.buffer.data()) + offset;
    return handle;
}

Result<SlotHandle> FirstSlotAllocator::allocate_first_slot(uint64_t epoch) {
    std::lock_guard<std::mutex> lock(mu_);
    for (uint32_t s = first_nonfull_slab_; s < slabs_.size(); ++s) {
        Slab& slab = slabs_[s];
        if (slab.active_count >= slots_per_slab_) {
            if (s == first_nonfull_slab_) ++first_nonfull_slab_;
            continue;
        }
        for (uint32_t w = 0; w < slab.bitmap.size(); ++w) {
            uint64_t inv = ~slab.bitmap[w];
            if (inv == 0ULL) continue;
            auto res = ensure_slab_resident_locked(slab, epoch);
            if (!res) [[unlikely]] return res.error();
            uint32_t bit = static_cast<uint32_t>(std::countr_zero(inv));
            uint32_t local_slot = (w << 6) | bit;
            slab.bitmap[w] |= (1ULL << bit);
            ++slab.active_count;
            if (slab.active_count >= slots_per_slab_ && s == first_nonfull_slab_) {
                ++first_nonfull_slab_;
            }
            slab.last_active_epoch = epoch;
            ++active_slots_;
            peak_slots_ = std::max(peak_slots_, active_slots_);
            return make_handle_locked(s, local_slot);
        }
    }

    auto grown = grow_slab_locked(epoch);
    if (!grown) [[unlikely]] return grown.error();
    uint32_t s = static_cast<uint32_t>(slabs_.size() - 1);
    first_nonfull_slab_ = std::min(first_nonfull_slab_, s);
    Slab& slab = slabs_[s];
    slab.bitmap[0] |= 1ULL;
    slab.active_count = 1;
    slab.last_active_epoch = epoch;
    ++active_slots_;
    peak_slots_ = std::max(peak_slots_, active_slots_);
    return make_handle_locked(s, 0);
}

Result<std::vector<SlotHandle>> FirstSlotAllocator::allocate_contiguous(uint32_t count, uint64_t epoch) {
    if (count == 0 || count > slots_per_slab_) {
        return err("Invalid contiguous slot count requested");
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto try_slab = [&](uint32_t s) -> Result<std::vector<SlotHandle>> {
        Slab& slab = slabs_[s];
        if (slots_per_slab_ - slab.active_count < count) {
            return err("not_enough");
        }
        uint32_t run = 0;
        uint32_t run_start = 0;
        for (uint32_t idx = 0; idx < slots_per_slab_; ++idx) {
            bool used = (slab.bitmap[idx / 64u] & (1ULL << (idx % 64u))) != 0;
            if (!used) {
                if (run == 0) run_start = idx;
                ++run;
                if (run == count) {
                    auto res = ensure_slab_resident_locked(slab, epoch);
                    if (!res) return res.error();
                    std::vector<SlotHandle> out;
                    out.reserve(count);
                    for (uint32_t j = 0; j < count; ++j) {
                        uint32_t loc = run_start + j;
                        slab.bitmap[loc / 64u] |= (1ULL << (loc % 64u));
                        out.push_back(make_handle_locked(s, loc));
                    }
                    slab.active_count += count;
                    slab.last_active_epoch = epoch;
                    active_slots_ += count;
                    peak_slots_ = std::max(peak_slots_, active_slots_);
                    return out;
                }
            } else {
                run = 0;
            }
        }
        return err("not_found");
    };

    for (uint32_t s = 0; s < slabs_.size(); ++s) {
        auto hit = try_slab(s);
        if (hit) return hit;
    }
    auto grown = grow_slab_locked(epoch);
    if (!grown) return grown.error();
    return try_slab(static_cast<uint32_t>(slabs_.size() - 1));
}

bool FirstSlotAllocator::free_slot(uint32_t slot_id, uint64_t epoch) {
    std::lock_guard<std::mutex> lock(mu_);
    uint32_t slab_idx = slot_id / slots_per_slab_;
    uint32_t local_slot = slot_id % slots_per_slab_;
    if (slab_idx >= slabs_.size()) [[unlikely]] return false;
    Slab& slab = slabs_[slab_idx];
    uint64_t mask = 1ULL << (local_slot & 63u);
    uint64_t& word = slab.bitmap[local_slot >> 6];
    if ((word & mask) == 0) [[unlikely]] return false;
    word &= ~mask;
    --slab.active_count;
    if (slab_idx < first_nonfull_slab_) first_nonfull_slab_ = slab_idx;
    slab.last_active_epoch = epoch;
    --active_slots_;
    return true;
}

size_t FirstSlotAllocator::purge_idle_tail_slabs(uint64_t current_epoch, uint64_t grace_epochs) {
    std::lock_guard<std::mutex> lock(mu_);
    size_t purged_bytes = 0;
    for (int i = static_cast<int>(slabs_.size()) - 1; i >= 0; --i) {
        Slab& slab = slabs_[static_cast<size_t>(i)];
        if (slab.active_count > 0) break;
        if (slab.purged) continue;
        if (current_epoch >= slab.last_active_epoch &&
            (current_epoch - slab.last_active_epoch) >= grace_epochs) {
            device_->set_purgeable(slab.buffer, PurgeableState::Empty);
            slab.purged = true;
            purged_bytes += slab_bytes_;
        }
    }
    return purged_bytes;
}

SlotHandle FirstSlotAllocator::resolve(uint32_t slot_id) const {
    std::lock_guard<std::mutex> lock(mu_);
    uint32_t slab_idx = slot_id / slots_per_slab_;
    uint32_t local_slot = slot_id % slots_per_slab_;
    if (slab_idx >= slabs_.size()) return SlotHandle{};
    return make_handle_locked(slab_idx, local_slot);
}

AllocatorStats FirstSlotAllocator::stats() const {
    std::lock_guard<std::mutex> lock(mu_);
    AllocatorStats st;
    st.slot_bytes = slot_bytes_;
    st.total_slots = slabs_.size() * slots_per_slab_;
    st.active_slots = active_slots_;
    st.peak_slots = peak_slots_;
    st.slab_count = slabs_.size();
    st.budget_bytes = max_budget_bytes_;
    for (uint32_t s = 0; s < slabs_.size(); ++s) {
        const Slab& slab = slabs_[s];
        if (slab.purged) {
            ++st.purged_slabs;
        } else {
            st.resident_bytes += slab_bytes_;
        }
        if (slab.active_count > 0) {
            for (int w = static_cast<int>(slab.bitmap.size()) - 1; w >= 0; --w) {
                uint64_t word = slab.bitmap[static_cast<size_t>(w)];
                if (w == static_cast<int>(slab.bitmap.size()) - 1) {
                    uint32_t tail_bits = slots_per_slab_ % 64u;
                    if (tail_bits != 0) word &= ((1ULL << tail_bits) - 1ULL);
                }
                if (word != 0ULL) {
                    uint32_t highest = 63u - static_cast<uint32_t>(std::countl_zero(word));
                    st.high_water_slot = s * slots_per_slab_ + static_cast<uint32_t>(w) * 64u + highest + 1;
                    break;
                }
            }
        }
    }
    return st;
}

}  // namespace sillycon
