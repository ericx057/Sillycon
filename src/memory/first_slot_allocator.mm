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
      last_word_valid_mask_((slots_per_slab_ % 64u) == 0u ? ~0ULL : ((1ULL << (slots_per_slab_ % 64u)) - 1ULL)),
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

void FirstSlotAllocator::set_slab_nonfull_bit(uint32_t slab_idx, bool has_free) {
    const uint32_t sw = slab_idx >> 6;
    if (sw >= nonfull_slabs_.size()) nonfull_slabs_.resize(sw + 1, 0ULL);
    const uint64_t bit = 1ULL << (slab_idx & 63u);
    if (has_free) nonfull_slabs_[sw] |= bit;
    else nonfull_slabs_[sw] &= ~bit;
}

void FirstSlotAllocator::update_word_summaries(Slab& slab, uint32_t w) const noexcept {
    const uint64_t word = slab.bitmap[w];
    const uint64_t valid_mask = (w + 1u == slab.bitmap.size()) ? last_word_valid_mask_ : ~0ULL;
    const uint32_t l1_idx = w >> 6;
    const uint64_t l1_bit = 1ULL << (w & 63u);
    if (~word != 0ULL) slab.nonfull_l1[l1_idx] |= l1_bit;
    else slab.nonfull_l1[l1_idx] &= ~l1_bit;
    if ((word & valid_mask) != 0ULL) slab.nonempty_l1[l1_idx] |= l1_bit;
    else slab.nonempty_l1[l1_idx] &= ~l1_bit;
}

uint32_t FirstSlotAllocator::find_first_nonfull_slab_locked() const noexcept {
    for (uint32_t sw = 0; sw < nonfull_slabs_.size(); ++sw) {
        if (nonfull_slabs_[sw] != 0ULL) {
            return (sw << 6) | static_cast<uint32_t>(std::countr_zero(nonfull_slabs_[sw]));
        }
    }
    return UINT32_MAX;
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
    const uint32_t words = (slots_per_slab_ + 63u) / 64u;
    slab.bitmap.assign(words, 0ULL);
    if (last_word_valid_mask_ != ~0ULL) {
        slab.bitmap.back() = ~last_word_valid_mask_;
    }
    const uint32_t l1_words = (words + 63u) / 64u;
    slab.nonfull_l1.assign(l1_words, ~0ULL);
    const uint32_t l1_tail = words % 64u;
    if (l1_tail != 0u) {
        slab.nonfull_l1.back() = (1ULL << l1_tail) - 1ULL;
    }
    slab.nonempty_l1.assign(l1_words, 0ULL);
    slab.last_active_epoch = epoch;
    const uint32_t new_idx = static_cast<uint32_t>(slabs_.size());
    slabs_.push_back(std::move(slab));
    set_slab_nonfull_bit(new_idx, true);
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
    if (purged_slabs_ > 0) --purged_slabs_;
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
    uint32_t s = find_first_nonfull_slab_locked();
    if (s == UINT32_MAX) {
        auto grown = grow_slab_locked(epoch);
        if (!grown) [[unlikely]] return grown.error();
        s = static_cast<uint32_t>(slabs_.size() - 1);
    }
    Slab& slab = slabs_[s];
    auto res = ensure_slab_resident_locked(slab, epoch);
    if (!res) [[unlikely]] return res.error();

    // O(1) hierarchical lookup: L1 summary bitmask -> bitmap word -> free slot bit.
    uint32_t w = 0;
    for (uint32_t l1 = 0; l1 < slab.nonfull_l1.size(); ++l1) {
        if (slab.nonfull_l1[l1] != 0ULL) {
            w = (l1 << 6) | static_cast<uint32_t>(std::countr_zero(slab.nonfull_l1[l1]));
            break;
        }
    }
    const uint64_t inv = ~slab.bitmap[w];
    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(inv));
    const uint32_t local_slot = (w << 6) | bit;
    slab.bitmap[w] |= (1ULL << bit);
    update_word_summaries(slab, w);
    ++slab.active_count;
    if (slab.active_count >= slots_per_slab_) {
        set_slab_nonfull_bit(s, false);
    }
    slab.last_active_epoch = epoch;
    ++active_slots_;
    peak_slots_ = std::max(peak_slots_, active_slots_);
    return make_handle_locked(s, local_slot);
}

Result<std::vector<SlotHandle>> FirstSlotAllocator::allocate_contiguous(uint32_t count, uint64_t epoch) {
    if (count == 0 || count > slots_per_slab_) {
        return err("Invalid contiguous slot count requested");
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto find_run_in_slab = [&](uint32_t s, uint32_t& out_start) -> bool {
        const Slab& slab = slabs_[s];
        if (slots_per_slab_ - slab.active_count < count) return false;
        uint32_t run = 0;
        uint32_t run_start = 0;
        const uint32_t words = static_cast<uint32_t>(slab.bitmap.size());
        for (uint32_t w = 0; w < words; ++w) {
            const uint64_t word = slab.bitmap[w];
            if (word == ~0ULL) {
                run = 0;
                continue;
            }
            const uint32_t base = w << 6;
            const uint32_t end = std::min<uint32_t>(base + 64u, slots_per_slab_);
            if (word == 0ULL && end - base == 64u) {
                if (run == 0) run_start = base;
                run += 64u;
                if (run >= count) {
                    out_start = run_start;
                    return true;
                }
                continue;
            }
            for (uint32_t idx = base; idx < end; ++idx) {
                if ((word & (1ULL << (idx & 63u))) == 0ULL) {
                    if (run == 0) run_start = idx;
                    if (++run == count) {
                        out_start = run_start;
                        return true;
                    }
                } else {
                    run = 0;
                }
            }
        }
        return false;
    };

    auto commit_run = [&](uint32_t s, uint32_t run_start) -> Result<std::vector<SlotHandle>> {
        Slab& slab = slabs_[s];
        auto res = ensure_slab_resident_locked(slab, epoch);
        if (!res) return res.error();
        std::vector<SlotHandle> out;
        out.reserve(count);
        for (uint32_t j = 0; j < count; ++j) {
            const uint32_t loc = run_start + j;
            slab.bitmap[loc >> 6] |= (1ULL << (loc & 63u));
            out.push_back(make_handle_locked(s, loc));
        }
        const uint32_t w_first = run_start >> 6;
        const uint32_t w_last = (run_start + count - 1u) >> 6;
        for (uint32_t w = w_first; w <= w_last; ++w) update_word_summaries(slab, w);
        slab.active_count += count;
        if (slab.active_count >= slots_per_slab_) {
            set_slab_nonfull_bit(s, false);
        }
        slab.last_active_epoch = epoch;
        active_slots_ += count;
        peak_slots_ = std::max(peak_slots_, active_slots_);
        return out;
    };

    const uint32_t start_s = find_first_nonfull_slab_locked();
    if (start_s != UINT32_MAX) {
        for (uint32_t s = start_s; s < slabs_.size(); ++s) {
            uint32_t run_start = 0;
            if (find_run_in_slab(s, run_start)) {
                return commit_run(s, run_start);
            }
        }
    }
    auto grown = grow_slab_locked(epoch);
    if (!grown) return grown.error();
    return commit_run(static_cast<uint32_t>(slabs_.size() - 1), 0u);
}

bool FirstSlotAllocator::free_slot_locked(uint32_t slot_id, uint64_t epoch) {
    const uint32_t slab_idx = slot_id / slots_per_slab_;
    const uint32_t local_slot = slot_id % slots_per_slab_;
    if (slab_idx >= slabs_.size()) [[unlikely]] return false;
    Slab& slab = slabs_[slab_idx];
    const uint32_t w = local_slot >> 6;
    const uint64_t mask = 1ULL << (local_slot & 63u);
    uint64_t& word = slab.bitmap[w];
    if ((word & mask) == 0ULL) [[unlikely]] return false;
    const bool was_full = (slab.active_count >= slots_per_slab_);
    word &= ~mask;
    update_word_summaries(slab, w);
    --slab.active_count;
    if (was_full) set_slab_nonfull_bit(slab_idx, true);
    slab.last_active_epoch = epoch;
    --active_slots_;
    return true;
}

bool FirstSlotAllocator::free_slot(uint32_t slot_id, uint64_t epoch) {
    std::lock_guard<std::mutex> lock(mu_);
    return free_slot_locked(slot_id, epoch);
}

size_t FirstSlotAllocator::free_slots_batch(const uint32_t* slot_ids, size_t count, uint64_t epoch) {
    if (count == 0) return 0;
    std::lock_guard<std::mutex> lock(mu_);
    size_t freed = 0;
    for (size_t i = 0; i < count; ++i) {
        if (free_slot_locked(slot_ids[i], epoch)) ++freed;
    }
    return freed;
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
            ++purged_slabs_;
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
    st.purged_slabs = purged_slabs_;
    st.resident_bytes = (slabs_.size() - purged_slabs_) * slab_bytes_;
    st.budget_bytes = max_budget_bytes_;
    // Reverse scan breaks at the highest active slab and finds its highest set bit via L1 summary in O(1).
    for (int s = static_cast<int>(slabs_.size()) - 1; s >= 0; --s) {
        const Slab& slab = slabs_[static_cast<size_t>(s)];
        if (slab.active_count == 0) continue;
        for (int l1 = static_cast<int>(slab.nonempty_l1.size()) - 1; l1 >= 0; --l1) {
            const uint64_t l1w = slab.nonempty_l1[static_cast<size_t>(l1)];
            if (l1w == 0ULL) continue;
            const uint32_t w = (static_cast<uint32_t>(l1) << 6) | (63u - static_cast<uint32_t>(std::countl_zero(l1w)));
            uint64_t word = slab.bitmap[w];
            if (w + 1u == slab.bitmap.size()) word &= last_word_valid_mask_;
            const uint32_t highest = 63u - static_cast<uint32_t>(std::countl_zero(word));
            st.high_water_slot = static_cast<uint32_t>(s) * slots_per_slab_ + (w << 6) + highest + 1u;
            break;
        }
        break;
    }
    return st;
}

}  // namespace sillycon
