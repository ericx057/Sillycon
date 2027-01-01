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

#include "sillycon/runtime/kv_cache.h"

#include <algorithm>
#include <bit>
#include <cstring>

namespace sillycon {

uint64_t PagedKVCache::hash_block(uint64_t parent_hash, const uint32_t* tokens, uint32_t count) {
    uint64_t h = parent_hash ^ 14695981039346656037ULL;
    for (uint32_t i = 0; i < count; ++i) {
        h ^= static_cast<uint64_t>(tokens[i]) + 0x9e3779b97f4a7c15ULL;
        h *= 1099511628211ULL;
    }
    return h;
}

Result<std::unique_ptr<PagedKVCache>> PagedKVCache::create(
    std::shared_ptr<MetalDevice> device,
    const KvCacheConfig& config) {
    if (!device) return err("PagedKVCache requires valid MetalDevice");
    if (config.num_layers == 0 || config.num_kv_heads == 0 || config.head_dim == 0 ||
        config.page_size == 0 || config.max_pages == 0) {
        return err("Invalid zero dimension in KvCacheConfig");
    }

    auto cache = std::unique_ptr<PagedKVCache>(new PagedKVCache());
    cache->cfg_ = config;
    cache->device_ = device;
    cache->page_pow2_ = (config.page_size & (config.page_size - 1u)) == 0u;
    cache->page_shift_ = cache->page_pow2_ ? static_cast<uint32_t>(std::countr_zero(config.page_size)) : 0u;

    size_t elem_bytes = (config.kv_dtype == DType::FP8_E4M3) ? 1 : 2;
    size_t page_elems = static_cast<size_t>(config.page_size) * config.num_kv_heads * config.head_dim;
    size_t layer_bytes = page_elems * elem_bytes * config.max_pages;
    size_t scale_layer_bytes = static_cast<size_t>(config.page_size) * config.num_kv_heads * sizeof(uint16_t) * config.max_pages;

    cache->slot_alloc_ = std::make_unique<FirstSlotAllocator>(
        device, 256, std::max<uint32_t>(config.max_pages, 64), static_cast<size_t>(std::max<uint32_t>(config.max_pages, 64)) * 256);
    cache->gc_ = std::make_unique<JitGarbageCollector>(*cache->slot_alloc_, 2);
    cache->slot_refcounts_.assign(config.max_pages, 0);
    cache->slot_prefix_hash_.assign(config.max_pages, 0);
    cache->slot_has_prefix_.assign(config.max_pages, 0);
    cache->lru_prev_.assign(config.max_pages, kInvalidSlot);
    cache->lru_next_.assign(config.max_pages, kInvalidSlot);
    cache->in_lru_.assign(config.max_pages, 0);
    const size_t table_cap = std::bit_ceil(std::max<size_t>(64, static_cast<size_t>(config.max_pages) * 2));
    cache->prefix_table_.assign(table_cap, PrefixEntry{});
    cache->prefix_mask_ = table_cap - 1;

    cache->k_layers_.reserve(config.num_layers);
    cache->v_layers_.reserve(config.num_layers);
    for (uint32_t l = 0; l < config.num_layers; ++l) {
        auto kb = device->alloc_shared(layer_bytes, true);
        if (!kb) return kb.error();
        auto vb = device->alloc_shared(layer_bytes, true);
        if (!vb) return vb.error();
        cache->k_layers_.push_back(std::move(kb.value()));
        cache->v_layers_.push_back(std::move(vb.value()));

        if (config.kv_dtype == DType::FP8_E4M3) {
            auto ks = device->alloc_shared(scale_layer_bytes, true);
            if (!ks) return ks.error();
            auto vs = device->alloc_shared(scale_layer_bytes, true);
            if (!vs) return vs.error();
            cache->k_scales_.push_back(std::move(ks.value()));
            cache->v_scales_.push_back(std::move(vs.value()));
        }
    }
    return cache;
}

uint32_t PagedKVCache::prefix_find(uint64_t hash) const noexcept {
    if (prefix_table_.empty()) return kInvalidSlot;
    size_t idx = static_cast<size_t>(hash) & prefix_mask_;
    while (prefix_table_[idx].used) {
        if (prefix_table_[idx].hash == hash) return prefix_table_[idx].slot;
        idx = (idx + 1) & prefix_mask_;
    }
    return kInvalidSlot;
}

void PagedKVCache::prefix_insert(uint64_t hash, uint32_t slot) noexcept {
    size_t idx = static_cast<size_t>(hash) & prefix_mask_;
    while (prefix_table_[idx].used) {
        if (prefix_table_[idx].hash == hash) {
            prefix_table_[idx].slot = slot;
            return;
        }
        idx = (idx + 1) & prefix_mask_;
    }
    prefix_table_[idx] = PrefixEntry{hash, slot, 1};
}

void PagedKVCache::prefix_erase(uint64_t hash) noexcept {
    size_t idx = static_cast<size_t>(hash) & prefix_mask_;
    while (prefix_table_[idx].used) {
        if (prefix_table_[idx].hash == hash) {
            size_t hole = idx;
            size_t cur = (hole + 1) & prefix_mask_;
            while (prefix_table_[cur].used) {
                const size_t home = static_cast<size_t>(prefix_table_[cur].hash) & prefix_mask_;
                const size_t dist_cur = (cur - home) & prefix_mask_;
                const size_t dist_hole = (hole - home) & prefix_mask_;
                if (dist_hole < dist_cur) {
                    prefix_table_[hole] = prefix_table_[cur];
                    hole = cur;
                }
                cur = (cur + 1) & prefix_mask_;
            }
            prefix_table_[hole].used = 0;
            return;
        }
        idx = (idx + 1) & prefix_mask_;
    }
}

void PagedKVCache::lru_push_back(uint32_t slot) noexcept {
    if (in_lru_[slot]) return;
    lru_prev_[slot] = lru_tail_;
    lru_next_[slot] = kInvalidSlot;
    if (lru_tail_ != kInvalidSlot) lru_next_[lru_tail_] = slot;
    else lru_head_ = slot;
    lru_tail_ = slot;
    in_lru_[slot] = 1;
}

void PagedKVCache::lru_unlink(uint32_t slot) noexcept {
    if (!in_lru_[slot]) return;
    const uint32_t p = lru_prev_[slot];
    const uint32_t n = lru_next_[slot];
    if (p != kInvalidSlot) lru_next_[p] = n;
    else lru_head_ = n;
    if (n != kInvalidSlot) lru_prev_[n] = p;
    else lru_tail_ = p;
    lru_prev_[slot] = kInvalidSlot;
    lru_next_[slot] = kInvalidSlot;
    in_lru_[slot] = 0;
}

BufferView PagedKVCache::k_scales(uint32_t layer) const {
    if (layer < k_scales_.size()) return {&k_scales_[layer], 0};
    return {};
}

BufferView PagedKVCache::v_scales(uint32_t layer) const {
    if (layer < v_scales_.size()) return {&v_scales_[layer], 0};
    return {};
}

Result<void> PagedKVCache::create_sequence(uint64_t seq_id) {
    if (sequences_.find(seq_id) != sequences_.end()) {
        return err("Sequence already exists in PagedKVCache");
    }
    SequenceKvState st;
    st.seq_id = seq_id;
    sequences_.emplace(seq_id, std::move(st));
    return ok();
}

Result<uint32_t> PagedKVCache::match_prefix_and_allocate(uint64_t seq_id,
                                                         const std::vector<uint32_t>& prompt_tokens,
                                                         uint64_t epoch) {
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) {
        auto cr = create_sequence(seq_id);
        if (!cr) return cr.error();
        it = sequences_.find(seq_id);
    }

    auto& seq = it->second;
    last_seq_id_ = seq_id;
    last_seq_ptr_ = &seq;
    uint32_t matched_tokens = 0;
    if (cfg_.enable_prefix_cache && prompt_tokens.size() > cfg_.page_size) {
        uint64_t running_hash = 0;
        uint32_t full_blocks = page_pow2_
            ? static_cast<uint32_t>((prompt_tokens.size() - 1) >> page_shift_)
            : static_cast<uint32_t>((prompt_tokens.size() - 1) / cfg_.page_size);
        for (uint32_t b = 0; b < full_blocks; ++b) {
            uint64_t h = hash_block(running_hash, prompt_tokens.data() + b * cfg_.page_size, cfg_.page_size);
            uint32_t slot = prefix_find(h);
            if (slot == kInvalidSlot) break;
            if (slot_refcounts_[slot] == 1) lru_unlink(slot);
            ++slot_refcounts_[slot];
            seq.block_slots.push_back(slot);
            seq.block_hashes.push_back(h);
            running_hash = h;
            matched_tokens += cfg_.page_size;
            ++prefix_hits_;
        }
    }
    seq.seq_len = matched_tokens;
    auto cap = ensure_capacity(seq_id, static_cast<uint32_t>(prompt_tokens.size()), epoch);
    if (!cap) {
        release_sequence(seq_id, 0);
        return cap.error();
    }
    return matched_tokens;
}

bool PagedKVCache::evict_idle_prefix_slot(uint64_t epoch) {
    // O(1) true LRU eviction from the head of the idle prefix slot list.
    const uint32_t slot = lru_head_;
    if (slot == kInvalidSlot) return false;
    lru_unlink(slot);
    if (slot_has_prefix_[slot]) {
        prefix_erase(slot_prefix_hash_[slot]);
        slot_has_prefix_[slot] = 0;
        slot_prefix_hash_[slot] = 0;
    }
    slot_refcounts_[slot] = 0;
    slot_alloc_->free_slot(slot, epoch);
    return true;
}

Result<void> PagedKVCache::ensure_capacity(uint64_t seq_id, uint32_t new_total_tokens, uint64_t epoch) {
    SequenceKvState* seq_ptr = (seq_id == last_seq_id_ && last_seq_ptr_ != nullptr) ? last_seq_ptr_ : nullptr;
    if (!seq_ptr) {
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) [[unlikely]] return err("Unknown sequence in ensure_capacity");
        seq_ptr = &it->second;
        last_seq_id_ = seq_id;
        last_seq_ptr_ = seq_ptr;
    }
    auto& seq = *seq_ptr;
    uint32_t blocks_needed = page_pow2_
        ? ((new_total_tokens + cfg_.page_size - 1u) >> page_shift_)
        : ((new_total_tokens + cfg_.page_size - 1u) / cfg_.page_size);
    if (seq.block_slots.size() >= blocks_needed) [[likely]] return ok();
    while (seq.block_slots.size() < blocks_needed) {
        auto h = slot_alloc_->allocate_first_slot(epoch);
        if ((!h || h.value().slot_id >= cfg_.max_pages) && evict_idle_prefix_slot(epoch)) [[unlikely]] {
            if (h) slot_alloc_->free_slot(h.value().slot_id, epoch);
            h = slot_alloc_->allocate_first_slot(epoch);
        }
        if (!h) [[unlikely]] return err("PagedKVCache out of KV page slots");
        uint32_t slot = h.value().slot_id;
        if (slot >= cfg_.max_pages) [[unlikely]] {
            slot_alloc_->free_slot(slot, epoch);
            return err("PagedKVCache max_pages limit reached");
        }
        slot_refcounts_[slot] = 1;
        seq.block_slots.push_back(slot);
        seq.block_hashes.push_back(0);
    }
    return ok();
}

void PagedKVCache::commit_tokens(uint64_t seq_id, const std::vector<uint32_t>& all_tokens) {
    SequenceKvState* seq_ptr = (seq_id == last_seq_id_ && last_seq_ptr_ != nullptr) ? last_seq_ptr_ : nullptr;
    if (!seq_ptr) {
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) [[unlikely]] return;
        seq_ptr = &it->second;
        last_seq_id_ = seq_id;
        last_seq_ptr_ = seq_ptr;
    }
    auto& seq = *seq_ptr;
    seq.seq_len = static_cast<uint32_t>(all_tokens.size());
    if (!cfg_.enable_prefix_cache) [[unlikely]] return;

    uint32_t full_blocks = page_pow2_
        ? static_cast<uint32_t>(all_tokens.size() >> page_shift_)
        : static_cast<uint32_t>(all_tokens.size() / cfg_.page_size);
    uint32_t limit = std::min<uint32_t>(full_blocks, static_cast<uint32_t>(seq.block_slots.size()));
    if (seq.committed_blocks >= limit) [[likely]] return;
    uint64_t running_hash = (seq.committed_blocks > 0 && seq.committed_blocks <= seq.block_hashes.size())
        ? seq.block_hashes[seq.committed_blocks - 1]
        : 0;
    for (uint32_t b = seq.committed_blocks; b < limit; ++b) {
        if (seq.block_hashes[b] != 0) {
            running_hash = seq.block_hashes[b];
            seq.committed_blocks = b + 1;
            continue;
        }
        uint64_t h = hash_block(running_hash, all_tokens.data() + b * cfg_.page_size, cfg_.page_size);
        running_hash = h;
        uint32_t slot = seq.block_slots[b];
        if (prefix_find(h) == kInvalidSlot) {
            prefix_insert(h, slot);
            slot_prefix_hash_[slot] = h;
            slot_has_prefix_[slot] = 1;
            ++slot_refcounts_[slot];
        }
        seq.block_hashes[b] = h;
        seq.committed_blocks = b + 1;
    }
}

void PagedKVCache::decrement_slot_ref(uint32_t slot_id, uint64_t retire_fence) {
    if (slot_id >= slot_refcounts_.size() || slot_refcounts_[slot_id] == 0) return;
    --slot_refcounts_[slot_id];
    if (slot_refcounts_[slot_id] == 1 && slot_has_prefix_[slot_id]) {
        // Slot is now owned solely by prefix cache: insert at MRU tail for O(1) LRU eviction.
        lru_push_back(slot_id);
        return;
    }
    if (slot_refcounts_[slot_id] == 0) {
        lru_unlink(slot_id);
        if (slot_has_prefix_[slot_id]) {
            prefix_erase(slot_prefix_hash_[slot_id]);
            slot_has_prefix_[slot_id] = 0;
            slot_prefix_hash_[slot_id] = 0;
        }
        gc_->defer_free(slot_id, retire_fence);
    }
}

void PagedKVCache::rollback_sequence(uint64_t seq_id, uint32_t new_seq_len, uint64_t retire_fence) {
    SequenceKvState* seq_ptr = (seq_id == last_seq_id_ && last_seq_ptr_ != nullptr) ? last_seq_ptr_ : nullptr;
    if (!seq_ptr) {
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) return;
        seq_ptr = &it->second;
    }
    auto& seq = *seq_ptr;
    if (new_seq_len >= seq.seq_len) return;
    seq.seq_len = new_seq_len;
    uint32_t keep_blocks = page_pow2_
        ? ((new_seq_len + cfg_.page_size - 1u) >> page_shift_)
        : ((new_seq_len + cfg_.page_size - 1u) / cfg_.page_size);
    uint32_t full_kept = page_pow2_ ? (new_seq_len >> page_shift_) : (new_seq_len / cfg_.page_size);
    if (seq.committed_blocks > full_kept) seq.committed_blocks = full_kept;
    while (seq.block_slots.size() > keep_blocks) {
        uint32_t slot = seq.block_slots.back();
        seq.block_slots.pop_back();
        seq.block_hashes.pop_back();
        decrement_slot_ref(slot, retire_fence);
    }
}

void PagedKVCache::release_sequence(uint64_t seq_id, uint64_t retire_fence) {
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) [[unlikely]] return;
    if (last_seq_id_ == seq_id) {
        last_seq_id_ = UINT64_MAX;
        last_seq_ptr_ = nullptr;
    }
    for (uint32_t slot : it->second.block_slots) {
        decrement_slot_ref(slot, retire_fence);
    }
    sequences_.erase(it);
}

size_t PagedKVCache::gc_collect(uint64_t completed_fence, bool aggressive) {
    return gc_->collect(completed_fence, aggressive);
}

const SequenceKvState* PagedKVCache::get_sequence(uint64_t seq_id) const {
    if (seq_id == last_seq_id_ && last_seq_ptr_ != nullptr) [[likely]] {
        return last_seq_ptr_;
    }
    auto it = sequences_.find(seq_id);
    if (it == sequences_.end()) [[unlikely]] return nullptr;
    last_seq_id_ = seq_id;
    last_seq_ptr_ = const_cast<SequenceKvState*>(&it->second);
    return &it->second;
}

}  // namespace sillycon
