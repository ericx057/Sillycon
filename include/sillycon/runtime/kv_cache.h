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

#include "sillycon/memory/first_slot_allocator.h"
#include "sillycon/memory/jit_gc.h"
#include "sillycon/metal/device.h"
#include "sillycon/metal/kernels.h"
#include "sillycon/types.h"

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace sillycon {

struct KvCacheConfig {
    uint32_t num_layers = 1;
    uint32_t num_kv_heads = 4;
    uint32_t head_dim = 64;
    uint32_t page_size = 16;
    uint32_t max_pages = 512;
    DType kv_dtype = DType::FP16;
    bool enable_prefix_cache = true;
};

struct SequenceKvState {
    uint64_t seq_id = 0;
    std::vector<uint32_t> block_slots;
    std::vector<uint64_t> block_hashes;
    uint32_t seq_len = 0;
    uint32_t committed_blocks = 0;
};

class PagedKVCache {
public:
    static Result<std::unique_ptr<PagedKVCache>> create(
        std::shared_ptr<MetalDevice> device,
        const KvCacheConfig& config);

    Result<void> create_sequence(uint64_t seq_id);
    Result<uint32_t> match_prefix_and_allocate(uint64_t seq_id,
                                               const std::vector<uint32_t>& prompt_tokens,
                                               uint64_t epoch = 0);
    Result<void> ensure_capacity(uint64_t seq_id, uint32_t new_total_tokens, uint64_t epoch = 0);
    void commit_tokens(uint64_t seq_id, const std::vector<uint32_t>& all_tokens);
    void rollback_sequence(uint64_t seq_id, uint32_t new_seq_len, uint64_t retire_fence);
    void release_sequence(uint64_t seq_id, uint64_t retire_fence);
    size_t gc_collect(uint64_t completed_fence, bool aggressive = false);

    [[nodiscard]] const SequenceKvState* get_sequence(uint64_t seq_id) const;
    [[nodiscard]] const KvCacheConfig& config() const { return cfg_; }
    [[nodiscard]] BufferView k_pool(uint32_t layer) const { return {&k_layers_[layer], 0}; }
    [[nodiscard]] BufferView v_pool(uint32_t layer) const { return {&v_layers_[layer], 0}; }
    [[nodiscard]] BufferView k_scales(uint32_t layer) const;
    [[nodiscard]] BufferView v_scales(uint32_t layer) const;
    [[nodiscard]] uint64_t prefix_cache_hits() const { return prefix_hits_; }
    [[nodiscard]] AllocatorStats allocator_stats() const { return slot_alloc_->stats(); }
    [[nodiscard]] GcStats gc_stats() const { return gc_->stats(); }

private:
    static constexpr uint32_t kInvalidSlot = UINT32_MAX;

    struct PrefixEntry {
        uint64_t hash = 0;
        uint32_t slot = kInvalidSlot;
        uint8_t used = 0;
    };

    PagedKVCache() = default;

    static uint64_t hash_block(uint64_t parent_hash, const uint32_t* tokens, uint32_t count);
    void decrement_slot_ref(uint32_t slot_id, uint64_t retire_fence);
    bool evict_idle_prefix_slot(uint64_t epoch);

    // O(1) flat open-addressed prefix hash table (backward-shift deletion, zero heap churn).
    uint32_t prefix_find(uint64_t hash) const noexcept;
    void prefix_insert(uint64_t hash, uint32_t slot) noexcept;
    void prefix_erase(uint64_t hash) noexcept;

    // O(1) intrusive LRU list of idle cached prefix slots (refcount == 1).
    void lru_push_back(uint32_t slot) noexcept;
    void lru_unlink(uint32_t slot) noexcept;

    KvCacheConfig cfg_;
    std::shared_ptr<MetalDevice> device_;
    std::unique_ptr<FirstSlotAllocator> slot_alloc_;
    std::unique_ptr<JitGarbageCollector> gc_;
    std::vector<MetalBuffer> k_layers_;
    std::vector<MetalBuffer> v_layers_;
    std::vector<MetalBuffer> k_scales_;
    std::vector<MetalBuffer> v_scales_;

    std::vector<uint32_t> slot_refcounts_;
    std::vector<uint64_t> slot_prefix_hash_;
    std::vector<uint8_t> slot_has_prefix_;
    std::vector<uint32_t> lru_prev_;
    std::vector<uint32_t> lru_next_;
    std::vector<uint8_t> in_lru_;
    uint32_t lru_head_ = kInvalidSlot;
    uint32_t lru_tail_ = kInvalidSlot;
    std::vector<PrefixEntry> prefix_table_;
    size_t prefix_mask_ = 0;

    std::unordered_map<uint64_t, SequenceKvState> sequences_;
    mutable uint64_t last_seq_id_ = UINT64_MAX;
    mutable SequenceKvState* last_seq_ptr_ = nullptr;
    uint32_t page_shift_ = 0;
    bool page_pow2_ = false;
    uint64_t prefix_hits_ = 0;
};

}  // namespace sillycon
