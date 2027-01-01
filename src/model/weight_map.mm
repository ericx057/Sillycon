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

#include "weight_map.h"

#include <algorithm>
#include <atomic>
#include <dispatch/dispatch.h>
#include <sys/mman.h>
#include <unistd.h>

namespace sillycon {

namespace {

struct Chunk {
    uint64_t start;
    uint64_t end;
};

}  // namespace

Result<std::vector<id<MTLBuffer>>> map_gguf_weights(id<MTLDevice> device, const GgufFile& file) {
    std::vector<id<MTLBuffer>> buffers;
    const uint64_t page = uint64_t(getpagesize());
    const uint64_t max_len = std::min<uint64_t>(device.maxBufferLength, 2ull << 30) / page * page;
    std::vector<const GgufTensor*> sorted;
    for (const auto& [name, t] : file.tensors()) {
        if (t.split_index == 0 && name != "per_layer_token_embd.weight") sorted.push_back(&t);
    }
    std::sort(sorted.begin(), sorted.end(), [](auto* a, auto* b) { return a->file_offset < b->file_offset; });

    std::vector<Chunk> chunks;
    constexpr uint64_t kMaxGap = 4ull << 20;
    for (const auto* t : sorted) {
        const uint64_t t_end = t->file_offset + t->size_bytes;
        if (!chunks.empty() && t->file_offset <= chunks.back().end + kMaxGap && t_end - chunks.back().start <= max_len) {
            chunks.back().end = std::max(chunks.back().end, t_end);
            continue;
        }
        const uint64_t start = t->file_offset / page * page;
        if (t_end - start > max_len) return err("tensor larger than maxBufferLength: " + t->name);
        chunks.push_back({start, t_end});
    }

    const uint64_t mapped = (file.size() + page - 1) / page * page;
    for (const auto& c : chunks) {
        const uint64_t len = std::min((c.end - c.start + page - 1) / page * page, mapped - c.start);
        void* ptr = const_cast<uint8_t*>(file.data()) + c.start;
        madvise(ptr, len, MADV_WILLNEED);
        id<MTLBuffer> b = [device newBufferWithBytesNoCopy:ptr
                                                    length:len
                                                   options:MTLResourceStorageModeShared |
                                                           MTLResourceHazardTrackingModeUntracked
                                               deallocator:nil];
        if (!b) return err("failed to wrap weight chunk as Metal buffer");
        buffers.push_back(b);
    }

    const uint8_t* base = file.data();
    constexpr uint64_t kParallelThreshold = 4ull << 20;
    for (const auto& c : chunks) {
        const uint64_t c_size = c.end - c.start;
        if (c_size >= kParallelThreshold) {
            const size_t n_stripes = 8;
            const uint64_t stripe = ((c_size + n_stripes - 1) / n_stripes + page - 1) / page * page;
            std::atomic<uint8_t> acc{0};
            std::atomic<uint8_t>* acc_ptr = &acc;
            const uint64_t c_start = c.start;
            const uint64_t c_end = c.end;
            dispatch_apply(n_stripes, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t s) {
                const uint64_t beg = c_start + uint64_t(s) * stripe;
                const uint64_t end = std::min(c_end, beg + stripe);
                uint8_t local = 0;
                for (uint64_t off = beg; off < end; off += page) local ^= base[off];
                acc_ptr->fetch_xor(local, std::memory_order_relaxed);
            });
            (void)acc.load(std::memory_order_relaxed);
        } else {
            volatile uint8_t sink = 0;
            for (uint64_t off = c.start; off < c.end; off += page) sink ^= base[off];
            (void)sink;
        }
    }
    return buffers;
}

Result<TensorRef> bind_tensor(const GgufFile& file, const std::vector<id<MTLBuffer>>& buffers, const std::string& name,
                              std::initializer_list<uint32_t> allowed, bool required) {
    auto t = file.tensor(name);
    if (!t) {
        if (!required) return TensorRef{};
        return t.error();
    }
    const GgufTensor& g = *t.value();
    if (g.split_index != 0) {
        return err(name + ": split tensor not mapped to GPU");
    }
    const uint32_t type = uint32_t(g.type);
    uint64_t allowed_mask = 0;
    bool type_ok = false;
    for (uint32_t a : allowed) {
        if (a < 64u) allowed_mask |= (1ULL << a);
        else if (a == type) type_ok = true;
    }
    if (type < 64u) type_ok = ((allowed_mask >> type) & 1ULL) != 0ULL;
    if (!type_ok) {
        return err(name + ": unsupported tensor type " + std::to_string(type));
    }
    // buffers from map_gguf_weights are sorted by file_offset: O(log B) binary search with safe linear fallback.
    const uint8_t* fbase = file.data();
    const uint64_t g_off = g.file_offset;
    const uint64_t g_end = g_off + g.size_bytes;
    if (!buffers.empty()) {
        size_t lo = 0, hi = buffers.size();
        while (lo + 1 < hi) {
            const size_t mid = lo + ((hi - lo) >> 1);
            const uint64_t mstart = uint64_t(static_cast<const uint8_t*>(buffers[mid].contents) - fbase);
            if (g_off >= mstart) lo = mid;
            else hi = mid;
        }
        id<MTLBuffer> b = buffers[lo];
        const uint64_t start = uint64_t(static_cast<const uint8_t*>(b.contents) - fbase);
        if (g_off >= start && g_end <= start + b.length) {
            return TensorRef{b.gpuAddress + (g_off - start), type, g.dims, g.size_bytes};
        }
    }
    for (id<MTLBuffer> b : buffers) {
        const uint64_t start = uint64_t(static_cast<const uint8_t*>(b.contents) - fbase);
        if (g_off >= start && g_end <= start + b.length) {
            return TensorRef{b.gpuAddress + (g_off - start), type, g.dims, g.size_bytes};
        }
    }
    return err(name + ": not covered by any weight buffer");
}


Result<id<MTLResidencySet>> make_residency(id<MTLDevice> device, id<MTLCommandQueue> queue,
                                          const std::vector<id<MTLBuffer>>& buffers) {
    MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
    d.initialCapacity = buffers.size();
    NSError* error = nil;
    id<MTLResidencySet> set = [device newResidencySetWithDescriptor:d error:&error];
    if (!set) return err("failed to create residency set");
    for (id<MTLBuffer> b : buffers) [set addAllocation:b];
    [set commit];
    [set requestResidency];
    [queue addResidencySet:set];
    return set;
}

}  // namespace sillycon
