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

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "sillycon/metal/device.h"

#include <algorithm>
#include <utility>

namespace sillycon {

MetalBuffer::~MetalBuffer() {
    release();
}

MetalBuffer::MetalBuffer(MetalBuffer&& other) noexcept
    : handle_(other.handle_), cpu_ptr_(other.cpu_ptr_), size_bytes_(other.size_bytes_) {
    other.handle_ = nullptr;
    other.cpu_ptr_ = nullptr;
    other.size_bytes_ = 0;
}

MetalBuffer& MetalBuffer::operator=(MetalBuffer&& other) noexcept {
    if (this != &other) {
        release();
        handle_ = other.handle_;
        cpu_ptr_ = other.cpu_ptr_;
        size_bytes_ = other.size_bytes_;
        other.handle_ = nullptr;
        other.cpu_ptr_ = nullptr;
        other.size_bytes_ = 0;
    }
    return *this;
}

void MetalBuffer::release() {
    if (handle_ != nullptr) {
        CFRelease(handle_);
        handle_ = nullptr;
        cpu_ptr_ = nullptr;
        size_bytes_ = 0;
    }
}

MetalBuffer MetalBuffer::from_retained_handle(void* retained_mtl_buffer, void* cpu_ptr, size_t size_bytes) {
    MetalBuffer buf;
    buf.handle_ = retained_mtl_buffer;
    buf.cpu_ptr_ = cpu_ptr;
    buf.size_bytes_ = size_bytes;
    return buf;
}

MetalDevice::~MetalDevice() {
    if (queue_ != nullptr) {
        CFRelease(queue_);
        queue_ = nullptr;
    }
    if (device_ != nullptr) {
        CFRelease(device_);
        device_ = nullptr;
    }
}

Result<std::shared_ptr<MetalDevice>> MetalDevice::create() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            return err("No Apple Silicon Metal device available");
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            return err("Failed to create Metal command queue");
        }

        auto instance = std::shared_ptr<MetalDevice>(new MetalDevice());
        instance->device_ = (__bridge_retained void*)dev;
        instance->queue_ = (__bridge_retained void*)queue;
        instance->info_.name = [dev.name UTF8String];
        instance->info_.has_unified_memory = dev.hasUnifiedMemory;
        instance->info_.recommended_max_working_set_bytes =
            static_cast<size_t>(dev.recommendedMaxWorkingSetSize);
        instance->info_.max_threadgroup_memory_bytes =
            static_cast<size_t>(dev.maxThreadgroupMemoryLength);
        instance->info_.max_buffer_length = static_cast<size_t>(dev.maxBufferLength);
        return instance;
    }
}

Result<MetalBuffer> MetalDevice::alloc_shared(size_t bytes, bool untracked) const {
    if (bytes == 0) return err("Cannot allocate zero-byte Metal buffer");
    if (bytes > info_.max_buffer_length) {
        return err("Requested Metal buffer exceeds maxBufferLength");
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        if (untracked) {
            opts |= MTLResourceHazardTrackingModeUntracked;
        }
        id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:opts];
        if (!buf) {
            return err("MTLDevice newBufferWithLength failed");
        }
        void* ptr = [buf contents];
        void* retained = (__bridge_retained void*)buf;
        return MetalBuffer::from_retained_handle(retained, ptr, bytes);
    }
}

Result<MetalBuffer> MetalDevice::wrap_nocopy(void* page_aligned_ptr, size_t bytes,
                                             std::function<void()> on_release) const {
    if (!page_aligned_ptr || bytes == 0) {
        return err("Invalid pointer or size for zero-copy Metal buffer");
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_;
        MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        auto cb = on_release ? std::make_shared<std::function<void()>>(std::move(on_release)) : nullptr;
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:page_aligned_ptr
                                                   length:bytes
                                                  options:opts
                                              deallocator:^(void*, NSUInteger) {
                                                  if (cb && *cb) {
                                                      (*cb)();
                                                  }
                                              }];
        if (!buf) {
            return err("MTLDevice newBufferWithBytesNoCopy failed");
        }
        void* retained = (__bridge_retained void*)buf;
        return MetalBuffer::from_retained_handle(retained, page_aligned_ptr, bytes);
    }
}

bool MetalDevice::set_purgeable(const MetalBuffer& buffer, PurgeableState state) const {
    if (!buffer.valid()) return false;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer.raw_handle();
        MTLPurgeableState mtl_state = MTLPurgeableStateKeepCurrent;
        switch (state) {
            case PurgeableState::KeepCurrent: mtl_state = MTLPurgeableStateKeepCurrent; break;
            case PurgeableState::NonVolatile: mtl_state = MTLPurgeableStateNonVolatile; break;
            case PurgeableState::Volatile: mtl_state = MTLPurgeableStateVolatile; break;
            case PurgeableState::Empty: mtl_state = MTLPurgeableStateEmpty; break;
        }
        MTLPurgeableState prev = [buf setPurgeableState:mtl_state];
        return prev != MTLPurgeableStateEmpty || state != PurgeableState::NonVolatile;
    }
}

uint64_t MetalDevice::next_fence_id() {
    return next_fence_.fetch_add(1, std::memory_order_acq_rel);
}

void MetalDevice::mark_fence_completed(uint64_t fence_id) {
    uint64_t cur = completed_fence_.load(std::memory_order_acquire);
    while (fence_id > cur &&
           !completed_fence_.compare_exchange_weak(cur, fence_id, std::memory_order_acq_rel)) {
    }
}

uint64_t MetalDevice::completed_fence() const {
    return completed_fence_.load(std::memory_order_acquire);
}

void MetalDevice::synchronize_all() const {
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

}  // namespace sillycon
