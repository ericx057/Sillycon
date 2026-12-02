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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace sillycon {

enum class PurgeableState : uint8_t {
    KeepCurrent = 0,
    NonVolatile = 1,
    Volatile = 2,
    Empty = 3
};

class MetalBuffer {
public:
    MetalBuffer() = default;
    ~MetalBuffer();

    MetalBuffer(const MetalBuffer&) = delete;
    MetalBuffer& operator=(const MetalBuffer&) = delete;
    MetalBuffer(MetalBuffer&& other) noexcept;
    MetalBuffer& operator=(MetalBuffer&& other) noexcept;

    [[nodiscard]] bool valid() const { return handle_ != nullptr; }
    [[nodiscard]] void* raw_handle() const { return handle_; }
    [[nodiscard]] void* data() const { return cpu_ptr_; }
    [[nodiscard]] size_t size_bytes() const { return size_bytes_; }

    template <typename T>
    [[nodiscard]] T* as() const {
        return reinterpret_cast<T*>(cpu_ptr_);
    }

    static MetalBuffer from_retained_handle(void* retained_mtl_buffer, void* cpu_ptr, size_t size_bytes);

private:
    void release();

    void* handle_ = nullptr;
    void* cpu_ptr_ = nullptr;
    size_t size_bytes_ = 0;
};

struct MetalDeviceInfo {
    std::string name;
    bool has_unified_memory = false;
    size_t recommended_max_working_set_bytes = 0;
    size_t max_threadgroup_memory_bytes = 0;
    size_t max_buffer_length = 0;
};

class MetalDevice {
public:
    ~MetalDevice();
    MetalDevice(const MetalDevice&) = delete;
    MetalDevice& operator=(const MetalDevice&) = delete;

    static Result<std::shared_ptr<MetalDevice>> create();

    [[nodiscard]] const MetalDeviceInfo& info() const { return info_; }
    [[nodiscard]] void* raw_device() const { return device_; }
    [[nodiscard]] void* raw_queue() const { return queue_; }

    Result<MetalBuffer> alloc_shared(size_t bytes, bool untracked = true) const;
    Result<MetalBuffer> wrap_nocopy(void* page_aligned_ptr, size_t bytes,
                                    std::function<void()> on_release = nullptr) const;

    bool set_purgeable(const MetalBuffer& buffer, PurgeableState state) const;

    uint64_t next_fence_id();
    void mark_fence_completed(uint64_t fence_id);
    [[nodiscard]] uint64_t completed_fence() const;
    void synchronize_all() const;

private:
    MetalDevice() = default;

    void* device_ = nullptr;
    void* queue_ = nullptr;
    MetalDeviceInfo info_;
    std::atomic<uint64_t> next_fence_{1};
    std::atomic<uint64_t> completed_fence_{0};
};

}  // namespace sillycon
