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

#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace sillycon {

template <typename T>
class RingBuffer {
public:
    explicit RingBuffer(size_t min_capacity = 256)
        : capacity_(next_power_of_two(min_capacity)),
          mask_(capacity_ - 1),
          storage_(new Slot[capacity_]) {}

    ~RingBuffer() {
        clear();
    }

    RingBuffer(const RingBuffer&) = delete;
    RingBuffer& operator=(const RingBuffer&) = delete;

    RingBuffer(RingBuffer&& other) noexcept
        : capacity_(other.capacity_),
          mask_(other.mask_),
          storage_(std::move(other.storage_)),
          head_(other.head_),
          tail_(other.tail_) {
        other.capacity_ = 0;
        other.mask_ = 0;
        other.head_ = 0;
        other.tail_ = 0;
    }

    RingBuffer& operator=(RingBuffer&& other) noexcept {
        if (this != &other) {
            clear();
            capacity_ = other.capacity_;
            mask_ = other.mask_;
            storage_ = std::move(other.storage_);
            head_ = other.head_;
            tail_ = other.tail_;
            other.capacity_ = 0;
            other.mask_ = 0;
            other.head_ = 0;
            other.tail_ = 0;
        }
        return *this;
    }

    bool try_push(T&& value) {
        if (full()) return false;
        std::construct_at(slot_ptr(tail_ & mask_), std::move(value));
        ++tail_;
        return true;
    }

    bool try_push(const T& value) {
        if (full()) return false;
        std::construct_at(slot_ptr(tail_ & mask_), value);
        ++tail_;
        return true;
    }

    T* peek_front() {
        if (empty()) return nullptr;
        return slot_ptr(head_ & mask_);
    }

    const T* peek_front() const {
        if (empty()) return nullptr;
        return slot_ptr(head_ & mask_);
    }

    bool try_pop(T& out) {
        if (empty()) return false;
        T* ptr = slot_ptr(head_ & mask_);
        out = std::move(*ptr);
        std::destroy_at(ptr);
        ++head_;
        return true;
    }

    bool pop_front() {
        if (empty()) return false;
        std::destroy_at(slot_ptr(head_ & mask_));
        ++head_;
        return true;
    }

    void clear() {
        if constexpr (std::is_trivially_destructible_v<T>) {
            head_ = tail_;
            return;
        }
        while (!empty()) {
            std::destroy_at(slot_ptr(head_ & mask_));
            ++head_;
        }
    }

    [[nodiscard]] bool empty() const { return head_ == tail_; }
    [[nodiscard]] bool full() const { return (tail_ - head_) >= capacity_; }
    [[nodiscard]] size_t size() const { return tail_ - head_; }
    [[nodiscard]] size_t capacity() const { return capacity_; }

private:
    struct alignas(T) Slot {
        std::byte bytes[sizeof(T)];
    };

    static size_t next_power_of_two(size_t n) {
        if (n <= 1) return 2;
        return std::bit_ceil(n);
    }

    T* slot_ptr(size_t index) {
        return std::launder(reinterpret_cast<T*>(storage_[index].bytes));
    }

    const T* slot_ptr(size_t index) const {
        return std::launder(reinterpret_cast<const T*>(storage_[index].bytes));
    }

    size_t capacity_ = 0;
    size_t mask_ = 0;
    std::unique_ptr<Slot[]> storage_;
    alignas(64) size_t head_ = 0;
    alignas(64) size_t tail_ = 0;
};

}  // namespace sillycon
