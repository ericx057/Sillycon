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

#include "sillycon/model/inkling2.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sillycon {

struct PrefixCacheModelKey {
    uint64_t model_file_size = 0;
    int64_t model_mtime_sec = 0;
    uint32_t kv_cache_type = 0;
    uint32_t n_slots = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim = 0;
    uint32_t conv_len = 0;
    uint32_t n_embd = 0;
};

class DiskPrefixCache {
public:
    static constexpr uint64_t kDefaultMaxBytes = 384ull * 1024ull * 1024ull;

    DiskPrefixCache(std::string dir, uint64_t max_bytes = kDefaultMaxBytes);

    static DiskPrefixCache create_default();

    [[nodiscard]] bool enabled() const noexcept { return max_bytes_ > 0 && !dir_.empty(); }
    [[nodiscard]] const std::string& dir() const noexcept { return dir_; }
    [[nodiscard]] uint64_t max_bytes() const noexcept { return max_bytes_; }

    [[nodiscard]] std::string make_key(const PrefixCacheModelKey& model,
                                       const std::vector<uint32_t>& tokens) const;

    [[nodiscard]] std::optional<Inkling2FullSnapshot> load(const PrefixCacheModelKey& model,
                                                           const std::vector<uint32_t>& expected_tokens) const;

    bool save(const PrefixCacheModelKey& model, const Inkling2FullSnapshot& snap) const;

    void enforce_budget() const;
    [[nodiscard]] uint64_t current_bytes() const;

private:
    std::string dir_;
    uint64_t max_bytes_ = 0;
};

}  // namespace sillycon
