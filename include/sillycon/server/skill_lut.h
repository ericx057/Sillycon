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

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sillycon {

struct SkillView {
    std::string_view name;
    std::string_view description;
    std::string_view path;
};

struct SkillInput {
    std::string name;
    std::string description;
    std::string path;
};

class SkillLut {
public:
    static std::vector<std::string> default_skill_dirs();
    static SkillLut build(const std::vector<SkillInput>& inputs);
    static SkillLut build_from_dirs(const std::vector<std::string>& dirs);

    [[nodiscard]] std::optional<SkillView> lookup(std::string_view name) const noexcept;
    [[nodiscard]] std::vector<SkillView> find(std::string_view query, size_t limit = 5) const;
    [[nodiscard]] Result<std::string> load_body(std::string_view name, size_t max_bytes = 512 * 1024) const;

    bool upsert(const SkillInput& input);
    bool erase(std::string_view name);
    void reserve(size_t expected_skills);
    void compact();

    [[nodiscard]] std::vector<uint8_t> serialize() const;
    static Result<SkillLut> deserialize(const std::vector<uint8_t>& blob);

    [[nodiscard]] size_t size() const noexcept { return records_.size(); }
    [[nodiscard]] bool empty() const noexcept { return records_.empty(); }
    [[nodiscard]] size_t arena_bytes() const noexcept { return arena_.size(); }
    [[nodiscard]] size_t table_slots() const noexcept { return table_.size(); }

private:
    struct Record {
        uint32_t name_off = 0;
        uint32_t name_len = 0;
        uint32_t desc_off = 0;
        uint32_t desc_len = 0;
        uint32_t path_off = 0;
        uint32_t path_len = 0;
        uint64_t name_hash = 0;
    };

    struct Slot {
        uint64_t hash = 0;
        uint32_t record_idx = 0;
        uint32_t pad = 0;
    };

    // Flat open-addressed trigram table -> CSR posting slice for sub-linear find().
    struct TrigramSlot {
        uint32_t key = 0;       // 0 = empty; valid 24-bit trigram packed with bit 24 set
        uint32_t post_off = 0;
        uint32_t post_len = 0;
    };

    [[nodiscard]] SkillView view_for(const Record& rec) const noexcept;
    void rehash(size_t new_slot_count);
    void maybe_compact();
    void rebuild_trigram_index();
    [[nodiscard]] const TrigramSlot* lookup_trigram(uint32_t key) const noexcept;

    std::vector<Record> records_;
    std::vector<Slot> table_;
    std::vector<uint8_t> arena_;
    size_t dead_arena_bytes_ = 0;
    std::vector<TrigramSlot> trigram_table_;
    std::vector<uint32_t> trigram_postings_;
    bool trigram_valid_ = false;
};

}  // namespace sillycon
