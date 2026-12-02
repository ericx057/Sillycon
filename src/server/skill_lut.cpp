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

#include "sillycon/server/skill_lut.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <type_traits>
#include <unordered_map>

namespace sillycon {

namespace {

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;
constexpr size_t kMinTableSlots = 16;
constexpr size_t kMaxFrontmatterBytes = 16 * 1024;
constexpr size_t kMinFindLimit = 1;
constexpr size_t kMaxFindLimit = 20;
constexpr uint32_t kFormatVersion = 1;
constexpr char kMagic[4] = {'S', 'L', 'U', 'T'};

struct SerializedHeader {
    char magic[4];
    uint32_t version;
    uint32_t num_records;
    uint32_t num_slots;
    uint32_t arena_bytes;
};

static_assert(sizeof(SerializedHeader) == 20);
static_assert(std::is_trivially_copyable_v<SerializedHeader>);

uint64_t fnv1a_64(std::string_view data) noexcept {
    uint64_t hash = kFnvOffsetBasis;
    for (unsigned char c : data) {
        hash ^= static_cast<uint64_t>(c);
        hash *= kFnvPrime;
    }
    return hash == 0 ? 1ULL : hash;
}

bool is_ascii_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

char to_ascii_lower(char c) noexcept {
    if (c >= 'A' && c <= 'Z') {
        return static_cast<char>(c - 'A' + 'a');
    }
    return c;
}

std::string_view trim_view(std::string_view sv) noexcept {
    size_t start = 0;
    while (start < sv.size() && is_ascii_space(sv[start])) {
        ++start;
    }
    size_t end = sv.size();
    while (end > start && is_ascii_space(sv[end - 1])) {
        --end;
    }
    return sv.substr(start, end - start);
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        out.push_back(to_ascii_lower(c));
    }
    return out;
}

std::vector<std::string_view> split_whitespace(std::string_view sv) {
    std::vector<std::string_view> terms;
    size_t i = 0;
    while (i < sv.size()) {
        while (i < sv.size() && is_ascii_space(sv[i])) {
            ++i;
        }
        size_t start = i;
        while (i < sv.size() && !is_ascii_space(sv[i])) {
            ++i;
        }
        if (i > start) {
            terms.push_back(sv.substr(start, i - start));
        }
    }
    return terms;
}

size_t count_leading_spaces(std::string_view line) noexcept {
    size_t n = 0;
    while (n < line.size() && (line[n] == ' ' || line[n] == '\t')) {
        ++n;
    }
    return n;
}

std::string unquote_yaml_scalar(std::string_view raw) {
    std::string_view v = trim_view(raw);
    if (v.size() >= 2 && v.front() == '"' && v.back() == '"') {
        std::string out;
        out.reserve(v.size() - 2);
        for (size_t i = 1; i + 1 < v.size(); ++i) {
            if (v[i] == '\\' && i + 2 < v.size()) {
                char next = v[++i];
                switch (next) {
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    default: out.push_back(next); break;
                }
            } else {
                out.push_back(v[i]);
            }
        }
        return out;
    }
    if (v.size() >= 2 && v.front() == '\'' && v.back() == '\'') {
        std::string out;
        out.reserve(v.size() - 2);
        for (size_t i = 1; i + 1 < v.size(); ++i) {
            if (v[i] == '\'' && i + 2 < v.size() && v[i + 1] == '\'') {
                out.push_back('\'');
                ++i;
            } else {
                out.push_back(v[i]);
            }
        }
        return out;
    }
    return std::string(v);
}

bool is_block_scalar_indicator(std::string_view val, bool& is_folded) noexcept {
    if (val.empty()) {
        return false;
    }
    char first = val[0];
    if (first != '>' && first != '|') {
        return false;
    }
    size_t idx = 1;
    while (idx < val.size() && (val[idx] == '-' || val[idx] == '+' || (val[idx] >= '1' && val[idx] <= '9'))) {
        ++idx;
    }
    std::string_view rest = trim_view(val.substr(idx));
    if (!rest.empty() && rest[0] != '#') {
        return false;
    }
    is_folded = (first == '>');
    return true;
}

std::vector<std::string_view> split_lines(std::string_view text) {
    std::vector<std::string_view> lines;
    size_t start = 0;
    while (start < text.size()) {
        size_t nl = text.find('\n', start);
        size_t end = (nl == std::string_view::npos) ? text.size() : nl;
        size_t line_end = end;
        if (line_end > start && text[line_end - 1] == '\r') {
            --line_end;
        }
        lines.push_back(text.substr(start, line_end - start));
        if (nl == std::string_view::npos) {
            break;
        }
        start = nl + 1;
    }
    return lines;
}

struct FrontmatterMeta {
    std::string name;
    std::string description;
};

FrontmatterMeta parse_skill_frontmatter(const std::filesystem::path& file_path) {
    FrontmatterMeta meta;
    std::ifstream file(file_path, std::ios::binary);
    if (!file.is_open()) {
        return meta;
    }

    std::string buf(kMaxFrontmatterBytes, '\0');
    file.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const auto bytes_read = static_cast<size_t>(file.gcount());
    buf.resize(bytes_read);

    std::string_view text(buf);
    if (text.size() >= 3 &&
        static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF) {
        text.remove_prefix(3);
    }

    const auto lines = split_lines(text);
    if (lines.empty() || trim_view(lines[0]) != "---") {
        return meta;
    }

    size_t end_line = lines.size();
    for (size_t i = 1; i < lines.size(); ++i) {
        std::string_view trimmed = trim_view(lines[i]);
        if (trimmed == "---" || trimmed == "...") {
            end_line = i;
            break;
        }
    }
    if (end_line == lines.size()) {
        return meta;
    }

    for (size_t i = 1; i < end_line; ++i) {
        std::string_view line = lines[i];
        if (line.empty() || count_leading_spaces(line) > 0) {
            continue;
        }
        size_t colon = line.find(':');
        if (colon == std::string_view::npos) {
            continue;
        }
        std::string_view key = trim_view(line.substr(0, colon));
        if (key != "name" && key != "description") {
            continue;
        }
        std::string_view raw_val = trim_view(line.substr(colon + 1));

        std::string parsed;
        bool is_folded = false;
        if (is_block_scalar_indicator(raw_val, is_folded)) {
            size_t base_indent = std::string_view::npos;
            std::vector<std::string_view> block_lines;
            size_t j = i + 1;
            while (j < end_line) {
                std::string_view next_line = lines[j];
                if (trim_view(next_line).empty()) {
                    block_lines.push_back(std::string_view{});
                    ++j;
                    continue;
                }
                size_t indent = count_leading_spaces(next_line);
                if (indent == 0) {
                    break;
                }
                if (base_indent == std::string_view::npos) {
                    base_indent = indent;
                }
                size_t strip = std::min(indent, base_indent);
                block_lines.push_back(next_line.substr(strip));
                ++j;
            }
            while (!block_lines.empty() && block_lines.back().empty()) {
                block_lines.pop_back();
            }
            if (is_folded) {
                bool prev_blank = false;
                for (size_t k = 0; k < block_lines.size(); ++k) {
                    if (block_lines[k].empty()) {
                        if (!parsed.empty() && !prev_blank) {
                            parsed.push_back('\n');
                        }
                        prev_blank = true;
                    } else {
                        if (!parsed.empty() && !prev_blank) {
                            parsed.push_back(' ');
                        }
                        parsed.append(block_lines[k]);
                        prev_blank = false;
                    }
                }
            } else {
                for (size_t k = 0; k < block_lines.size(); ++k) {
                    if (k > 0) {
                        parsed.push_back('\n');
                    }
                    parsed.append(block_lines[k]);
                }
            }
            parsed = std::string(trim_view(parsed));
            i = j - 1;
        } else if (raw_val.empty()) {
            size_t j = i + 1;
            while (j < end_line) {
                std::string_view next_line = lines[j];
                if (trim_view(next_line).empty()) {
                    ++j;
                    continue;
                }
                if (count_leading_spaces(next_line) == 0) {
                    break;
                }
                if (!parsed.empty()) {
                    parsed.push_back(' ');
                }
                parsed.append(trim_view(next_line));
                ++j;
            }
            i = j - 1;
        } else {
            bool quoted = (raw_val.size() >= 2) &&
                          ((raw_val.front() == '"' && raw_val.back() == '"') ||
                           (raw_val.front() == '\'' && raw_val.back() == '\''));
            parsed = unquote_yaml_scalar(raw_val);
            if (!quoted) {
                size_t j = i + 1;
                while (j < end_line) {
                    std::string_view next_line = lines[j];
                    if (trim_view(next_line).empty() || count_leading_spaces(next_line) == 0) {
                        break;
                    }
                    if (!parsed.empty()) {
                        parsed.push_back(' ');
                    }
                    parsed.append(trim_view(next_line));
                    ++j;
                }
                i = j - 1;
            }
        }

        if (key == "name") {
            meta.name = std::move(parsed);
        } else {
            meta.description = std::move(parsed);
        }
    }

    return meta;
}

bool is_power_of_two(uint32_t value) noexcept {
    return value != 0 && (value & (value - 1)) == 0;
}

}  // namespace

SkillView SkillLut::view_for(const Record& rec) const noexcept {
    const char* base = reinterpret_cast<const char*>(arena_.data());
    return SkillView{
        std::string_view(base + rec.name_off, rec.name_len),
        std::string_view(base + rec.desc_off, rec.desc_len),
        std::string_view(base + rec.path_off, rec.path_len),
    };
}

std::vector<std::string> SkillLut::default_skill_dirs() {
    std::vector<std::string> dirs;
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        std::string home_str(home);
        while (home_str.size() > 1 && home_str.back() == '/') {
            home_str.pop_back();
        }
        dirs.push_back(home_str + "/.agents/skills");
        dirs.push_back(home_str + "/.claude/skills");
    }
    dirs.push_back("./.agents/skills");
    dirs.push_back("./.claude/skills");
    return dirs;
}

SkillLut SkillLut::build(const std::vector<SkillInput>& inputs) {
    SkillLut lut;
    if (inputs.empty()) {
        return lut;
    }

    std::unordered_map<std::string_view, size_t> last_index;
    last_index.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        last_index[inputs[i].name] = i;
    }

    std::vector<size_t> winners;
    winners.reserve(last_index.size());
    size_t total_arena_bytes = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (last_index[inputs[i].name] == i) {
            const size_t entry_bytes =
                inputs[i].name.size() + inputs[i].description.size() + inputs[i].path.size();
            if (total_arena_bytes + entry_bytes > std::numeric_limits<uint32_t>::max()) {
                break;
            }
            total_arena_bytes += entry_bytes;
            winners.push_back(i);
        }
    }

    if (winners.empty()) {
        return lut;
    }

    lut.records_.reserve(winners.size());
    lut.arena_.reserve(total_arena_bytes);

    auto append_bytes = [&](const std::string& str, uint32_t& out_off, uint32_t& out_len) {
        out_off = static_cast<uint32_t>(lut.arena_.size());
        out_len = static_cast<uint32_t>(str.size());
        if (!str.empty()) {
            const auto* ptr = reinterpret_cast<const uint8_t*>(str.data());
            lut.arena_.insert(lut.arena_.end(), ptr, ptr + str.size());
        }
    };

    for (size_t idx : winners) {
        const SkillInput& input = inputs[idx];
        Record rec;
        append_bytes(input.name, rec.name_off, rec.name_len);
        append_bytes(input.description, rec.desc_off, rec.desc_len);
        append_bytes(input.path, rec.path_off, rec.path_len);
        rec.name_hash = fnv1a_64(input.name);
        lut.records_.push_back(rec);
    }

    size_t num_slots = kMinTableSlots;
    while (num_slots < lut.records_.size() * 2) {
        num_slots <<= 1;
    }
    lut.table_.assign(num_slots, Slot{});

    const size_t mask = num_slots - 1;
    for (size_t rec_idx = 0; rec_idx < lut.records_.size(); ++rec_idx) {
        const uint64_t hash = lut.records_[rec_idx].name_hash;
        size_t slot_idx = static_cast<size_t>(hash) & mask;
        while (lut.table_[slot_idx].hash != 0) {
            slot_idx = (slot_idx + 1) & mask;
        }
        lut.table_[slot_idx] = Slot{hash, static_cast<uint32_t>(rec_idx), 0};
    }

    return lut;
}

SkillLut SkillLut::build_from_dirs(const std::vector<std::string>& dirs) {
    std::vector<SkillInput> inputs;

    for (const std::string& dir_str : dirs) {
        std::error_code ec;
        std::filesystem::path dir_path(dir_str);
        if (!std::filesystem::exists(dir_path, ec) || ec ||
            !std::filesystem::is_directory(dir_path, ec) || ec) {
            continue;
        }

        std::vector<std::filesystem::path> skill_files;
        std::filesystem::path direct_skill = dir_path / "SKILL.md";
        if (std::filesystem::is_regular_file(direct_skill, ec) && !ec) {
            skill_files.push_back(direct_skill);
        }

        std::filesystem::directory_iterator it(dir_path, ec);
        if (!ec) {
            for (const auto& entry : it) {
                std::error_code entry_ec;
                if (!entry.is_directory(entry_ec) || entry_ec) {
                    continue;
                }
                std::filesystem::path nested_skill = entry.path() / "SKILL.md";
                if (std::filesystem::is_regular_file(nested_skill, entry_ec) && !entry_ec) {
                    skill_files.push_back(nested_skill);
                }
            }
        }

        std::sort(skill_files.begin(), skill_files.end());

        for (const auto& skill_file : skill_files) {
            FrontmatterMeta meta = parse_skill_frontmatter(skill_file);
            if (meta.name.empty()) {
                meta.name = skill_file.parent_path().filename().string();
            }
            if (meta.name.empty()) {
                continue;
            }
            inputs.push_back(SkillInput{
                std::move(meta.name),
                std::move(meta.description),
                skill_file.string(),
            });
        }
    }

    return build(inputs);
}

std::optional<SkillView> SkillLut::lookup(std::string_view name) const noexcept {
    if (table_.empty()) {
        return std::nullopt;
    }

    const uint64_t hash = fnv1a_64(name);
    const size_t mask = table_.size() - 1;
    size_t idx = static_cast<size_t>(hash) & mask;

    for (size_t probe = 0; probe < table_.size(); ++probe) {
        const Slot& slot = table_[idx];
        if (slot.hash == 0) {
            return std::nullopt;
        }
        if (slot.hash == hash) {
            const Record& rec = records_[slot.record_idx];
            const std::string_view rec_name(
                reinterpret_cast<const char*>(arena_.data() + rec.name_off),
                rec.name_len);
            if (rec_name == name) {
                return view_for(rec);
            }
        }
        idx = (idx + 1) & mask;
    }

    return std::nullopt;
}

void SkillLut::rehash(size_t new_slot_count) {
    size_t num_slots = kMinTableSlots;
    while (num_slots < new_slot_count || num_slots < records_.size() * 2) {
        num_slots <<= 1;
    }
    table_.assign(num_slots, Slot{});
    const size_t mask = num_slots - 1;
    for (size_t rec_idx = 0; rec_idx < records_.size(); ++rec_idx) {
        const uint64_t hash = records_[rec_idx].name_hash;
        size_t slot_idx = static_cast<size_t>(hash) & mask;
        while (table_[slot_idx].hash != 0) {
            slot_idx = (slot_idx + 1) & mask;
        }
        table_[slot_idx] = Slot{hash, static_cast<uint32_t>(rec_idx), 0};
    }
}

void SkillLut::reserve(size_t expected_skills) {
    if (expected_skills == 0) return;
    records_.reserve(expected_skills);
    if (table_.size() < expected_skills * 2) {
        rehash(expected_skills * 2);
    }
}

void SkillLut::compact() {
    if (records_.empty()) {
        arena_.clear();
        dead_arena_bytes_ = 0;
        return;
    }
    size_t live_bytes = 0;
    for (const Record& rec : records_) {
        live_bytes += static_cast<size_t>(rec.name_len) + rec.desc_len + rec.path_len;
    }
    std::vector<uint8_t> fresh;
    fresh.reserve(live_bytes);
    auto copy_slice = [&](uint32_t& off, uint32_t len) {
        const uint32_t new_off = static_cast<uint32_t>(fresh.size());
        if (len > 0) {
            fresh.insert(fresh.end(), arena_.data() + off, arena_.data() + off + len);
        }
        off = new_off;
    };
    for (Record& rec : records_) {
        copy_slice(rec.name_off, rec.name_len);
        copy_slice(rec.desc_off, rec.desc_len);
        copy_slice(rec.path_off, rec.path_len);
    }
    arena_ = std::move(fresh);
    dead_arena_bytes_ = 0;
}

void SkillLut::maybe_compact() {
    if (records_.empty()) {
        arena_.clear();
        dead_arena_bytes_ = 0;
        return;
    }
    if (dead_arena_bytes_ > arena_.size() / 2 && arena_.size() >= 4096) {
        compact();
    }
}

bool SkillLut::upsert(const SkillInput& input) {
    if (input.name.empty()) return false;
    const size_t entry_bytes = input.name.size() + input.description.size() + input.path.size();
    if (arena_.size() + entry_bytes > std::numeric_limits<uint32_t>::max()) {
        compact();
        if (arena_.size() + entry_bytes > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
    }

    auto append_bytes = [&](const std::string& str, uint32_t& out_off, uint32_t& out_len) {
        out_off = static_cast<uint32_t>(arena_.size());
        out_len = static_cast<uint32_t>(str.size());
        if (!str.empty()) {
            const auto* ptr = reinterpret_cast<const uint8_t*>(str.data());
            arena_.insert(arena_.end(), ptr, ptr + str.size());
        }
    };

    const uint64_t hash = fnv1a_64(input.name);
    if (!table_.empty()) {
        const size_t mask = table_.size() - 1;
        size_t idx = static_cast<size_t>(hash) & mask;
        for (size_t probe = 0; probe < table_.size(); ++probe) {
            const Slot& slot = table_[idx];
            if (slot.hash == 0) break;
            if (slot.hash == hash) {
                Record& rec = records_[slot.record_idx];
                const std::string_view rec_name(
                    reinterpret_cast<const char*>(arena_.data() + rec.name_off), rec.name_len);
                if (rec_name == input.name) {
                    dead_arena_bytes_ += static_cast<size_t>(rec.name_len) + rec.desc_len + rec.path_len;
                    append_bytes(input.name, rec.name_off, rec.name_len);
                    append_bytes(input.description, rec.desc_off, rec.desc_len);
                    append_bytes(input.path, rec.path_off, rec.path_len);
                    maybe_compact();
                    return false;
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    if (table_.empty() || (records_.size() + 1) * 2 > table_.size()) {
        rehash(table_.empty() ? kMinTableSlots : table_.size() * 2);
    }

    Record rec;
    append_bytes(input.name, rec.name_off, rec.name_len);
    append_bytes(input.description, rec.desc_off, rec.desc_len);
    append_bytes(input.path, rec.path_off, rec.path_len);
    rec.name_hash = hash;

    const uint32_t rec_idx = static_cast<uint32_t>(records_.size());
    records_.push_back(rec);

    const size_t mask = table_.size() - 1;
    size_t idx = static_cast<size_t>(hash) & mask;
    while (table_[idx].hash != 0) {
        idx = (idx + 1) & mask;
    }
    table_[idx] = Slot{hash, rec_idx, 0};
    return true;
}

bool SkillLut::erase(std::string_view name) {
    if (table_.empty() || records_.empty()) return false;

    const uint64_t hash = fnv1a_64(name);
    const size_t mask = table_.size() - 1;
    size_t idx = static_cast<size_t>(hash) & mask;
    size_t found_slot = table_.size();

    for (size_t probe = 0; probe < table_.size(); ++probe) {
        const Slot& slot = table_[idx];
        if (slot.hash == 0) return false;
        if (slot.hash == hash) {
            const Record& rec = records_[slot.record_idx];
            const std::string_view rec_name(
                reinterpret_cast<const char*>(arena_.data() + rec.name_off), rec.name_len);
            if (rec_name == name) {
                found_slot = idx;
                break;
            }
        }
        idx = (idx + 1) & mask;
    }
    if (found_slot == table_.size()) return false;

    const uint32_t removed_rec_idx = table_[found_slot].record_idx;
    const Record& removed_rec = records_[removed_rec_idx];
    dead_arena_bytes_ += static_cast<size_t>(removed_rec.name_len) + removed_rec.desc_len + removed_rec.path_len;

    size_t hole = found_slot;
    size_t cur = (hole + 1) & mask;
    while (table_[cur].hash != 0) {
        const size_t home = static_cast<size_t>(table_[cur].hash) & mask;
        const size_t dist_cur = (cur - home) & mask;
        const size_t dist_hole = (cur - hole) & mask;
        if (dist_cur >= dist_hole) {
            table_[hole] = table_[cur];
            hole = cur;
        }
        cur = (cur + 1) & mask;
    }
    table_[hole] = Slot{};

    const uint32_t last_rec_idx = static_cast<uint32_t>(records_.size() - 1);
    if (removed_rec_idx != last_rec_idx) {
        records_[removed_rec_idx] = records_[last_rec_idx];
        const uint64_t moved_hash = records_[removed_rec_idx].name_hash;
        size_t s = static_cast<size_t>(moved_hash) & mask;
        for (size_t probe = 0; probe < table_.size(); ++probe) {
            if (table_[s].hash == moved_hash && table_[s].record_idx == last_rec_idx) {
                table_[s].record_idx = removed_rec_idx;
                break;
            }
            s = (s + 1) & mask;
        }
    }
    records_.pop_back();

    maybe_compact();
    if (table_.size() > kMinTableSlots && records_.size() * 8 < table_.size()) {
        rehash(table_.size() / 2);
    }
    return true;
}

std::vector<SkillView> SkillLut::find(std::string_view query, size_t limit) const {
    const size_t clamped_limit = std::clamp(limit, kMinFindLimit, kMaxFindLimit);
    std::vector<SkillView> results;
    if (records_.empty()) {
        return results;
    }

    const std::string_view trimmed = trim_view(query);
    if (trimmed.empty()) {
        const size_t count = std::min(clamped_limit, records_.size());
        results.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            results.push_back(view_for(records_[i]));
        }
        return results;
    }

    const std::string lower_query = to_lower_ascii(trimmed);
    const std::vector<std::string_view> terms = split_whitespace(lower_query);

    struct ScoredRecord {
        int score;
        size_t idx;
    };
    std::vector<ScoredRecord> scored;
    scored.reserve(records_.size());

    for (size_t i = 0; i < records_.size(); ++i) {
        const SkillView view = view_for(records_[i]);
        const std::string lower_name = to_lower_ascii(view.name);
        const std::string lower_desc = to_lower_ascii(view.description);

        int score = 0;
        if (lower_name == lower_query) {
            score += 100;
        }
        if (lower_name.find(lower_query) != std::string::npos) {
            score += 40;
        }
        for (std::string_view term : terms) {
            if (lower_name.find(term) != std::string::npos) {
                score += 15;
            }
            if (lower_desc.find(term) != std::string::npos) {
                score += 5;
            }
        }

        if (score > 0) {
            scored.push_back(ScoredRecord{score, i});
        }
    }

    std::sort(scored.begin(), scored.end(), [&](const ScoredRecord& a, const ScoredRecord& b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return view_for(records_[a.idx]).name < view_for(records_[b.idx]).name;
    });

    const size_t count = std::min(clamped_limit, scored.size());
    results.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        results.push_back(view_for(records_[scored[i].idx]));
    }
    return results;
}

Result<std::string> SkillLut::load_body(std::string_view name, size_t max_bytes) const {
    const auto view = lookup(name);
    if (!view.has_value()) {
        return err("Skill not found: " + std::string(name));
    }

    std::error_code ec;
    const std::filesystem::path file_path(view->path);
    if (!std::filesystem::exists(file_path, ec) || ec) {
        return err("Skill file does not exist: " + std::string(view->path));
    }

    const auto file_size = std::filesystem::file_size(file_path, ec);
    if (ec) {
        return err("Failed to stat skill file: " + std::string(view->path));
    }
    if (file_size > max_bytes) {
        return err("Skill file exceeds max_bytes limit (" + std::to_string(file_size) +
                   " > " + std::to_string(max_bytes) + ")");
    }

    std::ifstream file(file_path, std::ios::binary);
    if (!file.is_open()) {
        return err("Failed to open skill file: " + std::string(view->path));
    }

    std::string content(static_cast<size_t>(file_size), '\0');
    if (file_size > 0) {
        file.read(content.data(), static_cast<std::streamsize>(file_size));
        if (file.bad() || static_cast<uintmax_t>(file.gcount()) != file_size) {
            return err("Failed to read skill file: " + std::string(view->path));
        }
    }

    char extra = '\0';
    if (file.read(&extra, 1)) {
        return err("Skill file grew beyond max_bytes limit during read");
    }

    return content;
}

std::vector<uint8_t> SkillLut::serialize() const {
    static_assert(std::is_trivially_copyable_v<Record>);
    static_assert(std::is_trivially_copyable_v<Slot>);

    SerializedHeader hdr{};
    std::memcpy(hdr.magic, kMagic, sizeof(kMagic));
    hdr.version = kFormatVersion;
    hdr.num_records = static_cast<uint32_t>(records_.size());
    hdr.num_slots = static_cast<uint32_t>(table_.size());
    hdr.arena_bytes = static_cast<uint32_t>(arena_.size());

    const size_t records_bytes = records_.size() * sizeof(Record);
    const size_t table_bytes = table_.size() * sizeof(Slot);
    const size_t total_size = sizeof(SerializedHeader) + records_bytes + table_bytes + arena_.size();

    std::vector<uint8_t> blob(total_size);
    size_t offset = 0;

    std::memcpy(blob.data() + offset, &hdr, sizeof(SerializedHeader));
    offset += sizeof(SerializedHeader);

    if (records_bytes > 0) {
        std::memcpy(blob.data() + offset, records_.data(), records_bytes);
        offset += records_bytes;
    }
    if (table_bytes > 0) {
        std::memcpy(blob.data() + offset, table_.data(), table_bytes);
        offset += table_bytes;
    }
    if (!arena_.empty()) {
        std::memcpy(blob.data() + offset, arena_.data(), arena_.size());
    }

    return blob;
}

Result<SkillLut> SkillLut::deserialize(const std::vector<uint8_t>& blob) {
    static_assert(std::is_trivially_copyable_v<Record>);
    static_assert(std::is_trivially_copyable_v<Slot>);

    if (blob.size() < sizeof(SerializedHeader)) {
        return err("SkillLut blob too small for header");
    }

    SerializedHeader hdr{};
    std::memcpy(&hdr, blob.data(), sizeof(SerializedHeader));

    if (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0) {
        return err("SkillLut blob has invalid magic");
    }
    if (hdr.version != kFormatVersion) {
        return err("SkillLut blob has unsupported version: " + std::to_string(hdr.version));
    }
    if (hdr.num_slots != 0 && !is_power_of_two(hdr.num_slots)) {
        return err("SkillLut blob num_slots is not a power of two");
    }
    if (hdr.num_records > 0 && (hdr.num_slots == 0 || hdr.num_slots < hdr.num_records)) {
        return err("SkillLut blob has invalid slot count for non-empty table");
    }

    const uint64_t records_bytes = static_cast<uint64_t>(hdr.num_records) * sizeof(Record);
    const uint64_t table_bytes = static_cast<uint64_t>(hdr.num_slots) * sizeof(Slot);
    const uint64_t expected_size =
        static_cast<uint64_t>(sizeof(SerializedHeader)) + records_bytes + table_bytes +
        static_cast<uint64_t>(hdr.arena_bytes);

    if (static_cast<uint64_t>(blob.size()) != expected_size) {
        return err("SkillLut blob size mismatch");
    }

    SkillLut lut;
    lut.records_.resize(hdr.num_records);
    lut.table_.resize(hdr.num_slots);
    lut.arena_.resize(hdr.arena_bytes);

    size_t offset = sizeof(SerializedHeader);
    if (records_bytes > 0) {
        std::memcpy(lut.records_.data(), blob.data() + offset, static_cast<size_t>(records_bytes));
        offset += static_cast<size_t>(records_bytes);
    }
    if (table_bytes > 0) {
        std::memcpy(lut.table_.data(), blob.data() + offset, static_cast<size_t>(table_bytes));
        offset += static_cast<size_t>(table_bytes);
    }
    if (hdr.arena_bytes > 0) {
        std::memcpy(lut.arena_.data(), blob.data() + offset, hdr.arena_bytes);
    }

    const uint64_t arena_limit = hdr.arena_bytes;
    for (const Record& rec : lut.records_) {
        if (static_cast<uint64_t>(rec.name_off) + static_cast<uint64_t>(rec.name_len) > arena_limit ||
            static_cast<uint64_t>(rec.desc_off) + static_cast<uint64_t>(rec.desc_len) > arena_limit ||
            static_cast<uint64_t>(rec.path_off) + static_cast<uint64_t>(rec.path_len) > arena_limit) {
            return err("SkillLut blob contains out-of-bounds record span");
        }
    }

    for (const Slot& slot : lut.table_) {
        if (slot.hash != 0 && slot.record_idx >= hdr.num_records) {
            return err("SkillLut blob contains out-of-bounds slot record_idx");
        }
    }

    return lut;
}

}  // namespace sillycon
