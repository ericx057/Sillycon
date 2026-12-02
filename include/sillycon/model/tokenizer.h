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

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sillycon {

class Tokenizer {
public:
    static Result<Tokenizer> load_from_dir(const std::string& model_dir);
    static Tokenizer from_vocab_and_merges(
        std::vector<std::string> vocab,
        const std::vector<std::string>& merges,
        const std::vector<int32_t>& token_types,
        uint32_t bos_id,
        uint32_t eos_id,
        uint32_t unk_id);
    static Tokenizer create_byte_fallback(uint32_t vocab_size);

    [[nodiscard]] std::vector<uint32_t> encode(const std::string& text, bool add_bos = false) const;
    [[nodiscard]] std::string decode(const std::vector<uint32_t>& tokens, bool skip_special = false) const;
    [[nodiscard]] std::string decode_token(uint32_t token_id) const;
    [[nodiscard]] uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_token_.size()); }
    [[nodiscard]] uint32_t bos_id() const { return bos_id_; }
    [[nodiscard]] uint32_t eos_id() const { return eos_id_; }
    [[nodiscard]] bool has_token(const std::string& token) const {
        return token_to_id_.find(token) != token_to_id_.end();
    }
    [[nodiscard]] std::optional<uint32_t> token_id(const std::string& token) const {
        auto it = token_to_id_.find(token);
        if (it == token_to_id_.end()) return std::nullopt;
        return it->second;
    }

private:
    struct MergeSlot {
        uint64_t hash = 0;
        uint32_t off = 0;
        uint32_t rank = 0;
        uint16_t len = 0;
    };

    void build_merge_table(const std::vector<std::string>& merges);
    [[nodiscard]] bool find_merge_rank(std::string_view a, std::string_view b, uint32_t& out_rank) const noexcept;
    std::vector<uint32_t> encode_segment(const std::string& segment) const;

    std::unordered_map<std::string, uint32_t> token_to_id_;
    std::vector<std::string> id_to_token_;
    std::string merge_arena_;
    std::vector<MergeSlot> merge_table_;
    std::vector<std::pair<std::string, uint32_t>> special_tokens_;
    std::vector<bool> is_special_;
    bool uses_gpt2_bytes_ = false;
    uint32_t bos_id_ = 1;
    uint32_t eos_id_ = 2;
    uint32_t unk_id_ = 0;
};

}  // namespace sillycon
