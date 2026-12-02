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

#include "sillycon/model/tokenizer.h"
#include "sillycon/json.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <limits>

namespace sillycon {

namespace {

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

uint64_t fnv1a_pair(std::string_view a, std::string_view b) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : a) { h ^= c; h *= 1099511628211ULL; }
    h ^= static_cast<unsigned char>(' ');
    h *= 1099511628211ULL;
    for (unsigned char c : b) { h ^= c; h *= 1099511628211ULL; }
    return h == 0 ? 1ULL : h;
}

uint64_t fnv1a_str(std::string_view s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h == 0 ? 1ULL : h;
}

}  // namespace

void Tokenizer::build_merge_table(const std::vector<std::string>& merges) {
    merge_arena_.clear();
    merge_table_.clear();
    if (merges.empty()) return;

    size_t total_chars = 0;
    for (const auto& m : merges) total_chars += m.size();
    merge_arena_.reserve(total_chars);

    size_t slots = 16;
    while (slots < merges.size() * 2) slots <<= 1;
    merge_table_.assign(slots, MergeSlot{});
    const size_t mask = slots - 1;

    uint32_t rank = 0;
    for (const auto& m : merges) {
        if (m.size() > 65535) { ++rank; continue; }
        const uint64_t h = fnv1a_str(m);
        size_t idx = static_cast<size_t>(h) & mask;
        while (merge_table_[idx].hash != 0) {
            if (merge_table_[idx].hash == h &&
                merge_table_[idx].len == m.size() &&
                std::string_view(merge_arena_.data() + merge_table_[idx].off, merge_table_[idx].len) == m) {
                merge_table_[idx].rank = rank;
                goto next_merge;
            }
            idx = (idx + 1) & mask;
        }
        merge_table_[idx].hash = h;
        merge_table_[idx].off = static_cast<uint32_t>(merge_arena_.size());
        merge_table_[idx].len = static_cast<uint16_t>(m.size());
        merge_table_[idx].rank = rank;
        merge_arena_.append(m);
    next_merge:
        ++rank;
    }
}

bool Tokenizer::find_merge_rank(std::string_view a, std::string_view b, uint32_t& out_rank) const noexcept {
    if (merge_table_.empty()) return false;
    const size_t total_len = a.size() + 1 + b.size();
    if (total_len > 65535) return false;
    const uint64_t h = fnv1a_pair(a, b);
    const size_t mask = merge_table_.size() - 1;
    size_t idx = static_cast<size_t>(h) & mask;
    while (merge_table_[idx].hash != 0) {
        const auto& s = merge_table_[idx];
        if (s.hash == h && s.len == total_len) {
            const char* p = merge_arena_.data() + s.off;
            if (p[a.size()] == ' ' &&
                std::string_view(p, a.size()) == a &&
                std::string_view(p + a.size() + 1, b.size()) == b) {
                out_rank = s.rank;
                return true;
            }
        }
        idx = (idx + 1) & mask;
    }
    return false;
}

Tokenizer Tokenizer::from_vocab_and_merges(
    std::vector<std::string> vocab,
    const std::vector<std::string>& merges,
    const std::vector<int32_t>& token_types,
    uint32_t bos_id,
    uint32_t eos_id,
    uint32_t unk_id) {
    Tokenizer tok;
    tok.id_to_token_ = std::move(vocab);
    tok.is_special_.assign(tok.id_to_token_.size(), false);
    tok.bos_id_ = bos_id;
    tok.eos_id_ = eos_id;
    tok.unk_id_ = unk_id;
    tok.token_to_id_.reserve(tok.id_to_token_.size());
    for (uint32_t i = 0; i < tok.id_to_token_.size(); ++i) {
        tok.token_to_id_[tok.id_to_token_[i]] = i;
        if (i < token_types.size() && (token_types[i] == 3 || token_types[i] == 4)) {
            tok.is_special_[i] = true;
            tok.special_tokens_.emplace_back(tok.id_to_token_[i], i);
        }
    }
    std::sort(tok.special_tokens_.begin(), tok.special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    tok.build_merge_table(merges);
    tok.uses_gpt2_bytes_ = tok.token_to_id_.find("\xC4\xA0") != tok.token_to_id_.end();
    return tok;
}

Tokenizer Tokenizer::create_byte_fallback(uint32_t vocab_size) {
    Tokenizer tok;
    tok.id_to_token_.resize(std::max<uint32_t>(vocab_size, 260));
    tok.is_special_.assign(tok.id_to_token_.size(), false);
    tok.id_to_token_[0] = "<unk>";
    tok.id_to_token_[1] = "<s>";
    tok.id_to_token_[2] = "</s>";
    tok.is_special_[0] = tok.is_special_[1] = tok.is_special_[2] = true;
    for (uint32_t b = 0; b < 256; ++b) {
        std::string s(1, static_cast<char>(b));
        uint32_t id = b + 3;
        tok.id_to_token_[id] = s;
        tok.token_to_id_[s] = id;
    }
    return tok;
}

Result<Tokenizer> Tokenizer::load_from_dir(const std::string& model_dir) {
    namespace fs = std::filesystem;
    fs::path tok_path = fs::path(model_dir) / "tokenizer.json";
    if (!fs::exists(tok_path)) {
        return err("Missing tokenizer.json in " + model_dir);
    }
    std::ifstream ifs(tok_path);
    std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    auto parsed = parse_json(raw);
    if (!parsed || !parsed.value().is_object()) {
        return err("Malformed tokenizer.json");
    }

    Tokenizer tok;
    const auto* model = parsed.value().find("model");
    if (!model || !model->is_object()) return err("Missing model section in tokenizer.json");

    const auto* vocab = model->find("vocab");
    if (!vocab || !vocab->is_object()) return err("Missing vocab in tokenizer.json");

    uint32_t max_id = 0;
    for (const auto& [k, v] : vocab->as_object()) {
        if (v.is_number()) {
            uint32_t id = static_cast<uint32_t>(v.as_int());
            max_id = std::max(max_id, id);
            tok.token_to_id_[k] = id;
        }
    }
    if (const auto* added = parsed.value().find("added_tokens"); added && added->is_array()) {
        for (const auto& item : added->as_array()) {
            if (!item.is_object()) continue;
            const auto* id_v = item.find("id");
            const auto* c_v = item.find("content");
            if (id_v && id_v->is_number() && c_v && c_v->is_string()) {
                uint32_t id = static_cast<uint32_t>(id_v->as_int());
                max_id = std::max(max_id, id);
                tok.token_to_id_[c_v->as_string()] = id;
                tok.special_tokens_.emplace_back(c_v->as_string(), id);
            }
        }
    }

    tok.id_to_token_.resize(max_id + 1);
    tok.is_special_.assign(max_id + 1, false);
    for (const auto& [k, id] : tok.token_to_id_) {
        if (id < tok.id_to_token_.size()) tok.id_to_token_[id] = k;
    }
    for (const auto& [content, id] : tok.special_tokens_) {
        if (id < tok.is_special_.size()) tok.is_special_[id] = true;
    }

    std::sort(tok.special_tokens_.begin(), tok.special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    if (const auto* merges = model->find("merges"); merges && merges->is_array()) {
        std::vector<std::string> merge_list;
        merge_list.reserve(merges->as_array().size());
        for (const auto& m : merges->as_array()) {
            if (m.is_string()) {
                merge_list.push_back(m.as_string());
            } else if (m.is_array() && m.as_array().size() == 2 &&
                       m.as_array()[0].is_string() && m.as_array()[1].is_string()) {
                merge_list.push_back(m.as_array()[0].as_string() + " " + m.as_array()[1].as_string());
            }
        }
        tok.build_merge_table(merge_list);
    }

    tok.uses_gpt2_bytes_ = tok.token_to_id_.find("\xC4\xA0") != tok.token_to_id_.end();

    if (auto it = tok.token_to_id_.find("<s>"); it != tok.token_to_id_.end()) tok.bos_id_ = it->second;
    else if (auto it2 = tok.token_to_id_.find("<|begin_of_text|>"); it2 != tok.token_to_id_.end()) tok.bos_id_ = it2->second;

    if (auto it = tok.token_to_id_.find("</s>"); it != tok.token_to_id_.end()) tok.eos_id_ = it->second;
    else if (auto it2 = tok.token_to_id_.find("<|im_end|>"); it2 != tok.token_to_id_.end()) tok.eos_id_ = it2->second;
    else if (auto it3 = tok.token_to_id_.find("<|eot_id|>"); it3 != tok.token_to_id_.end()) tok.eos_id_ = it3->second;

    return tok;
}

std::vector<uint32_t> Tokenizer::encode_segment(const std::string& segment) const {
    if (segment.empty()) return {};

    auto encode_piece = [&](const std::string& piece) -> std::vector<uint32_t> {
        std::string transformed = piece;
        if (uses_gpt2_bytes_) {
            transformed = replace_all(transformed, " ", "\xC4\xA0");
            transformed = replace_all(transformed, "\n", "\xC4\x8A");
            transformed = replace_all(transformed, "\t", "\xC4\x89");
            transformed = replace_all(transformed, "\r", "\xC4\x8D");
        }

        if (merge_table_.empty()) {
            std::vector<uint32_t> ids;
            size_t pos = 0;
            while (pos < transformed.size()) {
                size_t max_len = std::min<size_t>(24, transformed.size() - pos);
                bool matched = false;
                for (size_t len = max_len; len >= 1; --len) {
                    auto it = token_to_id_.find(transformed.substr(pos, len));
                    if (it != token_to_id_.end()) {
                        ids.push_back(it->second);
                        pos += len;
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    ids.push_back(unk_id_);
                    ++pos;
                }
            }
            return ids;
        }

        if (auto direct = token_to_id_.find(transformed); direct != token_to_id_.end()) {
            return {direct->second};
        }

        std::vector<std::string> symbols;
        for (size_t i = 0; i < transformed.size();) {
            unsigned char c = static_cast<unsigned char>(transformed[i]);
            size_t len = 1;
            if ((c & 0xE0u) == 0xC0u && i + 1 < transformed.size()) len = 2;
            else if ((c & 0xF0u) == 0xE0u && i + 2 < transformed.size()) len = 3;
            else if ((c & 0xF8u) == 0xF0u && i + 3 < transformed.size()) len = 4;
            symbols.push_back(transformed.substr(i, len));
            i += len;
        }

        while (symbols.size() >= 2) {
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < symbols.size(); ++i) {
                uint32_t rank = 0;
                if (find_merge_rank(symbols[i], symbols[i + 1], rank) && rank < best_rank) {
                    best_rank = rank;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) break;
            symbols[best_idx] += symbols[best_idx + 1];
            symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
        }

        std::vector<uint32_t> out;
        out.reserve(symbols.size());
        for (const auto& sym : symbols) {
            auto it = token_to_id_.find(sym);
            if (it != token_to_id_.end()) {
                out.push_back(it->second);
            } else {
                for (char ch : sym) {
                    auto cit = token_to_id_.find(std::string(1, ch));
                    out.push_back(cit != token_to_id_.end() ? cit->second : unk_id_);
                }
            }
        }
        return out;
    };

    if (merge_table_.empty()) {
        return encode_piece(segment);
    }

    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < segment.size()) {
        size_t start = i;
        if (segment[i] == '\n' || segment[i] == '\r') {
            ++i;
            while (i < segment.size() && (segment[i] == '\n' || segment[i] == '\r') && (i - start) < 16) ++i;
        } else if ((segment[i] == ' ' || segment[i] == '\t') &&
                   i + 1 < segment.size() && (segment[i + 1] == ' ' || segment[i + 1] == '\t')) {
            while (i < segment.size() && (segment[i] == ' ' || segment[i] == '\t') && (i - start) < 32) ++i;
            if (i < segment.size() && segment[i] != '\n' && segment[i] != '\r' && (i - start) > 1) {
                --i;
            }
        } else {
            if (segment[i] == ' ' || segment[i] == '\t') ++i;
            while (i < segment.size() && segment[i] != ' ' && segment[i] != '\n' &&
                   segment[i] != '\r' && segment[i] != '\t' && (i - start) < 48) {
                ++i;
            }
        }
        auto sub = encode_piece(segment.substr(start, i - start));
        out.insert(out.end(), sub.begin(), sub.end());
    }
    return out;
}

std::vector<uint32_t> Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<uint32_t> ids;
    if (add_bos) ids.push_back(bos_id_);
    size_t pos = 0;
    while (pos < text.size()) {
        size_t next_pos = std::string::npos;
        size_t match_len = 0;
        uint32_t match_id = 0;
        for (const auto& [sp, id] : special_tokens_) {
            if (sp.empty()) continue;
            size_t found = text.find(sp, pos);
            if (found != std::string::npos && (found < next_pos || (found == next_pos && sp.size() > match_len))) {
                next_pos = found;
                match_len = sp.size();
                match_id = id;
            }
        }
        if (next_pos == std::string::npos) {
            auto seg = encode_segment(text.substr(pos));
            ids.insert(ids.end(), seg.begin(), seg.end());
            break;
        }
        if (next_pos > pos) {
            auto seg = encode_segment(text.substr(pos, next_pos - pos));
            ids.insert(ids.end(), seg.begin(), seg.end());
        }
        ids.push_back(match_id);
        pos = next_pos + match_len;
    }
    return ids;
}

std::string Tokenizer::decode_token(uint32_t token_id) const {
    if (token_id >= id_to_token_.size()) return "";
    std::string s = id_to_token_[token_id];
    if (uses_gpt2_bytes_) {
        s = replace_all(s, "\xC4\xA0", " ");
        s = replace_all(s, "\xC4\x8A", "\n");
        s = replace_all(s, "\xC4\x89", "\t");
        s = replace_all(s, "\xC4\x8D", "\r");
    }
    s = replace_all(s, "\xE2\x96\x81", " ");
    return s;
}

std::string Tokenizer::decode(const std::vector<uint32_t>& tokens, bool skip_special) const {
    std::string out;
    for (uint32_t id : tokens) {
        if (skip_special && id < is_special_.size() && is_special_[id]) continue;
        out += decode_token(id);
    }
    return out;
}

}  // namespace sillycon
