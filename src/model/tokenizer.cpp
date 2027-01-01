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
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>

namespace sillycon {

namespace {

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

// Single-pass GPT-2 whitespace encoding (replaces 4 O(L^2) replace_all passes).
// Returns piece directly if no special whitespace bytes occur.
std::string_view gpt2_transform_view(std::string_view piece, bool uses_gpt2_bytes, std::string& scratch) {
    if (!uses_gpt2_bytes) return piece;
    size_t extra = 0;
    for (char c : piece) {
        if (c == ' ' || c == '\n' || c == '\t' || c == '\r') ++extra;
    }
    if (extra == 0) return piece;
    scratch.clear();
    scratch.reserve(piece.size() + extra);
    size_t chunk_start = 0;
    for (size_t i = 0; i < piece.size(); ++i) {
        const char c = piece[i];
        const char* rep = nullptr;
        if (c == ' ') rep = "\xC4\xA0";
        else if (c == '\n') rep = "\xC4\x8A";
        else if (c == '\t') rep = "\xC4\x89";
        else if (c == '\r') rep = "\xC4\x8D";
        if (rep) {
            if (i > chunk_start) scratch.append(piece.data() + chunk_start, i - chunk_start);
            scratch.append(rep, 2);
            chunk_start = i + 1;
        }
    }
    if (chunk_start < piece.size()) {
        scratch.append(piece.data() + chunk_start, piece.size() - chunk_start);
    }
    return scratch;
}

}  // namespace

struct Tokenizer::EncodeScratch {
    struct Sym {
        uint32_t off;
        uint32_t len;
        int32_t prev;
        int32_t next;
        uint32_t ver;
        bool alive;
    };

    struct MergeCand {
        uint32_t rank;
        uint32_t off;
        int32_t left;
        uint32_t left_ver;
        uint32_t right_ver;
    };

    std::string piece_buf;
    std::vector<Sym> syms;
    std::vector<MergeCand> heap_buf;
};

void Tokenizer::build_vocab_table() {
    vocab_table_.clear();
    if (id_to_token_.empty()) return;

    size_t slots = 16;
    while (slots < id_to_token_.size() * 2) slots <<= 1;
    vocab_table_.assign(slots, VocabSlot{});
    const size_t mask = slots - 1;

    for (uint32_t id = 0; id < id_to_token_.size(); ++id) {
        const std::string& tok = id_to_token_[id];
        if (tok.empty()) continue;
        const uint64_t h = fnv1a_str(tok);
        size_t idx = static_cast<size_t>(h) & mask;
        while (vocab_table_[idx].hash != 0) {
            if (vocab_table_[idx].hash == h && id_to_token_[vocab_table_[idx].id] == tok) {
                vocab_table_[idx].id = id;
                goto next_tok;
            }
            idx = (idx + 1) & mask;
        }
        vocab_table_[idx].hash = h;
        vocab_table_[idx].id = id;
    next_tok:;
    }
}

void Tokenizer::build_decoded_lut() {
    decoded_arena_.clear();
    decoded_spans_.resize(id_to_token_.size());
    size_t total_est = 0;
    for (const auto& s : id_to_token_) total_est += s.size();
    decoded_arena_.reserve(total_est);

    for (uint32_t id = 0; id < id_to_token_.size(); ++id) {
        const uint32_t off = static_cast<uint32_t>(decoded_arena_.size());
        const std::string& s = id_to_token_[id];
        const size_t n = s.size();
        const char* data = s.data();
        size_t chunk_start = 0;
        for (size_t i = 0; i < n;) {
            const unsigned char c = static_cast<unsigned char>(data[i]);
            if (uses_gpt2_bytes_ && c == 0xC4u && i + 1 < n) {
                const unsigned char c1 = static_cast<unsigned char>(data[i + 1]);
                char rep = 0;
                if (c1 == 0xA0u) rep = ' ';
                else if (c1 == 0x8Au) rep = '\n';
                else if (c1 == 0x89u) rep = '\t';
                else if (c1 == 0x8Du) rep = '\r';
                if (rep != 0) {
                    if (i > chunk_start) decoded_arena_.append(data + chunk_start, i - chunk_start);
                    decoded_arena_.push_back(rep);
                    i += 2;
                    chunk_start = i;
                    continue;
                }
            } else if (c == 0xE2u && i + 2 < n &&
                       static_cast<unsigned char>(data[i + 1]) == 0x96u &&
                       static_cast<unsigned char>(data[i + 2]) == 0x81u) {
                if (i > chunk_start) decoded_arena_.append(data + chunk_start, i - chunk_start);
                decoded_arena_.push_back(' ');
                i += 3;
                chunk_start = i;
                continue;
            }
            ++i;
        }
        if (chunk_start < n) {
            decoded_arena_.append(data + chunk_start, n - chunk_start);
        }
        decoded_spans_[id] = DecodedSpan{off, static_cast<uint32_t>(decoded_arena_.size() - off)};
    }
}

std::optional<uint32_t> Tokenizer::find_token_id(std::string_view sv) const noexcept {
    if (vocab_table_.empty() || sv.empty()) return std::nullopt;
    const uint64_t h = fnv1a_str(sv);
    const size_t mask = vocab_table_.size() - 1;
    size_t idx = static_cast<size_t>(h) & mask;
    while (vocab_table_[idx].hash != 0) {
        const VocabSlot& sl = vocab_table_[idx];
        if (sl.hash == h && id_to_token_[sl.id] == sv) {
            return sl.id;
        }
        idx = (idx + 1) & mask;
    }
    return std::nullopt;
}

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

void Tokenizer::build_special_index() {
    special_root_child_.fill(-1);
    special_trie_nodes_.clear();
    special_trie_edges_.clear();
    has_special_tokens_ = false;
    if (special_tokens_.empty()) return;

    struct BuildNode {
        std::vector<std::pair<uint8_t, uint32_t>> children;
        int32_t match_id = -1;
        uint16_t match_len = 0;
    };
    std::vector<BuildNode> nodes(1);

    for (const auto& [sp, id] : special_tokens_) {
        if (sp.empty() || sp.size() > 65535) continue;
        has_special_tokens_ = true;
        uint32_t cur = 0;
        for (unsigned char ch : sp) {
            uint32_t next = 0;
            bool found = false;
            for (const auto& [ec, child] : nodes[cur].children) {
                if (ec == ch) {
                    next = child;
                    found = true;
                    break;
                }
            }
            if (!found) {
                next = static_cast<uint32_t>(nodes.size());
                nodes[cur].children.emplace_back(ch, next);
                nodes.emplace_back();
            }
            cur = next;
        }
        // special_tokens_ is stable-sorted descending by length; preserve first match on duplicates.
        if (nodes[cur].match_id < 0) {
            nodes[cur].match_id = static_cast<int32_t>(id);
            nodes[cur].match_len = static_cast<uint16_t>(sp.size());
        }
    }

    if (!has_special_tokens_) return;

    special_trie_nodes_.resize(nodes.size());
    size_t total_edges = 0;
    for (const auto& bn : nodes) total_edges += bn.children.size();
    special_trie_edges_.reserve(total_edges);

    for (size_t i = 0; i < nodes.size(); ++i) {
        auto& chs = nodes[i].children;
        std::sort(chs.begin(), chs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        TrieNode& tn = special_trie_nodes_[i];
        tn.edge_off = static_cast<uint32_t>(special_trie_edges_.size());
        tn.edge_len = static_cast<uint16_t>(chs.size());
        tn.match_id = nodes[i].match_id;
        tn.match_len = nodes[i].match_len;
        for (const auto& [c, child] : chs) {
            special_trie_edges_.push_back(TrieEdge{c, child});
            if (i == 0) {
                special_root_child_[c] = static_cast<int32_t>(child);
            }
        }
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
                std::memcmp(p, a.data(), a.size()) == 0 &&
                std::memcmp(p + a.size() + 1, b.data(), b.size()) == 0) {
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
    tok.is_special_.assign(tok.id_to_token_.size(), 0);
    tok.bos_id_ = bos_id;
    tok.eos_id_ = eos_id;
    tok.unk_id_ = unk_id;
    for (uint32_t i = 0; i < tok.id_to_token_.size(); ++i) {
        if (i < token_types.size() && (token_types[i] == 3 || token_types[i] == 4)) {
            tok.is_special_[i] = 1;
            tok.special_tokens_.emplace_back(tok.id_to_token_[i], i);
        }
    }
    tok.build_vocab_table();
    std::stable_sort(tok.special_tokens_.begin(), tok.special_tokens_.end(),
                     [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    tok.build_special_index();
    tok.build_merge_table(merges);
    tok.uses_gpt2_bytes_ = tok.find_token_id("\xC4\xA0").has_value();
    tok.build_decoded_lut();
    return tok;
}

Tokenizer Tokenizer::create_byte_fallback(uint32_t vocab_size) {
    Tokenizer tok;
    tok.id_to_token_.resize(std::max<uint32_t>(vocab_size, 260));
    tok.is_special_.assign(tok.id_to_token_.size(), 0);
    tok.id_to_token_[0] = "<unk>";
    tok.id_to_token_[1] = "<s>";
    tok.id_to_token_[2] = "</s>";
    tok.is_special_[0] = tok.is_special_[1] = tok.is_special_[2] = 1;
    // Populate only the 256 byte tokens in vocab_table_ (matching original byte-fallback semantics).
    tok.vocab_table_.assign(512, VocabSlot{});
    const size_t mask = 511;
    for (uint32_t b = 0; b < 256; ++b) {
        std::string s(1, static_cast<char>(b));
        uint32_t id = b + 3;
        tok.id_to_token_[id] = s;
        const uint64_t h = fnv1a_str(s);
        size_t idx = static_cast<size_t>(h) & mask;
        while (tok.vocab_table_[idx].hash != 0) idx = (idx + 1) & mask;
        tok.vocab_table_[idx] = VocabSlot{h, id};
    }
    tok.build_decoded_lut();
    return tok;
}

Result<Tokenizer> Tokenizer::load_from_dir(const std::string& model_dir) {
    namespace fs = std::filesystem;
    fs::path tok_path = fs::path(model_dir) / "tokenizer.json";
    if (!fs::exists(tok_path)) {
        return err("Missing tokenizer.json in " + model_dir);
    }
    std::ifstream ifs(tok_path, std::ios::binary | std::ios::ate);
    std::string raw;
    if (auto sz = ifs.tellg(); sz > 0) {
        raw.resize(static_cast<size_t>(sz));
        ifs.seekg(0);
        ifs.read(raw.data(), sz);
    }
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
            max_id = std::max(max_id, static_cast<uint32_t>(v.as_int()));
        }
    }
    const auto* added = parsed.value().find("added_tokens");
    if (added && added->is_array()) {
        for (const auto& item : added->as_array()) {
            if (!item.is_object()) continue;
            const auto* id_v = item.find("id");
            const auto* c_v = item.find("content");
            if (id_v && id_v->is_number() && c_v && c_v->is_string()) {
                max_id = std::max(max_id, static_cast<uint32_t>(id_v->as_int()));
            }
        }
    }

    tok.id_to_token_.resize(max_id + 1);
    tok.is_special_.assign(max_id + 1, 0);
    for (const auto& [k, v] : vocab->as_object()) {
        if (v.is_number()) {
            uint32_t id = static_cast<uint32_t>(v.as_int());
            if (id < tok.id_to_token_.size()) tok.id_to_token_[id] = k;
        }
    }
    if (added && added->is_array()) {
        for (const auto& item : added->as_array()) {
            if (!item.is_object()) continue;
            const auto* id_v = item.find("id");
            const auto* c_v = item.find("content");
            if (id_v && id_v->is_number() && c_v && c_v->is_string()) {
                uint32_t id = static_cast<uint32_t>(id_v->as_int());
                if (id < tok.id_to_token_.size()) {
                    tok.id_to_token_[id] = c_v->as_string();
                    tok.is_special_[id] = 1;
                }
                tok.special_tokens_.emplace_back(c_v->as_string(), id);
            }
        }
    }
    tok.build_vocab_table();

    std::stable_sort(tok.special_tokens_.begin(), tok.special_tokens_.end(),
                     [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    tok.build_special_index();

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

    tok.uses_gpt2_bytes_ = tok.find_token_id("\xC4\xA0").has_value();
    tok.build_decoded_lut();

    if (auto id = tok.find_token_id("<s>")) tok.bos_id_ = *id;
    else if (auto id2 = tok.find_token_id("<|begin_of_text|>")) tok.bos_id_ = *id2;

    if (auto id = tok.find_token_id("</s>")) tok.eos_id_ = *id;
    else if (auto id2 = tok.find_token_id("<|im_end|>")) tok.eos_id_ = *id2;
    else if (auto id3 = tok.find_token_id("<|eot_id|>")) tok.eos_id_ = *id3;

    return tok;
}

void Tokenizer::encode_segment_into(
    std::string_view segment,
    std::vector<uint32_t>& out,
    EncodeScratch& es) const {
    if (segment.empty()) return;

    using Sym = EncodeScratch::Sym;
    using MergeCand = EncodeScratch::MergeCand;

    struct CandGreater {
        bool operator()(const MergeCand& a, const MergeCand& b) const noexcept {
            return (a.rank > b.rank) || (a.rank == b.rank && a.off > b.off);
        }
    };

    auto encode_piece = [&](std::string_view piece) {
        const std::string_view transformed = gpt2_transform_view(piece, uses_gpt2_bytes_, es.piece_buf);

        if (merge_table_.empty()) {
            size_t pos = 0;
            while (pos < transformed.size()) {
                size_t max_len = std::min<size_t>(24, transformed.size() - pos);
                bool matched = false;
                for (size_t len = max_len; len >= 1; --len) {
                    if (auto id = find_token_id(transformed.substr(pos, len))) {
                        out.push_back(*id);
                        pos += len;
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    out.push_back(unk_id_);
                    ++pos;
                }
            }
            return;
        }

        if (auto direct = find_token_id(transformed)) {
            out.push_back(*direct);
            return;
        }

        // Split into UTF-8 codepoint slices (zero per-symbol string allocations).
        es.syms.clear();
        for (size_t i = 0; i < transformed.size();) {
            unsigned char c = static_cast<unsigned char>(transformed[i]);
            size_t len = 1;
            if ((c & 0xE0u) == 0xC0u && i + 1 < transformed.size()) len = 2;
            else if ((c & 0xF0u) == 0xE0u && i + 2 < transformed.size()) len = 3;
            else if ((c & 0xF8u) == 0xF0u && i + 3 < transformed.size()) len = 4;
            const int32_t idx = static_cast<int32_t>(es.syms.size());
            es.syms.push_back(Sym{static_cast<uint32_t>(i), static_cast<uint32_t>(len), idx - 1, idx + 1, 0u, true});
            i += len;
        }
        if (es.syms.empty()) return;
        es.syms.back().next = -1;

        const auto sym_sv = [&](const Sym& s) noexcept {
            return std::string_view(transformed.data() + s.off, s.len);
        };

        // O(L log L) BPE via intrusive doubly-linked list + versioned min-heap ordered by (rank, left_off).
        if (es.syms.size() >= 2) {
            es.heap_buf.clear();
            const CandGreater cmp{};
            auto push_pair = [&](int32_t l) {
                const int32_t r = es.syms[l].next;
                if (r < 0) return;
                uint32_t rank = 0;
                if (find_merge_rank(sym_sv(es.syms[l]), sym_sv(es.syms[r]), rank)) {
                    es.heap_buf.push_back(MergeCand{rank, es.syms[l].off, l, es.syms[l].ver, es.syms[r].ver});
                    std::push_heap(es.heap_buf.begin(), es.heap_buf.end(), cmp);
                }
            };
            for (int32_t i = 0; i + 1 < static_cast<int32_t>(es.syms.size()); ++i) {
                push_pair(i);
            }
            while (!es.heap_buf.empty()) {
                std::pop_heap(es.heap_buf.begin(), es.heap_buf.end(), cmp);
                const MergeCand cand = es.heap_buf.back();
                es.heap_buf.pop_back();
                Sym& ls = es.syms[cand.left];
                if (!ls.alive || ls.ver != cand.left_ver || ls.next < 0) continue;
                const int32_t right = ls.next;
                Sym& rs = es.syms[right];
                if (!rs.alive || rs.ver != cand.right_ver) continue;

                ls.len += rs.len;
                ls.next = rs.next;
                ++ls.ver;
                rs.alive = false;
                if (rs.next >= 0) es.syms[rs.next].prev = cand.left;
                if (ls.prev >= 0) push_pair(ls.prev);
                if (ls.next >= 0) push_pair(cand.left);
            }
        }

        for (int32_t cur = 0; cur >= 0; cur = es.syms[cur].next) {
            const std::string_view sv = sym_sv(es.syms[cur]);
            if (auto id = find_token_id(sv)) {
                out.push_back(*id);
            } else {
                for (size_t k = 0; k < sv.size(); ++k) {
                    auto cid = find_token_id(sv.substr(k, 1));
                    out.push_back(cid ? *cid : unk_id_);
                }
            }
        }
    };

    if (merge_table_.empty()) {
        encode_piece(segment);
        return;
    }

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
        encode_piece(segment.substr(start, i - start));
    }
}

std::vector<uint32_t> Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<uint32_t> ids;
    ids.reserve(text.size() / 3 + (add_bos ? 2 : 1));
    if (add_bos) ids.push_back(bos_id_);
    EncodeScratch scratch;
    if (!has_special_tokens_) {
        encode_segment_into(text, ids, scratch);
        return ids;
    }

    // Single-pass O(N) flat CSR prefix-trie special token scanner
    // (O(1) first-byte reject LUT + O(L_match log deg) longest-match walk).
    size_t seg_start = 0;
    size_t p = 0;
    const size_t n = text.size();
    const char* data = text.data();
    while (p < n) {
        int32_t node = special_root_child_[static_cast<unsigned char>(data[p])];
        if (node >= 0) {
            int32_t best_id = -1;
            size_t best_len = 0;
            if (special_trie_nodes_[node].match_id >= 0) {
                best_id = special_trie_nodes_[node].match_id;
                best_len = special_trie_nodes_[node].match_len;
            }
            size_t q = p + 1;
            while (q < n) {
                const TrieNode& tn = special_trie_nodes_[node];
                if (tn.edge_len == 0) break;
                const uint8_t ch = static_cast<uint8_t>(data[q]);
                const TrieEdge* edges = special_trie_edges_.data() + tn.edge_off;
                int32_t next_node = -1;
                if (tn.edge_len <= 8) {
                    for (uint16_t e = 0; e < tn.edge_len; ++e) {
                        if (edges[e].ch == ch) {
                            next_node = static_cast<int32_t>(edges[e].child);
                            break;
                        }
                    }
                } else {
                    uint16_t lo = 0, hi = tn.edge_len;
                    while (lo < hi) {
                        uint16_t mid = static_cast<uint16_t>(lo + ((hi - lo) >> 1));
                        if (edges[mid].ch < ch) lo = static_cast<uint16_t>(mid + 1);
                        else hi = mid;
                    }
                    if (lo < tn.edge_len && edges[lo].ch == ch) {
                        next_node = static_cast<int32_t>(edges[lo].child);
                    }
                }
                if (next_node < 0) break;
                node = next_node;
                ++q;
                if (special_trie_nodes_[node].match_id >= 0) {
                    best_id = special_trie_nodes_[node].match_id;
                    best_len = special_trie_nodes_[node].match_len;
                }
            }
            if (best_id >= 0) {
                if (p > seg_start) {
                    encode_segment_into(std::string_view(data + seg_start, p - seg_start), ids, scratch);
                }
                ids.push_back(static_cast<uint32_t>(best_id));
                p += best_len;
                seg_start = p;
                continue;
            }
        }
        ++p;
    }
    if (seg_start < n) {
        encode_segment_into(std::string_view(data + seg_start, n - seg_start), ids, scratch);
    }
    return ids;
}

void Tokenizer::append_decoded_token(uint32_t token_id, std::string& out) const {
    if (token_id >= decoded_spans_.size()) return;
    const DecodedSpan& sp = decoded_spans_[token_id];
    out.append(decoded_arena_.data() + sp.off, sp.len);
}

std::string Tokenizer::decode_token(uint32_t token_id) const {
    if (token_id >= decoded_spans_.size()) return {};
    const DecodedSpan& sp = decoded_spans_[token_id];
    return std::string(decoded_arena_.data() + sp.off, sp.len);
}

std::string Tokenizer::decode(const std::vector<uint32_t>& tokens, bool skip_special) const {
    size_t total_bytes = 0;
    for (uint32_t id : tokens) {
        if (skip_special && id < is_special_.size() && is_special_[id]) continue;
        if (id < decoded_spans_.size()) total_bytes += decoded_spans_[id].len;
    }
    std::string out;
    out.reserve(total_bytes);
    for (uint32_t id : tokens) {
        if (skip_special && id < is_special_.size() && is_special_[id]) continue;
        append_decoded_token(id, out);
    }
    return out;
}

}  // namespace sillycon
