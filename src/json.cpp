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

#include "sillycon/json.h"

#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace sillycon {

namespace {

constexpr std::array<uint8_t, 256> make_ws_lut() {
    std::array<uint8_t, 256> t{};
    t[static_cast<unsigned char>(' ')] = 1;
    t[static_cast<unsigned char>('\t')] = 1;
    t[static_cast<unsigned char>('\r')] = 1;
    t[static_cast<unsigned char>('\n')] = 1;
    return t;
}

constexpr std::array<int8_t, 256> make_hex_lut() {
    std::array<int8_t, 256> t{};
    for (auto& v : t) v = -1;
    for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0');
    for (int c = 'a'; c <= 'f'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 10);
    for (int c = 'A'; c <= 'F'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A' + 10);
    return t;
}

constexpr std::array<uint8_t, 256> make_str_stop_lut() {
    std::array<uint8_t, 256> t{};
    for (size_t c = 0; c < 0x20u; ++c) t[c] = 1;
    t[static_cast<unsigned char>('"')] = 1;
    t[static_cast<unsigned char>('\\')] = 1;
    return t;
}

constexpr auto kWsLut = make_ws_lut();
constexpr auto kHexLut = make_hex_lut();
constexpr auto kStrStopLut = make_str_stop_lut();
constexpr char kHexDigits[16] = {'0', '1', '2', '3', '4', '5', '6', '7',
                                 '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'};

class Parser {
public:
    Parser(std::string_view input, size_t max_depth)
        : data_(input.data()), size_(input.size()), max_depth_(max_depth) {}

    Result<JsonValue> parse() {
        skip_ws();
        auto val = parse_value(0);
        if (!val) return val;
        skip_ws();
        if (pos_ != size_) {
            return err("Unexpected trailing characters in JSON");
        }
        return val;
    }

private:
    void skip_ws() noexcept {
        while (pos_ < size_ && kWsLut[static_cast<unsigned char>(data_[pos_])]) {
            ++pos_;
        }
    }

    bool consume(const char* literal, size_t len) noexcept {
        if (pos_ + len <= size_ && std::memcmp(data_ + pos_, literal, len) == 0) {
            pos_ += len;
            return true;
        }
        return false;
    }

    Result<JsonValue> parse_value(size_t depth) {
        if (depth > max_depth_) return err("JSON nesting depth exceeded");
        skip_ws();
        if (pos_ >= size_) return err("Unexpected end of JSON");

        const char c = data_[pos_];
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') {
            auto s = parse_string();
            if (!s) return s.error();
            return JsonValue(std::move(s.value()));
        }
        if (c == 't') {
            if (!consume("true", 4)) return err("Invalid literal");
            return JsonValue(true);
        }
        if (c == 'f') {
            if (!consume("false", 5)) return err("Invalid literal");
            return JsonValue(false);
        }
        if (c == 'n') {
            if (!consume("null", 4)) return err("Invalid literal");
            return JsonValue(nullptr);
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        return err("Unexpected token in JSON");
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    Result<uint32_t> parse_hex4() {
        if (pos_ + 4 > size_) return err("Truncated unicode escape");
        const int8_t h0 = kHexLut[static_cast<unsigned char>(data_[pos_])];
        const int8_t h1 = kHexLut[static_cast<unsigned char>(data_[pos_ + 1])];
        const int8_t h2 = kHexLut[static_cast<unsigned char>(data_[pos_ + 2])];
        const int8_t h3 = kHexLut[static_cast<unsigned char>(data_[pos_ + 3])];
        if ((h0 | h1 | h2 | h3) < 0) return err("Invalid hex digit in unicode escape");
        pos_ += 4;
        return (static_cast<uint32_t>(h0) << 12) |
               (static_cast<uint32_t>(h1) << 8) |
               (static_cast<uint32_t>(h2) << 4) |
               static_cast<uint32_t>(h3);
    }

    Result<std::string> parse_string() {
        if (pos_ >= size_ || data_[pos_] != '"') return err("Expected '\"'");
        ++pos_;

        // Fast path: bulk scan unescaped prefix (handles ~98% of strings in a single memcpy).
        const size_t start = pos_;
        while (pos_ < size_ && !kStrStopLut[static_cast<unsigned char>(data_[pos_])]) {
            ++pos_;
        }
        if (pos_ < size_ && data_[pos_] == '"') {
            std::string out(data_ + start, pos_ - start);
            ++pos_;
            return out;
        }

        std::string out;
        if (pos_ > start) out.append(data_ + start, pos_ - start);

        while (pos_ < size_) {
            const char c = data_[pos_++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20u) return err("Unescaped control character");
            // c must be '\\'
            if (pos_ >= size_) return err("Unterminated escape sequence");
            const char esc = data_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    auto cp = parse_hex4();
                    if (!cp) return cp.error();
                    uint32_t code = cp.value();
                    if (code >= 0xD800u && code <= 0xDBFFu) {
                        if (pos_ + 2 > size_ || data_[pos_] != '\\' || data_[pos_ + 1] != 'u') {
                            return err("Missing low surrogate");
                        }
                        pos_ += 2;
                        auto low = parse_hex4();
                        if (!low) return low.error();
                        if (low.value() < 0xDC00u || low.value() > 0xDFFFu) {
                            return err("Invalid low surrogate");
                        }
                        code = 0x10000u + (((code - 0xD800u) << 10) | (low.value() - 0xDC00u));
                    }
                    append_utf8(out, code);
                    break;
                }
                default:
                    return err("Invalid escape character");
            }

            const size_t chunk = pos_;
            while (pos_ < size_ && !kStrStopLut[static_cast<unsigned char>(data_[pos_])]) {
                ++pos_;
            }
            if (pos_ > chunk) out.append(data_ + chunk, pos_ - chunk);
        }
        return err("Unterminated string");
    }

    Result<JsonValue> parse_number() {
        const size_t start = pos_;
        if (data_[pos_] == '-') ++pos_;
        if (pos_ >= size_) return err("Invalid number");

        if (data_[pos_] == '0') {
            ++pos_;
        } else if (data_[pos_] >= '1' && data_[pos_] <= '9') {
            while (pos_ < size_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        } else {
            return err("Invalid number format");
        }

        bool is_float = false;
        if (pos_ < size_ && data_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= size_ || data_[pos_] < '0' || data_[pos_] > '9') {
                return err("Expected digit after decimal point");
            }
            while (pos_ < size_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        }
        if (pos_ < size_ && (data_[pos_] == 'e' || data_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < size_ && (data_[pos_] == '+' || data_[pos_] == '-')) ++pos_;
            if (pos_ >= size_ || data_[pos_] < '0' || data_[pos_] > '9') {
                return err("Expected exponent digits");
            }
            while (pos_ < size_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        }

        const char* tok_ptr = data_ + start;
        const size_t tok_len = pos_ - start;
        if (!is_float) {
            int64_t iv = 0;
            auto [ptr, ec] = std::from_chars(tok_ptr, tok_ptr + tok_len, iv);
            if (ec == std::errc() && ptr == tok_ptr + tok_len) {
                return JsonValue(iv);
            }
        }
        // Stack-buffered strtod avoids heap allocation for normal float literals.
        char stack_buf[128];
        if (tok_len < sizeof(stack_buf)) {
            std::memcpy(stack_buf, tok_ptr, tok_len);
            stack_buf[tok_len] = '\0';
            char* end_ptr = nullptr;
            double dv = std::strtod(stack_buf, &end_ptr);
            if (end_ptr != stack_buf + tok_len || !std::isfinite(dv)) {
                return err("Out-of-range numeric literal");
            }
            return JsonValue(dv);
        }
        std::string buf(tok_ptr, tok_len);
        char* end_ptr = nullptr;
        double dv = std::strtod(buf.c_str(), &end_ptr);
        if (end_ptr != buf.c_str() + buf.size() || !std::isfinite(dv)) {
            return err("Out-of-range numeric literal");
        }
        return JsonValue(dv);
    }

    Result<JsonValue> parse_array(size_t depth) {
        ++pos_;
        JsonValue::Array arr;
        skip_ws();
        if (pos_ < size_ && data_[pos_] == ']') {
            ++pos_;
            return JsonValue(std::move(arr));
        }
        while (true) {
            auto item = parse_value(depth);
            if (!item) return item;
            arr.push_back(std::move(item.value()));
            skip_ws();
            if (pos_ >= size_) return err("Unterminated array");
            if (data_[pos_] == ']') {
                ++pos_;
                return JsonValue(std::move(arr));
            }
            if (data_[pos_] != ',') return err("Expected ',' or ']' in array");
            ++pos_;
        }
    }

    Result<JsonValue> parse_object(size_t depth) {
        ++pos_;
        JsonValue::Object obj;
        skip_ws();
        if (pos_ < size_ && data_[pos_] == '}') {
            ++pos_;
            return JsonValue(std::move(obj));
        }
        while (true) {
            skip_ws();
            auto key = parse_string();
            if (!key) return key.error();
            skip_ws();
            if (pos_ >= size_ || data_[pos_] != ':') return err("Expected ':' in object");
            ++pos_;
            auto val = parse_value(depth);
            if (!val) return val;
            obj.insert_or_assign(std::move(key.value()), std::move(val.value()));
            skip_ws();
            if (pos_ >= size_) return err("Unterminated object");
            if (data_[pos_] == '}') {
                ++pos_;
                return JsonValue(std::move(obj));
            }
            if (data_[pos_] != ',') return err("Expected ',' or '}' in object");
            ++pos_;
        }
    }

    const char* data_;
    size_t size_;
    size_t max_depth_;
    size_t pos_ = 0;
};

void escape_json_string(const std::string& s, std::string& out) {
    out.push_back('"');
    const char* ptr = s.data();
    const size_t n = s.size();
    size_t chunk_start = 0;
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(ptr[i]);
        if (!kStrStopLut[c]) continue;
        if (i > chunk_start) out.append(ptr + chunk_start, i - chunk_start);
        switch (c) {
            case '"': out.append("\\\"", 2); break;
            case '\\': out.append("\\\\", 2); break;
            case '\b': out.append("\\b", 2); break;
            case '\f': out.append("\\f", 2); break;
            case '\n': out.append("\\n", 2); break;
            case '\r': out.append("\\r", 2); break;
            case '\t': out.append("\\t", 2); break;
            default: {
                char buf[6] = {'\\', 'u', '0', '0', kHexDigits[c >> 4], kHexDigits[c & 0xFu]};
                out.append(buf, 6);
                break;
            }
        }
        chunk_start = i + 1;
    }
    if (chunk_start < n) out.append(ptr + chunk_start, n - chunk_start);
    out.push_back('"');
}

void dump_impl(const JsonValue& val, std::string& out) {
    if (val.is_null()) {
        out.append("null", 4);
    } else if (val.is_bool()) {
        if (val.as_bool()) out.append("true", 4);
        else out.append("false", 5);
    } else if (val.is_int()) {
        char buf[32];
        auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), val.as_int());
        if (ec == std::errc()) out.append(buf, static_cast<size_t>(ptr - buf));
    } else if (val.is_double()) {
        double d = val.as_double();
        if (!std::isfinite(d)) {
            out.append("null", 4);
        } else {
            char buf[64];
            int len = std::snprintf(buf, sizeof(buf), "%.17g", d);
            if (len > 0) out.append(buf, static_cast<size_t>(len));
        }
    } else if (val.is_string()) {
        escape_json_string(val.as_string(), out);
    } else if (val.is_array()) {
        out.push_back('[');
        const auto& arr = val.as_array();
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out.push_back(',');
            dump_impl(arr[i], out);
        }
        out.push_back(']');
    } else if (val.is_object()) {
        out.push_back('{');
        const auto& obj = val.as_object();
        size_t i = 0;
        for (const auto& [k, v] : obj) {
            if (i++ > 0) out.push_back(',');
            escape_json_string(k, out);
            out.push_back(':');
            dump_impl(v, out);
        }
        out.push_back('}');
    }
}

void append_indent(std::string& out, int spaces) {
    out.append(static_cast<size_t>(spaces), ' ');
}

void dump_pretty_impl(const JsonValue& val, std::string& out, int indent, int depth) {
    if (val.is_array()) {
        const auto& arr = val.as_array();
        if (arr.empty()) {
            out.append("[]", 2);
            return;
        }
        out.append("[\n", 2);
        for (size_t i = 0; i < arr.size(); ++i) {
            append_indent(out, (depth + 1) * indent);
            dump_pretty_impl(arr[i], out, indent, depth + 1);
            if (i + 1 < arr.size()) out.push_back(',');
            out.push_back('\n');
        }
        append_indent(out, depth * indent);
        out.push_back(']');
    } else if (val.is_object()) {
        const auto& obj = val.as_object();
        if (obj.empty()) {
            out.append("{}", 2);
            return;
        }
        out.append("{\n", 2);
        size_t i = 0;
        for (const auto& [k, v] : obj) {
            append_indent(out, (depth + 1) * indent);
            escape_json_string(k, out);
            out.append(": ", 2);
            dump_pretty_impl(v, out, indent, depth + 1);
            if (++i < obj.size()) out.push_back(',');
            out.push_back('\n');
        }
        append_indent(out, depth * indent);
        out.push_back('}');
    } else {
        dump_impl(val, out);
    }
}

}  // namespace

std::string JsonValue::dump() const {
    std::string out;
    out.reserve(64);
    dump_impl(*this, out);
    return out;
}

std::string JsonValue::dump_pretty(int indent) const {
    std::string out;
    out.reserve(128);
    dump_pretty_impl(*this, out, indent < 0 ? 0 : indent, 0);
    return out;
}

Result<JsonValue> parse_json(std::string_view input, size_t max_depth) {
    Parser parser(input, max_depth);
    return parser.parse();
}

}  // namespace sillycon
