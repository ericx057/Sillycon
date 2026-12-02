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

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace sillycon {

namespace {

class Parser {
public:
    Parser(std::string_view input, size_t max_depth)
        : input_(input), max_depth_(max_depth) {}

    Result<JsonValue> parse() {
        skip_ws();
        auto val = parse_value(0);
        if (!val) return val;
        skip_ws();
        if (pos_ != input_.size()) {
            return err("Unexpected trailing characters in JSON");
        }
        return val;
    }

private:
    void skip_ws() {
        while (pos_ < input_.size()) {
            char c = input_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool consume(std::string_view literal) {
        if (input_.substr(pos_, literal.size()) == literal) {
            pos_ += literal.size();
            return true;
        }
        return false;
    }

    Result<JsonValue> parse_value(size_t depth) {
        if (depth > max_depth_) return err("JSON nesting depth exceeded");
        skip_ws();
        if (pos_ >= input_.size()) return err("Unexpected end of JSON");

        char c = input_[pos_];
        if (c == '{') return parse_object(depth + 1);
        if (c == '[') return parse_array(depth + 1);
        if (c == '"') {
            auto s = parse_string();
            if (!s) return s.error();
            return JsonValue(std::move(s.value()));
        }
        if (c == 't') {
            if (!consume("true")) return err("Invalid literal");
            return JsonValue(true);
        }
        if (c == 'f') {
            if (!consume("false")) return err("Invalid literal");
            return JsonValue(false);
        }
        if (c == 'n') {
            if (!consume("null")) return err("Invalid literal");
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
        if (pos_ + 4 > input_.size()) return err("Truncated unicode escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = input_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return err("Invalid hex digit in unicode escape");
        }
        return v;
    }

    Result<std::string> parse_string() {
        if (pos_ >= input_.size() || input_[pos_] != '"') return err("Expected '\"'");
        ++pos_;
        std::string out;
        while (pos_ < input_.size()) {
            char c = input_[pos_++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20u) return err("Unescaped control character");
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= input_.size()) return err("Unterminated escape sequence");
            char esc = input_[pos_++];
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
                        if (pos_ + 2 > input_.size() || input_[pos_] != '\\' || input_[pos_ + 1] != 'u') {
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
        }
        return err("Unterminated string");
    }

    Result<JsonValue> parse_number() {
        size_t start = pos_;
        if (input_[pos_] == '-') ++pos_;
        if (pos_ >= input_.size()) return err("Invalid number");

        if (input_[pos_] == '0') {
            ++pos_;
        } else if (input_[pos_] >= '1' && input_[pos_] <= '9') {
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') ++pos_;
        } else {
            return err("Invalid number format");
        }

        bool is_float = false;
        if (pos_ < input_.size() && input_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
                return err("Expected digit after decimal point");
            }
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') ++pos_;
        }
        if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) ++pos_;
            if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
                return err("Expected exponent digits");
            }
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') ++pos_;
        }

        std::string_view token = input_.substr(start, pos_ - start);
        if (!is_float) {
            int64_t iv = 0;
            auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), iv);
            if (ec == std::errc() && ptr == token.data() + token.size()) {
                return JsonValue(iv);
            }
        }
        std::string buf(token);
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
        if (pos_ < input_.size() && input_[pos_] == ']') {
            ++pos_;
            return JsonValue(std::move(arr));
        }
        while (true) {
            auto item = parse_value(depth);
            if (!item) return item;
            arr.push_back(std::move(item.value()));
            skip_ws();
            if (pos_ >= input_.size()) return err("Unterminated array");
            if (input_[pos_] == ']') {
                ++pos_;
                return JsonValue(std::move(arr));
            }
            if (input_[pos_] != ',') return err("Expected ',' or ']' in array");
            ++pos_;
        }
    }

    Result<JsonValue> parse_object(size_t depth) {
        ++pos_;
        JsonValue::Object obj;
        skip_ws();
        if (pos_ < input_.size() && input_[pos_] == '}') {
            ++pos_;
            return JsonValue(std::move(obj));
        }
        while (true) {
            skip_ws();
            auto key = parse_string();
            if (!key) return key.error();
            skip_ws();
            if (pos_ >= input_.size() || input_[pos_] != ':') return err("Expected ':' in object");
            ++pos_;
            auto val = parse_value(depth);
            if (!val) return val;
            obj.insert_or_assign(std::move(key.value()), std::move(val.value()));
            skip_ws();
            if (pos_ >= input_.size()) return err("Unterminated object");
            if (input_[pos_] == '}') {
                ++pos_;
                return JsonValue(std::move(obj));
            }
            if (input_[pos_] != ',') return err("Expected ',' or '}' in object");
            ++pos_;
        }
    }

    std::string_view input_;
    size_t max_depth_;
    size_t pos_ = 0;
};

void escape_json_string(const std::string& s, std::string& out) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
}

void dump_impl(const JsonValue& val, std::string& out) {
    if (val.is_null()) {
        out += "null";
    } else if (val.is_bool()) {
        out += val.as_bool() ? "true" : "false";
    } else if (val.is_int()) {
        out += std::to_string(val.as_int());
    } else if (val.is_double()) {
        double d = val.as_double();
        if (!std::isfinite(d)) {
            out += "null";
        } else {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", d);
            out += buf;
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
            out += "[]";
            return;
        }
        out += "[\n";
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
            out += "{}";
            return;
        }
        out += "{\n";
        size_t i = 0;
        for (const auto& [k, v] : obj) {
            append_indent(out, (depth + 1) * indent);
            escape_json_string(k, out);
            out += ": ";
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
    dump_impl(*this, out);
    return out;
}

std::string JsonValue::dump_pretty(int indent) const {
    std::string out;
    dump_pretty_impl(*this, out, indent < 0 ? 0 : indent, 0);
    return out;
}

Result<JsonValue> parse_json(std::string_view input, size_t max_depth) {
    Parser parser(input, max_depth);
    return parser.parse();
}

}  // namespace sillycon
