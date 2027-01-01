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

#include "sillycon/server/skill_mcp_server.h"
#include "sillycon/json.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <istream>
#include <ostream>
#include <string>
#include <utility>

#ifndef SILLYCON_VERSION
#define SILLYCON_VERSION "0.1.0"
#endif

namespace sillycon {

namespace {

constexpr const char* kDefaultProtocolVersion = "2024-11-05";
constexpr int64_t kErrParseError = -32700;
constexpr int64_t kErrInvalidRequest = -32600;
constexpr int64_t kErrMethodNotFound = -32601;
constexpr int64_t kErrInvalidParams = -32602;
constexpr int64_t kDefaultFindLimit = 5;
constexpr int64_t kMinFindLimit = 1;
constexpr int64_t kMaxFindLimit = 20;

std::string make_result_response(const JsonValue& id, JsonValue result) {
    JsonValue::Object resp;
    resp["jsonrpc"] = "2.0";
    resp["id"] = id;
    resp["result"] = std::move(result);
    return JsonValue(std::move(resp)).dump();
}

std::string make_error_response(const JsonValue& id, int64_t code, std::string message) {
    JsonValue::Object err_obj;
    err_obj["code"] = code;
    err_obj["message"] = std::move(message);

    JsonValue::Object resp;
    resp["jsonrpc"] = "2.0";
    resp["id"] = id;
    resp["error"] = JsonValue(std::move(err_obj));
    return JsonValue(std::move(resp)).dump();
}

JsonValue make_tool_text_result(std::string text, bool is_error) {
    JsonValue::Object item;
    item["type"] = "text";
    item["text"] = std::move(text);

    JsonValue::Array content;
    content.push_back(JsonValue(std::move(item)));

    JsonValue::Object result;
    result["content"] = JsonValue(std::move(content));
    result["isError"] = is_error;
    return JsonValue(std::move(result));
}

const JsonValue& build_tools_list_result() {
    static const JsonValue kCached = [] {
        JsonValue::Object find_query_prop;
        find_query_prop["type"] = "string";
        find_query_prop["description"] = "Keyword or phrase to search skills.";

        JsonValue::Object find_limit_prop;
        find_limit_prop["type"] = "integer";
        find_limit_prop["description"] = "Maximum number of matching skills to return (1-20, default 5).";
        find_limit_prop["default"] = kDefaultFindLimit;

        JsonValue::Object find_props;
        find_props["query"] = JsonValue(std::move(find_query_prop));
        find_props["limit"] = JsonValue(std::move(find_limit_prop));

        JsonValue::Array find_required;
        find_required.push_back("query");

        JsonValue::Object find_schema;
        find_schema["type"] = "object";
        find_schema["properties"] = JsonValue(std::move(find_props));
        find_schema["required"] = JsonValue(std::move(find_required));

        JsonValue::Object find_tool;
        find_tool["name"] = "find_skills";
        find_tool["description"] = "Search available skills by keyword in the O(1) skill LUT.";
        find_tool["inputSchema"] = JsonValue(std::move(find_schema));

        JsonValue::Object load_name_prop;
        load_name_prop["type"] = "string";
        load_name_prop["description"] = "Exact skill name from find_skills.";

        JsonValue::Object load_props;
        load_props["name"] = JsonValue(std::move(load_name_prop));

        JsonValue::Array load_required;
        load_required.push_back("name");

        JsonValue::Object load_schema;
        load_schema["type"] = "object";
        load_schema["properties"] = JsonValue(std::move(load_props));
        load_schema["required"] = JsonValue(std::move(load_required));

        JsonValue::Object load_tool;
        load_tool["name"] = "load_skill";
        load_tool["description"] = "Load full SKILL.md instructions for a skill by exact name (O(1) LUT lookup).";
        load_tool["inputSchema"] = JsonValue(std::move(load_schema));

        JsonValue::Array tools;
        tools.push_back(JsonValue(std::move(find_tool)));
        tools.push_back(JsonValue(std::move(load_tool)));

        JsonValue::Object result;
        result["tools"] = JsonValue(std::move(tools));
        return JsonValue(std::move(result));
    }();
    return kCached;
}

JsonValue build_initialize_result(const JsonValue* params) {
    std::string protocol_version = kDefaultProtocolVersion;
    if (params && params->is_object()) {
        const JsonValue* pv = params->find("protocolVersion");
        if (pv && pv->is_string() && !pv->as_string().empty()) {
            protocol_version = pv->as_string();
        }
    }

    JsonValue::Object capabilities;
    capabilities["tools"] = JsonValue(JsonValue::Object{});

    JsonValue::Object server_info;
    server_info["name"] = "sillycon-skills";
    server_info["version"] = SILLYCON_VERSION;

    JsonValue::Object result;
    result["protocolVersion"] = std::move(protocol_version);
    result["capabilities"] = JsonValue(std::move(capabilities));
    result["serverInfo"] = JsonValue(std::move(server_info));
    return JsonValue(std::move(result));
}

bool is_whitespace_only(std::string_view s) {
    for (unsigned char ch : s) {
        if (!std::isspace(ch)) return false;
    }
    return true;
}

bool read_bounded_line(std::istream& in, std::string& out, size_t max_bytes, bool& exceeded) {
    out.clear();
    exceeded = false;
    if (!in.good()) return false;

    char buf[4096];
    bool any = false;
    while (in.good()) {
        in.getline(buf, sizeof(buf));
        const std::streamsize got = in.gcount();
        if (got == 0 && in.eof()) break;
        any = true;
        const bool hit_newline = !in.fail() || in.eof();
        // When getline hits '\n', gcount() includes the delimiter (not stored in buf).
        const size_t chunk_len = (!in.fail() && !in.eof() && got > 0) ? static_cast<size_t>(got - 1)
                                                                       : static_cast<size_t>(got);
        if (!exceeded) {
            if (out.size() + chunk_len <= max_bytes) {
                out.append(buf, chunk_len);
            } else {
                const size_t rem = max_bytes - out.size();
                if (rem > 0) out.append(buf, rem);
                exceeded = true;
            }
        }
        if (hit_newline) break;
        if (in.fail() && !in.eof()) {
            in.clear();
        }
    }
    if (!any) return false;
    if (!exceeded && !out.empty() && out.back() == '\r') {
        out.pop_back();
    }
    return true;
}

}  // namespace

SkillMcpServer::SkillMcpServer(const SkillLut& lut) : lut_(lut) {}

std::optional<std::string> SkillMcpServer::handle_message(std::string_view json_line) const {
    if (json_line.size() > kMaxMessageBytes) {
        return make_error_response(JsonValue(nullptr), kErrInvalidRequest, "Invalid Request: message exceeds 1 MiB limit");
    }

    auto parsed = parse_json(json_line);
    if (!parsed) {
        return make_error_response(JsonValue(nullptr), kErrParseError, "Parse error");
    }

    const JsonValue& root = parsed.value();
    if (!root.is_object()) {
        return make_error_response(JsonValue(nullptr), kErrInvalidRequest, "Invalid Request");
    }

    const JsonValue* id_field = root.find("id");
    JsonValue response_id = id_field ? *id_field : JsonValue(nullptr);

    const JsonValue* method_field = root.find("method");
    if (!method_field || !method_field->is_string() || method_field->as_string().empty()) {
        return make_error_response(response_id, kErrInvalidRequest, "Invalid Request");
    }

    if (!id_field) {
        return std::nullopt;
    }

    const std::string& method = method_field->as_string();
    const JsonValue* params = root.find("params");

    if (method == "initialize") {
        return make_result_response(response_id, build_initialize_result(params));
    }

    if (method == "ping") {
        return make_result_response(response_id, JsonValue(JsonValue::Object{}));
    }

    if (method == "tools/list") {
        return make_result_response(response_id, build_tools_list_result());
    }

    if (method == "tools/call") {
        if (!params || !params->is_object()) {
            return make_error_response(response_id, kErrInvalidParams, "Invalid params");
        }

        const JsonValue* name_field = params->find("name");
        if (!name_field || !name_field->is_string() || name_field->as_string().empty()) {
            return make_error_response(response_id, kErrInvalidParams, "Invalid params: missing tool name");
        }

        const JsonValue::Object empty_args;
        const JsonValue::Object* args = &empty_args;
        if (const JsonValue* args_field = params->find("arguments"); args_field && !args_field->is_null()) {
            if (!args_field->is_object()) {
                return make_error_response(response_id, kErrInvalidParams, "Invalid params: arguments must be an object");
            }
            args = &args_field->as_object();
        }

        const std::string& tool_name = name_field->as_string();

        if (tool_name == "find_skills") {
            std::string query;
            if (auto it = args->find("query"); it != args->end() && !it->second.is_null()) {
                if (!it->second.is_string()) {
                    return make_error_response(response_id, kErrInvalidParams, "Invalid params: query must be a string");
                }
                query = it->second.as_string();
            }

            int64_t limit = kDefaultFindLimit;
            if (auto it = args->find("limit"); it != args->end() && !it->second.is_null()) {
                if (!it->second.is_number()) {
                    return make_error_response(response_id, kErrInvalidParams, "Invalid params: limit must be an integer");
                }
                limit = std::clamp(it->second.as_int(kDefaultFindLimit), kMinFindLimit, kMaxFindLimit);
            }

            auto matches = lut_.find(query, static_cast<size_t>(limit));
            JsonValue::Array arr;
            arr.reserve(matches.size());
            for (const auto& skill : matches) {
                JsonValue::Object entry;
                entry["name"] = std::string(skill.name);
                entry["description"] = std::string(skill.description);
                arr.push_back(JsonValue(std::move(entry)));
            }
            return make_result_response(response_id, make_tool_text_result(JsonValue(std::move(arr)).dump(), false));
        }

        if (tool_name == "load_skill") {
            auto it = args->find("name");
            if (it == args->end() || !it->second.is_string() || it->second.as_string().empty()) {
                return make_error_response(response_id, kErrInvalidParams, "Invalid params: name must be a non-empty string");
            }

            auto body = lut_.load_body(it->second.as_string());
            if (!body) {
                return make_result_response(response_id, make_tool_text_result(body.error().message, true));
            }
            return make_result_response(response_id, make_tool_text_result(std::move(body.value()), false));
        }

        return make_error_response(response_id, kErrInvalidParams, "Unknown tool: " + tool_name);
    }

    return make_error_response(response_id, kErrMethodNotFound, "Method not found: " + method);
}

int SkillMcpServer::run_stdio(std::istream& in, std::ostream& out) const {
    std::string line;
    bool exceeded = false;
    while (read_bounded_line(in, line, kMaxMessageBytes, exceeded)) {
        if (exceeded) {
            out << make_error_response(JsonValue(nullptr), kErrInvalidRequest,
                                       "Invalid Request: message exceeds 1 MiB limit")
                << '\n';
            out.flush();
            if (!out.good()) return 1;
            continue;
        }
        if (is_whitespace_only(line)) {
            continue;
        }
        auto resp = handle_message(line);
        if (resp.has_value()) {
            out << *resp << '\n';
            out.flush();
            if (!out.good()) return 1;
        }
    }
    return 0;
}

}  // namespace sillycon
