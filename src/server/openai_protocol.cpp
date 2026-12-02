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

#include "openai_protocol.h"

#include <algorithm>
#include <cctype>
#include <chrono>

namespace sillycon::server_detail {

namespace {

constexpr uint32_t kDefaultMaxTokens = 1024;
constexpr uint32_t kMaxAllowedTokens = 16384;
constexpr size_t kMaxStopSequences = 16;

std::string extract_message_content(const JsonValue& msg) {
    const auto* content = msg.find("content");
    if (!content || content->is_null()) return "";
    if (content->is_string()) return content->as_string();
    if (content->is_array()) {
        std::string combined;
        for (const auto& part : content->as_array()) {
            if (part.is_string()) {
                combined += part.as_string();
            } else if (part.is_object()) {
                const auto* type = part.find("type");
                const auto* text = part.find("text");
                if (text && text->is_string() &&
                    (!type || (type->is_string() &&
                               (type->as_string() == "text" || type->as_string() == "input_text")))) {
                    combined += text->as_string();
                }
            }
        }
        return combined;
    }
    return "";
}

std::string format_assistant_tool_calls(const JsonValue& msg) {
    const auto* tcs = msg.find("tool_calls");
    if (!tcs || !tcs->is_array()) return "";
    std::string out;
    for (const auto& tc : tcs->as_array()) {
        if (!tc.is_object()) continue;
        const auto* fn = tc.find("function");
        if (!fn || !fn->is_object()) continue;
        const auto* name = fn->find("name");
        if (!name || !name->is_string()) continue;

        JsonValue::Object payload;
        payload["name"] = name->as_string();
        if (const auto* args = fn->find("arguments")) {
            if (args->is_string()) {
                auto parsed_args = parse_json(args->as_string());
                payload["arguments"] = parsed_args ? std::move(parsed_args.value()) : JsonValue(args->as_string());
            } else {
                payload["arguments"] = *args;
            }
        } else {
            payload["arguments"] = JsonValue::Object{};
        }
        out += "<tool_call>\n" + JsonValue(std::move(payload)).dump() + "\n</tool_call>\n";
    }
    return out;
}

std::string build_tools_instruction(const JsonValue::Array& tools) {
    JsonValue::Array compact_tools;
    for (const auto& tool : tools) {
        if (!tool.is_object()) continue;
        const auto* fn = tool.find("function");
        if (fn && fn->is_object()) {
            compact_tools.push_back(*fn);
        } else {
            compact_tools.push_back(tool);
        }
    }
    if (compact_tools.empty()) return "";

    std::string out =
        "You have access to the following tools. To call a tool, respond with a JSON object inside "
        "<tool_call> and </tool_call> tags using the exact format "
        "{\"name\": \"<tool_name>\", \"arguments\": {<args>}}.\nTools:\n";
    out += JsonValue(std::move(compact_tools)).dump();
    return out;
}

enum class ChatTemplateKind { Default, ChatML, Llama3 };

ChatTemplateKind detect_chat_template(const Tokenizer& tokenizer) {
    if (tokenizer.has_token("<|im_start|>") && tokenizer.has_token("<|im_end|>")) {
        return ChatTemplateKind::ChatML;
    }
    if (tokenizer.has_token("<|start_header_id|>") && tokenizer.has_token("<|eot_id|>")) {
        return ChatTemplateKind::Llama3;
    }
    return ChatTemplateKind::Default;
}

void append_turn(std::string& prompt, ChatTemplateKind kind, const std::string& role, const std::string& content) {
    switch (kind) {
        case ChatTemplateKind::ChatML:
            prompt += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
            break;
        case ChatTemplateKind::Llama3:
            prompt += "<|start_header_id|>" + role + "<|end_header_id|>\n\n" + content + "<|eot_id|>";
            break;
        case ChatTemplateKind::Default:
            prompt += "<|" + role + "|>\n" + content + "\n";
            break;
    }
}

void append_assistant_prefix(std::string& prompt, ChatTemplateKind kind) {
    switch (kind) {
        case ChatTemplateKind::ChatML:
            prompt += "<|im_start|>assistant\n";
            break;
        case ChatTemplateKind::Llama3:
            prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            break;
        case ChatTemplateKind::Default:
            prompt += "<|assistant|>\n";
            break;
    }
}

}  // namespace

int64_t unix_timestamp_now() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

std::string trim_ascii(std::string_view sv) {
    size_t start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start]))) ++start;
    size_t end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1]))) --end;
    return std::string(sv.substr(start, end - start));
}

std::string error_body(const std::string& message, const std::string& type) {
    JsonValue::Object inner;
    inner["message"] = message;
    inner["type"] = type;
    JsonValue::Object root;
    root["error"] = JsonValue(std::move(inner));
    return JsonValue(std::move(root)).dump();
}

Result<ParsedChatRequest> parse_chat_request(const std::string& body, const Tokenizer& tokenizer) {
    auto parsed = parse_json(body);
    if (!parsed || !parsed.value().is_object()) {
        return err("Invalid JSON request body");
    }
    const auto& obj = parsed.value();
    const auto* msgs = obj.find("messages");
    if (!msgs || !msgs->is_array() || msgs->as_array().empty()) {
        return err("Field 'messages' must be a non-empty array");
    }

    ParsedChatRequest req;
    req.params.max_tokens = kDefaultMaxTokens;

    if (const auto* s = obj.find("stream"); s && s->is_bool()) {
        req.stream = s->as_bool();
    }
    if (const auto* so = obj.find("stream_options"); so && so->is_object()) {
        if (const auto* iu = so->find("include_usage"); iu && iu->is_bool()) {
            req.include_usage = iu->as_bool();
        }
    }

    const JsonValue* max_tok_field = obj.find("max_completion_tokens");
    if (!max_tok_field || max_tok_field->is_null()) {
        max_tok_field = obj.find("max_tokens");
    }
    if (max_tok_field && !max_tok_field->is_null()) {
        if (!max_tok_field->is_number()) return err("Field 'max_tokens' must be a number");
        int64_t v = max_tok_field->as_int(kDefaultMaxTokens);
        if (v < 1) return err("max_tokens must be >= 1");
        req.params.max_tokens = static_cast<uint32_t>(std::min<int64_t>(v, kMaxAllowedTokens));
    }

    if (const auto* temp = obj.find("temperature"); temp && !temp->is_null()) {
        if (!temp->is_number()) return err("Field 'temperature' must be a number");
        double tv = temp->as_double(0.0);
        if (tv < 0.0 || tv > 5.0) return err("temperature out of range [0, 5]");
        req.params.temperature = static_cast<float>(tv);
    }
    if (const auto* tp = obj.find("top_p"); tp && !tp->is_null()) {
        if (!tp->is_number()) return err("Field 'top_p' must be a number");
        double pv = tp->as_double(0.95);
        if (pv <= 0.0 || pv > 1.0) return err("top_p out of range (0, 1]");
        req.params.top_p = static_cast<float>(pv);
    }
    if (const auto* seed = obj.find("seed"); seed && seed->is_number()) {
        req.params.seed = static_cast<uint64_t>(seed->as_int(42));
    }

    if (const auto* stop = obj.find("stop"); stop && !stop->is_null()) {
        if (stop->is_string()) {
            if (!stop->as_string().empty()) req.stop_sequences.push_back(stop->as_string());
        } else if (stop->is_array()) {
            for (const auto& item : stop->as_array()) {
                if (req.stop_sequences.size() >= kMaxStopSequences) break;
                if (item.is_string() && !item.as_string().empty()) {
                    req.stop_sequences.push_back(item.as_string());
                }
            }
        }
    }

    bool tool_choice_none = false;
    if (const auto* tc = obj.find("tool_choice"); tc && tc->is_string() && tc->as_string() == "none") {
        tool_choice_none = true;
    }

    std::string tools_block;
    if (!tool_choice_none) {
        if (const auto* tools = obj.find("tools"); tools && tools->is_array() && !tools->as_array().empty()) {
            tools_block = build_tools_instruction(tools->as_array());
            req.tools_enabled = !tools_block.empty();
        }
    }

    ChatTemplateKind tmpl = detect_chat_template(tokenizer);
    if (tmpl == ChatTemplateKind::ChatML) {
        if (auto id = tokenizer.token_id("<|im_end|>")) req.params.stop_token_ids.push_back(*id);
    } else if (tmpl == ChatTemplateKind::Llama3) {
        if (auto id = tokenizer.token_id("<|eot_id|>")) req.params.stop_token_ids.push_back(*id);
    }

    bool injected_tools = false;
    for (const auto& m : msgs->as_array()) {
        if (!m.is_object()) continue;
        const auto* role_v = m.find("role");
        if (!role_v || !role_v->is_string()) continue;
        std::string role = role_v->as_string();
        if (role == "developer") role = "system";

        std::string text = extract_message_content(m);
        if (role == "assistant") {
            std::string tc_text = format_assistant_tool_calls(m);
            if (!tc_text.empty()) {
                if (!text.empty()) text += "\n";
                text += tc_text;
            }
        } else if (role == "tool") {
            std::string prefix;
            if (const auto* name = m.find("name"); name && name->is_string() && !name->as_string().empty()) {
                prefix = "Tool " + name->as_string() + " result:\n";
            } else if (const auto* tcid = m.find("tool_call_id"); tcid && tcid->is_string()) {
                prefix = "Tool result (" + tcid->as_string() + "):\n";
            }
            text = prefix + text;
        } else if (role == "system" && req.tools_enabled && !injected_tools) {
            if (!text.empty()) text += "\n\n";
            text += tools_block;
            injected_tools = true;
        }

        append_turn(req.prompt, tmpl, role, text);
    }

    if (req.tools_enabled && !injected_tools) {
        std::string sys_prefix;
        append_turn(sys_prefix, tmpl, "system", tools_block);
        req.prompt = sys_prefix + req.prompt;
    }

    append_assistant_prefix(req.prompt, tmpl);
    return req;
}

bool trim_at_stop_sequence(std::string& text, const std::vector<std::string>& stops) {
    size_t earliest = std::string::npos;
    for (const auto& s : stops) {
        if (s.empty()) continue;
        size_t pos = text.find(s);
        if (pos != std::string::npos && (earliest == std::string::npos || pos < earliest)) {
            earliest = pos;
        }
    }
    if (earliest != std::string::npos) {
        text.resize(earliest);
        return true;
    }
    return false;
}

std::vector<ParsedToolCall> extract_tool_calls_from_text(const std::string& text, std::string& cleaned_text) {
    constexpr std::string_view kOpenTag = "<tool_call>";
    constexpr std::string_view kCloseTag = "</tool_call>";

    std::vector<ParsedToolCall> calls;
    std::string remaining;
    size_t cursor = 0;

    while (cursor < text.size()) {
        size_t open_pos = text.find(kOpenTag, cursor);
        if (open_pos == std::string::npos) {
            remaining.append(text, cursor, std::string::npos);
            break;
        }
        size_t close_pos = text.find(kCloseTag, open_pos + kOpenTag.size());
        if (close_pos == std::string::npos) {
            remaining.append(text, cursor, std::string::npos);
            break;
        }

        std::string inner = trim_ascii(std::string_view(text).substr(
            open_pos + kOpenTag.size(),
            close_pos - (open_pos + kOpenTag.size())));

        auto parsed = parse_json(inner);
        bool valid = false;
        if (parsed && parsed.value().is_object()) {
            const auto* name = parsed.value().find("name");
            if (name && name->is_string() && !name->as_string().empty()) {
                ParsedToolCall tc;
                tc.name = name->as_string();
                const auto* args = parsed.value().find("arguments");
                if (!args || args->is_null()) {
                    tc.arguments_json = "{}";
                } else if (args->is_string()) {
                    tc.arguments_json = args->as_string();
                } else {
                    tc.arguments_json = args->dump();
                }
                calls.push_back(std::move(tc));
                valid = true;
            }
        }

        if (valid) {
            remaining.append(text, cursor, open_pos - cursor);
        } else {
            remaining.append(text, cursor, (close_pos + kCloseTag.size()) - cursor);
        }
        cursor = close_pos + kCloseTag.size();
    }

    cleaned_text = calls.empty() ? text : trim_ascii(remaining);
    return calls;
}

JsonValue make_usage_json(const TelemetrySnapshot& t) {
    JsonValue::Object usage;
    usage["prompt_tokens"] = static_cast<int64_t>(t.prompt_tokens);
    usage["completion_tokens"] = static_cast<int64_t>(t.generated_tokens);
    usage["total_tokens"] = static_cast<int64_t>(t.prompt_tokens + t.generated_tokens);
    return JsonValue(std::move(usage));
}

JsonValue make_model_entry(const std::string& model_name, int64_t created) {
    JsonValue::Object model;
    model["id"] = model_name;
    model["object"] = "model";
    model["created"] = created;
    model["owned_by"] = "sillycon";
    return JsonValue(std::move(model));
}

std::string format_sse_data(const JsonValue& payload) {
    return "data: " + payload.dump() + "\n\n";
}

JsonValue make_sse_chunk(
    const std::string& id,
    int64_t created,
    const std::string& model,
    JsonValue::Object delta,
    const std::optional<std::string>& finish_reason) {
    JsonValue::Object choice;
    choice["index"] = 0;
    choice["delta"] = JsonValue(std::move(delta));
    choice["finish_reason"] = finish_reason ? JsonValue(*finish_reason) : JsonValue(nullptr);
    JsonValue::Array choices;
    choices.emplace_back(std::move(choice));

    JsonValue::Object chunk;
    chunk["id"] = id;
    chunk["object"] = "chat.completion.chunk";
    chunk["created"] = created;
    chunk["model"] = model;
    chunk["choices"] = JsonValue(std::move(choices));
    return JsonValue(std::move(chunk));
}

JsonValue make_tool_call_delta_entry(
    size_t index,
    const std::string& call_id,
    const ParsedToolCall& tc) {
    JsonValue::Object fn;
    fn["name"] = tc.name;
    fn["arguments"] = tc.arguments_json;
    JsonValue::Object entry;
    entry["index"] = static_cast<int64_t>(index);
    entry["id"] = call_id;
    entry["type"] = "function";
    entry["function"] = JsonValue(std::move(fn));
    return JsonValue(std::move(entry));
}

}  // namespace sillycon::server_detail
