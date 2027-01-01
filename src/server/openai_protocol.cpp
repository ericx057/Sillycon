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
#include <cstdlib>
#include <unordered_map>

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

enum class ChatTemplateKind { Default, ChatML, Llama3, Inkling2 };

ChatTemplateKind detect_chat_template(const Tokenizer& tokenizer) {
    if (tokenizer.has_token("<|message_user|>") && tokenizer.has_token("<|end_message|>")) {
        return ChatTemplateKind::Inkling2;
    }
    if (tokenizer.has_token("<|im_start|>") && tokenizer.has_token("<|im_end|>")) {
        return ChatTemplateKind::ChatML;
    }
    if (tokenizer.has_token("<|start_header_id|>") && tokenizer.has_token("<|eot_id|>")) {
        return ChatTemplateKind::Llama3;
    }
    return ChatTemplateKind::Default;
}

std::string format_inkling2_prompt(
    const JsonValue::Array& messages,
    const JsonValue* tools,
    bool tool_choice_none,
    const std::string& reasoning_effort) {
    std::string prompt;
    if (!tool_choice_none && tools && tools->is_array() && !tools->as_array().empty()) {
        JsonValue::Array specs;
        for (const auto& tool : tools->as_array()) {
            if (!tool.is_object()) continue;
            const auto* fn = tool.find("function");
            const JsonValue& src = (fn && fn->is_object()) ? *fn : tool;
            const auto* name = src.find("name");
            if (!name || !name->is_string()) continue;
            JsonValue::Object spec;
            if (const auto* d = src.find("description"); d && d->is_string()) {
                spec["description"] = d->as_string();
            } else {
                spec["description"] = "";
            }
            spec["name"] = name->as_string();
            if (const auto* p = src.find("parameters"); p && p->is_object()) {
                spec["parameters"] = *p;
            } else {
                spec["parameters"] = JsonValue::Object{};
            }
            if (const auto* t = tool.find("type"); t && t->is_string()) {
                spec["type"] = t->as_string();
            } else {
                spec["type"] = "function";
            }
            specs.emplace_back(std::move(spec));
        }
        if (!specs.empty()) {
            prompt += "<|message_system|>tool_declare<|content_xml|>" +
                      JsonValue(std::move(specs)).dump() + "<|end_message|>";
        }
    }

    auto emit_effort = [&]() {
        prompt += "<|message_system|><|content_text|>Thinking effort level: " +
                  reasoning_effort + "<|end_message|>";
    };

    bool effort_emitted = false;
    bool tool_id_index_built = false;
    std::unordered_map<std::string_view, std::string_view> tool_id_to_name;
    auto ensure_tool_id_index = [&]() {
        if (tool_id_index_built) return;
        tool_id_index_built = true;
        for (const auto& prev : messages) {
            if (!prev.is_object()) continue;
            const auto* pr = prev.find("role");
            const auto* ptcs = prev.find("tool_calls");
            if (!pr || !pr->is_string() || pr->as_string() != "assistant" || !ptcs || !ptcs->is_array()) continue;
            for (const auto& tc : ptcs->as_array()) {
                const auto* id = tc.find("id");
                const auto* fn = tc.find("function");
                if (id && id->is_string() && fn && fn->is_object()) {
                    if (const auto* fn_name = fn->find("name"); fn_name && fn_name->is_string()) {
                        tool_id_to_name.emplace(id->as_string(), fn_name->as_string());
                    }
                }
            }
        }
    };

    for (const auto& m : messages) {
        if (!m.is_object()) continue;
        const auto* role_v = m.find("role");
        if (!role_v || !role_v->is_string()) continue;
        std::string role = role_v->as_string();
        if (role == "developer") role = "system";

        if (!effort_emitted && role != "system") {
            emit_effort();
            effort_emitted = true;
        }

        std::string rtok;
        if (role == "system") rtok = "<|message_system|>";
        else if (role == "user") rtok = "<|message_user|>";
        else if (role == "assistant") rtok = "<|message_model|>";
        else if (role == "tool") {
            rtok = "<|message_tool|>";
            if (const auto* name = m.find("name"); name && name->is_string() && !name->as_string().empty()) {
                rtok += name->as_string();
            } else if (const auto* tcid = m.find("tool_call_id"); tcid && tcid->is_string()) {
                ensure_tool_id_index();
                if (auto it = tool_id_to_name.find(tcid->as_string()); it != tool_id_to_name.end()) {
                    rtok.append(it->second.data(), it->second.size());
                }
            }
        } else {
            rtok = "<|message_user|>";
        }

        if (role == "assistant") {
            if (const auto* rc = m.find("reasoning_content"); rc && rc->is_string() && !rc->as_string().empty()) {
                prompt += rtok + "<|content_thinking|>" + rc->as_string() + "<|end_message|>";
            }
        }

        std::string text = extract_message_content(m);
        const auto* tcs = m.find("tool_calls");
        bool has_tcs = (role == "assistant" && tcs && tcs->is_array() && !tcs->as_array().empty());
        if (!text.empty() || !has_tcs) {
            prompt += rtok + "<|content_text|>" + text + "<|end_message|>";
        }

        if (has_tcs) {
            for (const auto& tc : tcs->as_array()) {
                if (!tc.is_object()) continue;
                const auto* fn = tc.find("function");
                if (!fn || !fn->is_object()) continue;
                const auto* name = fn->find("name");
                if (!name || !name->is_string()) continue;
                JsonValue args_obj = JsonValue::Object{};
                if (const auto* args = fn->find("arguments")) {
                    if (args->is_string()) {
                        auto parsed_args = parse_json(args->as_string());
                        if (parsed_args && parsed_args.value().is_object()) {
                            args_obj = std::move(parsed_args.value());
                        }
                    } else if (args->is_object()) {
                        args_obj = *args;
                    }
                }
                prompt += "<|message_model|>" + name->as_string() + "<|content_invoke_tool_json|>{\"name\":" +
                          JsonValue(name->as_string()).dump() + ",\"args\":" + args_obj.dump() + "}<|end_message|>";
            }
        }

        if (role == "assistant") {
            prompt += "<|content_model_end_sampling|>";
        }
    }

    if (!effort_emitted) emit_effort();
    return prompt;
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
        case ChatTemplateKind::Inkling2:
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
        case ChatTemplateKind::Inkling2:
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

    ChatTemplateKind tmpl = detect_chat_template(tokenizer);
    std::string tools_block;
    if (!tool_choice_none) {
        if (const auto* tools = obj.find("tools"); tools && tools->is_array() && !tools->as_array().empty()) {
            if (tmpl == ChatTemplateKind::Inkling2) {
                for (const auto& tool : tools->as_array()) {
                    if (tool.is_object()) {
                        req.tools_enabled = true;
                        break;
                    }
                }
            } else {
                tools_block = build_tools_instruction(tools->as_array());
                req.tools_enabled = !tools_block.empty();
            }
        }
    }

    if (tmpl == ChatTemplateKind::Inkling2) {
        req.is_inkling2 = true;
        if (auto id = tokenizer.token_id("<|content_model_end_sampling|>")) {
            req.params.stop_token_ids.push_back(*id);
        }
        std::string effort = "0.2";
        if (const char* env_eff = std::getenv("SILLYCON_REASONING_EFFORT"); env_eff && *env_eff != '\0') {
            effort = env_eff;
        }
        if (const auto* re = obj.find("reasoning_effort"); re && re->is_string()) {
            const std::string& e = re->as_string();
            if (e == "none") effort = "0";
            else if (e == "minimal") effort = "0.1";
            else if (e == "low") effort = "0.2";
            else if (e == "medium") effort = "0.7";
            else if (e == "high") effort = "0.9";
            else if (e == "xhigh" || e == "max") effort = "0.99";
        } else if (!req.tools_enabled && msgs->as_array().size() <= 2) {
            const std::string last_user = extract_message_content(msgs->as_array().back());
            if (last_user.size() < 512 &&
                (last_user.find("Reply with only") != std::string::npos ||
                 last_user.find("Return only") != std::string::npos ||
                 last_user.find("Output only") != std::string::npos)) {
                effort = "0";
            }
        }
        req.prompt = format_inkling2_prompt(msgs->as_array(), obj.find("tools"), tool_choice_none, effort);
        if (effort == "0" && !req.tools_enabled) {
            req.prompt += "<|message_model|><|content_text|>";
            req.inkling2_starts_in_text = true;
        }
        return req;
    }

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
                if (!args) args = parsed.value().find("args");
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

Inkling2ParsedOutput parse_inkling2_output(const std::string& raw) {
    constexpr std::string_view kModelTag = "<|message_model|>";
    constexpr std::string_view kTextTag = "<|content_text|>";
    constexpr std::string_view kThinkTag = "<|content_thinking|>";
    constexpr std::string_view kToolTag = "<|content_invoke_tool_json|>";
    constexpr std::string_view kEndMsg = "<|end_message|>";
    constexpr std::string_view kEndSampling = "<|content_model_end_sampling|>";

    Inkling2ParsedOutput out;
    std::string_view sv(raw);
    if (size_t es = sv.find(kEndSampling); es != std::string_view::npos) {
        sv = sv.substr(0, es);
    }

    size_t pos = 0;
    while (pos < sv.size()) {
        // Single-pass O(L) scan for the earliest of kTextTag / kThinkTag / kToolTag.
        size_t next_tag = std::string_view::npos;
        size_t tag_len = 0;
        enum class Kind { Text, Think, Tool } kind = Kind::Text;

        size_t scan = pos;
        while (scan < sv.size()) {
            size_t marker = sv.find("<|", scan);
            if (marker == std::string_view::npos) break;
            std::string_view rem = sv.substr(marker);
            if (rem.starts_with(kTextTag)) {
                next_tag = marker;
                tag_len = kTextTag.size();
                kind = Kind::Text;
                break;
            }
            if (rem.starts_with(kThinkTag)) {
                next_tag = marker;
                tag_len = kThinkTag.size();
                kind = Kind::Think;
                break;
            }
            if (rem.starts_with(kToolTag)) {
                next_tag = marker;
                tag_len = kToolTag.size();
                kind = Kind::Tool;
                break;
            }
            scan = marker + 2;
        }

        if (next_tag == std::string_view::npos) {
            std::string tail(sv.substr(pos));
            if (size_t mt = tail.find(kModelTag); mt != std::string::npos) {
                tail.erase(mt, kModelTag.size());
            }
            if (size_t em = tail.find(kEndMsg); em != std::string::npos) {
                tail.erase(em, kEndMsg.size());
            }
            out.content += tail;
            break;
        }

        size_t body_start = next_tag + tag_len;
        size_t body_end = sv.find(kEndMsg, body_start);
        std::string_view payload = (body_end == std::string_view::npos)
            ? sv.substr(body_start)
            : sv.substr(body_start, body_end - body_start);
        pos = (body_end == std::string_view::npos) ? sv.size() : body_end + kEndMsg.size();

        if (kind == Kind::Text) {
            out.content.append(payload.data(), payload.size());
        } else if (kind == Kind::Think) {
            out.reasoning.append(payload.data(), payload.size());
        } else {
            auto parsed = parse_json(trim_ascii(payload));
            if (parsed && parsed.value().is_object()) {
                const auto* name = parsed.value().find("name");
                if (name && name->is_string() && !name->as_string().empty()) {
                    ParsedToolCall tc;
                    tc.name = name->as_string();
                    const auto* args = parsed.value().find("args");
                    if (!args) args = parsed.value().find("arguments");
                    if (!args || args->is_null()) tc.arguments_json = "{}";
                    else if (args->is_string()) tc.arguments_json = args->as_string();
                    else tc.arguments_json = args->dump();
                    out.tool_calls.push_back(std::move(tc));
                }
            }
        }
    }
    return out;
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
