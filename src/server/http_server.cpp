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

#include "sillycon/server/http_server.h"
#include "openai_protocol.h"
#include "sillycon/json.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

namespace sillycon {

namespace {

using namespace server_detail;

constexpr size_t kMaxHeaderBytes = 64 * 1024;

const char* status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        default: return "Error";
    }
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv.size(), '\0');
    for (size_t i = 0; i < sv.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(sv[i])));
    }
    return out;
}

std::string format_http_response(const HttpResponse& resp) {
    std::ostringstream ss;
    ss << "HTTP/1.1 " << resp.status_code << " " << status_text(resp.status_code) << "\r\n"
       << "Access-Control-Allow-Origin: *\r\n";
    if (resp.status_code == 204) {
        ss << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
           << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
           << "Content-Length: 0\r\n"
           << "Connection: close\r\n\r\n";
        return ss.str();
    }
    ss << "Content-Type: " << resp.content_type << "\r\n"
       << "Content-Length: " << resp.body.size() << "\r\n"
       << "Connection: close\r\n\r\n"
       << resp.body;
    return ss.str();
}

std::string format_sse_headers() {
    return "HTTP/1.1 200 OK\r\n"
           "Content-Type: text/event-stream; charset=utf-8\r\n"
           "Cache-Control: no-cache\r\n"
           "Connection: close\r\n"
           "Access-Control-Allow-Origin: *\r\n"
           "\r\n";
}

std::optional<std::string> find_header_value(std::string_view header_block, std::string_view key_lower) {
    size_t pos = header_block.find("\r\n");
    if (pos == std::string_view::npos) return std::nullopt;
    pos += 2;
    while (pos < header_block.size()) {
        size_t line_end = header_block.find("\r\n", pos);
        if (line_end == std::string_view::npos) line_end = header_block.size();
        std::string_view line = header_block.substr(pos, line_end - pos);
        size_t colon = line.find(':');
        if (colon != std::string_view::npos &&
            to_lower_ascii(trim_ascii(line.substr(0, colon))) == key_lower) {
            return trim_ascii(line.substr(colon + 1));
        }
        if (line_end == header_block.size()) break;
        pos = line_end + 2;
    }
    return std::nullopt;
}

bool is_chunked_encoding(std::string_view header_block) {
    auto te = find_header_value(header_block, "transfer-encoding");
    return te && to_lower_ascii(*te).find("chunked") != std::string::npos;
}

enum class ChunkedParseState { Complete, Incomplete, Error, TooLarge };

// O(B) incremental HTTP/1.1 chunked transfer-encoding decoder.
struct ChunkedDecoder {
    enum class Phase { SizeLine, Data, DataCrLf, Trailers, Done, Failed };

    size_t max_body_bytes = 0;
    size_t pos = 0;
    size_t chunk_remaining = 0;
    size_t scan_pos = 0;
    Phase phase = Phase::SizeLine;
    ChunkedParseState state = ChunkedParseState::Incomplete;
    std::string decoded;

    explicit ChunkedDecoder(size_t max_bytes) : max_body_bytes(max_bytes) {}

    ChunkedParseState feed(std::string_view body) {
        if (state != ChunkedParseState::Incomplete) return state;
        while (true) {
            if (phase == Phase::SizeLine) {
                size_t search_from = scan_pos > pos ? scan_pos : pos;
                size_t line_end = body.find("\r\n", search_from);
                if (line_end == std::string_view::npos) {
                    scan_pos = body.size() > pos ? body.size() - 1 : pos;
                    return ChunkedParseState::Incomplete;
                }
                std::string_view size_part = body.substr(pos, line_end - pos);
                if (size_t semi = size_part.find(';'); semi != std::string_view::npos) {
                    size_part = size_part.substr(0, semi);
                }
                size_t hs = 0;
                while (hs < size_part.size() && std::isspace(static_cast<unsigned char>(size_part[hs]))) ++hs;
                size_t he = size_part.size();
                while (he > hs && std::isspace(static_cast<unsigned char>(size_part[he - 1]))) --he;
                std::string_view hex_sv = size_part.substr(hs, he - hs);
                if (hex_sv.empty()) {
                    phase = Phase::Failed;
                    return state = ChunkedParseState::Error;
                }

                size_t chunk_size = 0;
                for (char c : hex_sv) {
                    unsigned digit = 0;
                    if (c >= '0' && c <= '9') digit = static_cast<unsigned>(c - '0');
                    else if (c >= 'a' && c <= 'f') digit = static_cast<unsigned>(c - 'a' + 10);
                    else if (c >= 'A' && c <= 'F') digit = static_cast<unsigned>(c - 'A' + 10);
                    else {
                        phase = Phase::Failed;
                        return state = ChunkedParseState::Error;
                    }
                    if (chunk_size > (std::numeric_limits<size_t>::max() - digit) / 16) {
                        phase = Phase::Failed;
                        return state = ChunkedParseState::TooLarge;
                    }
                    chunk_size = (chunk_size << 4) | digit;
                }

                pos = line_end + 2;
                scan_pos = pos;
                if (chunk_size == 0) {
                    phase = Phase::Trailers;
                    continue;
                }
                if (chunk_size > max_body_bytes || decoded.size() > max_body_bytes - chunk_size) {
                    phase = Phase::Failed;
                    return state = ChunkedParseState::TooLarge;
                }
                chunk_remaining = chunk_size;
                phase = Phase::Data;
            } else if (phase == Phase::Data) {
                size_t avail = body.size() - pos;
                if (avail == 0) return ChunkedParseState::Incomplete;
                size_t take = std::min(avail, chunk_remaining);
                decoded.append(body.data() + pos, take);
                pos += take;
                chunk_remaining -= take;
                if (chunk_remaining > 0) return ChunkedParseState::Incomplete;
                phase = Phase::DataCrLf;
            } else if (phase == Phase::DataCrLf) {
                if (body.size() < pos + 2) return ChunkedParseState::Incomplete;
                if (body[pos] != '\r' || body[pos + 1] != '\n') {
                    phase = Phase::Failed;
                    return state = ChunkedParseState::Error;
                }
                pos += 2;
                scan_pos = pos;
                phase = Phase::SizeLine;
            } else if (phase == Phase::Trailers) {
                if (body.size() < pos + 2) return ChunkedParseState::Incomplete;
                if (body[pos] == '\r' && body[pos + 1] == '\n') {
                    pos += 2;
                    phase = Phase::Done;
                    return state = ChunkedParseState::Complete;
                }
                size_t search_from = scan_pos > pos ? scan_pos : pos;
                size_t end = body.find("\r\n\r\n", search_from);
                if (end == std::string_view::npos) {
                    scan_pos = body.size() > pos + 3 ? body.size() - 3 : pos;
                    return ChunkedParseState::Incomplete;
                }
                pos = end + 4;
                phase = Phase::Done;
                return state = ChunkedParseState::Complete;
            } else {
                return state;
            }
        }
    }
};

ChunkedParseState try_decode_chunked(std::string_view body, size_t max_body_bytes, std::string& decoded) {
    ChunkedDecoder dec(max_body_bytes);
    ChunkedParseState st = dec.feed(body);
    decoded = std::move(dec.decoded);
    return st;
}

std::string strip_query_string(const std::string& path) {
    size_t q = path.find('?');
    return q == std::string::npos ? path : path.substr(0, q);
}

}  // namespace

LocalHttpServer::LocalHttpServer(ChatBackend& backend, HttpServerConfig cfg)
    : backend_(backend), cfg_(std::move(cfg)) {}

LocalHttpServer::LocalHttpServer(InferenceEngine& engine, HttpServerConfig cfg)
    : owned_backend_(std::make_unique<EngineChatBackend>(engine)),
      backend_(*owned_backend_),
      cfg_(std::move(cfg)) {}

LocalHttpServer::~LocalHttpServer() {
    stop();
}

Result<HttpRequest> LocalHttpServer::parse_http_request(const std::string& raw, size_t max_body_bytes) {
    size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return err("Incomplete HTTP headers");
    if (hdr_end > kMaxHeaderBytes) return err("HTTP headers exceed maximum size");

    size_t first_line_end = raw.find("\r\n");
    std::istringstream iss(raw.substr(0, first_line_end));
    HttpRequest req;
    std::string raw_path;
    std::string version;
    if (!(iss >> req.method >> raw_path >> version)) {
        return err("Malformed HTTP request line");
    }
    req.path = strip_query_string(raw_path);

    std::string_view header_block(raw.data(), hdr_end);
    std::string_view raw_body(raw.data() + hdr_end + 4, raw.size() - (hdr_end + 4));

    if (is_chunked_encoding(header_block)) {
        std::string decoded;
        ChunkedParseState state = try_decode_chunked(raw_body, max_body_bytes, decoded);
        if (state == ChunkedParseState::TooLarge) return err("HTTP body exceeds configured limit");
        if (state != ChunkedParseState::Complete) return err("Malformed or incomplete chunked HTTP body");
        req.body = std::move(decoded);
        return req;
    }

    if (raw_body.size() > max_body_bytes) return err("HTTP body exceeds configured limit");
    req.body.assign(raw_body.data(), raw_body.size());
    return req;
}

std::vector<ParsedToolCall> LocalHttpServer::extract_tool_calls(const std::string& text, std::string& cleaned_text) {
    return extract_tool_calls_from_text(text, cleaned_text);
}

HttpResponse LocalHttpServer::handle_health() {
    auto t = backend_.telemetry();
    JsonValue::Object root;
    root["status"] = "ok";
    root["device"] = backend_.device_info().name;
    root["unified_memory"] = backend_.device_info().has_unified_memory;
    root["model"] = cfg_.model_name;
    root["architecture"] = backend_.architecture();
    JsonValue::Object stats;
    stats["decode_tps"] = t.decode_tps();
    stats["effective_tps"] = t.effective_tps();
    stats["skipped_tool_tokens"] = static_cast<int64_t>(t.skipped_tool_tokens);
    stats["skipped_layers"] = static_cast<int64_t>(t.skipped_layers);
    stats["prefix_cache_hits"] = static_cast<int64_t>(t.prefix_cache_hits);
    stats["gc_reclaimed_slots"] = static_cast<int64_t>(t.gc_reclaimed_slots);
    root["telemetry"] = JsonValue(std::move(stats));
    root["license"] = "AGPL-3.0-or-later";
    root["source"] = "https://github.com/ericx057/Sillycon";
    return {200, "application/json", JsonValue(std::move(root)).dump()};
}

HttpResponse LocalHttpServer::handle_models() {
    JsonValue::Array data;
    data.emplace_back(make_model_entry(cfg_.model_name, unix_timestamp_now()));
    JsonValue::Object root;
    root["object"] = "list";
    root["data"] = JsonValue(std::move(data));
    return {200, "application/json", JsonValue(std::move(root)).dump()};
}

HttpResponse LocalHttpServer::handle_model_by_id(const std::string& model_id) {
    if (model_id != cfg_.model_name) {
        return {404, "application/json", error_body("Model not found: " + model_id, "not_found_error")};
    }
    return {200, "application/json", make_model_entry(cfg_.model_name, unix_timestamp_now()).dump()};
}

namespace {

HttpResponse execute_chat_completions_non_streaming(
    ChatBackend& backend,
    const HttpServerConfig& cfg,
    const ParsedChatRequest& req) {
    auto gen = backend.generate(req.prompt, req.params);
    if (!gen) {
        return {500, "application/json", error_body(gen.error().message, "server_error")};
    }

    const auto& g = gen.value();
    std::string text = g.text;
    std::string reasoning;
    std::string finish_reason = g.finish_reason;
    if (trim_at_stop_sequence(text, req.stop_sequences)) finish_reason = "stop";

    std::vector<ParsedToolCall> all_tool_calls;
    for (const auto& tc : g.tool_calls) {
        all_tool_calls.push_back({tc.tool_name, tc.arguments_json});
    }
    if (req.is_inkling2) {
        auto parsed_ink = parse_inkling2_output(req.inkling2_starts_in_text ? ("<|content_text|>" + text) : text);
        text = std::move(parsed_ink.content);
        reasoning = std::move(parsed_ink.reasoning);
        for (auto& tc : parsed_ink.tool_calls) all_tool_calls.push_back(std::move(tc));
    } else if (req.tools_enabled) {
        std::string cleaned;
        auto parsed_calls = extract_tool_calls_from_text(text, cleaned);
        if (!parsed_calls.empty()) {
            text = std::move(cleaned);
            for (auto& tc : parsed_calls) all_tool_calls.push_back(std::move(tc));
        }
    }

    JsonValue::Object message;
    message["role"] = "assistant";
    if (!reasoning.empty()) {
        message["reasoning_content"] = reasoning;
    }
    if (!all_tool_calls.empty()) {
        message["content"] = text.empty() ? JsonValue(nullptr) : JsonValue(text);
        JsonValue::Array tcs;
        for (size_t i = 0; i < all_tool_calls.size(); ++i) {
            JsonValue::Object fn;
            fn["name"] = all_tool_calls[i].name;
            fn["arguments"] = all_tool_calls[i].arguments_json;
            JsonValue::Object tc;
            tc["id"] = "call_" + std::to_string(g.request_id) + "_" + std::to_string(i);
            tc["type"] = "function";
            tc["function"] = JsonValue(std::move(fn));
            tcs.emplace_back(std::move(tc));
        }
        message["tool_calls"] = JsonValue(std::move(tcs));
        finish_reason = "tool_calls";
    } else {
        message["content"] = text;
    }

    JsonValue::Object choice;
    choice["index"] = 0;
    choice["message"] = JsonValue(std::move(message));
    choice["finish_reason"] = finish_reason;
    JsonValue::Array choices;
    choices.emplace_back(std::move(choice));

    JsonValue::Object mf;
    mf["decode_tps"] = g.telemetry.decode_tps();
    mf["effective_tps"] = g.telemetry.effective_tps();
    mf["skipped_tool_tokens"] = static_cast<int64_t>(g.telemetry.skipped_tool_tokens);
    mf["skipped_layers"] = static_cast<int64_t>(g.telemetry.skipped_layers);

    JsonValue::Object resp;
    resp["id"] = "chatcmpl-" + std::to_string(g.request_id);
    resp["object"] = "chat.completion";
    resp["created"] = unix_timestamp_now();
    resp["model"] = cfg.model_name;
    resp["system_fingerprint"] = "sillycon";
    resp["choices"] = JsonValue(std::move(choices));
    resp["usage"] = make_usage_json(g.telemetry);
    resp["sillycon_stats"] = JsonValue(std::move(mf));
    return {200, "application/json", JsonValue(std::move(resp)).dump()};
}

void execute_chat_completions_streaming(
    ChatBackend& backend,
    const HttpServerConfig& cfg,
    const ParsedChatRequest& req,
    const std::function<bool(const std::string& wire_bytes)>& on_wire_bytes) {
    if (!on_wire_bytes(format_sse_headers())) return;

    const int64_t created = unix_timestamp_now();
    const std::string chunk_id = "chatcmpl-" + std::to_string(created);

    {
        JsonValue::Object role_delta;
        role_delta["role"] = "assistant";
        role_delta["content"] = "";
        if (!on_wire_bytes(format_sse_data(
                make_sse_chunk(chunk_id, created, cfg.model_name, std::move(role_delta), std::nullopt)))) {
            return;
        }
    }

    bool client_alive = true;
    bool hit_stop = false;
    bool in_tool_buffer = false;
    std::string pending;
    std::string stop_window;
    size_t max_stop_len = 0;
    for (const auto& s : req.stop_sequences) max_stop_len = std::max(max_stop_len, s.size());
    size_t emitted_tool_calls = 0;
    size_t tool_close_search_pos = 0;

    enum class InkSection { Header, Text, Thinking, Tool };
    InkSection ink_section = req.inkling2_starts_in_text ? InkSection::Text : InkSection::Header;
    std::string ink_tool_buf;
    std::string ink_tool_tail;
    bool ink_tool_started = false;
    size_t ink_tool_idx = 0;
    size_t ink_args_search_pos = 0;

    auto emit_text = [&](const std::string& s) {
        if (!client_alive || s.empty()) return;
        JsonValue::Object delta;
        delta["content"] = s;
        client_alive = on_wire_bytes(format_sse_data(
            make_sse_chunk(chunk_id, created, cfg.model_name, std::move(delta), std::nullopt)));
    };

    auto emit_reasoning = [&](const std::string& s) {
        if (!client_alive || s.empty()) return;
        JsonValue::Object delta;
        delta["reasoning_content"] = s;
        client_alive = on_wire_bytes(format_sse_data(
            make_sse_chunk(chunk_id, created, cfg.model_name, std::move(delta), std::nullopt)));
    };

    auto emit_tool_call = [&](const ParsedToolCall& tc) {
        if (!client_alive) return;
        size_t idx = emitted_tool_calls++;
        JsonValue::Array tc_arr;
        tc_arr.emplace_back(make_tool_call_delta_entry(
            idx, "call_" + std::to_string(created) + "_" + std::to_string(idx), tc));
        JsonValue::Object delta;
        delta["tool_calls"] = JsonValue(std::move(tc_arr));
        client_alive = on_wire_bytes(format_sse_data(
            make_sse_chunk(chunk_id, created, cfg.model_name, std::move(delta), std::nullopt)));
    };

    auto emit_tool_args_delta = [&](size_t idx, const std::string& args_chunk) {
        if (!client_alive || args_chunk.empty()) return;
        JsonValue::Object fn;
        fn["arguments"] = args_chunk;
        JsonValue::Object entry;
        entry["index"] = static_cast<int64_t>(idx);
        entry["function"] = JsonValue(std::move(fn));
        JsonValue::Array tc_arr;
        tc_arr.emplace_back(std::move(entry));
        JsonValue::Object delta;
        delta["tool_calls"] = JsonValue(std::move(tc_arr));
        client_alive = on_wire_bytes(format_sse_data(
            make_sse_chunk(chunk_id, created, cfg.model_name, std::move(delta), std::nullopt)));
    };

    auto flush_ink_tool_tail = [&](bool final_flush) {
        if (!ink_tool_started) return;
        if (!final_flush) {
            constexpr size_t kHoldBack = 4;
            if (ink_tool_tail.size() > kHoldBack) {
                size_t emit_len = ink_tool_tail.size() - kHoldBack;
                emit_tool_args_delta(ink_tool_idx, ink_tool_tail.substr(0, emit_len));
                ink_tool_tail.erase(0, emit_len);
            }
            return;
        }
        while (!ink_tool_tail.empty() && std::isspace(static_cast<unsigned char>(ink_tool_tail.back()))) {
            ink_tool_tail.pop_back();
        }
        if (!ink_tool_tail.empty() && ink_tool_tail.back() == '}') {
            ink_tool_tail.pop_back();
        }
        emit_tool_args_delta(ink_tool_idx, ink_tool_tail);
        ink_tool_tail.clear();
        ink_tool_started = false;
    };

    auto gen = backend.generate(req.prompt, req.params, [&](const std::string& piece) {
        if (!client_alive || hit_stop || piece.empty()) return;

        if (req.is_inkling2) {
            if (piece == "<|message_model|>" || piece == "<|content_model_end_sampling|>") {
                ink_section = InkSection::Header;
                return;
            }
            if (piece == "<|content_text|>") {
                ink_section = InkSection::Text;
                return;
            }
            if (piece == "<|content_thinking|>") {
                ink_section = InkSection::Thinking;
                return;
            }
            if (piece == "<|content_invoke_tool_json|>") {
                ink_section = InkSection::Tool;
                ink_tool_buf.clear();
                ink_tool_tail.clear();
                ink_tool_started = false;
                ink_args_search_pos = 0;
                return;
            }
            if (piece == "<|end_message|>") {
                if (ink_section == InkSection::Tool) {
                    if (ink_tool_started) {
                        flush_ink_tool_tail(true);
                    } else if (!ink_tool_buf.empty()) {
                        auto parsed = parse_json(trim_ascii(ink_tool_buf));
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
                                emit_tool_call(tc);
                            }
                        }
                        ink_tool_buf.clear();
                    }
                }
                ink_section = InkSection::Header;
                return;
            }
            if (ink_section == InkSection::Text) {
                emit_text(piece);
            } else if (ink_section == InkSection::Thinking) {
                emit_reasoning(piece);
            } else if (ink_section == InkSection::Tool) {
                if (ink_tool_started) {
                    ink_tool_tail += piece;
                    flush_ink_tool_tail(false);
                } else {
                    ink_tool_buf += piece;
                    size_t args_key = ink_tool_buf.find("\"args\"", ink_args_search_pos);
                    if (args_key == std::string::npos) {
                        args_key = ink_tool_buf.find("\"arguments\"", ink_args_search_pos);
                    }
                    if (args_key == std::string::npos) {
                        constexpr size_t kMaxKeyOverlap = 10;  // len("\"arguments\"") - 1
                        ink_args_search_pos = ink_tool_buf.size() > kMaxKeyOverlap
                            ? ink_tool_buf.size() - kMaxKeyOverlap
                            : 0;
                    } else {
                        size_t colon = ink_tool_buf.find(':', args_key);
                        if (colon != std::string::npos && colon + 1 < ink_tool_buf.size()) {
                            size_t val_start = colon + 1;
                            while (val_start < ink_tool_buf.size() &&
                                   std::isspace(static_cast<unsigned char>(ink_tool_buf[val_start]))) {
                                ++val_start;
                            }
                            if (val_start < ink_tool_buf.size() && ink_tool_buf[val_start] == '{') {
                                std::string header_json = ink_tool_buf.substr(0, args_key);
                                while (!header_json.empty() &&
                                       (std::isspace(static_cast<unsigned char>(header_json.back())) ||
                                        header_json.back() == ',')) {
                                    header_json.pop_back();
                                }
                                header_json.push_back('}');
                                auto hp = parse_json(header_json);
                                if (hp && hp.value().is_object()) {
                                    const auto* name = hp.value().find("name");
                                    if (name && name->is_string() && !name->as_string().empty()) {
                                        ink_tool_idx = emitted_tool_calls++;
                                        ink_tool_started = true;
                                        JsonValue::Array tc_arr;
                                        tc_arr.emplace_back(make_tool_call_delta_entry(
                                            ink_tool_idx,
                                            "call_" + std::to_string(created) + "_" + std::to_string(ink_tool_idx),
                                            {name->as_string(), ""}));
                                        JsonValue::Object delta;
                                        delta["tool_calls"] = JsonValue(std::move(tc_arr));
                                        client_alive = on_wire_bytes(format_sse_data(make_sse_chunk(
                                            chunk_id, created, cfg.model_name, std::move(delta), std::nullopt)));
                                        ink_tool_tail = ink_tool_buf.substr(val_start);
                                        ink_tool_buf.clear();
                                        ink_args_search_pos = 0;
                                        flush_ink_tool_tail(false);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return;
        }

        if (!req.stop_sequences.empty()) {
            // Bounded rolling window of at most (max_stop_len - 1) + piece.size() bytes:
            // O(G * S) total instead of O(G^2 * S).
            stop_window += piece;
            if (trim_at_stop_sequence(stop_window, req.stop_sequences)) {
                pending += piece;
                trim_at_stop_sequence(pending, req.stop_sequences);
                if (!pending.empty()) {
                    emit_text(pending);
                    pending.clear();
                }
                hit_stop = true;
                return;
            }
            if (max_stop_len <= 1) {
                stop_window.clear();
            } else if (stop_window.size() >= max_stop_len) {
                stop_window.erase(0, stop_window.size() - (max_stop_len - 1));
            }
        }

        if (!req.tools_enabled) {
            if (max_stop_len <= 1) {
                emit_text(piece);
            } else {
                pending += piece;
                if (pending.size() >= max_stop_len) {
                    size_t flush_len = pending.size() - (max_stop_len - 1);
                    emit_text(pending.substr(0, flush_len));
                    pending.erase(0, flush_len);
                }
            }
            return;
        }

        pending += piece;
        while (!pending.empty() && client_alive) {
            if (!in_tool_buffer) {
                size_t tag_pos = pending.find("<tool_call>");
                if (tag_pos != std::string::npos) {
                    emit_text(pending.substr(0, tag_pos));
                    pending.erase(0, tag_pos);
                    in_tool_buffer = true;
                    tool_close_search_pos = 0;
                    continue;
                }
                size_t keep = std::min<size_t>(pending.size(), std::string_view("<tool_call>").size() - 1);
                size_t flush_len = pending.size() - keep;
                if (flush_len > 0) {
                    emit_text(pending.substr(0, flush_len));
                    pending.erase(0, flush_len);
                }
                break;
            }
            constexpr std::string_view kCloseTag = "</tool_call>";
            size_t close_pos = pending.find(kCloseTag, tool_close_search_pos);
            if (close_pos == std::string::npos) {
                tool_close_search_pos = pending.size() >= kCloseTag.size()
                    ? pending.size() - (kCloseTag.size() - 1)
                    : 0;
                break;
            }
            size_t block_end = close_pos + kCloseTag.size();
            std::string block = pending.substr(0, block_end);
            pending.erase(0, block_end);
            in_tool_buffer = false;
            tool_close_search_pos = 0;

            std::string cleaned;
            auto calls = extract_tool_calls_from_text(block, cleaned);
            if (!calls.empty()) {
                for (const auto& tc : calls) emit_tool_call(tc);
            } else {
                emit_text(block);
            }
        }
    });

    if (!client_alive) return;

    if (!gen) {
        on_wire_bytes("data: " + error_body(gen.error().message, "server_error") + "\n\n");
        on_wire_bytes("data: [DONE]\n\n");
        return;
    }

    const auto& g = gen.value();
    if (ink_tool_started) {
        flush_ink_tool_tail(true);
    }
    if (!pending.empty() && !hit_stop) {
        trim_at_stop_sequence(pending, req.stop_sequences);
        if (req.tools_enabled) {
            std::string cleaned;
            auto calls = extract_tool_calls_from_text(pending, cleaned);
            if (!calls.empty()) {
                emit_text(cleaned);
                for (const auto& tc : calls) emit_tool_call(tc);
            } else {
                emit_text(pending);
            }
        } else {
            emit_text(pending);
        }
    }

    for (const auto& tc : g.tool_calls) emit_tool_call({tc.tool_name, tc.arguments_json});

    std::string finish_reason = emitted_tool_calls > 0
        ? std::string("tool_calls")
        : (hit_stop ? std::string("stop") : g.finish_reason);

    if (!on_wire_bytes(format_sse_data(
            make_sse_chunk(chunk_id, created, cfg.model_name, JsonValue::Object{}, finish_reason)))) {
        return;
    }

    if (req.include_usage) {
        JsonValue::Object usage_chunk;
        usage_chunk["id"] = chunk_id;
        usage_chunk["object"] = "chat.completion.chunk";
        usage_chunk["created"] = created;
        usage_chunk["model"] = cfg.model_name;
        usage_chunk["choices"] = JsonValue::Array{};
        usage_chunk["usage"] = make_usage_json(g.telemetry);
        if (!on_wire_bytes(format_sse_data(JsonValue(std::move(usage_chunk))))) return;
    }

    on_wire_bytes("data: [DONE]\n\n");
}

}  // namespace

HttpResponse LocalHttpServer::handle_chat_completions(const std::string& body) {
    auto req_res = parse_chat_request(body, backend_.tokenizer());
    if (!req_res) {
        return {400, "application/json", error_body(req_res.error().message, "invalid_request_error")};
    }
    const auto& req = req_res.value();

    if (req.stream) {
        std::string sse_body;
        execute_chat_completions_streaming(backend_, cfg_, req, [&](const std::string& wire) {
            sse_body += wire;
            return true;
        });
        if (size_t body_start = sse_body.find("\r\n\r\n"); body_start != std::string::npos) {
            sse_body.erase(0, body_start + 4);
        }
        return {200, "text/event-stream; charset=utf-8", std::move(sse_body)};
    }

    return execute_chat_completions_non_streaming(backend_, cfg_, req);
}

void LocalHttpServer::handle_chat_completions_streaming(
    const std::string& body,
    const std::function<bool(const std::string& wire_bytes)>& on_wire_bytes) {
    auto req_res = parse_chat_request(body, backend_.tokenizer());
    if (!req_res) {
        on_wire_bytes(format_http_response(
            {400, "application/json", error_body(req_res.error().message, "invalid_request_error")}));
        return;
    }
    const auto& req = req_res.value();
    if (!req.stream) {
        on_wire_bytes(format_http_response(execute_chat_completions_non_streaming(backend_, cfg_, req)));
        return;
    }

    execute_chat_completions_streaming(backend_, cfg_, req, on_wire_bytes);
}

HttpResponse LocalHttpServer::handle_request(const HttpRequest& req) {
    const std::string path = strip_query_string(req.path);
    if (req.method == "OPTIONS") return {204, "text/plain", ""};
    if (req.method == "GET" && path == "/health") return handle_health();
    if (req.method == "GET" && path == "/v1/models") return handle_models();
    if (req.method == "GET" && path.rfind("/v1/models/", 0) == 0) {
        return handle_model_by_id(path.substr(std::string_view("/v1/models/").size()));
    }
    if (req.method == "POST" && path == "/v1/chat/completions") {
        return handle_chat_completions(req.body);
    }
    return {404, "application/json", error_body("Not found", "not_found_error")};
}

void LocalHttpServer::handle_request_streaming(
    const HttpRequest& req,
    const std::function<bool(const std::string& wire_bytes)>& on_wire_bytes) {
    const std::string path = strip_query_string(req.path);
    if (req.method == "POST" && path == "/v1/chat/completions") {
        handle_chat_completions_streaming(req.body, on_wire_bytes);
        return;
    }
    on_wire_bytes(format_http_response(handle_request(req)));
}

Result<void> LocalHttpServer::start() {
    if (listen_fd_.load() >= 0) return err("Server is already running");
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return err("Failed to create socket");

    int opt = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.port);
    if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        ::close(fd);
        return err("Invalid bind IP address: " + cfg_.host);
    }

    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return err("Failed to bind server socket");
    }

    socklen_t len = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
        bound_port_.store(ntohs(addr.sin_port));
    }

    if (::listen(fd, 16) != 0) {
        ::close(fd);
        return err("Failed to listen on socket");
    }

    listen_fd_.store(fd);
    running_.store(true);
    while (running_.load()) {
        int current_fd = listen_fd_.load();
        if (current_fd < 0) break;
        int client_fd = ::accept(current_fd, nullptr, nullptr);
        if (client_fd < 0) {
            if (!running_.load()) break;
            continue;
        }
#ifdef SO_NOSIGPIPE
        int nosig = 1;
        ::setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
        int nodelay = 1;
        ::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        timeval tv{};
        tv.tv_sec = 30;
        ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

        auto send_all = [&](const std::string& wire) -> bool {
            size_t sent = 0;
            while (sent < wire.size()) {
#ifdef MSG_NOSIGNAL
                constexpr int kSendFlags = MSG_NOSIGNAL;
#else
                constexpr int kSendFlags = 0;
#endif
                ssize_t n = ::send(client_fd, wire.data() + sent, wire.size() - sent, kSendFlags);
                if (n <= 0) return false;
                sent += static_cast<size_t>(n);
            }
            return true;
        };

        std::string raw;
        char buf[4096];
        size_t expected_total = 0;
        size_t hdr_end = std::string::npos;
        size_t hdr_search_from = 0;
        bool chunked = false;
        bool payload_too_large = false;
        ChunkedDecoder chunked_decoder(cfg_.max_request_bytes);
        const size_t max_wire_bytes = cfg_.max_request_bytes + kMaxHeaderBytes;

        while (raw.size() <= max_wire_bytes) {
            ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<size_t>(n));
            if (hdr_end == std::string::npos) {
                hdr_end = raw.find("\r\n\r\n", hdr_search_from);
                if (hdr_end == std::string::npos) {
                    if (raw.size() > kMaxHeaderBytes) {
                        payload_too_large = true;
                        break;
                    }
                    hdr_search_from = raw.size() > 3 ? raw.size() - 3 : 0;
                    continue;
                }
                std::string_view hdr_block(raw.data(), hdr_end);
                chunked = is_chunked_encoding(hdr_block);
                if (!chunked) {
                    auto cl_val = find_header_value(hdr_block, "content-length");
                    if (cl_val) {
                        char* end_ptr = nullptr;
                        long long cl = std::strtoll(cl_val->c_str(), &end_ptr, 10);
                        if (cl < 0 || (end_ptr && *end_ptr != '\0')) break;
                        if (static_cast<size_t>(cl) > cfg_.max_request_bytes) {
                            payload_too_large = true;
                            break;
                        }
                        expected_total = hdr_end + 4 + static_cast<size_t>(cl);
                    } else {
                        expected_total = hdr_end + 4;
                    }
                }
            }
            if (chunked) {
                ChunkedParseState state = chunked_decoder.feed(
                    std::string_view(raw.data() + hdr_end + 4, raw.size() - (hdr_end + 4)));
                if (state == ChunkedParseState::TooLarge) {
                    payload_too_large = true;
                    break;
                }
                if (state == ChunkedParseState::Complete || state == ChunkedParseState::Error) break;
            } else if (expected_total > 0 && raw.size() >= expected_total) {
                break;
            }
        }

        if (raw.size() > max_wire_bytes) payload_too_large = true;

        if (payload_too_large) {
            send_all(format_http_response(
                {413, "application/json", error_body("Payload exceeds configured limit", "invalid_request_error")}));
        } else if (chunked && hdr_end != std::string::npos) {
            if (chunked_decoder.state != ChunkedParseState::Complete) {
                send_all(format_http_response(
                    {400, "application/json", error_body("Malformed or incomplete chunked HTTP body", "invalid_request_error")}));
            } else {
                size_t first_line_end = raw.find("\r\n");
                std::istringstream iss(raw.substr(0, first_line_end));
                HttpRequest parsed_req;
                std::string raw_path, version;
                if (!(iss >> parsed_req.method >> raw_path >> version)) {
                    send_all(format_http_response(
                        {400, "application/json", error_body("Malformed HTTP request line", "invalid_request_error")}));
                } else {
                    parsed_req.path = strip_query_string(raw_path);
                    parsed_req.body = std::move(chunked_decoder.decoded);
                    handle_request_streaming(parsed_req, send_all);
                }
            }
        } else {
            auto parsed = parse_http_request(raw, cfg_.max_request_bytes);
            if (!parsed) {
                int code = parsed.error().message.find("limit") != std::string::npos ? 413 : 400;
                send_all(format_http_response(
                    {code, "application/json", error_body(parsed.error().message, "invalid_request_error")}));
            } else {
                handle_request_streaming(parsed.value(), send_all);
            }
        }
        ::close(client_fd);
    }
    stop();
    return ok();
}

void LocalHttpServer::stop() {
    running_.store(false);
    int fd = listen_fd_.exchange(-1);
    if (fd >= 0) {
        ::shutdown(fd, SHUT_RDWR);
        ::close(fd);
    }
}

}  // namespace sillycon
