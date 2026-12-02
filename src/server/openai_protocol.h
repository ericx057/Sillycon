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

#include "sillycon/json.h"
#include "sillycon/model/tokenizer.h"
#include "sillycon/server/http_server.h"
#include "sillycon/types.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace sillycon::server_detail {

struct ParsedChatRequest {
    std::string prompt;
    SamplingParams params;
    std::vector<std::string> stop_sequences;
    bool stream = false;
    bool include_usage = false;
    bool tools_enabled = false;
    bool is_inkling2 = false;
    bool inkling2_starts_in_text = false;
};

struct Inkling2ParsedOutput {
    std::string content;
    std::string reasoning;
    std::vector<ParsedToolCall> tool_calls;
};

int64_t unix_timestamp_now();
std::string trim_ascii(std::string_view sv);
std::string error_body(const std::string& message, const std::string& type);
Result<ParsedChatRequest> parse_chat_request(const std::string& body, const Tokenizer& tokenizer);
bool trim_at_stop_sequence(std::string& text, const std::vector<std::string>& stops);
std::vector<ParsedToolCall> extract_tool_calls_from_text(const std::string& text, std::string& cleaned_text);
Inkling2ParsedOutput parse_inkling2_output(const std::string& raw);
JsonValue make_usage_json(const TelemetrySnapshot& t);
JsonValue make_model_entry(const std::string& model_name, int64_t created);
std::string format_sse_data(const JsonValue& payload);
JsonValue make_sse_chunk(
    const std::string& id,
    int64_t created,
    const std::string& model,
    JsonValue::Object delta,
    const std::optional<std::string>& finish_reason);
JsonValue make_tool_call_delta_entry(
    size_t index,
    const std::string& call_id,
    const ParsedToolCall& tc);

}  // namespace sillycon::server_detail
