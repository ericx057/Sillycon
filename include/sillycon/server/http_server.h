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

#include "sillycon/runtime/engine.h"
#include "sillycon/server/chat_backend.h"
#include "sillycon/types.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace sillycon {

struct HttpServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    size_t max_request_bytes = 16 * 1024 * 1024;
    std::string model_name = "sillycon-mlx";
};

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

struct HttpResponse {
    int status_code = 200;
    std::string content_type = "application/json";
    std::string body;
};

struct ParsedToolCall {
    std::string name;
    std::string arguments_json;
};

class LocalHttpServer {
public:
    LocalHttpServer(ChatBackend& backend, HttpServerConfig cfg = {});
    LocalHttpServer(InferenceEngine& engine, HttpServerConfig cfg = {});
    ~LocalHttpServer();
    LocalHttpServer(const LocalHttpServer&) = delete;
    LocalHttpServer& operator=(const LocalHttpServer&) = delete;
    LocalHttpServer(LocalHttpServer&&) = delete;
    LocalHttpServer& operator=(LocalHttpServer&&) = delete;

    Result<void> start();
    void stop();
    [[nodiscard]] bool is_running() const { return running_.load(); }
    [[nodiscard]] uint16_t bound_port() const { return bound_port_; }

    HttpResponse handle_request(const HttpRequest& req);
    void handle_request_streaming(
        const HttpRequest& req,
        const std::function<bool(const std::string& wire_bytes)>& on_wire_bytes);

    static Result<HttpRequest> parse_http_request(const std::string& raw, size_t max_body_bytes);
    static std::vector<ParsedToolCall> extract_tool_calls(const std::string& text, std::string& cleaned_text);

private:
    HttpResponse handle_health();
    HttpResponse handle_models();
    HttpResponse handle_model_by_id(const std::string& model_id);
    HttpResponse handle_chat_completions(const std::string& body);
    void handle_chat_completions_streaming(
        const std::string& body,
        const std::function<bool(const std::string& wire_bytes)>& on_wire_bytes);

    std::unique_ptr<ChatBackend> owned_backend_;
    ChatBackend& backend_;
    HttpServerConfig cfg_;
    std::atomic<int> listen_fd_{-1};
    std::atomic<uint16_t> bound_port_{0};
    std::atomic<bool> running_{false};
};

}  // namespace sillycon
