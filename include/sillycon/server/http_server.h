#pragma once

#include "sillycon/runtime/engine.h"
#include "sillycon/types.h"

#include <atomic>
#include <cstdint>
#include <string>

namespace sillycon {

struct HttpServerConfig {
    std::string host = "127.0.0.1";
    uint16_t port = 8080;
    size_t max_request_bytes = 4 * 1024 * 1024;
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

class LocalHttpServer {
public:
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

    static Result<HttpRequest> parse_http_request(const std::string& raw, size_t max_body_bytes);

private:
    HttpResponse handle_health();
    HttpResponse handle_models();
    HttpResponse handle_chat_completions(const std::string& body);

    InferenceEngine& engine_;
    HttpServerConfig cfg_;
    std::atomic<int> listen_fd_{-1};
    uint16_t bound_port_ = 0;
    std::atomic<bool> running_{false};
};

}  // namespace sillycon
