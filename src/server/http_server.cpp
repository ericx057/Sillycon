#include "sillycon/server/http_server.h"
#include "sillycon/json.h"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <netinet/in.h>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>

namespace sillycon {

namespace {

const char* status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        default: return "Error";
    }
}

std::string format_http_response(const HttpResponse& resp) {
    std::ostringstream ss;
    ss << "HTTP/1.1 " << resp.status_code << " " << status_text(resp.status_code) << "\r\n"
       << "Content-Type: " << resp.content_type << "\r\n"
       << "Content-Length: " << resp.body.size() << "\r\n"
       << "Connection: close\r\n\r\n"
       << resp.body;
    return ss.str();
}

}  // namespace

LocalHttpServer::LocalHttpServer(InferenceEngine& engine, HttpServerConfig cfg)
    : engine_(engine), cfg_(std::move(cfg)) {}

LocalHttpServer::~LocalHttpServer() {
    stop();
}

Result<HttpRequest> LocalHttpServer::parse_http_request(const std::string& raw, size_t max_body_bytes) {
    size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return err("Incomplete HTTP headers");
    size_t first_line_end = raw.find("\r\n");
    std::string first_line = raw.substr(0, first_line_end);
    std::istringstream iss(first_line);
    HttpRequest req;
    std::string version;
    if (!(iss >> req.method >> req.path >> version)) {
        return err("Malformed HTTP request line");
    }
    req.body = raw.substr(hdr_end + 4);
    if (req.body.size() > max_body_bytes) {
        return err("HTTP body exceeds configured limit");
    }
    return req;
}

HttpResponse LocalHttpServer::handle_health() {
    auto t = engine_.telemetry();
    JsonValue::Object root;
    root["status"] = "ok";
    root["device"] = engine_.device_info().name;
    root["unified_memory"] = engine_.device_info().has_unified_memory;
    JsonValue::Object stats;
    stats["decode_tps"] = t.decode_tps();
    stats["effective_tps"] = t.effective_tps();
    stats["skipped_tool_tokens"] = static_cast<int64_t>(t.skipped_tool_tokens);
    stats["skipped_layers"] = static_cast<int64_t>(t.skipped_layers);
    stats["prefix_cache_hits"] = static_cast<int64_t>(t.prefix_cache_hits);
    stats["gc_reclaimed_slots"] = static_cast<int64_t>(t.gc_reclaimed_slots);
    root["telemetry"] = JsonValue(std::move(stats));
    return {200, "application/json", JsonValue(std::move(root)).dump()};
}

HttpResponse LocalHttpServer::handle_models() {
    JsonValue::Object model;
    model["id"] = cfg_.model_name;
    model["object"] = "model";
    model["owned_by"] = "sillycon";
    JsonValue::Array data;
    data.emplace_back(std::move(model));
    JsonValue::Object root;
    root["object"] = "list";
    root["data"] = JsonValue(std::move(data));
    return {200, "application/json", JsonValue(std::move(root)).dump()};
}

HttpResponse LocalHttpServer::handle_chat_completions(const std::string& body) {
    auto parsed = parse_json(body);
    if (!parsed || !parsed.value().is_object()) {
        return {400, "application/json", R"({"error":"Invalid JSON request body"})"};
    }
    const auto& obj = parsed.value();
    const auto* msgs = obj.find("messages");
    if (!msgs || !msgs->is_array() || msgs->as_array().empty()) {
        return {400, "application/json", R"({"error":"Field 'messages' must be a non-empty array"})"};
    }

    std::string prompt;
    for (const auto& m : msgs->as_array()) {
        if (!m.is_object()) continue;
        const auto* role = m.find("role");
        const auto* content = m.find("content");
        if (role && role->is_string() && content && content->is_string()) {
            prompt += "<|" + role->as_string() + "|>\n" + content->as_string() + "\n";
        }
    }
    prompt += "<|assistant|>\n";

    SamplingParams sp;
    if (const auto* mt = obj.find("max_tokens"); mt && mt->is_number()) {
        int64_t v = mt->as_int(128);
        if (v < 1 || v > 16384) {
            return {400, "application/json", R"({"error":"max_tokens out of range [1, 16384]"})"};
        }
        sp.max_tokens = static_cast<uint32_t>(v);
    }
    if (const auto* temp = obj.find("temperature"); temp && temp->is_number()) {
        double tv = temp->as_double(0.0);
        if (tv < 0.0 || tv > 5.0) {
            return {400, "application/json", R"({"error":"temperature out of range [0, 5]"})"};
        }
        sp.temperature = static_cast<float>(tv);
    }
    if (const auto* tp = obj.find("top_p"); tp && tp->is_number()) {
        sp.top_p = static_cast<float>(tp->as_double(0.95));
    }

    auto gen = engine_.generate(prompt, sp);
    if (!gen) {
        JsonValue::Object err_obj;
        err_obj["error"] = gen.error().message;
        return {500, "application/json", JsonValue(std::move(err_obj)).dump()};
    }

    const auto& g = gen.value();
    JsonValue::Object message;
    message["role"] = "assistant";
    message["content"] = g.text;

    if (!g.tool_calls.empty()) {
        JsonValue::Array tcs;
        for (size_t i = 0; i < g.tool_calls.size(); ++i) {
            JsonValue::Object fn;
            fn["name"] = g.tool_calls[i].tool_name;
            fn["arguments"] = g.tool_calls[i].arguments_json;
            JsonValue::Object tc;
            tc["id"] = "call_" + std::to_string(g.request_id) + "_" + std::to_string(i);
            tc["type"] = "function";
            tc["function"] = JsonValue(std::move(fn));
            tcs.emplace_back(std::move(tc));
        }
        message["tool_calls"] = JsonValue(std::move(tcs));
    }

    JsonValue::Object choice;
    choice["index"] = 0;
    choice["message"] = JsonValue(std::move(message));
    choice["finish_reason"] = g.finish_reason;
    JsonValue::Array choices;
    choices.emplace_back(std::move(choice));

    JsonValue::Object usage;
    usage["prompt_tokens"] = static_cast<int64_t>(g.telemetry.prompt_tokens);
    usage["completion_tokens"] = static_cast<int64_t>(g.telemetry.generated_tokens);
    usage["total_tokens"] = static_cast<int64_t>(g.telemetry.prompt_tokens + g.telemetry.generated_tokens);

    JsonValue::Object mf;
    mf["decode_tps"] = g.telemetry.decode_tps();
    mf["effective_tps"] = g.telemetry.effective_tps();
    mf["skipped_tool_tokens"] = static_cast<int64_t>(g.telemetry.skipped_tool_tokens);
    mf["skipped_layers"] = static_cast<int64_t>(g.telemetry.skipped_layers);

    JsonValue::Object resp;
    resp["id"] = "chatcmpl-" + std::to_string(g.request_id);
    resp["object"] = "chat.completion";
    resp["model"] = cfg_.model_name;
    resp["choices"] = JsonValue(std::move(choices));
    resp["usage"] = JsonValue(std::move(usage));
    resp["sillycon_stats"] = JsonValue(std::move(mf));
    return {200, "application/json", JsonValue(std::move(resp)).dump()};
}

HttpResponse LocalHttpServer::handle_request(const HttpRequest& req) {
    if (req.method == "GET" && req.path == "/health") return handle_health();
    if (req.method == "GET" && req.path == "/v1/models") return handle_models();
    if (req.method == "POST" && req.path == "/v1/chat/completions") {
        return handle_chat_completions(req.body);
    }
    return {404, "application/json", R"({"error":"Not found"})"};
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
        bound_port_ = ntohs(addr.sin_port);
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
        int nosig = 1;
        ::setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));

        std::string raw;
        char buf[4096];
        size_t expected_total = 0;
        size_t hdr_end = std::string::npos;
        while (raw.size() < cfg_.max_request_bytes + 8192) {
            ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, static_cast<size_t>(n));
            if (hdr_end == std::string::npos) {
                hdr_end = raw.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    size_t cl_pos = raw.find("Content-Length:");
                    if (cl_pos == std::string::npos) cl_pos = raw.find("content-length:");
                    if (cl_pos != std::string::npos && cl_pos < hdr_end) {
                        size_t val_start = raw.find(':', cl_pos) + 1;
                        size_t val_end = raw.find("\r\n", val_start);
                        long cl = std::strtol(raw.substr(val_start, val_end - val_start).c_str(), nullptr, 10);
                        if (cl > 0) expected_total = hdr_end + 4 + static_cast<size_t>(cl);
                    } else {
                        expected_total = hdr_end + 4;
                    }
                }
            }
            if (expected_total > 0 && raw.size() >= expected_total) break;
        }

        HttpResponse resp;
        auto parsed = parse_http_request(raw, cfg_.max_request_bytes);
        if (!parsed) {
            resp = {400, "application/json", R"({"error":"Malformed HTTP request"})"};
        } else {
            resp = handle_request(parsed.value());
        }
        std::string wire = format_http_response(resp);
        size_t sent = 0;
        while (sent < wire.size()) {
            ssize_t n = ::send(client_fd, wire.data() + sent, wire.size() - sent, 0);
            if (n <= 0) break;
            sent += static_cast<size_t>(n);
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
