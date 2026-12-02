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
#include "sillycon/model/mlx_loader.h"
#include "sillycon/runtime/engine.h"
#include "sillycon/server/http_server.h"
#include "test_framework.h"

#include <arpa/inet.h>
#include <chrono>
#include <filesystem>
#include <netinet/in.h>
#include <sstream>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

using namespace sillycon;

namespace {

std::string send_raw_http(uint16_t port, const std::string& raw_request) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    REQUIRE(fd >= 0);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    REQUIRE(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
    REQUIRE(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);

    size_t sent = 0;
    while (sent < raw_request.size()) {
        ssize_t n = ::send(fd, raw_request.data() + sent, raw_request.size() - sent, 0);
        REQUIRE(n > 0);
        sent += static_cast<size_t>(n);
    }

    std::string response;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        response.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return response;
}

}  // namespace

TEST_CASE(http_server_parses_and_handles_openai_endpoints) {
    ModelConfig cfg;
    cfg.model_type = "llama";
    cfg.vocab_size = 256;
    cfg.hidden_size = 128;
    cfg.intermediate_size = 256;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 32;
    cfg.quant.mode = QuantMode::FP16;

    std::string dir = test::temp_path("sillycon_test_http");
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    REQUIRE(MlxModelLoader::write_synthetic_mlx_model(dir, cfg, 42).ok());

    EngineConfig ecfg;
    ecfg.model_dir = dir;
    auto eng = InferenceEngine::create(ecfg).value();

    LocalHttpServer server(*eng, HttpServerConfig{"127.0.0.1", 0, 1024 * 1024, "test-mlx"});

    auto health = server.handle_request({"GET", "/health", ""});
    REQUIRE(health.status_code == 200);
    auto hjson = parse_json(health.body);
    REQUIRE(hjson.ok());
    REQUIRE(hjson.value().find("status")->as_string() == "ok");

    auto cors = server.handle_request({"OPTIONS", "/v1/chat/completions", ""});
    REQUIRE(cors.status_code == 204);

    auto models = server.handle_request({"GET", "/v1/models", ""});
    REQUIRE(models.status_code == 200);
    auto mjson = parse_json(models.body);
    REQUIRE(mjson.ok());
    REQUIRE(mjson.value().find("data")->as_array().size() == 1);
    REQUIRE(mjson.value().find("data")->as_array()[0].find("created")->is_number());

    auto model_one = server.handle_request({"GET", "/v1/models/test-mlx", ""});
    REQUIRE(model_one.status_code == 200);
    auto model_missing = server.handle_request({"GET", "/v1/models/other", ""});
    REQUIRE(model_missing.status_code == 404);

    auto bad = server.handle_request({"POST", "/v1/chat/completions", "{invalid"});
    REQUIRE(bad.status_code == 400);
    auto bad_json = parse_json(bad.body);
    REQUIRE(bad_json.ok());
    REQUIRE(bad_json.value().find("error")->is_object());

    auto chat = server.handle_request({
        "POST",
        "/v1/chat/completions",
        R"({"model":"test-mlx","messages":[
            {"role":"developer","content":[{"type":"text","text":"Be concise."}]},
            {"role":"user","content":[{"type":"text","text":"read file"}]},
            {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"a.txt\"}"}}]},
            {"role":"tool","tool_call_id":"call_1","name":"read_file","content":"hello"}
        ],"tools":[{"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}],"max_completion_tokens":6,"temperature":0})"
    });
    REQUIRE(chat.status_code == 200);
    auto cjson = parse_json(chat.body);
    REQUIRE(cjson.ok());
    REQUIRE(cjson.value().find("created")->is_number());
    REQUIRE(cjson.value().find("choices")->as_array().size() == 1);

    auto clamped = server.handle_request({
        "POST",
        "/v1/chat/completions",
        R"({"model":"test-mlx","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":true,"stream_options":{"include_usage":true}})"
    });
    REQUIRE(clamped.status_code == 200);
    REQUIRE(clamped.content_type.find("text/event-stream") != std::string::npos);
    REQUIRE(clamped.body.find("data: [DONE]\n\n") != std::string::npos);

    std::istringstream iss(clamped.body);
    std::string line;
    int chunk_count = 0;
    bool saw_finish = false;
    bool saw_usage = false;
    while (std::getline(iss, line)) {
        if (line.rfind("data: ", 0) != 0) continue;
        std::string payload = line.substr(6);
        if (payload == "[DONE]") continue;
        auto cj = parse_json(payload);
        REQUIRE(cj.ok());
        REQUIRE(cj.value().find("object")->as_string() == "chat.completion.chunk");
        REQUIRE(cj.value().find("created")->is_number());
        const auto* ch = cj.value().find("choices");
        if (ch && ch->is_array() && !ch->as_array().empty()) {
            const auto* fr = ch->as_array()[0].find("finish_reason");
            if (fr && fr->is_string()) saw_finish = true;
        }
        const auto* u = cj.value().find("usage");
        if (u && u->is_object()) saw_usage = true;
        ++chunk_count;
    }
    REQUIRE(chunk_count >= 2);
    REQUIRE(saw_finish);
    REQUIRE(saw_usage);

    auto over = LocalHttpServer::parse_http_request("POST /v1/chat/completions HTTP/1.1\r\n\r\n" + std::string(100, 'a'), 32);
    REQUIRE(!over.ok());

    std::filesystem::remove_all(dir, ec);
}

TEST_CASE(http_server_live_socket_streams_chunked_opencode_request) {
    ModelConfig cfg;
    cfg.model_type = "llama";
    cfg.vocab_size = 256;
    cfg.hidden_size = 128;
    cfg.intermediate_size = 256;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 32;
    cfg.quant.mode = QuantMode::FP16;

    std::string dir = test::temp_path("sillycon_test_http_live");
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    REQUIRE(MlxModelLoader::write_synthetic_mlx_model(dir, cfg, 7).ok());

    EngineConfig ecfg;
    ecfg.model_dir = dir;
    auto eng = InferenceEngine::create(ecfg).value();

    LocalHttpServer server(*eng, HttpServerConfig{"127.0.0.1", 0, 1024 * 1024, "qwen-local"});
    std::thread srv_thread([&]() { (void)server.start(); });

    for (int i = 0; i < 100 && server.bound_port() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    REQUIRE(server.bound_port() != 0);

    std::string body = R"({"model":"qwen-local","messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}],"max_tokens":4,"stream":true,"stream_options":{"include_usage":true}})";
    std::ostringstream hex_len;
    hex_len << std::hex << body.size();
    std::string raw_req =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Content-Type: application/json\r\n"
        "Transfer-Encoding: chunked\r\n"
        "\r\n" +
        hex_len.str() + "\r\n" + body + "\r\n0\r\n\r\n";

    std::string resp = send_raw_http(server.bound_port(), raw_req);
    REQUIRE(resp.find("HTTP/1.1 200 OK") == 0);
    REQUIRE(resp.find("Content-Type: text/event-stream") != std::string::npos);
    REQUIRE(resp.find("chat.completion.chunk") != std::string::npos);
    REQUIRE(resp.find("data: [DONE]\n\n") != std::string::npos);

    server.stop();
    srv_thread.join();
    std::filesystem::remove_all(dir, ec);
}

int main() {
    return sillycon::test::run_all();
}
