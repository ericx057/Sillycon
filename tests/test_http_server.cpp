#include "sillycon/json.h"
#include "sillycon/model/mlx_loader.h"
#include "sillycon/runtime/engine.h"
#include "sillycon/server/http_server.h"
#include "test_framework.h"

#include <filesystem>

using namespace sillycon;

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

    auto models = server.handle_request({"GET", "/v1/models", ""});
    REQUIRE(models.status_code == 200);

    auto bad = server.handle_request({"POST", "/v1/chat/completions", "{invalid"});
    REQUIRE(bad.status_code == 400);

    auto chat = server.handle_request({
        "POST",
        "/v1/chat/completions",
        R"({"model":"test-mlx","messages":[{"role":"user","content":"read file"}],"max_tokens":6,"temperature":0})"
    });
    REQUIRE(chat.status_code == 200);
    auto cjson = parse_json(chat.body);
    REQUIRE(cjson.ok());
    REQUIRE(cjson.value().find("choices")->as_array().size() == 1);

    auto over = LocalHttpServer::parse_http_request("POST /v1/chat/completions HTTP/1.1\r\n\r\n" + std::string(100, 'a'), 32);
    REQUIRE(!over.ok());

    std::filesystem::remove_all(dir, ec);
}

int main() {
    return sillycon::test::run_all();
}
