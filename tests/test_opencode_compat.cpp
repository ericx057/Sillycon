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
#include "sillycon/server/http_server.h"
#include "sillycon/server/opencode_config.h"
#include "test_framework.h"

#include <filesystem>
#include <fstream>
#include <string>

using namespace sillycon;

TEST_CASE(derive_model_id_handles_files_dirs_and_edge_cases) {
    REQUIRE(derive_model_id_from_path("/models/Qwen3-8B-Q4_K_M.gguf") == "Qwen3-8B-Q4_K_M");
    REQUIRE(derive_model_id_from_path("/models/Inkling-2-Mini-UD-Q4_K_M.gguf.crdownload") == "Inkling-2-Mini-UD-Q4_K_M");
    REQUIRE(derive_model_id_from_path("/models/qwen3-coder/") == "qwen3-coder");
    REQUIRE(derive_model_id_from_path("my model/v1.0.gguf") == "v1.0");
    REQUIRE(derive_model_id_from_path("My Model Name.gguf") == "My-Model-Name");
    REQUIRE(derive_model_id_from_path("") == "sillycon-mlx");
    REQUIRE(derive_model_id_from_path("/") == "sillycon-mlx");
}

TEST_CASE(build_and_merge_opencode_config_preserves_existing_providers) {
    OpenCodeConfigOptions opts;
    opts.host = "127.0.0.1";
    opts.port = 8080;
    opts.model_id = "qwen3-coder";
    opts.display_name = "Qwen3 Coder";
    opts.context_limit = 16384;
    opts.output_limit = 4096;

    JsonValue cfg = build_opencode_config(opts);
    REQUIRE(cfg.is_object());
    REQUIRE(cfg.find("$schema")->as_string() == "https://opencode.ai/config.json");
    REQUIRE(cfg.find("model")->as_string() == "sillycon/qwen3-coder");

    const auto* provider = cfg.find("provider");
    REQUIRE(provider && provider->is_object());
    const auto* sc = provider->find("sillycon");
    REQUIRE(sc && sc->is_object());
    REQUIRE(sc->find("npm")->as_string() == "@ai-sdk/openai-compatible");
    REQUIRE(sc->find("options")->find("baseURL")->as_string() == "http://127.0.0.1:8080/v1");
    REQUIRE(sc->find("options")->find("apiKey")->as_string() == "sillycon");

    const auto* model = sc->find("models")->find("qwen3-coder");
    REQUIRE(model && model->is_object());
    REQUIRE(model->find("tool_call")->as_bool() == true);
    REQUIRE(model->find("limit")->find("context")->as_int() == 16384);
    REQUIRE(model->find("limit")->find("output")->as_int() == 4096);

    auto existing = parse_json(R"({
        "theme": "dark",
        "provider": {
            "anthropic": {
                "options": {"apiKey": "keep-me"}
            }
        }
    })");
    REQUIRE(existing.ok());

    auto merged = merge_opencode_config(existing.value(), opts);
    REQUIRE(merged.ok());
    REQUIRE(merged.value().find("theme")->as_string() == "dark");
    REQUIRE(merged.value().find("provider")->find("anthropic") != nullptr);
    REQUIRE(merged.value().find("provider")->find("sillycon") != nullptr);
    REQUIRE(merged.value().find("model")->as_string() == "sillycon/qwen3-coder");

    auto bad_merge = merge_opencode_config(JsonValue::Array{}, opts);
    REQUIRE(!bad_merge.ok());
}

TEST_CASE(write_opencode_config_file_creates_and_merges_safely) {
    std::string dir = test::temp_path("sillycon_test_opencode_cfg");
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);

    std::string cfg_path = dir + "/nested/opencode.json";
    OpenCodeConfigOptions opts;
    opts.port = 9090;
    opts.model_id = "llama-3";

    REQUIRE(write_opencode_config_file(cfg_path, opts).ok());
    {
        std::ifstream ifs(cfg_path);
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        REQUIRE(raw.find('\n') != std::string::npos);
        auto parsed = parse_json(raw);
        REQUIRE(parsed.ok());
        REQUIRE(parsed.value().find("model")->as_string() == "sillycon/llama-3");
        REQUIRE(parsed.value().find("provider")->find("sillycon")->find("options")->find("baseURL")->as_string()
                == "http://127.0.0.1:9090/v1");
    }

    {
        std::ofstream ofs(cfg_path);
        ofs << "{invalid json";
    }
    REQUIRE(!write_opencode_config_file(cfg_path, opts).ok());

    std::filesystem::remove_all(dir, ec);
}

TEST_CASE(http_parser_handles_chunked_encoding_query_strings_and_limits) {
    std::string chunked_req =
        "POST /v1/chat/completions?foo=bar HTTP/1.1\r\n"
        "Host: 127.0.0.1:8080\r\n"
        "transfer-encoding: chunked\r\n"
        "\r\n"
        "7\r\n"
        "{\"a\": 1\r\n"
        "8\r\n"
        ",\"b\": 2}\r\n"
        "0\r\n"
        "\r\n";
    auto parsed = LocalHttpServer::parse_http_request(chunked_req, 1024);
    REQUIRE(parsed.ok());
    REQUIRE(parsed.value().method == "POST");
    REQUIRE(parsed.value().path == "/v1/chat/completions");
    REQUIRE(parsed.value().body == "{\"a\": 1,\"b\": 2}");

    auto too_big = LocalHttpServer::parse_http_request(chunked_req, 8);
    REQUIRE(!too_big.ok());

    std::string malformed_chunk =
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Transfer-Encoding: chunked\r\n"
        "\r\n"
        "zz\r\nhello\r\n0\r\n\r\n";
    REQUIRE(!LocalHttpServer::parse_http_request(malformed_chunk, 1024).ok());
}

TEST_CASE(extract_tool_calls_parses_single_multiple_and_malformed_blocks) {
    std::string cleaned;
    auto single = LocalHttpServer::extract_tool_calls(
        "Let me check.\n<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"README.md\"}}\n</tool_call>",
        cleaned);
    REQUIRE(single.size() == 1);
    REQUIRE(single[0].name == "read_file");
    auto args = parse_json(single[0].arguments_json);
    REQUIRE(args.ok());
    REQUIRE(args.value().find("path")->as_string() == "README.md");
    REQUIRE(cleaned == "Let me check.");

    std::string cleaned_multi;
    auto multi = LocalHttpServer::extract_tool_calls(
        "<tool_call>{\"name\":\"ls\",\"arguments\":\"{\\\"dir\\\":\\\".\\\"}\"}</tool_call>"
        "<tool_call>{\"name\":\"pwd\"}</tool_call>",
        cleaned_multi);
    REQUIRE(multi.size() == 2);
    REQUIRE(multi[0].name == "ls");
    REQUIRE(multi[0].arguments_json == "{\"dir\":\".\"}");
    REQUIRE(multi[1].name == "pwd");
    REQUIRE(multi[1].arguments_json == "{}");
    REQUIRE(cleaned_multi.empty());

    std::string cleaned_bad;
    auto bad = LocalHttpServer::extract_tool_calls(
        "Keep <tool_call>not-json</tool_call> text",
        cleaned_bad);
    REQUIRE(bad.empty());
    REQUIRE(cleaned_bad == "Keep <tool_call>not-json</tool_call> text");
}

TEST_CASE(json_dump_pretty_roundtrips) {
    JsonValue::Object root;
    root["name"] = "sillycon";
    root["ports"] = JsonValue::Array{8080, 8081};
    JsonValue val(std::move(root));
    std::string pretty = val.dump_pretty(2);
    REQUIRE(pretty.find('\n') != std::string::npos);
    auto reparsed = parse_json(pretty);
    REQUIRE(reparsed.ok());
    REQUIRE(reparsed.value().find("name")->as_string() == "sillycon");
    REQUIRE(reparsed.value().find("ports")->as_array().size() == 2);
}

int main() {
    return sillycon::test::run_all();
}
