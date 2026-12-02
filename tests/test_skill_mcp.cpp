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
#include "sillycon/server/opencode_config.h"
#include "sillycon/server/skill_lut.h"
#include "sillycon/server/skill_mcp_server.h"
#include "test_framework.h"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace sillycon;

namespace {

struct TempSkillFixture {
    std::string dir;
    std::string rust_path;
    std::string metal_path;

    TempSkillFixture() {
        dir = test::temp_path("sillycon_test_skill_mcp");
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir + "/rust-guide", ec);
        std::filesystem::create_directories(dir + "/metal-kernels", ec);

        rust_path = dir + "/rust-guide/SKILL.md";
        metal_path = dir + "/metal-kernels/SKILL.md";

        {
            std::ofstream ofs(rust_path);
            ofs << "# Rust Guide\nUse Cargo and avoid unsafe.\n";
        }
        {
            std::ofstream ofs(metal_path);
            ofs << "# Metal Kernels\nOptimize simdgroup_matrix tiling on Apple Silicon.\n";
        }
    }

    ~TempSkillFixture() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }

    SkillLut build_lut() const {
        std::vector<SkillInput> inputs = {
            {"rust-guide", "Rust programming idioms and Cargo workflows", rust_path},
            {"metal-kernels", "Apple Silicon Metal shader optimization", metal_path},
        };
        return SkillLut::build(inputs);
    }
};

JsonValue parse_response(const std::optional<std::string>& resp) {
    REQUIRE(resp.has_value());
    auto parsed = parse_json(*resp);
    REQUIRE(parsed.ok());
    REQUIRE(parsed.value().is_object());
    REQUIRE(parsed.value().find("jsonrpc")->as_string() == "2.0");
    return std::move(parsed.value());
}

}  // namespace

TEST_CASE(mcp_initialize_and_notifications) {
    TempSkillFixture fx;
    SkillLut lut = fx.build_lut();
    SkillMcpServer server(lut);

    auto init_resp = parse_response(server.handle_message(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}})"));
    REQUIRE(init_resp.find("id")->as_int() == 1);
    const JsonValue* res = init_resp.find("result");
    REQUIRE(res && res->is_object());
    REQUIRE(res->find("protocolVersion")->as_string() == "2025-03-26");
    REQUIRE(res->find("capabilities")->find("tools")->is_object());
    REQUIRE(res->find("serverInfo")->find("name")->as_string() == "sillycon-skills");
    REQUIRE(res->find("serverInfo")->find("version")->is_string());

    auto default_init = parse_response(server.handle_message(
        R"({"jsonrpc":"2.0","id":"req-2","method":"initialize"})"));
    REQUIRE(default_init.find("id")->as_string() == "req-2");
    REQUIRE(default_init.find("result")->find("protocolVersion")->as_string() == "2024-11-05");

    REQUIRE(!server.handle_message(R"({"jsonrpc":"2.0","method":"notifications/initialized"})").has_value());
    REQUIRE(!server.handle_message(R"({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}})").has_value());
}

TEST_CASE(mcp_ping_and_tools_list) {
    TempSkillFixture fx;
    SkillLut lut = fx.build_lut();
    SkillMcpServer server(lut);

    auto ping_resp = parse_response(server.handle_message(R"({"jsonrpc":"2.0","id":7,"method":"ping"})"));
    REQUIRE(ping_resp.find("id")->as_int() == 7);
    REQUIRE(ping_resp.find("result")->is_object());
    REQUIRE(ping_resp.find("result")->as_object().empty());

    auto list_resp = parse_response(server.handle_message(R"({"jsonrpc":"2.0","id":8,"method":"tools/list"})"));
    const JsonValue* tools = list_resp.find("result")->find("tools");
    REQUIRE(tools && tools->is_array());
    REQUIRE(tools->as_array().size() == 2);
    REQUIRE(tools->as_array()[0].find("name")->as_string() == "find_skills");
    REQUIRE(tools->as_array()[0].find("inputSchema")->find("type")->as_string() == "object");
    REQUIRE(tools->as_array()[1].find("name")->as_string() == "load_skill");
    REQUIRE(tools->as_array()[1].find("inputSchema")->find("type")->as_string() == "object");
}

TEST_CASE(mcp_tools_call_find_and_load_skill) {
    TempSkillFixture fx;
    SkillLut lut = fx.build_lut();
    SkillMcpServer server(lut);

    auto find_resp = parse_response(server.handle_message(
        R"({"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"find_skills","arguments":{"query":"metal","limit":3}}})"));
    const JsonValue* find_res = find_resp.find("result");
    REQUIRE(find_res && find_res->is_object());
    REQUIRE(find_res->find("isError")->as_bool() == false);
    const std::string& find_text = find_res->find("content")->as_array()[0].find("text")->as_string();
    REQUIRE(find_text.find("metal-kernels") != std::string::npos);

    auto load_hit = parse_response(server.handle_message(
        R"({"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"load_skill","arguments":{"name":"rust-guide"}}})"));
    const JsonValue* hit_res = load_hit.find("result");
    REQUIRE(hit_res->find("isError")->as_bool() == false);
    const std::string& body = hit_res->find("content")->as_array()[0].find("text")->as_string();
    REQUIRE(body.find("Use Cargo") != std::string::npos);

    auto load_miss = parse_response(server.handle_message(
        R"({"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"load_skill","arguments":{"name":"does-not-exist"}}})"));
    const JsonValue* miss_res = load_miss.find("result");
    REQUIRE(miss_res->find("isError")->as_bool() == true);
    REQUIRE(!miss_res->find("content")->as_array()[0].find("text")->as_string().empty());

    auto unknown_tool = parse_response(server.handle_message(
        R"({"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"nope","arguments":{}}})"));
    REQUIRE(unknown_tool.find("error")->find("code")->as_int() == -32602);
}

TEST_CASE(mcp_error_codes_and_validation) {
    TempSkillFixture fx;
    SkillLut lut = fx.build_lut();
    SkillMcpServer server(lut);

    auto parse_err = parse_response(server.handle_message("{not valid json"));
    REQUIRE(parse_err.find("id")->is_null());
    REQUIRE(parse_err.find("error")->find("code")->as_int() == -32700);

    auto invalid_req = parse_response(server.handle_message(R"({"jsonrpc":"2.0","id":2})"));
    REQUIRE(invalid_req.find("id")->as_int() == 2);
    REQUIRE(invalid_req.find("error")->find("code")->as_int() == -32600);

    auto bad_method_type = parse_response(server.handle_message(R"({"jsonrpc":"2.0","id":3,"method":42})"));
    REQUIRE(bad_method_type.find("error")->find("code")->as_int() == -32600);

    auto unknown_method = parse_response(server.handle_message(R"({"jsonrpc":"2.0","id":4,"method":"resources/list"})"));
    REQUIRE(unknown_method.find("error")->find("code")->as_int() == -32601);

    auto empty_name = parse_response(server.handle_message(
        R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"load_skill","arguments":{"name":""}}})"));
    REQUIRE(empty_name.find("error")->find("code")->as_int() == -32602);
}

TEST_CASE(mcp_run_stdio_handles_session_stream) {
    TempSkillFixture fx;
    SkillLut lut = fx.build_lut();
    SkillMcpServer server(lut);

    std::istringstream in(
        "\n"
        "   \r\n"
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}\n"
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n"
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n"
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/list\"}\n");
    std::ostringstream out;

    REQUIRE(server.run_stdio(in, out) == 0);

    std::istringstream lines_in(out.str());
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(lines_in, line)) {
        if (!line.empty()) lines.push_back(line);
    }
    REQUIRE(lines.size() == 3);
    REQUIRE(parse_json(lines[0]).value().find("id")->as_int() == 1);
    REQUIRE(parse_json(lines[1]).value().find("id")->as_int() == 2);
    REQUIRE(parse_json(lines[2]).value().find("id")->as_int() == 3);
}

TEST_CASE(opencode_config_wires_skill_lut_mcp_and_preserves_existing) {
    OpenCodeConfigOptions opts;
    opts.model_id = "qwen3-coder";

    auto existing = parse_json(R"({
        "mcp": {
            "other-server": {
                "type": "local",
                "command": ["other-mcp"]
            }
        },
        "permission": {
            "bash": "allow"
        }
    })");
    REQUIRE(existing.ok());

    auto merged = merge_opencode_config(existing.value(), opts);
    REQUIRE(merged.ok());
    const JsonValue& cfg = merged.value();

    const JsonValue* mcp = cfg.find("mcp");
    REQUIRE(mcp && mcp->is_object());
    REQUIRE(mcp->find("other-server") != nullptr);
    const JsonValue* skills_mcp = mcp->find("sillycon-skills");
    REQUIRE(skills_mcp && skills_mcp->is_object());
    REQUIRE(skills_mcp->find("type")->as_string() == "local");
    REQUIRE(skills_mcp->find("enabled")->as_bool() == true);
    const JsonValue* cmd = skills_mcp->find("command");
    REQUIRE(cmd && cmd->is_array() && cmd->as_array().size() == 2);
    REQUIRE(cmd->as_array()[0].as_string() == "sillycon");
    REQUIRE(cmd->as_array()[1].as_string() == "skills-mcp");

    const JsonValue* perm = cfg.find("permission");
    REQUIRE(perm && perm->is_object());
    REQUIRE(perm->find("bash")->as_string() == "allow");
    REQUIRE(perm->find("skill")->find("*")->as_string() == "deny");

    OpenCodeConfigOptions disabled_opts = opts;
    disabled_opts.enable_skill_lut = false;
    JsonValue without_lut = build_opencode_config(disabled_opts);
    REQUIRE(without_lut.find("mcp") == nullptr);
    REQUIRE(without_lut.find("permission") == nullptr);
}

int main() {
    return sillycon::test::run_all();
}
