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

#include "sillycon/server/opencode_config.h"

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace sillycon {

namespace {

constexpr const char* kOpenCodeSchemaUrl = "https://opencode.ai/config.json";

std::string sanitize_model_id(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    bool prev_dash = false;
    for (unsigned char ch : raw) {
        if (std::isalnum(ch) || ch == '-' || ch == '_' || ch == '.' || ch == ':') {
            out.push_back(static_cast<char>(ch));
            prev_dash = false;
        } else if (!out.empty() && !prev_dash) {
            out.push_back('-');
            prev_dash = true;
        }
    }
    while (!out.empty() && out.back() == '-') out.pop_back();
    return out.empty() ? std::string("sillycon-mlx") : out;
}

JsonValue build_provider_object(const OpenCodeConfigOptions& opts) {
    std::string model_id = opts.model_id.empty() ? std::string("sillycon-mlx") : opts.model_id;
    std::string display = opts.display_name.empty() ? model_id : opts.display_name;

    JsonValue::Object limit;
    limit["context"] = static_cast<int64_t>(opts.context_limit);
    limit["output"] = static_cast<int64_t>(opts.output_limit);

    JsonValue::Object model_entry;
    model_entry["name"] = display;
    model_entry["tool_call"] = true;
    model_entry["limit"] = JsonValue(std::move(limit));

    JsonValue::Object models;
    models[model_id] = JsonValue(std::move(model_entry));

    JsonValue::Object options;
    options["baseURL"] = "http://" + opts.host + ":" + std::to_string(opts.port) + "/v1";
    options["apiKey"] = "sillycon";
    options["timeout"] = false;

    JsonValue::Object provider_entry;
    provider_entry["npm"] = "@ai-sdk/openai-compatible";
    provider_entry["name"] = "Sillycon (Local)";
    provider_entry["options"] = JsonValue(std::move(options));
    provider_entry["models"] = JsonValue(std::move(models));
    return JsonValue(std::move(provider_entry));
}

JsonValue build_skill_mcp_entry() {
    JsonValue::Array command;
    command.push_back("sillycon");
    command.push_back("skills-mcp");

    JsonValue::Object entry;
    entry["type"] = "local";
    entry["command"] = JsonValue(std::move(command));
    entry["enabled"] = true;
    return JsonValue(std::move(entry));
}

}  // namespace

std::string derive_model_id_from_path(const std::string& model_path) {
    if (model_path.empty()) return "sillycon-mlx";
    namespace fs = std::filesystem;
    fs::path p(model_path);
    while (p.has_relative_path() && p.filename().empty()) {
        p = p.parent_path();
    }
    if (p.extension() == ".crdownload") {
        p = p.parent_path() / p.stem();
    }
    std::string name = p.extension() == ".gguf" ? p.stem().string() : p.filename().string();
    return sanitize_model_id(name);
}

JsonValue build_opencode_config(const OpenCodeConfigOptions& opts) {
    JsonValue::Object empty;
    return merge_opencode_config(JsonValue(std::move(empty)), opts).value();
}

Result<JsonValue> merge_opencode_config(const JsonValue& existing, const OpenCodeConfigOptions& opts) {
    if (!existing.is_object()) {
        return err("Existing OpenCode config root must be a JSON object");
    }

    JsonValue::Object root = existing.as_object();
    if (root.find("$schema") == root.end()) {
        root["$schema"] = kOpenCodeSchemaUrl;
    }

    JsonValue::Object providers;
    if (auto it = root.find("provider"); it != root.end()) {
        if (!it->second.is_object()) {
            return err("Existing OpenCode config field 'provider' must be a JSON object");
        }
        providers = it->second.as_object();
    }

    std::string provider_id = opts.provider_id.empty() ? std::string("sillycon") : opts.provider_id;
    std::string model_id = opts.model_id.empty() ? std::string("sillycon-mlx") : opts.model_id;
    providers[provider_id] = build_provider_object(opts);
    root["provider"] = JsonValue(std::move(providers));

    if (opts.set_default_model) {
        root["model"] = provider_id + "/" + model_id;
    }

    if (opts.enable_skill_lut) {
        JsonValue::Object mcp;
        if (auto it = root.find("mcp"); it != root.end()) {
            if (!it->second.is_object()) {
                return err("Existing OpenCode config field 'mcp' must be a JSON object");
            }
            mcp = it->second.as_object();
        }
        mcp["sillycon-skills"] = build_skill_mcp_entry();
        root["mcp"] = JsonValue(std::move(mcp));

        JsonValue::Object permission;
        if (auto it = root.find("permission"); it != root.end()) {
            if (!it->second.is_object()) {
                return err("Existing OpenCode config field 'permission' must be a JSON object");
            }
            permission = it->second.as_object();
        }
        if (permission.find("skill") == permission.end()) {
            JsonValue::Object deny_all;
            deny_all["*"] = "deny";
            permission["skill"] = JsonValue(std::move(deny_all));
        }
        root["permission"] = JsonValue(std::move(permission));
    }

    return JsonValue(std::move(root));
}

Result<void> write_opencode_config_file(const std::string& path, const OpenCodeConfigOptions& opts) {
    if (path.empty()) return err("OpenCode config path cannot be empty");

    namespace fs = std::filesystem;
    fs::path target(path);
    JsonValue base(JsonValue::Object{});

    std::error_code ec;
    if (fs::exists(target, ec) && !ec) {
        std::ifstream ifs(target);
        if (!ifs) return err("Failed to read existing OpenCode config: " + path);
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        bool all_ws = true;
        for (unsigned char ch : raw) {
            if (!std::isspace(ch)) {
                all_ws = false;
                break;
            }
        }
        if (!all_ws) {
            auto parsed = parse_json(raw);
            if (!parsed) {
                return err("Refusing to overwrite invalid JSON in " + path + ": " + parsed.error().message);
            }
            base = std::move(parsed.value());
        }
    }

    auto merged = merge_opencode_config(base, opts);
    if (!merged) return merged.error();

    if (target.has_parent_path()) {
        fs::create_directories(target.parent_path(), ec);
        if (ec) return err("Failed to create config directory: " + ec.message());
    }

    fs::path tmp_path = target;
    tmp_path += ".tmp";
    {
        std::ofstream ofs(tmp_path, std::ios::trunc);
        if (!ofs) return err("Failed to open temporary config file for writing: " + tmp_path.string());
        ofs << merged.value().dump_pretty(2) << "\n";
        if (!ofs.good()) {
            ofs.close();
            fs::remove(tmp_path, ec);
            return err("Failed while writing OpenCode config: " + path);
        }
    }

    fs::rename(tmp_path, target, ec);
    if (ec) {
        std::error_code rm_ec;
        fs::remove(tmp_path, rm_ec);
        return err("Failed to commit OpenCode config: " + ec.message());
    }
    return ok();
}

std::string default_global_opencode_config_path() {
    namespace fs = std::filesystem;
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && *xdg != '\0') {
        return (fs::path(xdg) / "opencode" / "opencode.json").string();
    }
    if (const char* home = std::getenv("HOME"); home && *home != '\0') {
        return (fs::path(home) / ".config" / "opencode" / "opencode.json").string();
    }
    return "opencode.json";
}

}  // namespace sillycon
