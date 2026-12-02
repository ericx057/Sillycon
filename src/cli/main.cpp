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
#include "sillycon/metal/device.h"
#include "sillycon/model/gguf_loader.h"
#include "sillycon/model/mlx_loader.h"
#include "sillycon/runtime/engine.h"
#include "sillycon/server/chat_backend.h"
#include "sillycon/server/http_server.h"
#include "sillycon/server/opencode_config.h"
#include "sillycon/server/skill_lut.h"
#include "sillycon/server/skill_mcp_server.h"
#include "run_cmd.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace sillycon;

namespace {

#ifndef SILLYCON_VERSION
#define SILLYCON_VERSION "0.1.0"
#endif

void print_usage() {
    std::cout
        << "sillycon " << SILLYCON_VERSION << " - Apple Silicon Metal Inference Engine\n"
        << "Commands:\n"
        << "  info [--model <dir>]\n"
        << "  generate --model <dir> --prompt <text> [--draft-model <dir>] [--max-tokens N] [--kv-fp8] [--no-spec]\n"
        << "  bench [--model <dir>] [--quant fp4|fp8|fp16|q4] [--layers N] [--hidden N] [--prompt-len N] [--gen-len N] [--batch N] [--kv-fp8]\n"
        << "  serve --model <dir|file.gguf> [--model-name <id>] [--host 127.0.0.1] [--port 8080] [--ctx N] [--kv f16|tq4] [--kv-fp8] [--opencode|--opencode-global|--opencode-config <path>] [--no-skill-lut]\n"
        << "  opencode-config [--model <dir|file.gguf>] [--model-name <id>] [--host 127.0.0.1] [--port 8080] [--ctx N] [--out <path>|--global] [--no-skill-lut]\n"
        << "  skills-mcp [--skills-dir <dir>]...\n"
        << "  run --model <file.gguf> --tokens \"<ids>\" [--gen N] [--ctx N] [--best-fit] [--kv f16|tq4] [--serial-prefill] [--prefill-reps <n>] [--logits-out <file>]\n"
        << "  calibrate-tools --model <dir> --tools <tools.json> --out <probe.safetensors>\n"
        << "  --version\n";
}

QuantMode parse_quant_arg(const std::string& s) {
    if (s == "fp4" || s == "mxfp4") return QuantMode::FP4_E2M1;
    if (s == "fp8") return QuantMode::FP8_E4M3;
    if (s == "q4" || s == "mlx_q4") return QuantMode::MLX_AFFINE_Q4;
    if (s == "q4_0") return QuantMode::GGUF_Q4_0;
    if (s == "q8_0") return QuantMode::GGUF_Q8_0;
    if (s == "q4_k" || s == "gguf") return QuantMode::GGUF_Q4_K;
    if (s == "q6_k") return QuantMode::GGUF_Q6_K;
    if (s == "bf16") return QuantMode::BF16;
    return QuantMode::FP16;
}

Result<void> validate_model_path(const std::string& model_path) {
    if (model_path.empty()) return err("Missing required --model <path>");
    std::error_code ec;
    if (!std::filesystem::exists(model_path, ec)) {
        std::string msg = "Model path does not exist: " + model_path;
        if (std::filesystem::exists(model_path + ".crdownload", ec)) {
            msg += " (found incomplete download: " + model_path + ".crdownload)";
        }
        return err(msg);
    }
    return ok();
}

int cmd_info(const std::string& model_dir) {
    auto dev = MetalDevice::create();
    if (!dev) {
        std::cerr << "Error: " << dev.error().message << "\n";
        return 1;
    }
    const auto& info = dev.value()->info();
    std::cout << "Device: " << info.name << "\n"
              << "Unified Memory: " << (info.has_unified_memory ? "yes" : "no") << "\n"
              << "Recommended Max Working Set: " << (info.recommended_max_working_set_bytes / (1024 * 1024)) << " MB\n"
              << "Max Threadgroup Memory: " << info.max_threadgroup_memory_bytes << " bytes\n";
    if (!model_dir.empty()) {
        if (auto vp = validate_model_path(model_dir); !vp) {
            std::cerr << "Error: " << vp.error().message << "\n";
            return 1;
        }
        if (auto dinfo = DirectGgufBackend::inspect(model_dir)) {
            const auto& d = dinfo.value();
            std::cout << "Model Type: " << d.arch << " (direct Metal GGUF)\n"
                      << "Layers: " << d.n_layer << ", Hidden: " << d.n_embd
                      << ", FFN: " << d.n_ff << "\n"
                      << "Heads: " << d.n_head << " Q / " << d.n_head_kv
                      << " KV (head_dim=" << d.head_dim << ")\n";
            if (d.n_expert > 0) {
                std::cout << "MoE Experts: " << d.n_expert << " (active=" << d.n_expert_used << ")\n";
            }
            return 0;
        }
        auto cfg = GgufLoader::is_gguf_path(model_dir)
            ? GgufLoader::load_config(model_dir)
            : MlxModelLoader::load_config(model_dir);
        if (!cfg) {
            std::cerr << "Model error: " << cfg.error().message << "\n";
            return 1;
        }
        const auto& c = cfg.value();
        std::cout << "Model Type: " << c.model_type << "\n"
                  << "Layers: " << c.num_hidden_layers << ", Hidden: " << c.hidden_size
                  << ", Intermediate: " << c.intermediate_size << "\n"
                  << "Heads: " << c.num_attention_heads << " Q / " << c.num_key_value_heads
                  << " KV (head_dim=" << c.head_dim << ")\n"
                  << "Quantization: " << quant_mode_name(c.quant.mode)
                  << " (group_size=" << c.quant.group_size << ")\n";
    }
    return 0;
}

int cmd_bench(const std::string& model_dir,
              QuantMode synth_quant,
              uint32_t layers,
              uint32_t hidden,
              uint32_t prompt_len,
              uint32_t gen_len,
              uint32_t batch_size,
              bool kv_fp8,
              bool enable_spec) {
    std::string target_dir = model_dir;
    bool cleanup = false;
    struct TempCleanup {
        std::string& path;
        bool& active;
        ~TempCleanup() {
            if (active && !path.empty()) {
                std::error_code ec;
                std::filesystem::remove_all(path, ec);
            }
        }
    } temp_cleanup{target_dir, cleanup};
    if (target_dir.empty()) {
        target_dir = (std::filesystem::temp_directory_path() / ("sillycon_bench_" + std::string(quant_mode_name(synth_quant)))).string();
        cleanup = true;
        ModelConfig cfg;
        cfg.model_type = "qwen3";
        cfg.vocab_size = 4096;
        cfg.hidden_size = hidden;
        cfg.intermediate_size = hidden * 2;
        cfg.num_hidden_layers = layers;
        cfg.num_attention_heads = hidden / 64;
        cfg.num_key_value_heads = std::max<uint32_t>(1, (hidden / 64) / 4);
        cfg.head_dim = 64;
        cfg.quant.mode = synth_quant;
        cfg.quant.group_size = 32;
        if (is_gguf_block_quant(synth_quant)) {
            target_dir += ".gguf";
            auto wr = GgufLoader::write_synthetic_gguf(target_dir, cfg, 2026);
            if (!wr) {
                std::cerr << "Failed to generate synthetic GGUF model: " << wr.error().message << "\n";
                return 1;
            }
        } else {
            auto wr = MlxModelLoader::write_synthetic_mlx_model(target_dir, cfg, 2026);
            if (!wr) {
                std::cerr << "Failed to generate synthetic MLX model: " << wr.error().message << "\n";
                return 1;
            }
        }
    }

    EngineConfig ecfg;
    ecfg.model_dir = target_dir;
    ecfg.kv_dtype = kv_fp8 ? DType::FP8_E4M3 : DType::FP16;
    ecfg.kv_max_pages = 512;
    auto eng_res = InferenceEngine::create(ecfg);
    if (!eng_res) {
        std::cerr << "Engine init failed: " << eng_res.error().message << "\n";
        return 1;
    }
    auto& engine = *eng_res.value();

    std::string prompt;
    for (uint32_t i = 0; i < prompt_len; ++i) prompt += "the ";

    SamplingParams sp;
    sp.max_tokens = gen_len;
    sp.temperature = 0.0f;
    sp.enable_speculative = enable_spec;

    SamplingParams warmup_sp;
    warmup_sp.max_tokens = 32;
    warmup_sp.temperature = 0.0f;
    warmup_sp.enable_speculative = enable_spec;
    std::string warmup_prompt;
    for (uint32_t i = 0; i < 32; ++i) warmup_prompt += "the ";
    auto warmup = engine.generate(warmup_prompt, warmup_sp);
    if (!warmup) {
        std::cerr << "Warmup failed: " << warmup.error().message << "\n";
        return 1;
    }

    if (batch_size <= 1) {
        auto r = engine.generate(prompt, sp);
        if (!r) {
            std::cerr << "Bench error: " << r.error().message << "\n";
            return 1;
        }
        const auto& t = r.value().telemetry;
        std::cout << std::fixed << std::setprecision(2)
                  << "Quant: " << quant_mode_name(engine.model_config().quant.mode)
                  << " | KV: " << dtype_name(ecfg.kv_dtype)
                  << " | Prefill: " << t.prefill_tps() << " tok/s (" << t.prefill_ms << " ms)"
                  << " | Decode: " << t.decode_tps() << " tok/s (wall=" << t.decode_ms << " ms, gpu=" << t.gpu_ms << " ms)"
                  << " | Spec Accept: " << t.speculative_accepted << "/" << t.speculative_drafted
                  << " | Peak Slots: " << t.peak_slots << "\n";
    } else {
        std::vector<std::string> warmup_prompts(batch_size, "the read file the read file");
        SamplingParams bwarm;
        bwarm.max_tokens = 2;
        bwarm.temperature = 0.0f;
        bwarm.enable_speculative = false;
        auto bw = engine.generate_batch(warmup_prompts, bwarm);
        if (!bw) {
            std::cerr << "Batch warmup failed: " << bw.error().message << "\n";
            return 1;
        }

        std::vector<std::string> prompts(batch_size, prompt);
        auto r = engine.generate_batch(prompts, sp);
        if (!r) {
            std::cerr << "Batch bench error: " << r.error().message << "\n";
            return 1;
        }
        uint64_t total_gen = 0;
        uint64_t total_prompt = 0;
        double pre_ms = 0.0, dec_ms = 0.0, gpu_ms = 0.0;
        for (const auto& item : r.value()) {
            total_gen += item.telemetry.generated_tokens;
            total_prompt += item.telemetry.prompt_tokens;
            pre_ms = std::max(pre_ms, item.telemetry.prefill_ms);
            dec_ms = std::max(dec_ms, item.telemetry.decode_ms);
            gpu_ms = std::max(gpu_ms, item.telemetry.gpu_ms);
        }
        double pre_tps = pre_ms > 0.0 ? (static_cast<double>(total_prompt) * 1000.0 / pre_ms) : 0.0;
        double dec_tps = dec_ms > 0.0 ? (static_cast<double>(total_gen) * 1000.0 / dec_ms) : 0.0;
        std::cout << std::fixed << std::setprecision(2)
                  << "Batch=" << batch_size << " | Quant: " << quant_mode_name(engine.model_config().quant.mode)
                  << " | Prefill: " << pre_tps << " tok/s (" << pre_ms << " ms)"
                  << " | Decode: " << dec_tps << " tok/s (wall=" << dec_ms << " ms, total_gpu=" << gpu_ms << " ms)"
                  << " | Total Gen: " << total_gen
                  << " | Prefix Hits: " << engine.telemetry().prefix_cache_hits << "\n";
    }

    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }

    std::string cmd = argv[1];
    if (cmd == "--version" || cmd == "-v" || cmd == "version") {
        std::cout << "sillycon " << SILLYCON_VERSION << "\n";
        return 0;
    }
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        print_usage();
        return 0;
    }
    std::string model_dir, draft_dir, prompt, host = "127.0.0.1", tools_path, out_path, quant_str = "fp4";
    std::string model_name, opencode_config_path;
    std::vector<std::string> skills_dirs;
    uint16_t port = 8080;
    uint32_t max_tokens = 64, layers = 8, hidden = 1024, prompt_len = 64, batch_size = 1, serve_ctx = 0;
    bool kv_fp8 = false, enable_spec = true, write_opencode = false, write_opencode_global = false, enable_skill_lut = true;
    RunOptions run_opts;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (arg == "--model") model_dir = next();
        else if (arg == "--model-name") model_name = next();
        else if (arg == "--draft-model") draft_dir = next();
        else if (arg == "--prompt") prompt = next();
        else if (arg == "--host") host = next();
        else if (arg == "--port") port = static_cast<uint16_t>(std::atoi(next().c_str()));
        else if (arg == "--max-tokens" || arg == "--gen-len") max_tokens = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (arg == "--layers") layers = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (arg == "--hidden") hidden = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (arg == "--prompt-len") prompt_len = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (arg == "--batch") batch_size = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (arg == "--quant") quant_str = next();
        else if (arg == "--tools") tools_path = next();
        else if (arg == "--out") out_path = next();
        else if (arg == "--kv-fp8") kv_fp8 = true;
        else if (arg == "--no-spec") enable_spec = false;
        else if (arg == "--opencode") write_opencode = true;
        else if (arg == "--opencode-global" || arg == "--global") write_opencode_global = true;
        else if (arg == "--opencode-config") opencode_config_path = next();
        else if (arg == "--no-skill-lut") enable_skill_lut = false;
        else if (arg == "--skills-dir") skills_dirs.push_back(next());
        else if (arg == "--tokens") run_opts.tokens = next();
        else if (arg == "--gen") run_opts.gen = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (arg == "--ctx") {
            uint32_t c = static_cast<uint32_t>(std::atoi(next().c_str()));
            run_opts.ctx = c;
            serve_ctx = c;
        }
        else if (arg == "--logits-out") run_opts.logits_out = next();
        else if (arg == "--best-fit") run_opts.best_fit = true;
        else if (arg == "--serial-prefill") run_opts.serial_prefill = true;
        else if (arg == "--prefill-reps") run_opts.prefill_reps = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (arg == "--kv") {
            const std::string kv = next();
            if (kv != "f16" && kv != "tq4") {
                std::cerr << "Error: --kv must be f16 or tq4\n";
                return 1;
            }
            run_opts.kv_tq4 = kv == "tq4";
        }
    }

    if (cmd == "info") return cmd_info(model_dir);
    if (cmd == "run") {
        run_opts.model = model_dir;
        return cmd_run(run_opts);
    }
    if (cmd == "bench") {
        return cmd_bench(model_dir, parse_quant_arg(quant_str), layers, hidden, prompt_len, max_tokens, batch_size, kv_fp8, enable_spec);
    }

    if (cmd == "generate") {
        if (auto vp = validate_model_path(model_dir); !vp) {
            std::cerr << "Error: " << vp.error().message << "\n";
            return 1;
        }
        SamplingParams sp;
        sp.max_tokens = max_tokens;
        sp.enable_speculative = enable_spec;

        if (draft_dir.empty() && DirectGgufBackend::inspect(model_dir).ok()) {
            Inkling2Options iopts;
            iopts.max_ctx = serve_ctx > 0 ? serve_ctx : 4096;
            iopts.kv_cache = run_opts.kv_tq4 ? KvCacheType::TQ4 : KvCacheType::F16;
            iopts.fit_policy = run_opts.best_fit ? FitPolicy::BestFit : FitPolicy::FirstFit;
            auto backend = DirectGgufBackend::create(model_dir, iopts);
            if (!backend) {
                std::cerr << "Error: " << backend.error().message << "\n";
                return 1;
            }
            auto res = backend.value()->generate(prompt, sp, [](const std::string& piece) {
                std::cout << piece << std::flush;
            });
            std::cout << "\n";
            if (!res) {
                std::cerr << "Generation error: " << res.error().message << "\n";
                return 1;
            }
            const auto& t = res.value().telemetry;
            std::cerr << "[stats] prefill=" << t.prefill_tps() << " tok/s, decode=" << t.decode_tps() << " tok/s\n";
            return 0;
        }

        EngineConfig ecfg;
        ecfg.model_dir = model_dir;
        ecfg.draft_model_dir = draft_dir;
        ecfg.kv_dtype = kv_fp8 ? DType::FP8_E4M3 : DType::FP16;
        auto eng = InferenceEngine::create(ecfg);
        if (!eng) {
            std::cerr << "Error: " << eng.error().message << "\n";
            return 1;
        }
        auto res = eng.value()->generate(prompt, sp, [](const std::string& piece) {
            std::cout << piece << std::flush;
        });
        std::cout << "\n";
        if (!res) {
            std::cerr << "Generation error: " << res.error().message << "\n";
            return 1;
        }
        const auto& t = res.value().telemetry;
        std::cerr << "[stats] decode=" << t.decode_tps() << " tok/s, effective=" << t.effective_tps()
                  << " tok/s, skipped_tool_tokens=" << t.skipped_tool_tokens
                  << ", skipped_layers=" << t.skipped_layers << "\n";
        return 0;
    }

    if (cmd == "skills-mcp") {
        const auto dirs = skills_dirs.empty() ? SkillLut::default_skill_dirs() : skills_dirs;
        SkillLut lut = SkillLut::build_from_dirs(dirs);
        std::cerr << "[sillycon-skills] indexed " << lut.size() << " skills ("
                  << lut.arena_bytes() << " B contiguous arena, "
                  << lut.table_slots() << " O(1) hash slots)\n" << std::flush;
        SkillMcpServer mcp(lut);
        return mcp.run_stdio(std::cin, std::cout);
    }

    if (cmd == "opencode-config") {
        OpenCodeConfigOptions ocfg;
        ocfg.host = host;
        ocfg.port = port;
        ocfg.model_id = !model_name.empty() ? model_name : derive_model_id_from_path(model_dir);
        ocfg.enable_skill_lut = enable_skill_lut;
        const uint32_t default_ctx = run_opts.kv_tq4 ? 65536u : 32768u;
        ocfg.context_limit = serve_ctx > 0 ? serve_ctx : default_ctx;
        if (!model_dir.empty()) {
            if (auto vp = validate_model_path(model_dir); !vp) {
                std::cerr << "Error: " << vp.error().message << "\n";
                return 1;
            }
            if (auto dinfo = DirectGgufBackend::inspect(model_dir)) {
                if (serve_ctx == 0 && dinfo.value().context_length > 0) {
                    ocfg.context_limit = std::min<uint32_t>(dinfo.value().context_length, default_ctx);
                }
            } else {
                auto mcfg = GgufLoader::is_gguf_path(model_dir)
                    ? GgufLoader::load_config(model_dir)
                    : MlxModelLoader::load_config(model_dir);
                if (!mcfg) {
                    std::cerr << "Model error: " << mcfg.error().message << "\n";
                    return 1;
                }
                if (serve_ctx == 0 && mcfg.value().max_position_embeddings > 0) {
                    ocfg.context_limit = std::min<uint32_t>(mcfg.value().max_position_embeddings, 8192u);
                }
            }
        }
        ocfg.output_limit = std::min<uint32_t>(ocfg.context_limit / 4, 8192u);
        if (ocfg.output_limit == 0) ocfg.output_limit = 1024;

        std::string target_path = out_path;
        if (target_path.empty() && write_opencode_global) {
            target_path = default_global_opencode_config_path();
        }
        if (target_path.empty()) {
            std::cout << build_opencode_config(ocfg).dump_pretty(2) << "\n";
            return 0;
        }
        auto wr = write_opencode_config_file(target_path, ocfg);
        if (!wr) {
            std::cerr << "Error: " << wr.error().message << "\n";
            return 1;
        }
        std::cout << "Wrote OpenCode config to " << target_path
                  << " (model: sillycon/" << ocfg.model_id << ")\n";
        return 0;
    }

    if (cmd == "serve") {
        if (auto vp = validate_model_path(model_dir); !vp) {
            std::cerr << "Error: " << vp.error().message << "\n";
            return 1;
        }

        std::unique_ptr<InferenceEngine> engine_owner;
        std::unique_ptr<ChatBackend> backend;
        uint32_t effective_ctx = 8192;

        auto dinfo = draft_dir.empty() ? DirectGgufBackend::inspect(model_dir) : Result<DirectGgufInfo>(err("draft"));
        if (dinfo.ok()) {
            const uint32_t default_ctx = run_opts.kv_tq4 ? 65536u : 32768u;
            const uint32_t model_ctx = dinfo.value().context_length > 0 ? dinfo.value().context_length : default_ctx;
            Inkling2Options iopts;
            iopts.max_ctx = serve_ctx > 0 ? serve_ctx : std::min<uint32_t>(model_ctx, default_ctx);
            iopts.kv_cache = run_opts.kv_tq4 ? KvCacheType::TQ4 : KvCacheType::F16;
            iopts.fit_policy = run_opts.best_fit ? FitPolicy::BestFit : FitPolicy::FirstFit;
            std::cout << "Loading direct Metal GGUF model (ctx=" << iopts.max_ctx
                      << ", kv=" << (run_opts.kv_tq4 ? "tq4" : "f16") << ")...\n" << std::flush;
            auto direct = DirectGgufBackend::create(model_dir, iopts);
            if (!direct) {
                std::cerr << "Error: " << direct.error().message << "\n";
                return 1;
            }
            effective_ctx = direct.value()->context_limit();
            backend = std::move(direct.value());
        } else {
            EngineConfig ecfg;
            ecfg.model_dir = model_dir;
            ecfg.draft_model_dir = draft_dir;
            ecfg.kv_dtype = kv_fp8 ? DType::FP8_E4M3 : DType::FP16;
            if (serve_ctx > 0) {
                ecfg.kv_max_pages = std::max<uint32_t>(
                    16u, (serve_ctx + ecfg.kv_page_size - 1u) / ecfg.kv_page_size);
            }
            auto eng = InferenceEngine::create(ecfg);
            if (!eng) {
                std::cerr << "Error: " << eng.error().message << "\n";
                return 1;
            }
            uint32_t kv_ctx = ecfg.kv_max_pages * ecfg.kv_page_size;
            uint32_t model_ctx = eng.value()->model_config().max_position_embeddings;
            effective_ctx = model_ctx > 0 ? std::min(kv_ctx, model_ctx) : kv_ctx;
            engine_owner = std::move(eng.value());
            backend = std::make_unique<EngineChatBackend>(*engine_owner, effective_ctx);
        }

        const std::string resolved_model_name =
            !model_name.empty() ? model_name : derive_model_id_from_path(model_dir);
        HttpServerConfig hcfg;
        hcfg.host = host;
        hcfg.port = port;
        hcfg.model_name = resolved_model_name;

        std::string target_oc_path = opencode_config_path;
        if (target_oc_path.empty() && write_opencode_global) {
            target_oc_path = default_global_opencode_config_path();
        } else if (target_oc_path.empty() && write_opencode) {
            target_oc_path = "opencode.json";
        }

        if (!target_oc_path.empty()) {
            OpenCodeConfigOptions ocfg;
            ocfg.host = host;
            ocfg.port = port;
            ocfg.model_id = resolved_model_name;
            ocfg.context_limit = effective_ctx;
            ocfg.output_limit = std::min<uint32_t>(ocfg.context_limit / 4, 8192u);
            if (ocfg.output_limit == 0) ocfg.output_limit = 1024;
            ocfg.enable_skill_lut = enable_skill_lut;

            auto wr = write_opencode_config_file(target_oc_path, ocfg);
            if (!wr) {
                std::cerr << "Error writing OpenCode config: " << wr.error().message << "\n";
                return 1;
            }
            std::cout << "Configured OpenCode at " << target_oc_path
                      << " (model: sillycon/" << resolved_model_name << ")\n"
                      << "Launch OpenCode with: opencode --model sillycon/" << resolved_model_name << "\n";
        }

        LocalHttpServer server(*backend, hcfg);
        std::cout << "Sillycon listening on http://" << host << ":" << port
                  << " (model: " << resolved_model_name
                  << ", arch: " << backend->architecture() << ")\n" << std::flush;
        auto r = server.start();
        if (!r) {
            std::cerr << "Server error: " << r.error().message << "\n";
            return 1;
        }
        return 0;
    }

    if (cmd == "calibrate-tools") {
        std::ifstream ifs(tools_path);
        if (!ifs) {
            std::cerr << "Cannot open tools JSON file: " << tools_path << "\n";
            return 1;
        }
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto parsed = parse_json(raw);
        if (!parsed || !parsed.value().is_array()) {
            std::cerr << "tools.json must be a JSON array\n";
            return 1;
        }
        EngineConfig ecfg;
        ecfg.model_dir = model_dir;
        auto eng = InferenceEngine::create(ecfg);
        if (!eng) {
            std::cerr << "Error: " << eng.error().message << "\n";
            return 1;
        }
        for (const auto& item : parsed.value().as_array()) {
            if (!item.is_object()) continue;
            ToolDefinition td;
            if (const auto* n = item.find("name"); n && n->is_string()) td.name = n->as_string();
            if (const auto* d = item.find("description"); d && d->is_string()) td.description = d->as_string();
            if (const auto* pl = item.find("parameterless"); pl && pl->is_bool()) td.is_parameterless = pl->as_bool();
            if (const auto* ex = item.find("examples"); ex && ex->is_array()) {
                for (const auto& e : ex->as_array()) {
                    if (e.is_string()) td.trigger_examples.push_back(e.as_string());
                }
            }
            eng.value()->register_tool(std::move(td));
        }
        if (auto c = eng.value()->calibrate_tools(); !c) {
            std::cerr << "Calibration failed: " << c.error().message << "\n";
            return 1;
        }
        if (auto s = eng.value()->save_tool_probe(out_path); !s) {
            std::cerr << "Save probe failed: " << s.error().message << "\n";
            return 1;
        }
        std::cout << "Saved calibrated residual tool probe to " << out_path << "\n";
        return 0;
    }

    print_usage();
    return 1;
}
