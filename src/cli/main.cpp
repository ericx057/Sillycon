#include "sillycon/json.h"
#include "sillycon/metal/device.h"
#include "sillycon/model/gguf_loader.h"
#include "sillycon/model/mlx_loader.h"
#include "sillycon/runtime/engine.h"
#include "sillycon/server/http_server.h"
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
        << "  serve --model <dir> [--host 127.0.0.1] [--port 8080] [--kv-fp8]\n"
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
    uint16_t port = 8080;
    uint32_t max_tokens = 64, layers = 8, hidden = 1024, prompt_len = 64, batch_size = 1;
    bool kv_fp8 = false, enable_spec = true;
    RunOptions run_opts;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (arg == "--model") model_dir = next();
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
        else if (arg == "--tokens") run_opts.tokens = next();
        else if (arg == "--gen") run_opts.gen = static_cast<uint32_t>(std::atoi(next().c_str()));
        else if (arg == "--ctx") run_opts.ctx = static_cast<uint32_t>(std::atoi(next().c_str()));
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
        EngineConfig ecfg;
        ecfg.model_dir = model_dir;
        ecfg.draft_model_dir = draft_dir;
        ecfg.kv_dtype = kv_fp8 ? DType::FP8_E4M3 : DType::FP16;
        auto eng = InferenceEngine::create(ecfg);
        if (!eng) {
            std::cerr << "Error: " << eng.error().message << "\n";
            return 1;
        }
        SamplingParams sp;
        sp.max_tokens = max_tokens;
        sp.enable_speculative = enable_spec;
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

    if (cmd == "serve") {
        EngineConfig ecfg;
        ecfg.model_dir = model_dir;
        ecfg.draft_model_dir = draft_dir;
        ecfg.kv_dtype = kv_fp8 ? DType::FP8_E4M3 : DType::FP16;
        auto eng = InferenceEngine::create(ecfg);
        if (!eng) {
            std::cerr << "Error: " << eng.error().message << "\n";
            return 1;
        }
        HttpServerConfig hcfg;
        hcfg.host = host;
        hcfg.port = port;
        LocalHttpServer server(*eng.value(), hcfg);
        std::cout << "Sillycon listening on http://" << host << ":" << port << "\n";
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
