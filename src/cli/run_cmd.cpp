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

#include "run_cmd.h"

#include "sillycon/model/decoder.h"
#include "sillycon/model/gguf_file.h"
#include "sillycon/model/inkling2.h"
#include "sillycon/model/qwen4exp.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace sillycon {

namespace {

constexpr uint32_t kMaxGen = 1u << 20;
constexpr uint32_t kMaxPrefillReps = 1000;

Result<std::vector<uint32_t>> parse_ids(const std::string& s) {
    std::vector<uint32_t> ids;
    std::istringstream in(s);
    long long v;
    while (in >> v) {
        if (v < 0 || v > INT32_MAX) return err("token id out of range: " + std::to_string(v));
        ids.push_back(uint32_t(v));
    }
    if (!in.eof()) return err("token list must be whitespace-separated integers");
    if (ids.empty()) return err("token list is empty");
    return ids;
}

}  // namespace

template <class Runner>
int run_model(const RunOptions& o) {
    auto ids = parse_ids(o.tokens);
    if (!ids) {
        std::cerr << "Error: " << ids.error().message << "\n";
        return 1;
    }
    if (o.prefill_reps == 0 || o.prefill_reps > kMaxPrefillReps) {
        std::cerr << "Error: --prefill-reps must be in [1, " << kMaxPrefillReps << "]\n";
        return 1;
    }
    if (o.gen > kMaxGen) {
        std::cerr << "Error: --gen too large\n";
        return 1;
    }
    Inkling2Options opts;
    opts.max_ctx = o.ctx;
    opts.fit_policy = o.best_fit ? FitPolicy::BestFit : FitPolicy::FirstFit;
    opts.kv_cache = o.kv_tq4 ? KvCacheType::TQ4 : KvCacheType::F16;
    const auto t0 = std::chrono::steady_clock::now();
    auto runner = Runner::create(o.model, opts);
    if (!runner) {
        std::cerr << "Error: " << runner.error().message << "\n";
        return 1;
    }
    auto& r = *runner.value();
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (ids.value().size() + o.gen > o.ctx) {
        std::cerr << "Error: prompt + gen exceeds --ctx\n";
        return 1;
    }

    std::unique_ptr<FILE, decltype(&std::fclose)> logit_file(nullptr, &std::fclose);
    if (!o.logits_out.empty()) {
        logit_file.reset(std::fopen(o.logits_out.c_str(), "wb"));
        if (!logit_file) {
            std::cerr << "Error: cannot open " << o.logits_out << "\n";
            return 1;
        }
    }

    std::vector<float> logits;
    std::vector<float>* lp = logit_file ? &logits : nullptr;
    uint32_t pos = 0;
    uint32_t next = 0;
    double prefill_ms = 0;
    if constexpr (requires { r.prefill(ids.value(), pos, lp); }) {
        if (!o.serial_prefill) {
            std::vector<double> times;
            for (uint32_t rep = 0; rep < o.prefill_reps; ++rep) {
                const auto pt0 = std::chrono::steady_clock::now();
                auto s = r.prefill(ids.value(), 0, lp);
                if (!s) {
                    std::cerr << "Error: " << s.error().message << "\n";
                    return 1;
                }
                const double pms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - pt0).count();
                next = s.value();
                times.push_back(pms);
            }
            std::sort(times.begin(), times.end());
            pos = uint32_t(ids.value().size());
            prefill_ms = times[times.size() / 2];
        }
    }
    for (size_t i = pos; i < ids.value().size(); ++i) {
        const bool last = i + 1 == ids.value().size();
        auto s = r.step(ids.value()[i], pos, last ? lp : nullptr);
        ++pos;
        if (!s) {
            std::cerr << "Error: " << s.error().message << "\n";
            return 1;
        }
        next = s.value();
        prefill_ms += r.last_timing().wall_ms;
    }
    if (logit_file) std::fwrite(logits.data(), sizeof(float), logits.size(), logit_file.get());

    std::vector<uint32_t> out{next};
    double decode_ms = 0, decode_gpu_ms = 0;
    for (uint32_t g = 1; g < o.gen; ) {
        if constexpr (std::is_same_v<Runner, Qwen4ExpRunner>) {
            static const bool no_mtp = (std::getenv("SILLYCON_NO_MTP") != nullptr);
            if (!logit_file && !no_mtp && r.has_mtp() && g + 1 < o.gen) {
                const auto mt0 = std::chrono::steady_clock::now();
                auto ms = r.step_mtp_greedy(next, pos);
                if (!ms) {
                    std::cerr << "Error: " << ms.error().message << "\n";
                    return 1;
                }
                const double wms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - mt0).count();
                decode_ms += wms;
                decode_gpu_ms += r.last_timing().gpu_ms;
                for (uint32_t tok : ms.value()) {
                    ++pos;
                    next = tok;
                    out.push_back(next);
                    if (++g >= o.gen) break;
                }
                continue;
            }
        }
        auto s = r.step(next, pos, lp);
        ++pos;
        if (!s) {
            std::cerr << "Error: " << s.error().message << "\n";
            return 1;
        }
        if (logit_file) std::fwrite(logits.data(), sizeof(float), logits.size(), logit_file.get());
        decode_ms += r.last_timing().wall_ms;
        decode_gpu_ms += r.last_timing().gpu_ms;
        next = s.value();
        out.push_back(next);
        ++g;
    }
    logit_file.reset();

    for (uint32_t t : out) std::cout << t << " ";
    std::cout << "\n";
    const auto ps = r.pool_stats();
    const uint32_t n_prompt = uint32_t(ids.value().size());
    std::cerr << "load_s=" << load_s << " prompt_tokens=" << n_prompt
              << " prefill_tps=" << (n_prompt * 1000.0 / prefill_ms) << " decode_tokens=" << (o.gen - 1)
              << " decode_tps=" << (o.gen > 1 ? (o.gen - 1) * 1000.0 / decode_ms : 0.0)
              << " decode_gpu_tps=" << (o.gen > 1 ? (o.gen - 1) * 1000.0 / decode_gpu_ms : 0.0)
              << " pool_used=" << ps.used << " pool_internal_waste=" << ps.internal_waste
              << " pool_ext_frag=" << ps.external_fragmentation << "\n";
    return 0;
}

int cmd_run(const RunOptions& o) {
    auto f = GgufFile::open(o.model, false);
    if (!f) {
        std::cerr << "Error: " << f.error().message << "\n";
        return 1;
    }
    auto arch = f.value()->str("general.architecture");
    if (!arch) {
        std::cerr << "Error: " << arch.error().message << "\n";
        return 1;
    }
    f.value().reset();
    if (Qwen4ExpConfig::supports(arch.value())) return run_model<Qwen4ExpRunner>(o);
    if (DecoderConfig::supports(arch.value())) return run_model<DecoderRunner>(o);
    return run_model<Inkling2Runner>(o);
}

}  // namespace sillycon
