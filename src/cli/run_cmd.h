#pragma once

#include <cstdint>
#include <string>

namespace sillycon {

struct RunOptions {
    std::string model;
    std::string tokens;
    std::string logits_out;
    uint32_t gen = 16;
    uint32_t ctx = 4096;
    bool best_fit = false;
    bool kv_tq4 = false;
    bool serial_prefill = false;
    uint32_t prefill_reps = 1;
};

int cmd_run(const RunOptions& o);

}  // namespace sillycon
