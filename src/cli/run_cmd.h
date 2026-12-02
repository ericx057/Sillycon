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
