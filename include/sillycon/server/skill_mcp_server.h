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

#include "sillycon/server/skill_lut.h"

#include <cstddef>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>

namespace sillycon {

class SkillMcpServer {
public:
    static constexpr size_t kMaxMessageBytes = 1024 * 1024;

    explicit SkillMcpServer(const SkillLut& lut);

    [[nodiscard]] std::optional<std::string> handle_message(std::string_view json_line) const;
    int run_stdio(std::istream& in, std::ostream& out) const;

private:
    const SkillLut& lut_;
};

}  // namespace sillycon
