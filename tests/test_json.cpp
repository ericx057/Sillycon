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
#include "sillycon/types.h"
#include "test_framework.h"

using namespace sillycon;

TEST_CASE(json_roundtrip_and_escapes) {
    const std::string raw = R"({"model":"qwen3","bits":4,"theta":1000000.5,"ok":true,"arr":[1,"a\nb\u0041",null]})";
    auto parsed = parse_json(raw);
    REQUIRE(parsed.ok());
    REQUIRE(parsed.value().is_object());
    REQUIRE(parsed.value().find("model")->as_string() == "qwen3");
    REQUIRE(parsed.value().find("bits")->as_int() == 4);
    REQUIRE_NEAR(parsed.value().find("theta")->as_double(), 1000000.5, 1e-6);
    REQUIRE(parsed.value().find("ok")->as_bool() == true);
    const auto& arr = parsed.value().find("arr")->as_array();
    REQUIRE(arr.size() == 3);
    REQUIRE(arr[1].as_string() == "a\nbA");
    REQUIRE(arr[2].is_null());

    auto reparsed = parse_json(parsed.value().dump());
    REQUIRE(reparsed.ok());
    REQUIRE(reparsed.value().find("bits")->as_int() == 4);
}

TEST_CASE(json_rejects_malformed_and_deep_nesting) {
    REQUIRE(!parse_json("{bad}").ok());
    REQUIRE(!parse_json("[1, 2,]").ok());
    REQUIRE(!parse_json("{\"a\":1} trailing").ok());
    std::string deep(128, '[');
    deep += std::string(128, ']');
    REQUIRE(!parse_json(deep, 32).ok());
}

TEST_CASE(quant_scalar_codecs_accuracy) {
    for (float x : {0.0f, 0.5f, -1.5f, 3.0f, -6.0f, 1.25f}) {
        uint16_t h = float_to_fp16(x);
        REQUIRE_NEAR(fp16_to_float(h), x, 1e-2);
        uint16_t b = float_to_bf16(x);
        REQUIRE_NEAR(bf16_to_float(b), x, 5e-2);
        uint8_t f8 = float_to_fp8_e4m3(x);
        REQUIRE_NEAR(fp8_e4m3_to_float(f8), x, 0.2);
    }
    for (uint8_t nibble = 0; nibble < 16; ++nibble) {
        float v = fp4_e2m1_to_float(nibble);
        uint8_t round = float_to_fp4_e2m1(v);
        REQUIRE_NEAR(fp4_e2m1_to_float(round), v, 1e-6);
    }
    uint8_t e8 = float_to_e8m0(12.0f);
    REQUIRE_NEAR(e8m0_to_float(e8), 4.0f, 4.0f);
}

int main() {
    return sillycon::test::run_all();
}
