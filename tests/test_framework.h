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

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace sillycon::test {

inline std::string temp_path(const std::string& name) {
    return (std::filesystem::temp_directory_path() / name).string();
}

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> cases;
    return cases;
}

struct Registrar {
    Registrar(std::string name, std::function<void()> fn) {
        registry().push_back(TestCase{std::move(name), std::move(fn)});
    }
};

inline int run_all() {
    int passed = 0;
    int failed = 0;
    for (const auto& tc : registry()) {
        try {
            tc.fn();
            std::cout << "[PASS] " << tc.name << "\n";
            ++passed;
        } catch (const std::exception& e) {
            std::cerr << "[FAIL] " << tc.name << ": " << e.what() << "\n";
            ++failed;
        }
    }
    std::cout << "Summary: " << passed << " passed, " << failed << " failed\n";
    return failed == 0 ? 0 : 1;
}

}  // namespace sillycon::test

#define TEST_CASE(NAME)                                                      \
    static void test_fn_##NAME();                                            \
    static ::sillycon::test::Registrar test_reg_##NAME(#NAME, test_fn_##NAME); \
    static void test_fn_##NAME()

#define REQUIRE(EXPR)                                                        \
    do {                                                                     \
        if (!(EXPR)) {                                                       \
            throw std::runtime_error(std::string("Assertion failed: ") + #EXPR + \
                                     " at " + __FILE__ + ":" + std::to_string(__LINE__)); \
        }                                                                    \
    } while (0)

#define REQUIRE_NEAR(A, B, EPS)                                              \
    do {                                                                     \
        double _a = static_cast<double>(A);                                  \
        double _b = static_cast<double>(B);                                  \
        if (std::fabs(_a - _b) > static_cast<double>(EPS)) {                 \
            throw std::runtime_error(std::string("Expected ") + std::to_string(_a) + \
                                     " ~= " + std::to_string(_b) + " (tol=" + std::to_string(EPS) + ")"); \
        }                                                                    \
    } while (0)
