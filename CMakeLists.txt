# Sillycon - Metal-native LLM inference engine for Apple Silicon.
# Copyright (C) 2026 Eric Xu
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

cmake_minimum_required(VERSION 3.22)
project(sillycon VERSION 0.2.0 LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

add_compile_options(
    -Wall
    -Wextra
    -Wpedantic
    -Wno-gnu-anonymous-struct
    -Wno-nested-anon-types
    -Wno-overlength-strings
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -mcpu=apple-m1 -DNDEBUG")
set(CMAKE_OBJCXX_FLAGS_RELEASE "-O3 -mcpu=apple-m1 -DNDEBUG")

find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)

set(KERNEL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/kernels/quant_tables.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/kernels/quant.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/kernels/gemv.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/kernels/gemm.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/kernels/attention.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/kernels/ops.metal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/metal/kernels/qwen4.metal
)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${KERNEL_SOURCES})
set(KERNEL_BUNDLE "")
foreach(kernel_file ${KERNEL_SOURCES})
    file(READ ${kernel_file} kernel_text)
    string(APPEND KERNEL_BUNDLE "${kernel_text}\n")
endforeach()
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/generated/kernel_source.h
    "#pragma once\nstatic const char* const kKernelSource = R\"MSL(${KERNEL_BUNDLE})MSL\";\n")

set(SILLYCON_SOURCES
    src/memory/pool_allocator.cpp
    src/metal/kernel_library.mm
    src/model/gguf_file.mm
    src/model/inkling2_config.cpp
    src/model/inkling2_weights.mm
    src/model/inkling2_runtime.mm
    src/model/inkling2_graph.mm
    src/json.cpp
    src/memory/first_slot_allocator.mm
    src/memory/jit_gc.mm
    src/metal/device.mm
    src/metal/micro_compiler.mm
    src/metal/msl_gemm_codegen.mm
    src/metal/msl_fused_codegen.mm
    src/metal/msl_ops_codegen.mm
    src/metal/kernels.mm
    src/model/safetensors.mm
    src/model/mlx_loader.mm
    src/model/gguf_loader.mm
    src/model/gguf_writer.mm
    src/model/tokenizer.cpp
    src/model/transformer.mm
    src/model/weight_map.mm
    src/model/decoder.mm
    src/model/decoder_config.cpp
    src/model/qwen4exp_config.cpp
    src/model/qwen4exp.mm
    src/runtime/kv_cache.mm
    src/runtime/scheduler.mm
    src/runtime/speculative.mm
    src/runtime/residual_tools.mm
    src/runtime/engine.mm
    src/server/direct_gguf_backend.mm
    src/server/http_server.cpp
    src/server/openai_protocol.cpp
    src/server/opencode_config.cpp
    src/server/prefix_cache.cpp
    src/server/skill_lut.cpp
    src/server/skill_mcp_server.cpp
)

add_library(sillycon_core STATIC ${SILLYCON_SOURCES})
target_compile_definitions(sillycon_core PUBLIC SILLYCON_VERSION="${PROJECT_VERSION}-beta.1")
target_include_directories(sillycon_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(sillycon_core PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(sillycon_core PUBLIC
    ${METAL_FRAMEWORK}
    ${FOUNDATION_FRAMEWORK}
)

add_executable(sillycon src/cli/main.cpp src/cli/run_cmd.cpp)
target_link_libraries(sillycon PRIVATE sillycon_core)
install(TARGETS sillycon RUNTIME DESTINATION bin)

enable_testing()

function(add_sillycon_test target_name source_file)
    add_executable(${target_name} ${source_file})
    target_link_libraries(${target_name} PRIVATE sillycon_core)
    target_include_directories(${target_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    add_test(NAME ${target_name} COMMAND ${target_name})
endfunction()

add_sillycon_test(test_json tests/test_json.cpp)
add_sillycon_test(test_first_slot_and_gc tests/test_first_slot_and_gc.mm)
add_sillycon_test(test_micro_compiler tests/test_micro_compiler.mm)
add_sillycon_test(test_quant_and_kernels tests/test_quant_and_kernels.mm)
add_sillycon_test(test_mlx_loader tests/test_mlx_loader.mm)
add_sillycon_test(test_kv_and_varlen tests/test_kv_and_varlen.mm)
add_sillycon_test(test_speculative tests/test_speculative.mm)
add_sillycon_test(test_residual_tools tests/test_residual_tools.mm)
add_sillycon_test(test_engine_e2e tests/test_engine_e2e.mm)
add_sillycon_test(test_http_server tests/test_http_server.cpp)
add_sillycon_test(test_opencode_compat tests/test_opencode_compat.cpp)
add_sillycon_test(test_skill_lut tests/test_skill_lut.cpp)
add_sillycon_test(test_skill_mcp tests/test_skill_mcp.cpp)
add_sillycon_test(test_gguf_and_fused_kernels tests/test_gguf_and_fused_kernels.mm)
add_sillycon_test(test_ring_buffer tests/test_ring_buffer.cpp)
add_sillycon_test(test_runtime_kernels tests/test_runtime_kernels.mm)
add_sillycon_test(test_qwen4exp_kernels tests/test_qwen4exp_kernels.mm)
add_sillycon_test(test_prefix_cache tests/test_prefix_cache.cpp)
