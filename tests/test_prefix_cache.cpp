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

#include "sillycon/runtime/residual_tools.h"
#include "sillycon/server/prefix_cache.h"
#include "test_framework.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <thread>
#include <unistd.h>

using namespace sillycon;

namespace {

std::filesystem::path make_temp_dir(const std::string& tag) {
    auto p = std::filesystem::temp_directory_path() /
             ("sillycon_test_" + tag + "_" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    std::filesystem::create_directories(p, ec);
    return p;
}

Inkling2FullSnapshot make_snap(const std::vector<uint32_t>& tokens, size_t payload_bytes, uint8_t fill) {
    Inkling2FullSnapshot s;
    s.tokens = tokens;
    s.prefix_len = static_cast<uint32_t>(tokens.size());
    s.kv_cache_type = 1;
    s.n_slots = 48;
    s.data.assign(payload_bytes, fill);
    for (size_t i = 0; i < s.data.size(); i += 137) {
        s.data[i] = static_cast<uint8_t>((fill + i) & 0xff);
    }
    return s;
}

}  // namespace

TEST_CASE(disk_prefix_cache_roundtrip_and_corruption_detection) {
    auto dir = make_temp_dir("pc_rt");
    DiskPrefixCache cache(dir.string(), 64ull * 1024ull);

    PrefixCacheModelKey mk{};
    mk.model_file_size = 16610544608ull;
    mk.model_mtime_sec = 1700000000;
    mk.kv_cache_type = 1;
    mk.n_slots = 48;
    mk.n_head_kv = 8;
    mk.head_dim = 128;
    mk.conv_len = 4;
    mk.n_embd = 2304;

    std::vector<uint32_t> toks = {1, 42, 99, 1024, 2048, 7};
    auto snap = make_snap(toks, 8192, 0x5a);
    REQUIRE(cache.save(mk, snap));
    REQUIRE(cache.current_bytes() > 8192);

    auto loaded = cache.load(mk, toks);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->tokens == toks);
    REQUIRE(loaded->prefix_len == toks.size());
    REQUIRE(loaded->data == snap.data);

    // Different model key or token list must miss
    PrefixCacheModelKey mk2 = mk;
    mk2.model_mtime_sec += 1;
    REQUIRE(!cache.load(mk2, toks).has_value());
    std::vector<uint32_t> other_toks = {1, 42, 99, 1024, 2048, 8};
    REQUIRE(!cache.load(mk, other_toks).has_value());

    // Corrupt a byte inside the saved payload -> checksum must reject
    auto file_path = dir / (cache.make_key(mk, toks) + ".scache");
    {
        std::fstream fs(file_path, std::ios::binary | std::ios::in | std::ios::out);
        REQUIRE(fs.good());
        fs.seekp(-16, std::ios::end);
        char c = 0;
        fs.read(&c, 1);
        c ^= 0x7f;
        fs.seekp(-16, std::ios::end);
        fs.write(&c, 1);
    }
    REQUIRE(!cache.load(mk, toks).has_value());

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE(disk_prefix_cache_enforces_lru_budget_and_disabled_mode) {
    auto dir = make_temp_dir("pc_lru");
    // Budget fits 2 entries (~10KB each) but not 3 (~30KB > 24KB)
    DiskPrefixCache cache(dir.string(), 24ull * 1024ull);

    PrefixCacheModelKey mk{};
    mk.model_file_size = 123456;
    mk.kv_cache_type = 1;
    mk.n_slots = 48;

    std::vector<uint32_t> t1 = {10, 11, 12};
    std::vector<uint32_t> t2 = {20, 21, 22};
    std::vector<uint32_t> t3 = {30, 31, 32};

    REQUIRE(cache.save(mk, make_snap(t1, 10000, 0x11)));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    REQUIRE(cache.save(mk, make_snap(t2, 10000, 0x22)));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    // Touch t1 so t2 becomes the oldest LRU entry
    REQUIRE(cache.load(mk, t1).has_value());
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    REQUIRE(cache.save(mk, make_snap(t3, 10000, 0x33)));
    REQUIRE(cache.current_bytes() <= cache.max_bytes());
    REQUIRE(cache.load(mk, t1).has_value());
    REQUIRE(cache.load(mk, t3).has_value());
    REQUIRE(!cache.load(mk, t2).has_value());

    // Oversized single entry must be rejected without crashing
    std::vector<uint32_t> t_big = {99, 100};
    REQUIRE(!cache.save(mk, make_snap(t_big, 30000, 0x44)));

    // Disabled cache (max_bytes = 0) never writes
    DiskPrefixCache disabled(dir.string(), 0);
    REQUIRE(!disabled.enabled());
    REQUIRE(!disabled.save(mk, make_snap(t2, 1000, 0x55)));

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

TEST_CASE(residual_tool_router_cpu_evaluate_residual_fast_path) {
    ResidualToolConfig cfg;
    cfg.early_exit_threshold = 0.75f;
    cfg.fast_path_threshold = 0.50f;
    cfg.min_margin = 0.20f;
    cfg.normalize_residual = true;

    ResidualToolRouter router(nullptr, 4, cfg);

    ToolDefinition t0;
    t0.name = "get_status";
    t0.is_parameterless = true;
    t0.default_args_json = "{}";
    router.register_tool(t0);

    ToolDefinition t1;
    t1.name = "bash";
    t1.is_parameterless = false;
    t1.fast_prefix_tokens = {100, 101, 102};
    router.register_tool(t1);

    // 3 classes (none, get_status, bash) x dim 4
    std::vector<float> w = {
        6.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 6.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 6.0f, 0.0f,
    };
    std::vector<float> b = {0.0f, 0.0f, 0.0f};
    REQUIRE(router.set_probe_weights(w, b).ok());
    REQUIRE(router.is_ready());

    const float h_none[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    auto d_none = router.evaluate_residual(h_none, 4);
    REQUIRE(d_none.action == ToolRouteAction::NoTool);

    const float h_status[4] = {0.0f, 3.0f, 0.0f, 0.0f};
    auto d_status = router.evaluate_residual(h_status, 4);
    REQUIRE(d_status.action == ToolRouteAction::DirectEarlyExitDispatch);
    REQUIRE(d_status.tool_name == "get_status");
    REQUIRE(d_status.arguments_json == "{}");

    const float h_bash[4] = {0.0f, 0.0f, 2.0f, 0.0f};
    auto d_bash = router.evaluate_residual(h_bash, 4);
    REQUIRE(d_bash.action == ToolRouteAction::SkipBoilerplateFastPath);
    REQUIRE(d_bash.tool_name == "bash");
    REQUIRE(d_bash.skip_prefix_tokens.size() == 3);
}

TEST_CASE(tokenizer_preserves_gpt2_multispace_word_attachment) {
    std::vector<std::string> vocab = {
        "<unk>", "<s>", "</s>",
        "\xC4\xA0", "\xC4\xA0\xC4\xA0", "\xC4\xA0\xC4\xA0\xC4\xA0", "\xC4\xA0\xC4\xA0\xC4\xA0\xC4\xA0",
        "b", "o", "l", "bool", "\xC4\xA0" "bool",
    };
    std::vector<std::string> merges = {
        "\xC4\xA0 \xC4\xA0",
        "\xC4\xA0\xC4\xA0 \xC4\xA0",
        "\xC4\xA0\xC4\xA0 \xC4\xA0\xC4\xA0",
        "\xC4\xA0 bool",
    };
    auto tok = Tokenizer::from_vocab_and_merges(vocab, merges, {}, 1, 2, 0);
    auto ids = tok.encode("    bool", false);
    REQUIRE(ids.size() == 2);
    REQUIRE(tok.decode_token(ids[0]) == "   ");
    REQUIRE(tok.decode_token(ids[1]) == " bool");
}

int main() {
    return sillycon::test::run_all();
}
