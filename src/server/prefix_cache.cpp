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

#include "sillycon/server/prefix_cache.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unistd.h>
#include <vector>

namespace sillycon {

namespace {

constexpr uint32_t kCacheMagic = 0x43504353u;  // "SCPC"
constexpr uint32_t kCacheVersion = 1u;
constexpr uint64_t kMaxValidPayload = 2ull * 1024ull * 1024ull * 1024ull;

struct FileHeader {
    uint32_t magic = kCacheMagic;
    uint32_t version = kCacheVersion;
    uint32_t prefix_len = 0;
    uint32_t kv_cache_type = 0;
    uint32_t n_slots = 0;
    uint32_t reserved = 0;
    uint64_t data_bytes = 0;
    uint64_t checksum = 0;
};

uint64_t mix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

uint64_t fnv1a_bytes(const void* ptr, size_t len, uint64_t seed = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const uint8_t*>(ptr);
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t compute_payload_checksum(const std::vector<uint32_t>& tokens, const std::vector<uint8_t>& data) noexcept {
    uint64_t h = fnv1a_bytes(tokens.data(), tokens.size() * sizeof(uint32_t));
    // Hash sampled strides + endpoints + full size for fast integrity check (~0.5ms on 150MB)
    const size_t n = data.size();
    h = mix64(h ^ n);
    if (n <= 4096) {
        return fnv1a_bytes(data.data(), n, h);
    }
    h = fnv1a_bytes(data.data(), 1024, h);
    h = fnv1a_bytes(data.data() + n - 1024, 1024, h);
    const size_t step = std::max<size_t>(4096, n / 256);
    for (size_t off = 1024; off + 64 < n - 1024; off += step) {
        h = fnv1a_bytes(data.data() + off, 64, h);
    }
    return h;
}

std::string to_hex128(uint64_t hi, uint64_t lo) {
    static constexpr char kHex[16] = {'0', '1', '2', '3', '4', '5', '6', '7',
                                      '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'};
    char buf[32];
    for (int i = 15; i >= 0; --i) {
        buf[i] = kHex[hi & 0xFu];
        hi >>= 4;
        buf[16 + i] = kHex[lo & 0xFu];
        lo >>= 4;
    }
    return std::string(buf, 32);
}

}  // namespace

DiskPrefixCache::DiskPrefixCache(std::string dir, uint64_t max_bytes)
    : dir_(std::move(dir)), max_bytes_(max_bytes) {}

DiskPrefixCache DiskPrefixCache::create_default() {
    uint64_t max_bytes = kDefaultMaxBytes;
    if (const char* env_mb = std::getenv("SILLYCON_PREFIX_CACHE_MB"); env_mb && *env_mb != '\0') {
        char* end = nullptr;
        unsigned long long mb = std::strtoull(env_mb, &end, 10);
        if (end && *end == '\0') {
            max_bytes = mb * 1024ull * 1024ull;
        }
    }

    std::string dir;
    if (const char* env_dir = std::getenv("SILLYCON_PREFIX_CACHE_DIR"); env_dir && *env_dir != '\0') {
        dir = env_dir;
    } else if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg != '\0') {
        dir = (std::filesystem::path(xdg) / "sillycon" / "prefix_cache").string();
    } else if (const char* home = std::getenv("HOME"); home && *home != '\0') {
        dir = (std::filesystem::path(home) / ".cache" / "sillycon" / "prefix_cache").string();
    }
    return DiskPrefixCache(std::move(dir), max_bytes);
}

std::string DiskPrefixCache::make_key(const PrefixCacheModelKey& model,
                                      const std::vector<uint32_t>& tokens) const {
    uint64_t h1 = fnv1a_bytes(&model, sizeof(model), 14695981039346656037ULL);
    h1 = fnv1a_bytes(tokens.data(), tokens.size() * sizeof(uint32_t), h1);

    uint64_t h2 = mix64(model.model_file_size ^ static_cast<uint64_t>(model.model_mtime_sec));
    h2 = mix64(h2 ^ (uint64_t(model.kv_cache_type) << 32 | model.n_slots));
    h2 = mix64(h2 ^ (uint64_t(model.n_head_kv) << 32 | model.head_dim));
    h2 = mix64(h2 ^ (uint64_t(model.conv_len) << 32 | model.n_embd));
    h2 = mix64(h2 ^ tokens.size());
    for (uint32_t t : tokens) {
        h2 = mix64(h2 ^ t);
    }
    return to_hex128(h1, h2);
}

std::optional<Inkling2FullSnapshot> DiskPrefixCache::load(const PrefixCacheModelKey& model,
                                                          const std::vector<uint32_t>& expected_tokens) const {
    if (!enabled() || expected_tokens.empty()) return std::nullopt;
    namespace fs = std::filesystem;
    fs::path path = fs::path(dir_) / (make_key(model, expected_tokens) + ".scache");

    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || ec) return std::nullopt;

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return std::nullopt;

    FileHeader hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return std::nullopt;
    if (hdr.magic != kCacheMagic || hdr.version != kCacheVersion) return std::nullopt;
    if (hdr.prefix_len != expected_tokens.size() || hdr.kv_cache_type != model.kv_cache_type ||
        hdr.n_slots != model.n_slots) {
        return std::nullopt;
    }
    if (hdr.data_bytes == 0 || hdr.data_bytes > kMaxValidPayload || hdr.data_bytes > max_bytes_) {
        return std::nullopt;
    }

    Inkling2FullSnapshot snap;
    snap.prefix_len = hdr.prefix_len;
    snap.kv_cache_type = hdr.kv_cache_type;
    snap.n_slots = hdr.n_slots;
    snap.tokens.resize(hdr.prefix_len);
    if (!ifs.read(reinterpret_cast<char*>(snap.tokens.data()),
                  static_cast<std::streamsize>(snap.tokens.size() * sizeof(uint32_t)))) {
        return std::nullopt;
    }
    if (snap.tokens != expected_tokens) return std::nullopt;

    snap.data.resize(static_cast<size_t>(hdr.data_bytes));
    if (!ifs.read(reinterpret_cast<char*>(snap.data.data()), static_cast<std::streamsize>(hdr.data_bytes))) {
        return std::nullopt;
    }
    if (compute_payload_checksum(snap.tokens, snap.data) != hdr.checksum) {
        return std::nullopt;
    }

    fs::last_write_time(path, fs::file_time_type::clock::now(), ec);
    return snap;
}

bool DiskPrefixCache::save(const PrefixCacheModelKey& model, const Inkling2FullSnapshot& snap) const {
    if (!enabled() || snap.tokens.empty() || snap.data.empty()) return false;
    const uint64_t file_size = sizeof(FileHeader) + snap.tokens.size() * sizeof(uint32_t) + snap.data.size();
    if (file_size > max_bytes_) return false;

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(dir_, ec);
    if (ec) return false;

    const std::string key = make_key(model, snap.tokens);
    const fs::path final_path = fs::path(dir_) / (key + ".scache");
    const fs::path tmp_path = fs::path(dir_) / (key + ".tmp." + std::to_string(::getpid()));

    FileHeader hdr{};
    hdr.prefix_len = snap.prefix_len;
    hdr.kv_cache_type = snap.kv_cache_type;
    hdr.n_slots = snap.n_slots;
    hdr.data_bytes = snap.data.size();
    hdr.checksum = compute_payload_checksum(snap.tokens, snap.data);

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(snap.tokens.data()),
                  static_cast<std::streamsize>(snap.tokens.size() * sizeof(uint32_t)));
        ofs.write(reinterpret_cast<const char*>(snap.data.data()),
                  static_cast<std::streamsize>(snap.data.size()));
        if (!ofs.good()) {
            ofs.close();
            fs::remove(tmp_path, ec);
            return false;
        }
    }

    fs::rename(tmp_path, final_path, ec);
    if (ec) {
        std::error_code rm_ec;
        fs::remove(tmp_path, rm_ec);
        return false;
    }

    enforce_budget();
    return true;
}

void DiskPrefixCache::enforce_budget() const {
    if (!enabled()) return;
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(dir_, ec) || ec) return;

    struct Entry {
        fs::path path;
        uint64_t size = 0;
        fs::file_time_type mtime{};
    };
    std::vector<Entry> entries;
    uint64_t total = 0;

    for (const auto& de : fs::directory_iterator(dir_, ec)) {
        if (ec) break;
        if (!de.is_regular_file(ec) || ec) continue;
        const auto ext = de.path().extension();
        if (ext != ".scache") continue;
        uint64_t sz = de.file_size(ec);
        if (ec) continue;
        auto mt = de.last_write_time(ec);
        if (ec) continue;
        entries.push_back({de.path(), sz, mt});
        total += sz;
    }

    if (total <= max_bytes_) return;
    // O(F + k log F) min-heap eviction instead of O(F log F) full sort.
    auto newer_first = [](const Entry& a, const Entry& b) { return a.mtime > b.mtime; };
    std::make_heap(entries.begin(), entries.end(), newer_first);
    while (!entries.empty() && total > max_bytes_) {
        std::pop_heap(entries.begin(), entries.end(), newer_first);
        const Entry& e = entries.back();
        std::error_code rm_ec;
        if (fs::remove(e.path, rm_ec) && !rm_ec) {
            total = total > e.size ? (total - e.size) : 0;
        }
        entries.pop_back();
    }
}

uint64_t DiskPrefixCache::current_bytes() const {
    if (dir_.empty()) return 0;
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(dir_, ec) || ec) return 0;
    uint64_t total = 0;
    for (const auto& de : fs::directory_iterator(dir_, ec)) {
        if (ec) break;
        if (!de.is_regular_file(ec) || ec) continue;
        if (de.path().extension() != ".scache") continue;
        uint64_t sz = de.file_size(ec);
        if (!ec) total += sz;
    }
    return total;
}

}  // namespace sillycon
