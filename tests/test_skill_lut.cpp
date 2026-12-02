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

#include "sillycon/server/skill_lut.h"
#include "test_framework.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace sillycon;

namespace {

struct ScopedTempDir {
    std::filesystem::path path;

    explicit ScopedTempDir(const std::string& name) : path(sillycon::test::temp_path(name)) {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void write_text_file(const std::filesystem::path& path, const std::string& content) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.is_open());
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    REQUIRE(out.good());
}

}  // namespace

TEST_CASE(empty_lut_and_basic_lookup_and_dedup) {
    SkillLut empty = SkillLut::build({});
    REQUIRE(empty.empty());
    REQUIRE(empty.size() == 0);
    REQUIRE(empty.arena_bytes() == 0);
    REQUIRE(empty.table_slots() == 0);
    REQUIRE(!empty.lookup("anything").has_value());
    REQUIRE(empty.find("query").empty());

    std::vector<SkillInput> inputs = {
        {"alpha", "first alpha description", "/dir1/alpha/SKILL.md"},
        {"beta", "beta tool", "/dir1/beta/SKILL.md"},
        {"alpha", "overridden alpha description", "/dir2/alpha/SKILL.md"},
    };
    SkillLut lut = SkillLut::build(inputs);
    REQUIRE(!lut.empty());
    REQUIRE(lut.size() == 2);
    REQUIRE(lut.table_slots() == 16);

    auto alpha = lut.lookup("alpha");
    REQUIRE(alpha.has_value());
    REQUIRE(alpha->name == "alpha");
    REQUIRE(alpha->description == "overridden alpha description");
    REQUIRE(alpha->path == "/dir2/alpha/SKILL.md");

    auto beta = lut.lookup("beta");
    REQUIRE(beta.has_value());
    REQUIRE(beta->description == "beta tool");
    REQUIRE(beta->path == "/dir1/beta/SKILL.md");

    REQUIRE(!lut.lookup("gamma").has_value());
    REQUIRE(!lut.lookup("").has_value());

    const size_t expected_arena =
        std::string("beta").size() + std::string("beta tool").size() + std::string("/dir1/beta/SKILL.md").size() +
        std::string("alpha").size() + std::string("overridden alpha description").size() +
        std::string("/dir2/alpha/SKILL.md").size();
    REQUIRE(lut.arena_bytes() == expected_arena);
}

TEST_CASE(large_table_200_skills_lookup_and_load_factor) {
    std::vector<SkillInput> inputs;
    inputs.reserve(250);
    for (int i = 0; i < 250; ++i) {
        inputs.push_back(SkillInput{
            "skill-" + std::to_string(i),
            "Description for skill number " + std::to_string(i),
            "/skills/skill-" + std::to_string(i) + "/SKILL.md",
        });
    }

    SkillLut lut = SkillLut::build(inputs);
    REQUIRE(lut.size() == 250);
    REQUIRE(lut.table_slots() == 512);
    REQUIRE((lut.table_slots() & (lut.table_slots() - 1)) == 0);
    REQUIRE(lut.size() * 2 <= lut.table_slots());

    for (int i = 0; i < 250; ++i) {
        std::string name = "skill-" + std::to_string(i);
        auto view = lut.lookup(name);
        REQUIRE(view.has_value());
        REQUIRE(view->name == name);
        REQUIRE(view->description == "Description for skill number " + std::to_string(i));
        REQUIRE(view->path == "/skills/" + name + "/SKILL.md");
    }

    REQUIRE(!lut.lookup("skill-250").has_value());
    REQUIRE(!lut.lookup("skill-999").has_value());
}

TEST_CASE(find_ranking_clamping_and_tie_breaking) {
    std::vector<SkillInput> inputs = {
        {"deploy", "Deploy applications to cloud", "/s/deploy/SKILL.md"},
        {"deploy-aws", "AWS deployment helper", "/s/deploy-aws/SKILL.md"},
        {"cloud-helper", "Helps you deploy services quickly", "/s/cloud-helper/SKILL.md"},
        {"zeta-tool", "Handles container builds", "/s/zeta/SKILL.md"},
        {"alpha-tool", "Handles container builds", "/s/alpha/SKILL.md"},
    };
    SkillLut lut = SkillLut::build(inputs);

    auto ranked = lut.find("deploy", 5);
    REQUIRE(ranked.size() == 3);
    REQUIRE(ranked[0].name == "deploy");
    REQUIRE(ranked[1].name == "deploy-aws");
    REQUIRE(ranked[2].name == "cloud-helper");

    auto case_insensitive = lut.find("DEPLOY", 5);
    REQUIRE(case_insensitive.size() == 3);
    REQUIRE(case_insensitive[0].name == "deploy");

    auto tied = lut.find("container builds", 5);
    REQUIRE(tied.size() == 2);
    REQUIRE(tied[0].name == "alpha-tool");
    REQUIRE(tied[1].name == "zeta-tool");

    auto empty_query = lut.find("", 2);
    REQUIRE(empty_query.size() == 2);
    REQUIRE(empty_query[0].name == "deploy");
    REQUIRE(empty_query[1].name == "deploy-aws");

    auto zero_limit = lut.find("", 0);
    REQUIRE(zero_limit.size() == 1);

    std::vector<SkillInput> many;
    for (int i = 0; i < 30; ++i) {
        many.push_back(SkillInput{"item-" + std::to_string(i), "common keyword", "/p"});
    }
    SkillLut big_lut = SkillLut::build(many);
    auto clamped = big_lut.find("common", 100);
    REQUIRE(clamped.size() == 20);
    auto clamped_empty = big_lut.find("", 50);
    REQUIRE(clamped_empty.size() == 20);
}

TEST_CASE(build_from_dirs_frontmatter_and_load_body) {
    ScopedTempDir dir1("sillycon_test_skills_dir1");
    ScopedTempDir dir2("sillycon_test_skills_dir2");

    const std::string single_line_content =
        "---\n"
        "name: simple-skill\n"
        "description: Simple one line description\n"
        "---\n"
        "# Simple Skill Body\n"
        "Instructions here.\n";
    write_text_file(dir1.path / "simple-folder" / "SKILL.md", single_line_content);

    const std::string quoted_content =
        "---\n"
        "name: \"quoted-skill\"\n"
        "description: 'It''s a single-quoted description'\n"
        "---\n"
        "Quoted body.\n";
    write_text_file(dir1.path / "quoted-folder" / "SKILL.md", quoted_content);

    const std::string folded_content =
        "---\n"
        "name: folded-skill\n"
        "description: >\n"
        "  First folded line\n"
        "  second folded line.\n"
        "---\n"
        "Folded body.\n";
    write_text_file(dir1.path / "folded-folder" / "SKILL.md", folded_content);

    const std::string literal_content =
        "---\n"
        "name: literal-skill\n"
        "description: |-\n"
        "  Line A\n"
        "  Line B\n"
        "---\n"
        "Literal body.\n";
    write_text_file(dir1.path / "literal-folder" / "SKILL.md", literal_content);

    std::string large_body(32 * 1024, 'X');
    const std::string fallback_content =
        "---\n"
        "description: Uses parent folder name\n"
        "---\n" + large_body;
    write_text_file(dir1.path / "folder-fallback" / "SKILL.md", fallback_content);

    const std::string override_content =
        "---\n"
        "name: simple-skill\n"
        "description: Overridden from dir2\n"
        "---\n"
        "Updated body from dir2.\n";
    write_text_file(dir2.path / "SKILL.md", override_content);

    SkillLut lut = SkillLut::build_from_dirs({
        dir1.path.string(),
        (dir1.path / "does-not-exist").string(),
        dir2.path.string(),
    });

    REQUIRE(lut.size() == 5);

    auto simple = lut.lookup("simple-skill");
    REQUIRE(simple.has_value());
    REQUIRE(simple->description == "Overridden from dir2");

    auto quoted = lut.lookup("quoted-skill");
    REQUIRE(quoted.has_value());
    REQUIRE(quoted->description == "It's a single-quoted description");

    auto folded = lut.lookup("folded-skill");
    REQUIRE(folded.has_value());
    REQUIRE(folded->description == "First folded line second folded line.");

    auto literal = lut.lookup("literal-skill");
    REQUIRE(literal.has_value());
    REQUIRE(literal->description == "Line A\nLine B");

    auto fallback = lut.lookup("folder-fallback");
    REQUIRE(fallback.has_value());
    REQUIRE(fallback->description == "Uses parent folder name");

    auto body_ok = lut.load_body("simple-skill");
    REQUIRE(body_ok.ok());
    REQUIRE(body_ok.value() == override_content);

    auto large_ok = lut.load_body("folder-fallback", 64 * 1024);
    REQUIRE(large_ok.ok());
    REQUIRE(large_ok.value().size() == fallback_content.size());

    auto too_large = lut.load_body("folder-fallback", 1024);
    REQUIRE(!too_large.ok());

    auto missing = lut.load_body("no-such-skill");
    REQUIRE(!missing.ok());

    auto dirs = SkillLut::default_skill_dirs();
    REQUIRE(dirs.size() >= 2);
    REQUIRE(dirs[dirs.size() - 2] == "./.agents/skills");
    REQUIRE(dirs[dirs.size() - 1] == "./.claude/skills");
}

TEST_CASE(serialize_deserialize_roundtrip_and_validation) {
    SkillLut empty_lut = SkillLut::build({});
    auto empty_blob = empty_lut.serialize();
    auto empty_restored = SkillLut::deserialize(empty_blob);
    REQUIRE(empty_restored.ok());
    REQUIRE(empty_restored.value().empty());

    std::vector<SkillInput> inputs = {
        {"s1", "First skill", "/path/one/SKILL.md"},
        {"s2", "Second skill", "/path/two/SKILL.md"},
        {"s3", "Third skill with longer description", "/path/three/SKILL.md"},
    };
    SkillLut orig = SkillLut::build(inputs);
    std::vector<uint8_t> blob = orig.serialize();

    auto restored_res = SkillLut::deserialize(blob);
    REQUIRE(restored_res.ok());
    const SkillLut& restored = restored_res.value();
    REQUIRE(restored.size() == orig.size());
    REQUIRE(restored.table_slots() == orig.table_slots());
    REQUIRE(restored.arena_bytes() == orig.arena_bytes());

    for (const auto& input : inputs) {
        auto view = restored.lookup(input.name);
        REQUIRE(view.has_value());
        REQUIRE(view->name == input.name);
        REQUIRE(view->description == input.description);
        REQUIRE(view->path == input.path);
    }

    // Truncated header
    std::vector<uint8_t> tiny = {'S', 'L', 'U'};
    REQUIRE(!SkillLut::deserialize(tiny).ok());

    // Wrong magic
    auto bad_magic = blob;
    bad_magic[0] = 'X';
    REQUIRE(!SkillLut::deserialize(bad_magic).ok());

    // Wrong version
    auto bad_version = blob;
    uint32_t v2 = 2;
    std::memcpy(bad_version.data() + 4, &v2, sizeof(v2));
    REQUIRE(!SkillLut::deserialize(bad_version).ok());

    // Truncated body
    auto truncated = blob;
    truncated.pop_back();
    REQUIRE(!SkillLut::deserialize(truncated).ok());

    // Trailing extra bytes
    auto trailing = blob;
    trailing.push_back(0);
    REQUIRE(!SkillLut::deserialize(trailing).ok());

    // Non-power-of-two num_slots
    auto bad_slots = blob;
    uint32_t non_pow2 = 12;
    std::memcpy(bad_slots.data() + 12, &non_pow2, sizeof(non_pow2));
    REQUIRE(!SkillLut::deserialize(bad_slots).ok());

    // Out-of-bounds record offset in arena
    auto bad_rec = blob;
    uint32_t huge_off = 999999;
    std::memcpy(bad_rec.data() + 20, &huge_off, sizeof(huge_off));
    REQUIRE(!SkillLut::deserialize(bad_rec).ok());

    // Out-of-bounds slot record_idx
    auto bad_slot_idx = blob;
    const size_t table_offset = 20 + orig.size() * 32;
    for (size_t s = 0; s < orig.table_slots(); ++s) {
        uint64_t h = 0;
        std::memcpy(&h, bad_slot_idx.data() + table_offset + s * 16, sizeof(h));
        if (h != 0) {
            uint32_t oob_idx = 999;
            std::memcpy(bad_slot_idx.data() + table_offset + s * 16 + 8, &oob_idx, sizeof(oob_idx));
            break;
        }
    }
    REQUIRE(!SkillLut::deserialize(bad_slot_idx).ok());
}

TEST_CASE(dynamic_amortized_upsert_erase_and_compaction) {
    SkillLut lut;
    REQUIRE(lut.empty());

    for (int i = 0; i < 300; ++i) {
        SkillInput in{
            "dyn-skill-" + std::to_string(i),
            "Dynamic skill descriptor number " + std::to_string(i),
            "/tmp/dyn-" + std::to_string(i) + "/SKILL.md",
        };
        REQUIRE(lut.upsert(in));
    }
    REQUIRE(lut.size() == 300);
    REQUIRE(lut.table_slots() >= 600);

    REQUIRE(!lut.upsert(SkillInput{"dyn-skill-42", "Updated descriptor", "/tmp/updated/SKILL.md"}));
    REQUIRE(lut.size() == 300);
    auto updated = lut.lookup("dyn-skill-42");
    REQUIRE(updated.has_value());
    REQUIRE(updated->description == "Updated descriptor");

    for (int i = 0; i < 280; ++i) {
        REQUIRE(lut.erase("dyn-skill-" + std::to_string(i)));
    }
    REQUIRE(!lut.erase("dyn-skill-0"));
    REQUIRE(!lut.erase("does-not-exist"));
    REQUIRE(lut.size() == 20);
    REQUIRE(lut.table_slots() < 600);

    for (int i = 0; i < 280; ++i) {
        REQUIRE(!lut.lookup("dyn-skill-" + std::to_string(i)).has_value());
    }
    for (int i = 280; i < 300; ++i) {
        auto v = lut.lookup("dyn-skill-" + std::to_string(i));
        REQUIRE(v.has_value());
        REQUIRE(v->name == "dyn-skill-" + std::to_string(i));
    }

    auto blob = lut.serialize();
    auto restored = SkillLut::deserialize(blob);
    REQUIRE(restored.ok());
    REQUIRE(restored.value().size() == 20);
    REQUIRE(restored.value().lookup("dyn-skill-295").has_value());
}

int main() {
    return sillycon::test::run_all();
}
