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

#include "sillycon/metal/device.h"
#include "sillycon/metal/micro_compiler.h"
#include "test_framework.h"

#include <filesystem>

using namespace sillycon;

TEST_CASE(micro_compiler_compiles_all_quant_and_attention_specs) {
    auto dev = MetalDevice::create();
    REQUIRE(dev.ok());

    std::string archive = test::temp_path("sillycon_test_archive.metallib");
    std::error_code ec;
    std::filesystem::remove(archive, ec);

    MicroCompiler compiler(dev.value(), archive);

    for (QuantMode qm : {QuantMode::FP16, QuantMode::BF16, QuantMode::FP8_E4M3,
                         QuantMode::FP4_E2M1, QuantMode::MLX_AFFINE_Q4}) {
        KernelSpec qmv;
        qmv.kind = KernelKind::QuantGemv;
        qmv.quant_mode = qm;
        qmv.scale_format = (qm == QuantMode::FP4_E2M1) ? ScaleFormat::E8M0 : ScaleFormat::FP16;
        qmv.group_size = 32;
        auto p1 = compiler.get_or_compile(qmv);
        REQUIRE(p1.ok());
        REQUIRE(p1.value().pipeline_state != nullptr);

        KernelSpec gemm = qmv;
        gemm.kind = KernelKind::TiledGemm;
        auto p2 = compiler.get_or_compile(gemm);
        REQUIRE(p2.ok());
    }

    KernelSpec attn;
    attn.kind = KernelKind::VarlenFlashAttn;
    attn.head_dim = 64;
    attn.kv_dtype = DType::FP8_E4M3;
    REQUIRE(compiler.get_or_compile(attn).ok());

    KernelSpec decode = attn;
    decode.kind = KernelKind::PagedFlashDecode;
    REQUIRE(compiler.get_or_compile(decode).ok());

    KernelSpec fused;
    fused.kind = KernelKind::FusedElementwiseChain;
    fused.fusion_ops = {FusionOpKind::SiLU, FusionOpKind::Mul, FusionOpKind::AddResidual};
    auto pf = compiler.get_or_compile(fused);
    REQUIRE(pf.ok());

    auto hit = compiler.get_or_compile(fused);
    REQUIRE(hit.ok());
    REQUIRE(compiler.stats().memory_cache_hits >= 1);

    REQUIRE(compiler.flush_archive().ok());
    std::filesystem::remove(archive, ec);
}

int main() {
    return sillycon::test::run_all();
}
