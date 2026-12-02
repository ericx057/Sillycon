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

#include "sillycon/model/mlx_loader.h"
#include "sillycon/json.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>

namespace sillycon {

namespace {

Result<BufferView> load_fp16_vector(const SafeTensorsArchive& archive,
                                    const std::shared_ptr<MetalDevice>& device,
                                    std::deque<MetalBuffer>& converted,
                                    const std::string& name) {
    const TensorMeta* meta = archive.find_meta(name);
    if (!meta) return err("Missing norm tensor: " + name);
    if (meta->dtype == DType::FP16) {
        return archive.tensor_view(name);
    }
    const uint8_t* raw = archive.tensor_bytes(name);
    size_t count = 1;
    for (uint64_t d : meta->shape) count *= static_cast<size_t>(d);
    auto buf = device->alloc_shared(count * sizeof(uint16_t), true);
    if (!buf) return buf.error();
    auto* dst = buf.value().as<uint16_t>();
    if (meta->dtype == DType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < count; ++i) dst[i] = float_to_fp16(bf16_to_float(src[i]));
    } else if (meta->dtype == DType::FP32) {
        const auto* src = reinterpret_cast<const float*>(raw);
        for (size_t i = 0; i < count; ++i) dst[i] = float_to_fp16(src[i]);
    } else {
        return err("Unsupported norm tensor dtype for: " + name);
    }
    converted.push_back(std::move(buf.value()));
    return BufferView{&converted.back(), 0};
}

Result<QuantLinearWeight> load_linear(const SafeTensorsArchive& archive,
                                      const ModelConfig& cfg,
                                      const std::string& prefix,
                                      uint32_t expected_out,
                                      uint32_t expected_in) {
    std::string w_name = prefix + ".weight";
    const TensorMeta* wm = archive.find_meta(w_name);
    if (!wm) return err("Missing weight tensor: " + w_name);
    auto wv = archive.tensor_view(w_name);
    if (!wv) return wv.error();

    QuantLinearWeight out;
    out.weight = wv.value();
    out.out_features = expected_out;
    out.in_features = expected_in;
    out.spec.group_size = cfg.quant.group_size > 0 ? cfg.quant.group_size : 32;

    std::string sc_name = prefix + ".scales";
    if (!archive.has_tensor(sc_name) && archive.has_tensor(prefix + ".weight_scale_inv")) {
        sc_name = prefix + ".weight_scale_inv";
    }
    const TensorMeta* sm = archive.find_meta(sc_name);
    const TensorMeta* bm = archive.find_meta(prefix + ".biases");

    if (wm->dtype == DType::UINT32) {
        if (!sm) return err("Packed 4-bit weight missing scales: " + w_name);
        auto sv = archive.tensor_view(sc_name);
        if (!sv) return sv.error();
        out.scales = sv.value();
        out.spec.bits = 4;
        if (sm->dtype == DType::UINT8) out.spec.scale_format = ScaleFormat::E8M0;
        else if (sm->dtype == DType::BF16) out.spec.scale_format = ScaleFormat::BF16;
        else if (sm->dtype == DType::FP32) out.spec.scale_format = ScaleFormat::FP32;
        else out.spec.scale_format = ScaleFormat::FP16;

        if (bm) {
            auto bv = archive.tensor_view(prefix + ".biases");
            if (!bv) return bv.error();
            out.biases = bv.value();
            out.spec.mode = QuantMode::MLX_AFFINE_Q4;
            out.spec.has_biases = true;
        } else {
            out.spec.mode = QuantMode::FP4_E2M1;
            out.spec.has_biases = false;
        }
        if (sm->shape.size() == 2 && sm->shape[1] > 0) {
            out.spec.group_size = expected_in / static_cast<uint32_t>(sm->shape[1]);
        }
    } else if (wm->dtype == DType::FP8_E4M3 || (wm->dtype == DType::UINT8 && sm != nullptr)) {
        out.spec.mode = QuantMode::FP8_E4M3;
        out.spec.bits = 8;
        if (sm) {
            auto sv = archive.tensor_view(sc_name);
            if (!sv) return sv.error();
            out.scales = sv.value();
            if (sm->dtype == DType::BF16) out.spec.scale_format = ScaleFormat::BF16;
            else if (sm->dtype == DType::FP32) out.spec.scale_format = ScaleFormat::FP32;
            else if (sm->dtype == DType::UINT8) out.spec.scale_format = ScaleFormat::E8M0;
            else out.spec.scale_format = ScaleFormat::FP16;
            if (sm->shape.size() == 2 && sm->shape[1] > 0) {
                out.spec.group_size = expected_in / static_cast<uint32_t>(sm->shape[1]);
            }
        }
    } else if (wm->dtype == DType::BF16) {
        out.spec.mode = QuantMode::BF16;
        out.spec.bits = 16;
    } else if (wm->dtype == DType::FP16) {
        out.spec.mode = QuantMode::FP16;
        out.spec.bits = 16;
    } else {
        return err("Unsupported linear weight dtype for " + w_name + ": " + dtype_name(wm->dtype));
    }

    return out;
}

void append_quantized_tensor(std::vector<std::pair<TensorMeta, std::vector<uint8_t>>>& entries,
                             const std::string& prefix,
                             const std::vector<float>& weights,
                             uint32_t rows,
                             uint32_t cols,
                             const QuantSpec& qspec) {
    uint32_t G = qspec.group_size > 0 ? qspec.group_size : 32;
    uint32_t groups_per_row = cols / G;

    if (qspec.mode == QuantMode::FP16 || qspec.mode == QuantMode::None) {
        std::vector<uint8_t> buf(rows * cols * 2);
        auto* dst = reinterpret_cast<uint16_t*>(buf.data());
        for (size_t i = 0; i < weights.size(); ++i) dst[i] = float_to_fp16(weights[i]);
        entries.push_back({TensorMeta{prefix + ".weight", DType::FP16, {rows, cols}, 0, buf.size(), 0}, std::move(buf)});
        return;
    }

    if (qspec.mode == QuantMode::BF16) {
        std::vector<uint8_t> buf(rows * cols * 2);
        auto* dst = reinterpret_cast<uint16_t*>(buf.data());
        for (size_t i = 0; i < weights.size(); ++i) dst[i] = float_to_bf16(weights[i]);
        entries.push_back({TensorMeta{prefix + ".weight", DType::BF16, {rows, cols}, 0, buf.size(), 0}, std::move(buf)});
        return;
    }

    if (qspec.mode == QuantMode::FP8_E4M3) {
        std::vector<uint8_t> wbuf(rows * cols);
        std::vector<uint8_t> sbuf(rows * groups_per_row * 2);
        auto* sdst = reinterpret_cast<uint16_t*>(sbuf.data());
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t g = 0; g < groups_per_row; ++g) {
                float mx = 1e-6f;
                for (uint32_t j = 0; j < G; ++j) mx = std::max(mx, std::fabs(weights[r * cols + g * G + j]));
                uint16_t sh = float_to_fp16(mx / 240.0f);
                float sf = fp16_to_float(sh);
                sdst[r * groups_per_row + g] = sh;
                for (uint32_t j = 0; j < G; ++j) {
                    wbuf[r * cols + g * G + j] = float_to_fp8_e4m3(weights[r * cols + g * G + j] / sf);
                }
            }
        }
        entries.push_back({TensorMeta{prefix + ".weight", DType::FP8_E4M3, {rows, cols}, 0, wbuf.size(), 0}, std::move(wbuf)});
        entries.push_back({TensorMeta{prefix + ".scales", DType::FP16, {rows, groups_per_row}, 0, sbuf.size(), 0}, std::move(sbuf)});
        return;
    }

    uint32_t packed_cols = cols / 8;
    std::vector<uint8_t> wbuf(rows * packed_cols * 4);
    auto* wdst = reinterpret_cast<uint32_t*>(wbuf.data());

    if (qspec.mode == QuantMode::FP4_E2M1) {
        std::vector<uint8_t> sbuf(rows * groups_per_row);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t g = 0; g < groups_per_row; ++g) {
                float mx = 1e-6f;
                for (uint32_t j = 0; j < G; ++j) mx = std::max(mx, std::fabs(weights[r * cols + g * G + j]));
                uint8_t e8 = float_to_e8m0(mx);
                float sf = e8m0_to_float(e8);
                sbuf[r * groups_per_row + g] = e8;
                for (uint32_t pk = 0; pk < G / 8; ++pk) {
                    uint32_t word = 0;
                    for (uint32_t sub = 0; sub < 8; ++sub) {
                        uint8_t nib = float_to_fp4_e2m1(weights[r * cols + g * G + pk * 8 + sub] / sf);
                        word |= (static_cast<uint32_t>(nib) << (sub * 4));
                    }
                    wdst[r * packed_cols + g * (G / 8) + pk] = word;
                }
            }
        }
        entries.push_back({TensorMeta{prefix + ".weight", DType::UINT32, {rows, packed_cols}, 0, wbuf.size(), 0}, std::move(wbuf)});
        entries.push_back({TensorMeta{prefix + ".scales", DType::UINT8, {rows, groups_per_row}, 0, sbuf.size(), 0}, std::move(sbuf)});
        return;
    }

    std::vector<uint8_t> sbuf(rows * groups_per_row * 2);
    std::vector<uint8_t> bbuf(rows * groups_per_row * 2);
    auto* sdst = reinterpret_cast<uint16_t*>(sbuf.data());
    auto* bdst = reinterpret_cast<uint16_t*>(bbuf.data());
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t g = 0; g < groups_per_row; ++g) {
            float mn = 1e30f, mx = -1e30f;
            for (uint32_t j = 0; j < G; ++j) {
                float v = weights[r * cols + g * G + j];
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            uint16_t sh = float_to_fp16(std::max((mx - mn) / 15.0f, 1e-5f));
            uint16_t bh = float_to_fp16(mn);
            float sf = fp16_to_float(sh);
            float bf = fp16_to_float(bh);
            sdst[r * groups_per_row + g] = sh;
            bdst[r * groups_per_row + g] = bh;
            for (uint32_t pk = 0; pk < G / 8; ++pk) {
                uint32_t word = 0;
                for (uint32_t sub = 0; sub < 8; ++sub) {
                    float v = weights[r * cols + g * G + pk * 8 + sub];
                    uint8_t nib = static_cast<uint8_t>(std::clamp(std::lround((v - bf) / sf), 0L, 15L));
                    word |= (static_cast<uint32_t>(nib) << (sub * 4));
                }
                wdst[r * packed_cols + g * (G / 8) + pk] = word;
            }
        }
    }
    entries.push_back({TensorMeta{prefix + ".weight", DType::UINT32, {rows, packed_cols}, 0, wbuf.size(), 0}, std::move(wbuf)});
    entries.push_back({TensorMeta{prefix + ".scales", DType::FP16, {rows, groups_per_row}, 0, sbuf.size(), 0}, std::move(sbuf)});
    entries.push_back({TensorMeta{prefix + ".biases", DType::FP16, {rows, groups_per_row}, 0, bbuf.size(), 0}, std::move(bbuf)});
}

}  // namespace

Result<ModelConfig> MlxModelLoader::load_config(const std::string& model_dir) {
    namespace fs = std::filesystem;
    fs::path cfg_path = fs::path(model_dir) / "config.json";
    std::ifstream ifs(cfg_path);
    if (!ifs) return err("Missing config.json in MLX model directory: " + model_dir);
    std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    auto parsed = parse_json(raw);
    if (!parsed || !parsed.value().is_object()) return err("Invalid config.json");

    const auto& obj = parsed.value();
    ModelConfig cfg;
    if (const auto* v = obj.find("model_type"); v && v->is_string()) cfg.model_type = v->as_string();
    if (const auto* v = obj.find("vocab_size"); v && v->is_number()) cfg.vocab_size = static_cast<uint32_t>(v->as_int());
    if (const auto* v = obj.find("hidden_size"); v && v->is_number()) cfg.hidden_size = static_cast<uint32_t>(v->as_int());
    if (const auto* v = obj.find("intermediate_size"); v && v->is_number()) cfg.intermediate_size = static_cast<uint32_t>(v->as_int());
    if (const auto* v = obj.find("num_hidden_layers"); v && v->is_number()) cfg.num_hidden_layers = static_cast<uint32_t>(v->as_int());
    if (const auto* v = obj.find("num_attention_heads"); v && v->is_number()) cfg.num_attention_heads = static_cast<uint32_t>(v->as_int());
    if (const auto* v = obj.find("num_key_value_heads"); v && v->is_number()) {
        cfg.num_key_value_heads = static_cast<uint32_t>(v->as_int());
    } else {
        cfg.num_key_value_heads = cfg.num_attention_heads;
    }
    if (const auto* v = obj.find("head_dim"); v && v->is_number()) {
        cfg.head_dim = static_cast<uint32_t>(v->as_int());
    } else if (cfg.num_attention_heads > 0) {
        cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
    }
    if (const auto* v = obj.find("max_position_embeddings"); v && v->is_number()) {
        cfg.max_position_embeddings = static_cast<uint32_t>(v->as_int());
    }
    if (const auto* v = obj.find("rms_norm_eps"); v && v->is_number()) cfg.rms_norm_eps = static_cast<float>(v->as_double());
    if (const auto* v = obj.find("rope_theta"); v && v->is_number()) cfg.rope_theta = static_cast<float>(v->as_double());
    if (const auto* v = obj.find("tie_word_embeddings"); v && v->is_bool()) cfg.tie_word_embeddings = v->as_bool();
    if (const auto* v = obj.find("attention_bias"); v && v->is_bool()) cfg.attention_bias = v->as_bool();
    if (const auto* v = obj.find("bos_token_id"); v && v->is_number()) cfg.bos_token_id = static_cast<uint32_t>(v->as_int());
    if (const auto* v = obj.find("eos_token_id")) {
        if (v->is_number()) {
            cfg.eos_token_id = static_cast<uint32_t>(v->as_int());
            cfg.stop_token_ids.push_back(cfg.eos_token_id);
        } else if (v->is_array() && !v->as_array().empty()) {
            cfg.eos_token_id = static_cast<uint32_t>(v->as_array()[0].as_int());
            for (const auto& item : v->as_array()) {
                if (item.is_number()) cfg.stop_token_ids.push_back(static_cast<uint32_t>(item.as_int()));
            }
        }
    }
    if (cfg.model_type == "qwen3") cfg.qk_norm = true;

    const JsonValue* qobj = obj.find("quantization");
    if (!qobj) qobj = obj.find("quantization_config");
    if (qobj && qobj->is_object()) {
        if (const auto* gs = qobj->find("group_size"); gs && gs->is_number()) {
            cfg.quant.group_size = static_cast<uint32_t>(gs->as_int());
        }
        if (const auto* b = qobj->find("bits"); b && b->is_number()) {
            cfg.quant.bits = static_cast<uint32_t>(b->as_int());
        }
        if (const auto* m = qobj->find("mode"); m && m->is_string()) {
            const std::string& ms = m->as_string();
            if (ms == "mxfp4" || ms == "fp4") {
                cfg.quant.mode = QuantMode::FP4_E2M1;
                cfg.quant.scale_format = ScaleFormat::E8M0;
            } else if (ms == "fp8" || ms == "fp8_e4m3") {
                cfg.quant.mode = QuantMode::FP8_E4M3;
                cfg.quant.scale_format = ScaleFormat::FP16;
            } else if (ms == "affine") {
                cfg.quant.mode = QuantMode::MLX_AFFINE_Q4;
                cfg.quant.has_biases = true;
            }
        } else if (cfg.quant.bits == 4) {
            cfg.quant.mode = QuantMode::MLX_AFFINE_Q4;
            cfg.quant.has_biases = true;
        } else if (cfg.quant.bits == 8) {
            cfg.quant.mode = QuantMode::FP8_E4M3;
        }
    }

    if (cfg.hidden_size == 0 || cfg.num_hidden_layers == 0 || cfg.num_attention_heads == 0 ||
        cfg.num_key_value_heads == 0 || cfg.vocab_size == 0) {
        return err("Invalid zero dimension in model config.json");
    }
    if (cfg.num_attention_heads % cfg.num_key_value_heads != 0) {
        return err("num_attention_heads must be divisible by num_key_value_heads");
    }
    return cfg;
}

Result<std::shared_ptr<MlxModelWeights>> MlxModelLoader::load(
    const std::string& model_dir,
    std::shared_ptr<MetalDevice> device) {
    auto cfg_res = load_config(model_dir);
    if (!cfg_res) return cfg_res.error();
    auto arch_res = SafeTensorsArchive::open_directory(model_dir, device);
    if (!arch_res) return arch_res.error();

    auto weights = std::make_shared<MlxModelWeights>();
    weights->config = cfg_res.value();
    weights->archive = arch_res.value();
    const auto& cfg = weights->config;
    const auto& arch = *weights->archive;

    auto emb = load_linear(arch, cfg, "model.embed_tokens", cfg.vocab_size, cfg.hidden_size);
    if (!emb) return emb.error();
    weights->embed_tokens = emb.value();

    if (arch.has_tensor("lm_head.weight")) {
        auto lm = load_linear(arch, cfg, "lm_head", cfg.vocab_size, cfg.hidden_size);
        if (!lm) return lm.error();
        weights->lm_head = lm.value();
    } else if (cfg.tie_word_embeddings) {
        weights->lm_head = weights->embed_tokens;
    } else {
        return err("Missing lm_head.weight and tie_word_embeddings is false");
    }

    auto fn = load_fp16_vector(arch, device, weights->converted_norm_buffers, "model.norm.weight");
    if (!fn) return fn.error();
    weights->final_norm = fn.value();

    uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
    uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    weights->layers.resize(cfg.num_hidden_layers);
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        std::string lp = "model.layers." + std::to_string(l);
        auto& lw = weights->layers[l];

        auto in_ln = load_fp16_vector(arch, device, weights->converted_norm_buffers, lp + ".input_layernorm.weight");
        if (!in_ln) return in_ln.error();
        lw.input_layernorm = in_ln.value();

        auto post_ln = load_fp16_vector(arch, device, weights->converted_norm_buffers, lp + ".post_attention_layernorm.weight");
        if (!post_ln) return post_ln.error();
        lw.post_attention_layernorm = post_ln.value();

        if (arch.has_tensor(lp + ".self_attn.q_norm.weight") && arch.has_tensor(lp + ".self_attn.k_norm.weight")) {
            auto qn = load_fp16_vector(arch, device, weights->converted_norm_buffers, lp + ".self_attn.q_norm.weight");
            auto kn = load_fp16_vector(arch, device, weights->converted_norm_buffers, lp + ".self_attn.k_norm.weight");
            if (!qn) return qn.error();
            if (!kn) return kn.error();
            lw.q_norm = qn.value();
            lw.k_norm = kn.value();
            weights->config.qk_norm = true;
        }

        auto qp = load_linear(arch, cfg, lp + ".self_attn.q_proj", q_dim, cfg.hidden_size);
        auto kp = load_linear(arch, cfg, lp + ".self_attn.k_proj", kv_dim, cfg.hidden_size);
        auto vp = load_linear(arch, cfg, lp + ".self_attn.v_proj", kv_dim, cfg.hidden_size);
        auto op = load_linear(arch, cfg, lp + ".self_attn.o_proj", cfg.hidden_size, q_dim);
        auto gp = load_linear(arch, cfg, lp + ".mlp.gate_proj", cfg.intermediate_size, cfg.hidden_size);
        auto up = load_linear(arch, cfg, lp + ".mlp.up_proj", cfg.intermediate_size, cfg.hidden_size);
        auto dp = load_linear(arch, cfg, lp + ".mlp.down_proj", cfg.hidden_size, cfg.intermediate_size);

        if (!qp) return qp.error();
        if (!kp) return kp.error();
        if (!vp) return vp.error();
        if (!op) return op.error();
        if (!gp) return gp.error();
        if (!up) return up.error();
        if (!dp) return dp.error();

        lw.q_proj = qp.value();
        lw.k_proj = kp.value();
        lw.v_proj = vp.value();
        lw.o_proj = op.value();
        lw.gate_proj = gp.value();
        lw.up_proj = up.value();
        lw.down_proj = dp.value();
    }

    return weights;
}

Result<void> MlxModelLoader::write_synthetic_mlx_model(
    const std::string& output_dir,
    const ModelConfig& cfg,
    uint64_t seed) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(output_dir, ec);
    if (ec) return err("Failed to create synthetic model directory: " + ec.message());

    JsonValue::Object root;
    root["model_type"] = cfg.model_type;
    root["vocab_size"] = static_cast<int64_t>(cfg.vocab_size);
    root["hidden_size"] = static_cast<int64_t>(cfg.hidden_size);
    root["intermediate_size"] = static_cast<int64_t>(cfg.intermediate_size);
    root["num_hidden_layers"] = static_cast<int64_t>(cfg.num_hidden_layers);
    root["num_attention_heads"] = static_cast<int64_t>(cfg.num_attention_heads);
    root["num_key_value_heads"] = static_cast<int64_t>(cfg.num_key_value_heads);
    root["head_dim"] = static_cast<int64_t>(cfg.head_dim);
    root["max_position_embeddings"] = static_cast<int64_t>(cfg.max_position_embeddings);
    root["rms_norm_eps"] = static_cast<double>(cfg.rms_norm_eps);
    root["rope_theta"] = static_cast<double>(cfg.rope_theta);
    root["tie_word_embeddings"] = cfg.tie_word_embeddings;
    root["bos_token_id"] = static_cast<int64_t>(cfg.bos_token_id);
    root["eos_token_id"] = static_cast<int64_t>(cfg.eos_token_id);

    if (cfg.quant.mode == QuantMode::FP4_E2M1 || cfg.quant.mode == QuantMode::FP8_E4M3 ||
        cfg.quant.mode == QuantMode::MLX_AFFINE_Q4) {
        JsonValue::Object q;
        q["group_size"] = static_cast<int64_t>(cfg.quant.group_size);
        q["bits"] = static_cast<int64_t>(cfg.quant.mode == QuantMode::FP8_E4M3 ? 8 : 4);
        if (cfg.quant.mode == QuantMode::FP4_E2M1) q["mode"] = "mxfp4";
        else if (cfg.quant.mode == QuantMode::FP8_E4M3) q["mode"] = "fp8";
        else q["mode"] = "affine";
        root["quantization"] = JsonValue(std::move(q));
    }

    {
        std::ofstream ofs(fs::path(output_dir) / "config.json");
        ofs << JsonValue(std::move(root)).dump();
    }

    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.04f);
    auto rand_mat = [&](uint32_t r, uint32_t c) {
        std::vector<float> v(static_cast<size_t>(r) * c);
        float scale = 1.0f / std::sqrt(static_cast<float>(c));
        for (float& x : v) x = dist(rng) * scale * 4.0f;
        return v;
    };
    auto ones_fp16 = [&](uint32_t n) {
        std::vector<uint8_t> b(n * 2);
        auto* p = reinterpret_cast<uint16_t*>(b.data());
        for (uint32_t i = 0; i < n; ++i) p[i] = float_to_fp16(1.0f);
        return b;
    };

    std::vector<std::pair<TensorMeta, std::vector<uint8_t>>> entries;
    QuantSpec embed_spec = cfg.quant;
    append_quantized_tensor(entries, "model.embed_tokens", rand_mat(cfg.vocab_size, cfg.hidden_size),
                            cfg.vocab_size, cfg.hidden_size, embed_spec);
    if (!cfg.tie_word_embeddings) {
        append_quantized_tensor(entries, "lm_head", rand_mat(cfg.vocab_size, cfg.hidden_size),
                                cfg.vocab_size, cfg.hidden_size, cfg.quant);
    }
    entries.push_back({TensorMeta{"model.norm.weight", DType::FP16, {cfg.hidden_size}, 0, cfg.hidden_size * 2, 0},
                       ones_fp16(cfg.hidden_size)});

    uint32_t q_dim = cfg.num_attention_heads * cfg.head_dim;
    uint32_t kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        std::string lp = "model.layers." + std::to_string(l);
        entries.push_back({TensorMeta{lp + ".input_layernorm.weight", DType::FP16, {cfg.hidden_size}, 0, cfg.hidden_size * 2, 0},
                           ones_fp16(cfg.hidden_size)});
        entries.push_back({TensorMeta{lp + ".post_attention_layernorm.weight", DType::FP16, {cfg.hidden_size}, 0, cfg.hidden_size * 2, 0},
                           ones_fp16(cfg.hidden_size)});
        if (cfg.qk_norm) {
            entries.push_back({TensorMeta{lp + ".self_attn.q_norm.weight", DType::FP16, {cfg.head_dim}, 0, cfg.head_dim * 2, 0},
                               ones_fp16(cfg.head_dim)});
            entries.push_back({TensorMeta{lp + ".self_attn.k_norm.weight", DType::FP16, {cfg.head_dim}, 0, cfg.head_dim * 2, 0},
                               ones_fp16(cfg.head_dim)});
        }
        append_quantized_tensor(entries, lp + ".self_attn.q_proj", rand_mat(q_dim, cfg.hidden_size), q_dim, cfg.hidden_size, cfg.quant);
        append_quantized_tensor(entries, lp + ".self_attn.k_proj", rand_mat(kv_dim, cfg.hidden_size), kv_dim, cfg.hidden_size, cfg.quant);
        append_quantized_tensor(entries, lp + ".self_attn.v_proj", rand_mat(kv_dim, cfg.hidden_size), kv_dim, cfg.hidden_size, cfg.quant);
        append_quantized_tensor(entries, lp + ".self_attn.o_proj", rand_mat(cfg.hidden_size, q_dim), cfg.hidden_size, q_dim, cfg.quant);
        append_quantized_tensor(entries, lp + ".mlp.gate_proj", rand_mat(cfg.intermediate_size, cfg.hidden_size), cfg.intermediate_size, cfg.hidden_size, cfg.quant);
        append_quantized_tensor(entries, lp + ".mlp.up_proj", rand_mat(cfg.intermediate_size, cfg.hidden_size), cfg.intermediate_size, cfg.hidden_size, cfg.quant);
        append_quantized_tensor(entries, lp + ".mlp.down_proj", rand_mat(cfg.hidden_size, cfg.intermediate_size), cfg.hidden_size, cfg.intermediate_size, cfg.quant);
    }

    auto wr = SafeTensorsArchive::write_file((fs::path(output_dir) / "model.safetensors").string(), entries);
    if (!wr) return wr.error();

    JsonValue::Object tok_root;
    JsonValue::Object model_obj;
    JsonValue::Object vocab_obj;
    vocab_obj["<unk>"] = 0;
    vocab_obj["<s>"] = 1;
    vocab_obj["</s>"] = 2;
    vocab_obj["<tool_call>"] = 3;
    vocab_obj["</tool_call>"] = 4;
    for (int c = 32; c < 127 && static_cast<uint32_t>(vocab_obj.size()) < cfg.vocab_size; ++c) {
        std::string s(1, static_cast<char>(c));
        vocab_obj[s] = static_cast<int64_t>(vocab_obj.size());
    }
    vocab_obj["\n"] = static_cast<int64_t>(vocab_obj.size());
    std::vector<std::string> common = {"the", "read", "file", "search", "run", "shell", "tool", "name", "arguments", "path", "true", "false"};
    for (const auto& w : common) {
        if (static_cast<uint32_t>(vocab_obj.size()) < cfg.vocab_size && vocab_obj.find(w) == vocab_obj.end()) {
            vocab_obj[w] = static_cast<int64_t>(vocab_obj.size());
        }
    }
    model_obj["vocab"] = JsonValue(std::move(vocab_obj));
    model_obj["merges"] = JsonValue::Array{};
    tok_root["model"] = JsonValue(std::move(model_obj));
    JsonValue::Array added;
    for (auto [id, content] : std::vector<std::pair<int, std::string>>{{1, "<s>"}, {2, "</s>"}, {3, "<tool_call>"}, {4, "</tool_call>"}}) {
        JsonValue::Object a;
        a["id"] = id;
        a["content"] = content;
        a["special"] = true;
        added.emplace_back(std::move(a));
    }
    tok_root["added_tokens"] = JsonValue(std::move(added));
    std::ofstream tofs(fs::path(output_dir) / "tokenizer.json");
    tofs << JsonValue(std::move(tok_root)).dump();
    return ok();
}

}  // namespace sillycon
