#pragma once

#include "sillycon/types.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sillycon {

class Tokenizer {
public:
    static Result<Tokenizer> load_from_dir(const std::string& model_dir);
    static Tokenizer from_vocab_and_merges(
        std::vector<std::string> vocab,
        const std::vector<std::string>& merges,
        const std::vector<int32_t>& token_types,
        uint32_t bos_id,
        uint32_t eos_id,
        uint32_t unk_id);
    static Tokenizer create_byte_fallback(uint32_t vocab_size);

    [[nodiscard]] std::vector<uint32_t> encode(const std::string& text, bool add_bos = false) const;
    [[nodiscard]] std::string decode(const std::vector<uint32_t>& tokens, bool skip_special = false) const;
    [[nodiscard]] std::string decode_token(uint32_t token_id) const;
    [[nodiscard]] uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_token_.size()); }
    [[nodiscard]] uint32_t bos_id() const { return bos_id_; }
    [[nodiscard]] uint32_t eos_id() const { return eos_id_; }

private:
    std::vector<uint32_t> encode_segment(const std::string& segment) const;

    std::unordered_map<std::string, uint32_t> token_to_id_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, uint32_t> merge_ranks_;
    std::vector<std::pair<std::string, uint32_t>> special_tokens_;
    std::vector<bool> is_special_;
    bool uses_gpt2_bytes_ = false;
    uint32_t bos_id_ = 1;
    uint32_t eos_id_ = 2;
    uint32_t unk_id_ = 0;
};

}  // namespace sillycon
