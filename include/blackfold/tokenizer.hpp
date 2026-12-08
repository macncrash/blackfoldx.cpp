#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace bf {

// HuggingFace tokenizer.json byte-level BPE (GPT-2 / Qwen).
class BpeTokenizer {
 public:
  BpeTokenizer();
  ~BpeTokenizer();
  BpeTokenizer(BpeTokenizer&&) noexcept;
  BpeTokenizer& operator=(BpeTokenizer&&) noexcept;
  BpeTokenizer(const BpeTokenizer&) = delete;
  BpeTokenizer& operator=(const BpeTokenizer&) = delete;

  // File path, or a directory containing tokenizer.json or
  // tokenizer-compat/tokenizer.json.
  bool load(const std::string& model_dir_or_json, std::string& err);

  std::vector<uint32_t> encode(std::string_view text, bool parse_special = true) const;
  std::string decode(const uint32_t* ids, size_t n, bool skip_special = false) const;
  std::string decode_token(uint32_t id) const;

  // ChatML. When enable_thinking is false, appends `<think>\n\n</think>\n\n`.
  std::string format_qwen4_chat(std::string_view system_prompt, std::string_view user_prompt,
                                bool enable_thinking = false) const;

  bool is_eos(uint32_t id) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bf
