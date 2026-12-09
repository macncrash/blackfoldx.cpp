// DFlash2 draft config, safetensors checkout, and lossless lm_head shortlist.
#pragma once

#include "blackfold/safetensors.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace bf {

struct DFlash2Config {
  int hidden_size = 2048;
  int intermediate_size = 6144;
  int num_hidden_layers = 5;
  int vocab_size = 248320;
  int num_attention_heads = 16;
  int num_key_value_heads = 2;
  int head_dim = 128;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 10000000.0f;
  bool is_causal = true;
  int sliding_window = 2048;
  int block_size = 8;
  int mask_token_id = 248077;
  int conv_group_size = 16;
  int conv_kernel_size = 2;
  int selector_rank = 256;
  int selector_top_k = 16;
  float final_logit_softcapping = 0.0f;
  std::vector<int> target_layer_ids = {19, 23, 27, 31, 35};
};

// Reads drafter_dir/config.json. Nulls and rope_parameters do not clobber fields.
bool load_dflash2_config(const std::string& drafter_dir, DFlash2Config& out, std::string& err);

// Public tensor handle. SafetensorsStore exposes TensorView (its header name).
using TensorMeta = TensorView;

class DFlash2ModelFiles {
 public:
  DFlash2Config cfg;
  SafetensorsStore store;

  bool open(const std::string& drafter_dir, std::string& err);

  // Looks up `suffix` and `model.` + suffix (HF / RadixArk naming).
  const TensorMeta* find_tensor(const std::string& suffix) const;

  // Requires the 6 root BF16 tensors plus 15 tensors per draft layer.
  bool validate_tensors(std::string& err) const;
};

// Empty result means "use the full vocabulary" (shortlist_size <= 0 or >= vocab_size).
// A non-empty optional_shortlist_file is raw little-endian uint32 ids, unless the
// path ends in .txt or .json (whitespace/comma/bracket separated decimal ids).
// Ids are validated, deduplicated, and padded with the lowest missing ids.
// With no file, the list is the BPE frequency prefix plus a 512-id special-token
// tail [vocab_size - 512, vocab_size) when shortlist_size > 512 (covers 248044/45/46).
std::vector<uint32_t> build_draft_shortlist_ids(int vocab_size, int shortlist_size,
                                                const std::string& optional_shortlist_file,
                                                std::string& err);

}  // namespace bf
