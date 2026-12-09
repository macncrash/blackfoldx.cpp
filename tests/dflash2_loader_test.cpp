#include "blackfold/dflash2_loader.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#define BF_CHECK(cond)                                                      \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                         \
    }                                                                       \
  } while (0)

namespace {

std::vector<std::string> g_files;
std::vector<std::string> g_dirs;

void cleanup() {
  for (const std::string& path : g_files) ::unlink(path.c_str());
  for (auto it = g_dirs.rbegin(); it != g_dirs.rend(); ++it) ::rmdir(it->c_str());
}

std::string make_dir() {
  char tmpl[] = "/tmp/bf_dflash2_XXXXXX";
  char* p = ::mkdtemp(tmpl);
  if (p == nullptr) {
    std::perror("mkdtemp");
    std::exit(1);
  }
  g_dirs.emplace_back(p);
  return p;
}

void write_text(const std::string& path, const std::string& data) {
  std::ofstream out(path, std::ios::binary);
  BF_CHECK(static_cast<bool>(out));
  out.write(data.data(), static_cast<std::streamsize>(data.size()));
  BF_CHECK(static_cast<bool>(out));
  g_files.push_back(path);
}

void write_config(const std::string& dir, const std::string& json) { write_text(dir + "/config.json", json); }

// RadixArk/Qwen4-35B-A3B-Dflash2 config.json (commit cb9d9b2).
const char* kExactConfig = R"CFG({
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "initializer_range": 0.02,
  "num_hidden_layers": 5,
  "model_type": "qwen3",
  "tie_word_embeddings": false,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "use_gemma_norm": false,
  "num_attention_heads": 16,
  "attention_bias": false,
  "attention_dropout": 0.0,
  "is_causal": true,
  "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
  "sliding_window": 2048,
  "use_sliding_window": true,
  "max_window_layers": 5,
  "rope_theta": 10000000,
  "partial_rotary_factor": 1.0,
  "rope_scaling": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
  "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
  "rope_is_neox_style": true,
  "is_neox_style": true,
  "attention_sink_bias": false,
  "pad_token_id": null,
  "bos_token_id": null,
  "eos_token_id": null,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "block_size": 8,
  "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [19, 23, 27, 31, 35],
    "num_target_layers": null,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "output_multiplier": 1.0,
    "final_logit_softcapping": null,
    "projector_type": null,
    "attention_sink_bias": false,
    "attention_value_scale": null
  },
  "architectures": ["DFlash2DraftModel"],
  "torch_dtype": "bfloat16",
  "specforge_artifact": {"format": "sglang", "version": 1, "converter_version": 1, "sglang_commit": "c19e9c7d19a873498c4fee1d789596c1a2b6e6f0"},
  "dtype": "bfloat16"
})CFG";

void expect_exact(const bf::DFlash2Config& cfg) {
  BF_CHECK(cfg.hidden_size == 2048);
  BF_CHECK(cfg.intermediate_size == 6144);
  BF_CHECK(cfg.num_hidden_layers == 5);
  BF_CHECK(cfg.vocab_size == 248320);
  BF_CHECK(cfg.num_attention_heads == 16);
  BF_CHECK(cfg.num_key_value_heads == 2);
  BF_CHECK(cfg.head_dim == 128);
  float eps = cfg.rms_norm_eps - 1e-6f;
  if (eps < 0) eps = -eps;
  BF_CHECK(eps < 1e-12f);
  BF_CHECK(cfg.rope_theta == 10000000.0f);
  BF_CHECK(cfg.is_causal);
  BF_CHECK(cfg.sliding_window == 2048);
  BF_CHECK(cfg.block_size == 8);
  BF_CHECK(cfg.mask_token_id == 248077);
  BF_CHECK(cfg.conv_group_size == 16);
  BF_CHECK(cfg.conv_kernel_size == 2);
  BF_CHECK(cfg.selector_rank == 256);
  BF_CHECK(cfg.selector_top_k == 16);
  BF_CHECK(cfg.final_logit_softcapping == 0.0f);
  const int want[] = {19, 23, 27, 31, 35};
  BF_CHECK(cfg.target_layer_ids.size() == 5);
  for (int i = 0; i < 5; ++i) BF_CHECK(cfg.target_layer_ids[static_cast<size_t>(i)] == want[i]);
}

bool load_json(const std::string& json, bf::DFlash2Config& cfg, std::string& err) {
  const std::string dir = make_dir();
  write_config(dir, json);
  return bf::load_dflash2_config(dir, cfg, err);
}

void test_exact_and_nulls() {
  bf::DFlash2Config cfg;
  std::string err;
  if (!load_json(kExactConfig, cfg, err)) {
    std::fprintf(stderr, "exact config: %s\n", err.c_str());
    std::exit(1);
  }
  expect_exact(cfg);

  bf::DFlash2Config kept;
  err.clear();
  BF_CHECK(load_json(
      R"({"rope_theta": 42, "rope_parameters": {"rope_theta": 7}, "final_logit_softcapping": 3.5,
          "dflash_config": {"final_logit_softcapping": null, "num_target_layers": null},
          "target_layer_ids": [1, 2], "is_causal": false})",
      kept, err));
  BF_CHECK(kept.rope_theta == 42.0f);
  BF_CHECK(kept.final_logit_softcapping == 3.5f);
  BF_CHECK(!kept.is_causal);
  BF_CHECK(kept.target_layer_ids.size() == 2);
  BF_CHECK(kept.target_layer_ids[0] == 1 && kept.target_layer_ids[1] == 2);
  BF_CHECK(kept.hidden_size == 2048);
  BF_CHECK(kept.block_size == 8);
}

void test_reject() {
  bf::DFlash2Config cfg;
  cfg.hidden_size = 42;
  std::string err = "sentinel";
  BF_CHECK(!load_json(R"({"hidden_size": 100})", cfg, err));
  BF_CHECK(cfg.hidden_size == 42);
  BF_CHECK(err.find("conv_group_size") != std::string::npos);

  cfg.block_size = 9;
  err = "sentinel";
  BF_CHECK(!load_json(R"({"block_size": 1})", cfg, err));
  BF_CHECK(cfg.block_size == 9);
  BF_CHECK(err.find("block_size") != std::string::npos);

  err.clear();
  BF_CHECK(!load_json(R"({"block_size": 17})", cfg, err));
  BF_CHECK(err.find("block_size") != std::string::npos);
  err.clear();
  BF_CHECK(!load_json(R"({"target_layer_ids": []})", cfg, err));
  BF_CHECK(err.find("target_layer_ids") != std::string::npos);
  err.clear();
  BF_CHECK(!load_json(R"({"num_key_value_heads": 3})", cfg, err));
}

std::vector<std::string> tensor_names(int layers, bool include_norm) {
  std::vector<std::string> names = {
      "fc.weight",
      "hidden_norm.weight",
      "candidate_selector.hidden_projection.weight",
      "candidate_selector.predecessor_codebook",
      "candidate_selector.successor_codebook",
  };
  if (include_norm) names.insert(names.begin() + 2, "norm.weight");
  static const char* kSuffix[] = {
      "input_layernorm.weight",
      "post_attention_layernorm.weight",
      "attention_conv.base_kernel",
      "attention_conv.kernel_projection.weight",
      "mlp_conv.base_kernel",
      "mlp_conv.kernel_projection.weight",
      "self_attn.q_proj.weight",
      "self_attn.k_proj.weight",
      "self_attn.v_proj.weight",
      "self_attn.o_proj.weight",
      "self_attn.q_norm.weight",
      "self_attn.k_norm.weight",
      "mlp.gate_proj.weight",
      "mlp.up_proj.weight",
      "mlp.down_proj.weight",
  };
  for (int layer = 0; layer < layers; ++layer) {
    const std::string p = "layers." + std::to_string(layer) + ".";
    for (const char* s : kSuffix) names.push_back(p + s);
  }
  return names;
}

void write_safetensors(const std::string& path, const std::vector<std::string>& names) {
  std::string header = "{";
  size_t off = 0;
  for (size_t i = 0; i < names.size(); ++i) {
    if (i) header += ',';
    header += '"';
    header += names[i];
    header += "\":{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[";
    header += std::to_string(off);
    header += ',';
    off += 2;
    header += std::to_string(off);
    header += "]}";
  }
  header += '}';
  while (header.size() % 8 != 0) header.push_back(' ');
  std::vector<uint8_t> out(8 + header.size() + off, 0);
  const uint64_t n = header.size();
  for (int i = 0; i < 8; ++i) out[static_cast<size_t>(i)] = static_cast<uint8_t>(n >> (8 * i));
  std::memcpy(out.data() + 8, header.data(), header.size());
  for (size_t i = 0; i < off; ++i) out[8 + header.size() + i] = static_cast<uint8_t>(i + 1);
  write_text(path, std::string(reinterpret_cast<const char*>(out.data()), out.size()));
}

void test_safetensors() {
  const std::string dir = make_dir();
  write_config(dir, kExactConfig);
  auto names = tensor_names(5, true);
  BF_CHECK(names.size() == 81);
  names.push_back("model.alias_weight");
  write_safetensors(dir + "/model.safetensors", names);

  bf::DFlash2ModelFiles files;
  std::string err;
  if (!files.open(dir, err)) {
    std::fprintf(stderr, "open: %s\n", err.c_str());
    std::exit(1);
  }
  expect_exact(files.cfg);
  if (!files.validate_tensors(err)) {
    std::fprintf(stderr, "validate: %s\n", err.c_str());
    std::exit(1);
  }
  const bf::TensorMeta* fc = files.find_tensor("fc.weight");
  BF_CHECK(fc != nullptr);
  BF_CHECK(fc->dtype == bf::DType::BF16);
  BF_CHECK(fc->nbytes == 2);
  BF_CHECK(fc->data != nullptr);
  BF_CHECK(files.find_tensor("layers.4.mlp.down_proj.weight") != nullptr);
  BF_CHECK(files.find_tensor("layers.0.self_attn.q_norm.weight") != nullptr);
  BF_CHECK(files.find_tensor("candidate_selector.predecessor_codebook") != nullptr);
  BF_CHECK(files.find_tensor("alias_weight") != nullptr);
  BF_CHECK(files.find_tensor("does.not.exist") == nullptr);
  BF_CHECK(files.store.tensor_count() == 82);

  const std::string bad = make_dir();
  write_config(bad, kExactConfig);
  write_safetensors(bad + "/model.safetensors", tensor_names(5, false));
  bf::DFlash2ModelFiles missing;
  BF_CHECK(missing.open(bad, err));
  BF_CHECK(!missing.validate_tensors(err));
  BF_CHECK(err.find("norm.weight") != std::string::npos);
}

void test_shortlist() {
  std::string err = "dirty";
  const std::vector<uint32_t> ids = bf::build_draft_shortlist_ids(248320, 65536, "", err);
  BF_CHECK(err.empty());
  BF_CHECK(ids.size() == 65536);
  std::unordered_set<uint32_t> uniq(ids.begin(), ids.end());
  BF_CHECK(uniq.size() == 65536);
  for (uint32_t id : ids) BF_CHECK(id < 248320u);
  BF_CHECK(uniq.count(248044) == 1);
  BF_CHECK(uniq.count(248045) == 1);
  BF_CHECK(uniq.count(248046) == 1);
  BF_CHECK(ids.front() == 0);

  err = "dirty";
  BF_CHECK(bf::build_draft_shortlist_ids(248320, 0, "", err).empty());
  BF_CHECK(err.empty());
  BF_CHECK(bf::build_draft_shortlist_ids(248320, 248320, "", err).empty());
  BF_CHECK(bf::build_draft_shortlist_ids(248320, 248321, "", err).empty());

  const std::string dir = make_dir();
  const std::string txt = dir + "/ids.txt";
  write_text(txt, "248046\n248045\n248046\n");
  err = "dirty";
  const std::vector<uint32_t> padded = bf::build_draft_shortlist_ids(248320, 4, txt, err);
  BF_CHECK(err.empty());
  BF_CHECK(padded.size() == 4);
  BF_CHECK(padded[0] == 248046 && padded[1] == 248045 && padded[2] == 0 && padded[3] == 1);

  const std::string js = dir + "/ids.json";
  write_text(js, "[12, 4, 12]\n");
  err.clear();
  const std::vector<uint32_t> from_json = bf::build_draft_shortlist_ids(100, 5, js, err);
  BF_CHECK(err.empty());
  BF_CHECK(from_json.size() == 5);
  BF_CHECK(from_json[0] == 12 && from_json[1] == 4 && from_json[2] == 0 && from_json[3] == 1 &&
           from_json[4] == 2);

  const std::string bad = dir + "/bad.json";
  write_text(bad, "248044\n1\n");
  err.clear();
  BF_CHECK(bf::build_draft_shortlist_ids(100, 5, bad, err).empty());
  BF_CHECK(err.find("248044") != std::string::npos);

  const std::string bin = dir + "/ids.bin";
  std::string raw(8, '\0');
  const uint32_t a = 248044;
  const uint32_t b = 5;
  raw[0] = static_cast<char>(a & 0xFF);
  raw[1] = static_cast<char>((a >> 8) & 0xFF);
  raw[2] = static_cast<char>((a >> 16) & 0xFF);
  raw[3] = static_cast<char>((a >> 24) & 0xFF);
  raw[4] = static_cast<char>(b & 0xFF);
  raw[5] = static_cast<char>((b >> 8) & 0xFF);
  raw[6] = static_cast<char>((b >> 16) & 0xFF);
  raw[7] = static_cast<char>((b >> 24) & 0xFF);
  write_text(bin, raw);
  err.clear();
  const std::vector<uint32_t> from_bin = bf::build_draft_shortlist_ids(248320, 4, bin, err);
  BF_CHECK(err.empty());
  BF_CHECK(from_bin.size() == 4);
  BF_CHECK(from_bin[0] == 248044 && from_bin[1] == 5 && from_bin[2] == 0 && from_bin[3] == 1);
}

}  // namespace

int main() {
  std::atexit(cleanup);
  test_exact_and_nulls();
  test_reject();
  test_safetensors();
  test_shortlist();
  std::printf("dflash2_loader_test ok\n");
  return 0;
}
