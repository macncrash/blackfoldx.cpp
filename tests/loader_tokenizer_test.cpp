#include "blackfold/safetensors.hpp"
#include "blackfold/tokenizer.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#define BF_CHECK(cond)                                                         \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

namespace {

std::vector<std::string> g_files;
std::vector<std::string> g_dirs;

void cleanup() {
  for (const std::string& path : g_files) {
    ::unlink(path.c_str());
  }
  for (auto it = g_dirs.rbegin(); it != g_dirs.rend(); ++it) {
    ::rmdir(it->c_str());
  }
}

void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80u) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

std::string json_escape(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 8);
  for (unsigned char c : in) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20u) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

std::array<std::string, 256> byte_tokens() {
  std::vector<int> bs;
  bs.reserve(256);
  for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
  for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
  for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
  std::vector<int> cs = bs;
  std::array<char, 256> seen{};
  for (int b : bs) seen[static_cast<size_t>(b)] = 1;
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    if (!seen[static_cast<size_t>(b)]) {
      bs.push_back(b);
      cs.push_back(256 + n);
      ++n;
    }
  }
  std::array<std::string, 256> out{};
  for (int i = 0; i < 256; ++i) {
    append_utf8(out[static_cast<size_t>(bs[static_cast<size_t>(i)])],
                static_cast<uint32_t>(cs[static_cast<size_t>(i)]));
  }
  return out;
}

std::string make_tokenizer_json() {
  const std::array<std::string, 256> tokens = byte_tokens();
  std::string vocab = "{";
  bool first = true;
  auto add = [&](const std::string& key, int id) {
    if (!first) vocab += ',';
    first = false;
    vocab += '"';
    vocab += json_escape(key);
    vocab += '"';
    vocab += ':';
    vocab += std::to_string(id);
  };
  for (int b = 0; b < 256; ++b) add(tokens[static_cast<size_t>(b)], b);
  add("he", 300);
  add("hel", 301);
  add("hell", 302);
  add("hello", 303);
  add("<|endoftext|>", 256);
  add("<|im_start|>", 257);
  add("<|im_end|>", 258);
  add("<think>", 259);
  add("</think>", 260);
  add("<|custom|>", 261);
  vocab += '}';

  std::string json = "{\"added_tokens\":[";
  json += "{\"id\":256,\"content\":\"<|endoftext|>\",\"special\":true},";
  json += "{\"id\":257,\"content\":\"<|im_start|>\",\"special\":true},";
  json += "{\"id\":258,\"content\":\"<|im_end|>\",\"special\":true},";
  json += "{\"id\":259,\"content\":\"<think>\",\"special\":true},";
  json += "{\"id\":260,\"content\":\"</think>\",\"special\":true},";
  json += "{\"id\":261,\"content\":\"<|custom|>\",\"special\":false}";
  json += "],\"model\":{\"type\":\"BPE\",\"vocab\":";
  json += vocab;
  json += ",\"merges\":[\"h e\",[\"he\",\"l\"],\"hel l\",[\"hell\",\"o\"]]}}";
  return json;
}

std::vector<uint8_t> make_safetensor(const std::string& header_json,
                                    const std::vector<uint8_t>& payload) {
  std::string header = header_json;
  while (header.size() % 8 != 0) header.push_back(' ');
  std::vector<uint8_t> out(8 + header.size() + payload.size());
  uint64_t n = header.size();
  for (int i = 0; i < 8; ++i) {
    out[static_cast<size_t>(i)] = static_cast<uint8_t>(n >> (8 * i));
  }
  std::memcpy(out.data() + 8, header.data(), header.size());
  if (!payload.empty()) {
    std::memcpy(out.data() + 8 + header.size(), payload.data(), payload.size());
  }
  return out;
}

void append_f32(std::vector<uint8_t>& out, float value) {
  static_assert(sizeof(float) == 4, "float is 4 bytes");
  uint32_t bits = 0;
  std::memcpy(&bits, &value, 4);
  for (int i = 0; i < 4; ++i) {
    out.push_back(static_cast<uint8_t>(bits >> (8 * i)));
  }
}

bool write_bytes(const std::string& path, const std::vector<uint8_t>& data) {
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  out.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size()));
  g_files.push_back(path);
  return static_cast<bool>(out);
}

bool write_text(const std::string& path, const std::string& data) {
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  out.write(data.data(), static_cast<std::streamsize>(data.size()));
  g_files.push_back(path);
  return static_cast<bool>(out);
}

void mkdir_tracked(const std::string& path) {
  if (::mkdir(path.c_str(), 0755) != 0) {
    std::fprintf(stderr, "mkdir %s failed\n", path.c_str());
    std::exit(1);
  }
  g_dirs.push_back(path);
}

bool near(double a, double b) {
  double scale = b < 0 ? -b : b;
  if (scale < 1.0) scale = 1.0;
  double d = a - b;
  if (d < 0) d = -d;
  return d <= 1e-9 * scale;
}

void require_ids(const bf::BpeTokenizer& tok, std::string_view text,
                 const std::vector<uint32_t>& expect) {
  std::vector<uint32_t> got = tok.encode(text, true);
  if (got != expect) {
    std::fprintf(stderr, "encode mismatch for '%.*s':", static_cast<int>(text.size()),
                 text.data());
    for (uint32_t id : got) std::fprintf(stderr, " %u", id);
    std::fprintf(stderr, "\n");
    std::exit(1);
  }
}

int bench(const std::string& dir) {
  using clock = std::chrono::steady_clock;
  std::string err;
  bf::SafetensorsStore store;
  auto t0 = clock::now();
  if (!store.open(dir, err)) {
    std::fprintf(stderr, "model open: %s\n", err.c_str());
    return 1;
  }
  auto t1 = clock::now();
  double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const bf::RuntimeModelConfig& cfg = store.config();
  std::printf("model_dir=%s shards=%zu tensors=%zu load_ms=%.3f hidden=%lld vocab=%lld layers=%lld\n",
              dir.c_str(), store.shard_count(), store.tensor_count(), load_ms,
              static_cast<long long>(cfg.hidden_size), static_cast<long long>(cfg.vocab_size),
              static_cast<long long>(cfg.num_hidden_layers));

  bf::BpeTokenizer tok;
  auto t2 = clock::now();
  if (!tok.load(dir, err)) {
    std::fprintf(stderr, "tokenizer load: %s\n", err.c_str());
    return 1;
  }
  auto t3 = clock::now();
  double tok_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
  std::string prompt = tok.format_qwen4_chat("You are a helpful assistant.", "Hello", false);
  std::vector<uint32_t> ids = tok.encode(prompt, true);
  std::string back = tok.decode(ids.data(), ids.size(), false);
  std::printf("tok_load_ms=%.3f n_tokens=%zu ids=", tok_ms, ids.size());
  size_t shown = ids.size() < 64 ? ids.size() : 64;
  for (size_t i = 0; i < shown; ++i) {
    if (i != 0) std::printf(",");
    std::printf("%u", ids[i]);
  }
  if (ids.size() > shown) std::printf(",...");
  std::printf("\n");
  if (back != prompt) {
    std::fprintf(stderr, "model roundtrip mismatch in=%zu out=%zu\n", prompt.size(), back.size());
    return 1;
  }
  std::printf("roundtrip_ok\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--model-dir" && i + 1 < argc) {
      model_dir = argv[++i];
    } else {
      std::fprintf(stderr, "unknown arg %s\n", arg.c_str());
      return 2;
    }
  }

  std::atexit(cleanup);
  std::string dir = "/tmp/bf_m1_" + std::to_string(static_cast<long long>(::getpid()));
  std::string compat = dir + "_compat";
  mkdir_tracked(dir);
  mkdir_tracked(compat);
  mkdir_tracked(compat + "/tokenizer-compat");

  std::vector<uint8_t> shard1;
  append_f32(shard1, 1.f);
  append_f32(shard1, 2.f);
  append_f32(shard1, 3.f);
  append_f32(shard1, 4.f);
  shard1.push_back(0x80);
  shard1.push_back(0x3F);
  std::vector<uint8_t> shard2 = {10, 20, 30, 40, 0x7E};
  std::vector<uint8_t> lone_payload;
  append_f32(lone_payload, 42.f);

  const char* header1 =
      "{\"embed.weight\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},"
      "\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[16,18]}}";
  const char* header2 =
      "{\"lm_head.weight\":{\"dtype\":\"I8\",\"shape\":[4],\"data_offsets\":[0,4]},"
      "\"gate.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[1],\"data_offsets\":[4,5]}}";
  const char* header_lone =
      "{\"lone.weight\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
  const char* index =
      "{\"metadata\":{\"total_size\":23},\"weight_map\":{"
      "\"embed.weight\":\"model-00001-of-00002.safetensors\","
      "\"norm.weight\":\"model-00001-of-00002.safetensors\","
      "\"lm_head.weight\":\"model-00002-of-00002.safetensors\","
      "\"gate.weight\":\"model-00002-of-00002.safetensors\"}}";
  const char* config =
      "{\"hidden_size\":1,\"text_config\":{"
      "\"hidden_size\":2048,\"vocab_size\":248320,\"num_hidden_layers\":40,"
      "\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256,"
      "\"linear_num_key_heads\":16,\"linear_num_value_heads\":32,"
      "\"linear_key_head_dim\":128,\"linear_value_head_dim\":128,"
      "\"linear_conv_kernel_dim\":4,\"hc_count\":4,\"hc_lowrank\":256,"
      "\"indexer_n_heads\":8,\"indexer_kv_heads\":2,\"indexer_head_dim\":128,"
      "\"indexer_budget\":64,\"indexer_compress_ratio\":4,"
      "\"num_experts\":256,\"num_experts_per_tok\":8,"
      "\"moe_intermediate_size\":512,\"shared_expert_intermediate_size\":512,"
      "\"rms_norm_eps\":1e-6,\"partial_rotary_factor\":0.5,"
      "\"eos_token_id\":[258,256],\"bos_token_id\":256,"
      "\"ple_layer_ids\":[1,5,9],\"ple_conv_kernel_size\":4,"
      "\"ngram_size\":3,\"heads_per_ngram\":16,\"split_ngram_parts\":2,"
      "\"layer_types\":[\"linear_attention\",\"full_attention\"],"
      "\"rope_scaling\":{\"rope_theta\":1000000.0}}}";

  BF_CHECK(write_bytes(dir + "/model-00001-of-00002.safetensors", make_safetensor(header1, shard1)));
  BF_CHECK(write_bytes(dir + "/model-00002-of-00002.safetensors", make_safetensor(header2, shard2)));
  BF_CHECK(write_bytes(dir + "/lone.safetensors", make_safetensor(header_lone, lone_payload)));
  BF_CHECK(write_text(dir + "/model.safetensors.index.json", index));
  BF_CHECK(write_text(dir + "/config.json", config));
  const std::string tokenizer_json = make_tokenizer_json();
  BF_CHECK(write_text(dir + "/tokenizer.json", tokenizer_json));
  BF_CHECK(write_text(compat + "/tokenizer-compat/tokenizer.json", tokenizer_json));

  {
    std::string err;
    bf::SafetensorsStore missing;
    BF_CHECK(!missing.open(dir + "/nope.safetensors", err));
    BF_CHECK(!err.empty());
  }

  {
    bf::SafetensorsStore lone;
    std::string err;
    if (!lone.open(dir + "/lone.safetensors", err)) {
      std::fprintf(stderr, "lone open: %s\n", err.c_str());
      return 1;
    }
    BF_CHECK(lone.shard_count() == 1);
    BF_CHECK(lone.tensor_count() == 1);
    BF_CHECK(lone.find("embed.weight") == nullptr);
    const bf::TensorView* t = lone.find("lone.weight");
    BF_CHECK(t != nullptr);
    BF_CHECK(t->dtype == bf::DType::F32);
    BF_CHECK(t->shape.size() == 1 && t->shape[0] == 1);
    BF_CHECK(t->nbytes == 4);
    BF_CHECK(t->data != nullptr);
    BF_CHECK(std::memcmp(t->data, lone_payload.data(), 4) == 0);
    BF_CHECK(lone.config().hidden_size == 2048);

    bf::SafetensorsStore moved = std::move(lone);
    BF_CHECK(moved.find("lone.weight") != nullptr);
    BF_CHECK(moved.shard_count() == 1);
    BF_CHECK(lone.find("lone.weight") == nullptr);
  }

  {
    bf::SafetensorsStore store;
    std::string err;
    if (!store.open(dir, err)) {
      std::fprintf(stderr, "dir open: %s\n", err.c_str());
      return 1;
    }
    BF_CHECK(store.shard_count() == 2);
    BF_CHECK(store.tensor_count() == 4);

    const bf::TensorView* embed = store.find("embed.weight");
    BF_CHECK(embed != nullptr);
    BF_CHECK(embed->name == "embed.weight");
    BF_CHECK(embed->dtype == bf::DType::F32);
    BF_CHECK(embed->shape.size() == 2 && embed->shape[0] == 2 && embed->shape[1] == 2);
    BF_CHECK(embed->nbytes == 16);
    BF_CHECK(std::memcmp(embed->data, shard1.data(), 16) == 0);

    const bf::TensorView* norm = store.find("norm.weight");
    BF_CHECK(norm != nullptr);
    BF_CHECK(norm->dtype == bf::DType::BF16);
    BF_CHECK(norm->shape.size() == 1 && norm->shape[0] == 1);
    BF_CHECK(norm->nbytes == 2);
    BF_CHECK(norm->data[0] == 0x80 && norm->data[1] == 0x3F);

    const bf::TensorView* head = store.find("lm_head.weight");
    BF_CHECK(head != nullptr);
    BF_CHECK(head->dtype == bf::DType::I8);
    BF_CHECK(head->shape.size() == 1 && head->shape[0] == 4);
    BF_CHECK(head->nbytes == 4);
    BF_CHECK(std::memcmp(head->data, shard2.data(), 4) == 0);

    const bf::TensorView* gate = store.find("gate.weight");
    BF_CHECK(gate != nullptr);
    BF_CHECK(gate->dtype == bf::DType::F8_E4M3);
    BF_CHECK(gate->nbytes == 1);
    BF_CHECK(gate->data[0] == 0x7E);
    BF_CHECK(store.find("missing.weight") == nullptr);

    const bf::RuntimeModelConfig& cfg = store.config();
    BF_CHECK(cfg.hidden_size == 2048);
    BF_CHECK(cfg.vocab_size == 248320);
    BF_CHECK(cfg.num_hidden_layers == 40);
    BF_CHECK(cfg.num_attention_heads == 16);
    BF_CHECK(cfg.num_key_value_heads == 2);
    BF_CHECK(cfg.head_dim == 256);
    BF_CHECK(cfg.linear_num_key_heads == 16);
    BF_CHECK(cfg.linear_num_value_heads == 32);
    BF_CHECK(cfg.linear_key_head_dim == 128);
    BF_CHECK(cfg.linear_value_head_dim == 128);
    BF_CHECK(cfg.linear_conv_kernel_dim == 4);
    BF_CHECK(cfg.hc_count == 4);
    BF_CHECK(cfg.hc_lowrank == 256);
    BF_CHECK(cfg.indexer_n_heads == 8);
    BF_CHECK(cfg.indexer_kv_heads == 2);
    BF_CHECK(cfg.indexer_head_dim == 128);
    BF_CHECK(cfg.indexer_budget == 64);
    BF_CHECK(cfg.indexer_compress_ratio == 4);
    BF_CHECK(cfg.num_experts == 256);
    BF_CHECK(cfg.num_experts_per_tok == 8);
    BF_CHECK(cfg.moe_intermediate_size == 512);
    BF_CHECK(cfg.shared_expert_intermediate_size == 512);
    BF_CHECK(near(cfg.rms_norm_eps, 1e-6));
    BF_CHECK(near(cfg.rope_theta, 1000000.0));
    BF_CHECK(near(cfg.partial_rotary_factor, 0.5));
    BF_CHECK(cfg.eos_token_id == 258);
    BF_CHECK(cfg.bos_token_id == 256);
    BF_CHECK(cfg.ple_layer_ids.size() == 3);
    BF_CHECK(cfg.ple_layer_ids[0] == 1 && cfg.ple_layer_ids[1] == 5 && cfg.ple_layer_ids[2] == 9);
    BF_CHECK(cfg.ple_conv_kernel_size == 4);
    BF_CHECK(cfg.ngram_size == 3);
    BF_CHECK(cfg.heads_per_ngram == 16);
    BF_CHECK(cfg.split_ngram_parts == 2);
    BF_CHECK(cfg.layer_types.size() == 2);
    BF_CHECK(cfg.layer_types[0] == "linear_attention");
    BF_CHECK(cfg.layer_types[1] == "full_attention");
  }

  {
    bf::BpeTokenizer tok;
    std::string err;
    if (!tok.load(dir, err)) {
      std::fprintf(stderr, "tok load: %s\n", err.c_str());
      return 1;
    }
    require_ids(tok, "A", {65});
    require_ids(tok, " ", {32});
    require_ids(tok, "he", {300});
    require_ids(tok, "hel", {301});
    require_ids(tok, "hell", {302});
    require_ids(tok, "hello", {303});
    BF_CHECK(tok.decode_token(303) == "hello");
    BF_CHECK(tok.decode_token(32) == " ");
    BF_CHECK(tok.decode_token(257) == "<|im_start|>");
    BF_CHECK(tok.is_eos(258));
    BF_CHECK(tok.is_eos(256));
    BF_CHECK(!tok.is_eos(257));
    BF_CHECK(!tok.is_eos(303));

    std::vector<uint32_t> raw = tok.encode("<|im_start|>", false);
    BF_CHECK(raw.size() != 1 || raw[0] != 257);
    require_ids(tok, "<|im_start|>", {257});
    require_ids(tok, "<|im_start|>hello<|im_end|>", {257, 303, 258});

    std::vector<uint32_t> custom = tok.encode("A<|custom|>B", true);
    BF_CHECK(custom.size() == 3 && custom[0] == 65 && custom[1] == 261 && custom[2] == 66);
    BF_CHECK(tok.decode(custom.data(), custom.size(), true) == "A<|custom|>B");

    std::vector<uint32_t> skipped = tok.encode("A<|im_end|>B", true);
    BF_CHECK(tok.decode(skipped.data(), skipped.size(), true) == "AB");
    BF_CHECK(tok.decode(skipped.data(), skipped.size(), false) == "A<|im_end|>B");

    const std::string samples[] = {
        "",
        "Hello, world! 123",
        "it's a test",
        "café",
        "hello world",
        std::string("\x00\x01\xff", 3),
    };
    std::string all(256, '\0');
    for (int i = 0; i < 256; ++i) all[static_cast<size_t>(i)] = static_cast<char>(i);
    for (const std::string& text : samples) {
      std::vector<uint32_t> ids = tok.encode(text, true);
      std::string back = tok.decode(ids.data(), ids.size(), false);
      if (back != text) {
        std::fprintf(stderr, "roundtrip mismatch len %zu -> %zu\n", text.size(), back.size());
        std::exit(1);
      }
    }
    std::vector<uint32_t> all_ids = tok.encode(all, true);
    BF_CHECK(tok.decode(all_ids.data(), all_ids.size(), false) == all);

    const std::string chat = tok.format_qwen4_chat("You are helpful.", "Hi", false);
    BF_CHECK(chat ==
             "<|im_start|>system\nYou are helpful.<|im_end|>\n"
             "<|im_start|>user\nHi<|im_end|>\n"
             "<|im_start|>assistant\n"
             "<think>\n\n</think>\n\n");
    const std::string chat_think = tok.format_qwen4_chat("S", "U", true);
    BF_CHECK(chat_think ==
             "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
             "<|im_start|>assistant\n");
    BF_CHECK(chat_think.find("<think>") == std::string::npos);
    std::vector<uint32_t> chat_ids = tok.encode(chat, true);
    BF_CHECK(tok.decode(chat_ids.data(), chat_ids.size(), false) == chat);
    bool saw_eos = false;
    for (uint32_t id : chat_ids) {
      if (tok.is_eos(id)) saw_eos = true;
    }
    BF_CHECK(saw_eos);

    bf::BpeTokenizer from_file;
    if (!from_file.load(dir + "/tokenizer.json", err)) {
      std::fprintf(stderr, "file load: %s\n", err.c_str());
      return 1;
    }
    require_ids(from_file, "hello", {303});

    bf::BpeTokenizer from_compat;
    if (!from_compat.load(compat, err)) {
      std::fprintf(stderr, "compat load: %s\n", err.c_str());
      return 1;
    }
    require_ids(from_compat, "hello", {303});
    BF_CHECK(from_compat.is_eos(258));
  }

  if (!model_dir.empty()) {
    int rc = bench(model_dir);
    if (rc != 0) return rc;
  }
  std::puts("PASS");
  return 0;
}
