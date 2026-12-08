// M1 standalone Qwen4-35B-A3B greedy decode & timing CLI on Blackwell GPUs.
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "blackfold/qwen4_engine.hpp"
#include "blackfold/tokenizer.hpp"

int main(int argc, char** argv) {
  std::string model_dir;
  std::string prompt = "Write a concise Python function implementing iterative binary search.";
  std::string system_prompt = "You are a helpful assistant.";
  int max_tokens = 64;
  int max_ctx = 4096;
  int top_k = 0;
  bool thinking = false;
  bool use_w8a16 = true;
  bool use_graph = true;
  bool zero_copy_ple = true;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    else if (a == "--system" && i + 1 < argc) system_prompt = argv[++i];
    else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
    else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
    else if (a == "--top-k" && i + 1 < argc) top_k = std::atoi(argv[++i]);
    else if (a == "--thinking") thinking = true;
    else if (a == "--no-w8a16") use_w8a16 = false;
    else if (a == "--no-graph") use_graph = false;
    else if (a == "--no-zero-copy-ple") zero_copy_ple = false;
    else if (a == "-h" || a == "--help") {
      std::fprintf(stderr,
                   "usage: blackfold-qwen4-cli --model DIR [--prompt TEXT] [--max-tokens 64] "
                   "[--max-ctx 4096] [--top-k 0] [--thinking] [--no-w8a16] [--no-graph] [--no-zero-copy-ple]\n");
      return 0;
    }
  }
  if (model_dir.empty()) {
    std::fprintf(stderr, "error: --model DIR is required\n");
    return 1;
  }

  bf::BpeTokenizer tok;
  std::string err;
  if (!tok.load(model_dir, err)) {
    std::fprintf(stderr, "tokenizer load failed: %s\n", err.c_str());
    return 1;
  }

  bf::Qwen4Engine engine;
  bf::Qwen4EngineOptions opts;
  opts.max_ctx = max_ctx;
  opts.override_top_k = top_k;
  opts.quantize_w8a16 = use_w8a16;
  opts.use_cuda_graph = use_graph;
  opts.zero_copy_ple = zero_copy_ple;
  if (!engine.load(model_dir, opts, err)) {
    std::fprintf(stderr, "engine load failed: %s\n", err.c_str());
    return 1;
  }

  const auto& st0 = engine.stats();
  std::fprintf(stderr,
               "loaded Qwen4-35B-A3B (top_k=%d, w8a16=%d, graph=%d [%.1fms], ple_zc=%d) in %.2f s "
               "| weights=%.2f GiB | state+kv=%.2f GiB\n",
               engine.top_k(), use_w8a16 ? 1 : 0, st0.cuda_graph_active ? 1 : 0,
               st0.graph_capture_ms, st0.ple_zero_copy_active ? 1 : 0, st0.load_ms / 1000.0,
               static_cast<double>(st0.device_weight_bytes) / (1024.0 * 1024.0 * 1024.0),
               static_cast<double>(st0.device_kv_bytes) / (1024.0 * 1024.0 * 1024.0));

  std::string chat = tok.format_qwen4_chat(system_prompt, prompt, thinking);
  std::vector<uint32_t> ids = tok.encode(chat, true);
  std::fprintf(stderr, "prompt tokens: %zu\n", ids.size());

  std::vector<uint32_t> out_ids;
  if (!engine.generate_greedy(
          ids, max_tokens,
          [&](uint32_t tid) {
            std::string piece = tok.decode_token(tid);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            return true;
          },
          out_ids, err)) {
    std::fprintf(stderr, "\ngeneration failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("\n");

  const auto& st = engine.stats();
  double prefill_tps = st.prefill_ms > 0 ? (st.prompt_tokens * 1000.0 / st.prefill_ms) : 0.0;
  double decode_tps =
      (st.generated_tokens > 1 && st.decode_ms > 0)
          ? ((st.generated_tokens - 1) * 1000.0 / st.decode_ms)
          : 0.0;
  std::fprintf(stderr,
               "prefill: %d tok in %.1f ms (%.1f tok/s) | decode: %d tok in %.1f ms (%.2f tok/s)\n",
               st.prompt_tokens, st.prefill_ms, prefill_tps, st.generated_tokens, st.decode_ms,
               decode_tps);
  std::fprintf(stderr, "first_16_ids=");
  for (size_t i = 0; i < std::min<size_t>(16, out_ids.size()); ++i) {
    std::fprintf(stderr, "%s%u", i ? "," : "", out_ids[i]);
  }
  std::fprintf(stderr, "\n");
  return 0;
}
