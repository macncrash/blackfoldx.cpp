// Standalone Qwen4-35B-A3B greedy & DFlash2 speculative decode CLI on Blackwell GPUs.
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "blackfold/qwen4_engine.hpp"
#include "blackfold/tokenizer.hpp"

int main(int argc, char** argv) {
  std::string model_dir;
  std::string drafter_dir;
  std::string shortlist_file;
  std::string tap_mode = "hc_mix_next";
  std::string prompt = "Write a concise Python function implementing iterative binary search.";
  std::string system_prompt = "You are a helpful assistant.";
  int max_tokens = 64;
  int max_ctx = 4096;
  int top_k = 0;
  int moe_gpu_layers = -1;
  int draft_block = 0;
  int shortlist_size = 65536;
  bool thinking = false;
  bool use_w8a16 = true;
  bool use_w4a16_dense = false;
  bool use_w4a16_draft = false;
  bool use_w4a16_draft_explicit = false;
  bool use_adaptive_w = true;
  bool use_graph = true;
  bool zero_copy_ple = false;
  bool enable_vision = true;
  bool bench_4cat = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--drafter" && i + 1 < argc) drafter_dir = argv[++i];
    else if (a == "--draft-block" && i + 1 < argc) draft_block = std::atoi(argv[++i]);
    else if (a == "--shortlist" && i + 1 < argc) shortlist_size = std::atoi(argv[++i]);
    else if (a == "--shortlist-file" && i + 1 < argc) shortlist_file = argv[++i];
    else if (a == "--tap-mode" && i + 1 < argc) tap_mode = argv[++i];
    else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    else if (a == "--system" && i + 1 < argc) system_prompt = argv[++i];
    else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
    else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
    else if (a == "--top-k" && i + 1 < argc) top_k = std::atoi(argv[++i]);
    else if (a == "--moe-gpu-layers" && i + 1 < argc) moe_gpu_layers = std::atoi(argv[++i]);
    else if (a == "--thinking") thinking = true;
    else if (a == "--w4a16-dense") use_w4a16_dense = true;
    else if (a == "--w4a16-draft") { use_w4a16_draft = true; use_w4a16_draft_explicit = true; }
    else if (a == "--no-w4a16-draft") { use_w4a16_draft = false; use_w4a16_draft_explicit = true; }
    else if (a == "--no-adaptive-w") use_adaptive_w = false;
    else if (a == "--no-w8a16") use_w8a16 = false;
    else if (a == "--no-graph") use_graph = false;
    else if (a == "--zero-copy-ple") zero_copy_ple = true;
    else if (a == "--no-zero-copy-ple") zero_copy_ple = false;
    else if (a == "--no-vision") enable_vision = false;
    else if (a == "--bench-4cat") bench_4cat = true;
    else if (a == "-h" || a == "--help") {
      std::fprintf(stderr,
                   "usage: blackfold-qwen4-cli --model DIR [--drafter DIR] [--draft-block 8] "
                   "[--shortlist 65536] [--tap-mode hc_mix_next|hc_mix_same|mean_after] "
                   "[--w4a16-dense] [--no-w4a16-draft] [--no-adaptive-w] "
                   "[--prompt TEXT] [--max-tokens 64] [--max-ctx 4096] [--top-k 0] "
                   "[--thinking] [--no-w8a16] [--no-graph]\n");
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
  opts.moe_gpu_layers = moe_gpu_layers;
  opts.quantize_w8a16 = use_w8a16;
  opts.quantize_w4a16_dense = use_w4a16_dense;
  opts.quantize_w4a16_draft = use_w4a16_draft_explicit ? use_w4a16_draft : use_w4a16_dense;
  opts.adaptive_w = use_adaptive_w;
  opts.use_cuda_graph = use_graph;
  opts.zero_copy_ple = zero_copy_ple;
  opts.enable_vision = enable_vision;
  opts.drafter_dir = drafter_dir;
  opts.draft_block_size = draft_block;
  opts.draft_shortlist_size = shortlist_size;
  opts.draft_shortlist_file = shortlist_file;
  opts.tap_mode = tap_mode;
  if (!engine.load(model_dir, opts, err)) {
    std::fprintf(stderr, "engine load failed: %s\n", err.c_str());
    return 1;
  }

  const auto& st0 = engine.stats();
  std::fprintf(stderr,
               "loaded Qwen4-35B-A3B (top_k=%d, w8a16=%d, graph=%d, dflash2=%d, spec_graph=%d, "
               "shortlist=%d, tap=%s [graph=%.1fms]) in %.2f s (load_ms=%.1f) "
               "| vram_weights=%.2f GiB | host_offload=%.2f GiB (moe_gpu=%d/%d) | state+kv=%.2f GiB\n",
               engine.top_k(), use_w8a16 ? 1 : 0, st0.cuda_graph_active ? 1 : 0,
               st0.dflash2_active ? 1 : 0, st0.spec_graph_active ? 1 : 0,
               st0.draft_shortlist_active ? shortlist_size : 0, tap_mode.c_str(),
               st0.graph_capture_ms, st0.load_ms / 1000.0, st0.load_ms,
               static_cast<double>(st0.device_weight_bytes) / (1024.0 * 1024.0 * 1024.0),
               static_cast<double>(st0.host_offload_weight_bytes) / (1024.0 * 1024.0 * 1024.0),
               st0.moe_gpu_layers_active, st0.moe_gpu_layers_active + st0.moe_offload_layers,
               static_cast<double>(st0.device_kv_bytes) / (1024.0 * 1024.0 * 1024.0));

  struct BenchCase {
    std::string label;
    std::string prompt;
  };
  std::vector<BenchCase> cases;
  if (bench_4cat) {
    cases = {
        {"code", "Write a concise Python function implementing iterative binary search with docstring and edge-case handling."},
        {"math", "Prove by mathematical induction that the sum of the first n odd positive integers equals n^2."},
        {"struct", "Return a JSON object with keys 'language', 'paradigm', 'year', and 'features' (a list of 4 strings) describing Rust."},
        {"prose", "Write a vivid two-paragraph description of a coastal lighthouse during an autumn storm."},
    };
  } else {
    cases = {{"single", prompt}};
  }

  double sum_decode_tps = 0.0;
  int n_decode = 0;
  for (size_t ci = 0; ci < cases.size(); ++ci) {
    if (ci > 0) engine.reset();
    std::string chat = tok.format_qwen4_chat(system_prompt, cases[ci].prompt, thinking);
    std::vector<uint32_t> ids = tok.encode(chat, true);
    std::fprintf(stderr, "\n=== [%s] prompt tokens: %zu ===\n", cases[ci].label.c_str(), ids.size());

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
    if (decode_tps > 0.0) {
      sum_decode_tps += decode_tps;
      ++n_decode;
    }
    std::fprintf(stderr,
                 "[%s] prefill: %d tok in %.1f ms (%.1f tok/s) | decode: %d tok in %.1f ms (%.2f tok/s)\n",
                 cases[ci].label.c_str(), st.prompt_tokens, st.prefill_ms, prefill_tps,
                 st.generated_tokens, st.decode_ms, decode_tps);
    if (st.dflash2_active && st.spec_rounds > 0) {
      std::fprintf(stderr, "[%s] speculative: rounds=%d accepted=%d avg_accept=%.3f\n",
                   cases[ci].label.c_str(), st.spec_rounds, st.spec_accepted_tokens, st.spec_avg_accept);
    }
    std::fprintf(stderr, "[%s] out_ids=", cases[ci].label.c_str());
    for (size_t i = 0; i < out_ids.size(); ++i) {
      std::fprintf(stderr, "%s%u", i ? "," : "", out_ids[i]);
    }
    std::fprintf(stderr, "\n");
  }
  if (cases.size() > 1 && n_decode > 0) {
    std::fprintf(stderr, "\n=== 4-CAT MEAN decode: %.2f tok/s (%d categories) ===\n",
                 sum_decode_tps / n_decode, n_decode);
  }
  return 0;
}
