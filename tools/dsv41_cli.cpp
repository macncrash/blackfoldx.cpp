#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "blackfold/dsv41_engine.hpp"
#include "blackfold/tokenizer.hpp"

namespace {

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos < s.size()) {
    size_t c = s.find(',', pos);
    std::string tok = (c == std::string::npos) ? s.substr(pos) : s.substr(pos, c - pos);
    if (!tok.empty()) out.push_back(tok);
    if (c == std::string::npos) break;
    pos = c + 1;
  }
  return out;
}

std::string format_deepseek_prompt(const std::string& user_text, bool thinking) {
  std::string out = "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
  out += "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
  out += user_text;
  out += "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";
  if (!thinking) out += "</think>";
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  bf::dsv41::Dsv41EngineOptions opts;
  opts.rdma_devices = {"rocep1s0f1", "roceP2p1s0f1"};

  std::string prompt = "Write a concise C++20 lock-free ring buffer with atomic head and tail.";
  int max_tokens = 256;
  bool bench4 = false;
  bool thinking = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--rank") opts.rank = static_cast<uint32_t>(std::atoi(next().c_str()));
    else if (a == "--world") opts.world = static_cast<uint32_t>(std::atoi(next().c_str()));
    else if (a == "--master") opts.master_host = next();
    else if (a == "--port") opts.master_port = static_cast<uint16_t>(std::atoi(next().c_str()));
    else if (a == "--model") opts.model_dir = next();
    else if (a == "--cache") opts.cache_dir = next();
    else if (a == "--kit") opts.kit_dir = next();
    else if (a == "--engram") opts.engram_dir = next();
    else if (a == "--token-map") opts.token_map_path = next();
    else if (a == "--rdma") opts.rdma_devices = split_csv(next());
    else if (a == "--pool-cap") opts.pool_cap = static_cast<size_t>(std::strtoull(next().c_str(), nullptr, 10));
    else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
    else if (a == "--prompt") prompt = next();
    else if (a == "--bench4") bench4 = true;
    else if (a == "--thinking") thinking = true;
    else if (a == "--no-dspark") opts.use_dspark = false;
    else if (a == "--no-graphs") opts.use_graphs = false;
    else if (a == "--no-side") opts.use_side_stream = false;
  }

  bf::dsv41::DeepSeekV41Engine eng;
  std::string err;
  if (!eng.load(opts, err)) {
    std::fprintf(stderr, "LOAD FAIL (rank %u): %s\n", opts.rank, err.c_str());
    return 1;
  }

  if (opts.rank != 0) {
    if (!eng.run_follower_loop(err)) {
      std::fprintf(stderr, "FOLLOWER ERROR: %s\n", err.c_str());
      return 1;
    }
    return 0;
  }

  bf::BpeTokenizer tok;
  if (!tok.load(opts.model_dir, err)) {
    std::fprintf(stderr, "TOKENIZER LOAD FAIL: %s\n", err.c_str());
    eng.send_shutdown();
    return 1;
  }

  struct Case {
    std::string name;
    std::string prompt;
  };
  std::vector<Case> cases;
  if (bench4) {
    cases = {
        {"code", "Write a fast Python implementation of a Red-Black Tree with insert, delete, and search methods, plus brief docstrings."},
        {"math", "Prove that there are infinitely many prime numbers of the form 4k + 3, then compute the first ten such primes and their sum."},
        {"prose", "Write a vivid 200-word essay explaining how deep-sea hydrothermal vents sustain chemosynthetic ecosystems without sunlight."},
        {"struct", "Output a valid JSON array of 8 European capitals, each with keys: city, country, population_millions, river, and founded_year."},
    };
  } else {
    cases = {{"prompt", prompt}};
  }

  double sum_tok_s = 0.0;
  int n_done = 0;

  for (const auto& c : cases) {
    const std::string formatted = format_deepseek_prompt(c.prompt, thinking);
    auto u_ids = tok.encode(formatted, true);
    std::vector<int32_t> p_ids;
    p_ids.reserve(u_ids.size());
    for (uint32_t id : u_ids) p_ids.push_back(static_cast<int32_t>(id));

    bf::dsv41::Dsv41GenerateParams gp;
    gp.max_tokens = max_tokens;
    gp.temperature = 0.0f;
    gp.stop_token_ids = {static_cast<int32_t>(eng.config().eos)};

    std::vector<int32_t> out_ids;
    bf::dsv41::Dsv41GenerateStats st;
    if (!eng.generate(p_ids, gp, out_ids, st, nullptr, err)) {
      std::fprintf(stderr, "GEN FAIL [%s]: %s\n", c.name.c_str(), err.c_str());
      eng.send_shutdown();
      return 1;
    }

    std::vector<uint32_t> u_out;
    u_out.reserve(out_ids.size());
    for (int32_t id : out_ids) u_out.push_back(static_cast<uint32_t>(id));
    std::string text = tok.decode(u_out.data(), u_out.size(), true);

    const double decode_tok_s = (st.decode_ms > 0.0 && st.generated_tokens > 1)
                                    ? (static_cast<double>(st.generated_tokens - 1) * 1000.0 / st.decode_ms)
                                    : 0.0;
    const double wall_tok_s = (st.total_ms > 0.0)
                                  ? (static_cast<double>(st.generated_tokens) * 1000.0 / st.total_ms)
                                  : 0.0;
    const double accept_per_round =
        (st.verify_rounds > 0) ? (static_cast<double>(st.generated_tokens) / st.verify_rounds) : 0.0;
    const double draft_acc_rate =
        (st.draft_proposed > 0) ? (100.0 * st.draft_accepted / st.draft_proposed) : 0.0;

    std::printf(
        "\n=== [%s] prompt=%zu gen=%zu rounds=%zu tok/round=%.2f draft_acc=%.1f%% "
        "prefill=%.1fms decode=%.1fms (%.2f tok/s) wall=%.1fms (%.2f tok/s) ===\n",
        c.name.c_str(), st.prompt_tokens, st.generated_tokens, st.verify_rounds, accept_per_round,
        draft_acc_rate, st.prefill_ms, st.decode_ms, decode_tok_s, st.total_ms, wall_tok_s);
    std::printf("%s\n", text.substr(0, 600).c_str());
    std::fflush(stdout);

    sum_tok_s += wall_tok_s;
    ++n_done;
  }

  if (bench4 && n_done > 0) {
    std::printf("\nBENCH4_MEAN_WALL_TOK_S=%.2f\n", sum_tok_s / n_done);
  }

  eng.send_shutdown();
  return 0;
}
