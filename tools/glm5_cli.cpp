#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "blackfold/glm5_engine.hpp"
#include "blackfold/tokenizer.hpp"

namespace {

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  bf::glm5::Glm5EngineOptions opts{};
  bf::glm5::Glm5GenerateParams params{};
  std::string prompt = "What is 37 * 43? Reply with just the number.";
  std::string system_prompt;
  bool thinking = false;
  bool raw_prompt = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) opts.model_dir = argv[++i];
    else if (a == "--drafter" && i + 1 < argc) opts.drafter_dir = argv[++i];
    else if (a == "--max-ctx" && i + 1 < argc) opts.max_ctx = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--prompt-chunk" && i + 1 < argc) opts.max_prompt_rows = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--max-tokens" && i + 1 < argc) params.max_tokens = std::atoi(argv[++i]);
    else if (a == "--temp" && i + 1 < argc) params.temperature = std::strtof(argv[++i], nullptr);
    else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    else if (a == "--system" && i + 1 < argc) system_prompt = argv[++i];
    else if (a == "--thinking") thinking = true;
    else if (a == "--raw") raw_prompt = true;
    else if (a == "--bf16-kv") opts.fp8_kv = false;
    else if (a == "--no-graphs") opts.use_graphs = false;
    else if (a == "--tp-rank" && i + 1 < argc) opts.rank = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--tp-world" && i + 1 < argc) opts.world = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--tp-master" && i + 1 < argc) opts.tp_master = argv[++i];
    else if (a == "--tp-port" && i + 1 < argc) opts.tp_port = static_cast<uint16_t>(std::atoi(argv[++i]));
    else if (a == "--rdma" && i + 1 < argc) opts.rdma_devices = split_csv(argv[++i]);
  }

  if (opts.model_dir.empty()) {
    std::cerr << "usage: blackfold-glm5-cli --model DIR [--max-ctx 1048576] [--bf16-kv]\n"
                 "       [--tp-rank 0] [--tp-world 2] [--tp-master IP] [--tp-port 29640] [--rdma dev]\n";
    return 2;
  }

  bf::glm5::Glm5Engine engine;
  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  if (!engine.load(opts, err)) {
    std::cerr << "glm5 load failed: " << err << "\n";
    return 1;
  }
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cerr << "glm5 rank " << opts.rank << "/" << opts.world << " loaded in " << load_s << " s\n";

  if (opts.world > 1u && opts.rank != 0u) {
    if (!engine.run_follower_loop(err)) {
      std::cerr << "glm5 follower error: " << err << "\n";
      return 1;
    }
    return 0;
  }

  bf::BpeTokenizer tok;
  if (!tok.load(opts.model_dir, err)) {
    std::cerr << "tokenizer load failed: " << err << "\n";
    engine.send_shutdown();
    return 1;
  }

  const std::string formatted =
      raw_prompt ? prompt : bf::glm5::Glm5Engine::format_chat_prompt(system_prompt, prompt, thinking);
  const auto u_ids = tok.encode(formatted, true);
  std::vector<int32_t> ids(u_ids.size());
  for (size_t i = 0; i < u_ids.size(); ++i) ids[i] = static_cast<int32_t>(u_ids[i]);
  std::cerr << "prompt tokens: " << ids.size() << "\n";

  std::vector<int32_t> out_ids;
  bf::glm5::Glm5GenerateStats stats{};
  auto on_tok = [&](int32_t id) -> bool {
    std::cout << tok.decode_token(static_cast<uint32_t>(id)) << std::flush;
    return true;
  };
  if (!engine.generate(ids, params, out_ids, stats, on_tok, err)) {
    std::cerr << "\nglm5 generate failed: " << err << "\n";
    engine.send_shutdown();
    return 1;
  }
  std::cout << "\n";
  const double pf_tps = stats.prefill_ms > 0 ? (stats.prompt_tokens * 1000.0 / stats.prefill_ms) : 0.0;
  const double dec_tps =
      (stats.decode_ms > 0 && stats.generated_tokens > 1)
          ? ((stats.generated_tokens - 1) * 1000.0 / stats.decode_ms)
          : 0.0;
  std::cerr << "[stats] prompt=" << stats.prompt_tokens << " (" << stats.prefill_ms << " ms, "
            << pf_tps << " tok/s) | gen=" << stats.generated_tokens << " (" << stats.decode_ms
            << " ms, " << dec_tps << " tok/s) | eos=" << (stats.hit_eos ? 1 : 0) << "\n";
  engine.send_shutdown();
  return 0;
}
