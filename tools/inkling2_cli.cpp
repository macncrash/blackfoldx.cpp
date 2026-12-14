#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "blackfold/inkling2_engine.hpp"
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
  bf::inkling2::Inkling2EngineOptions opts{};
  bf::inkling2::Inkling2GenerateParams params{};
  std::string prompt = "What is 37 * 43? Reply with just the number.";
  std::string system_prompt;
  std::string image_path;
  double effort = 0.0;
  bool raw_prompt = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) opts.model_dir = argv[++i];
    else if (a == "--device" && i + 1 < argc) opts.device_id = std::atoi(argv[++i]);
    else if (a == "--max-ctx" && i + 1 < argc) opts.max_ctx = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--prompt-chunk" && i + 1 < argc) opts.max_prompt_rows = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--max-tokens" && i + 1 < argc) params.max_tokens = std::atoi(argv[++i]);
    else if (a == "--temp" && i + 1 < argc) params.temperature = std::strtof(argv[++i], nullptr);
    else if (a == "--effort" && i + 1 < argc) effort = std::strtod(argv[++i], nullptr);
    else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    else if (a == "--system" && i + 1 < argc) system_prompt = argv[++i];
    else if (a == "--image" && i + 1 < argc) image_path = argv[++i];
    else if (a == "--raw") raw_prompt = true;
    else if (a == "--use-nccl") opts.use_nccl = true;
    else if (a == "--q8-attn") opts.q8_attn = true;
    else if (a == "--no-vision") opts.use_vision = false;
    else if (a == "--no-graphs") opts.use_graphs = false;
    else if (a == "--no-dspark") opts.use_dspark = false;
    else if (a == "--draft-depth" && i + 1 < argc) opts.draft_depth = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--tp-rank" && i + 1 < argc) opts.rank = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--tp-world" && i + 1 < argc) opts.world = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--tp-master" && i + 1 < argc) opts.tp_master = argv[++i];
    else if (a == "--tp-port" && i + 1 < argc) opts.tp_port = static_cast<uint16_t>(std::atoi(argv[++i]));
    else if (a == "--rdma" && i + 1 < argc) opts.rdma_devices = split_csv(argv[++i]);
  }

  if (opts.model_dir.empty()) {
    std::cerr << "usage: blackfold-inkling2-cli --model DIR [--prompt STR] [--max-tokens 128]\n"
                 "       [--max-ctx 32768] [--effort 0.0] [--no-graphs]\n"
                 "       [--tp-rank 0] [--tp-world 1] [--tp-master IP] [--tp-port 29630] [--rdma dev1,dev2]\n";
    return 2;
  }

  bf::inkling2::Inkling2Engine engine;
  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  if (!engine.load(opts, err)) {
    std::cerr << "engine load failed: " << err << "\n";
    return 1;
  }
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cerr << "rank " << opts.rank << "/" << opts.world << " loaded in " << load_s << " s\n";

  if (opts.world > 1u && opts.rank != 0u) {
    if (!engine.run_follower_loop(err)) {
      std::cerr << "follower error: " << err << "\n";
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

  std::vector<int32_t> ids;
  std::vector<uint16_t> vis_embeds;
  if (!image_path.empty()) {
    std::ifstream ifs(image_path, std::ios::binary);
    if (!ifs) {
      std::cerr << "cannot open image: " << image_path << "\n";
      engine.send_shutdown();
      return 1;
    }
    std::vector<uint8_t> img_bytes((std::istreambuf_iterator<char>(ifs)),
                                   std::istreambuf_iterator<char>());
    bf::inkling2::EncodedInkling2Image enc{};
    if (!engine.encode_image(img_bytes.data(), img_bytes.size(), enc, err)) {
      std::cerr << "encode_image failed: " << err << "\n";
      engine.send_shutdown();
      return 1;
    }
    vis_embeds = std::move(enc.embeds_bf16);
    std::ostringstream pre;
    if (!system_prompt.empty()) {
      pre << "<|message_system|><|content_text|>" << system_prompt << "<|end_message|>";
    }
    pre << "<|message_system|><|content_text|>Thinking effort level: ";
    if (effort <= 0.0) pre << "0";
    else pre << effort;
    pre << "<|end_message|><|message_user|><|content_image|>";
    for (uint32_t t : tok.encode(pre.str(), true)) ids.push_back(static_cast<int32_t>(t));
    for (uint32_t k = 0; k < enc.tokens(); ++k) ids.push_back(bf::inkling2::kImageTokenId);
    const std::string post =
        "<|end_message|><|message_user|><|content_text|>" + prompt + "<|end_message|>";
    for (uint32_t t : tok.encode(post, true)) ids.push_back(static_cast<int32_t>(t));
    std::cerr << "encoded image " << enc.rows << "x" << enc.cols << " (" << enc.tokens()
              << " vision tokens), total prompt tokens: " << ids.size() << "\n";
  } else {
    const std::string formatted =
        raw_prompt ? prompt : bf::inkling2::Inkling2Engine::format_chat_prompt(system_prompt, prompt, effort);
    const auto u_ids = tok.encode(formatted, true);
    ids.resize(u_ids.size());
    for (size_t i = 0; i < u_ids.size(); ++i) ids[i] = static_cast<int32_t>(u_ids[i]);
    std::cerr << "prompt tokens: " << ids.size() << "\n";
  }

  std::vector<int32_t> out_ids;
  bf::inkling2::Inkling2GenerateStats stats{};
  auto on_tok = [&](int32_t id) -> bool {
    const std::string piece = tok.decode_token(static_cast<uint32_t>(id));
    std::cout << piece << std::flush;
    return true;
  };
  const bool ok = vis_embeds.empty()
                      ? engine.generate(ids, params, out_ids, stats, on_tok, err)
                      : engine.generate_multimodal(ids, vis_embeds, params, out_ids, stats, on_tok, err);
  if (!ok) {
    std::cerr << "\ngenerate failed: " << err << "\n";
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
            << " ms, " << dec_tps << " tok/s) | eos=" << (stats.hit_eos ? 1 : 0);
  if (stats.draft_rounds > 0) {
    const double avg_acc = static_cast<double>(stats.draft_accepted) / static_cast<double>(stats.draft_rounds);
    std::cerr << " | dspark=" << stats.draft_accepted << "/" << stats.draft_rounds
              << " (+" << avg_acc << " draft/round, " << (avg_acc + 1.0) << " tok/round)";
  }
  std::cerr << "\n";
  engine.send_shutdown();
  return 0;
}
