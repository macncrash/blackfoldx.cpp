#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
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

std::string hex_decode(const std::string& hex) {
  std::string out;
  out.reserve(hex.size() / 2);
  auto nib = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return 0;
  };
  for (size_t i = 0; i + 1 < hex.size(); i += 2) {
    out.push_back(static_cast<char>((nib(hex[i]) << 4) | nib(hex[i + 1])));
  }
  return out;
}

std::vector<std::string> split_tab(const std::string& line) {
  std::vector<std::string> cols;
  size_t start = 0;
  while (true) {
    const size_t pos = line.find('\t', start);
    if (pos == std::string::npos) {
      cols.push_back(line.substr(start));
      break;
    }
    cols.push_back(line.substr(start, pos - start));
    start = pos + 1;
  }
  return cols;
}

std::vector<int32_t> parse_int_csv(const std::string& s) {
  std::vector<int32_t> out;
  if (s.empty() || s == "-") return out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(std::atoi(item.c_str()));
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
  std::string dump_hidden_batch;
  std::string out_hidden_prefix;
  std::string eval_logprobs_file;
  std::string out_logprobs_file;
  int eval_top_k = 64;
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
    else if (a == "--dump-hidden-batch" && i + 1 < argc) dump_hidden_batch = argv[++i];
    else if (a == "--out-hidden" && i + 1 < argc) out_hidden_prefix = argv[++i];
    else if (a == "--eval-logprobs" && i + 1 < argc) eval_logprobs_file = argv[++i];
    else if (a == "--out-logprobs" && i + 1 < argc) out_logprobs_file = argv[++i];
    else if (a == "--top-k" && i + 1 < argc) eval_top_k = std::atoi(argv[++i]);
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

  // Batch hidden-state dump mode: TSV lines of `<effort>\t<hex_utf8_prompt>\n`
  if (!dump_hidden_batch.empty()) {
    if (out_hidden_prefix.empty()) {
      std::cerr << "--dump-hidden-batch requires --out-hidden PREFIX\n";
      engine.send_shutdown();
      return 2;
    }
    std::ifstream ifs(dump_hidden_batch);
    if (!ifs) {
      std::cerr << "cannot open " << dump_hidden_batch << "\n";
      engine.send_shutdown();
      return 1;
    }
    std::ofstream f_pre(out_hidden_prefix + ".pre_mlp.f32", std::ios::binary);
    std::ofstream f_post(out_hidden_prefix + ".post_layer.f32", std::ios::binary);
    std::ofstream f_fin(out_hidden_prefix + ".final.f32", std::ios::binary);
    if (!f_pre || !f_post || !f_fin) {
      std::cerr << "cannot open output hidden files at " << out_hidden_prefix << "\n";
      engine.send_shutdown();
      return 1;
    }
    std::string line;
    size_t count = 0;
    const auto tb0 = std::chrono::steady_clock::now();
    std::vector<float> pre_mlp, post_layer, fin;
    while (std::getline(ifs, line)) {
      if (line.empty()) continue;
      auto cols = split_tab(line);
      if (cols.size() < 2) continue;
      const double eff = std::strtod(cols[0].c_str(), nullptr);
      const std::string text = hex_decode(cols[1]);
      const std::string formatted =
          bf::inkling2::Inkling2Engine::format_chat_prompt(system_prompt, text, eff);
      const auto u_ids = tok.encode(formatted, true);
      std::vector<int32_t> ids(u_ids.size());
      for (size_t i = 0; i < u_ids.size(); ++i) ids[i] = static_cast<int32_t>(u_ids[i]);
      if (!engine.dump_prompt_hiddens(ids, pre_mlp, post_layer, fin, err)) {
        std::cerr << "dump_prompt_hiddens failed at row " << count << ": " << err << "\n";
        engine.send_shutdown();
        return 1;
      }
      f_pre.write(reinterpret_cast<const char*>(pre_mlp.data()),
                  static_cast<std::streamsize>(pre_mlp.size() * sizeof(float)));
      f_post.write(reinterpret_cast<const char*>(post_layer.data()),
                   static_cast<std::streamsize>(post_layer.size() * sizeof(float)));
      f_fin.write(reinterpret_cast<const char*>(fin.data()),
                  static_cast<std::streamsize>(fin.size() * sizeof(float)));
      ++count;
      if (count % 64 == 0) {
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
        std::cerr << "[dump-hidden] " << count << " prompts in " << dt << " s\n";
      }
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
    std::ofstream f_meta(out_hidden_prefix + ".meta.json");
    f_meta << "{\"n\":" << count << ",\"num_layers\":" << engine.config().num_hidden_layers
           << ",\"hidden_size\":" << engine.config().hidden_size
           << ",\"elapsed_s\":" << dt << "}\n";
    std::cerr << "[dump-hidden] DONE " << count << " prompts in " << dt << " s\n";
    engine.send_shutdown();
    return 0;
  }

  // Exact teacher-forced logprobs mode for Seq-KL:
  // TSV lines: `<id>\t<effort>\t<hex_utf8_prompt>\t<gen_max_tokens>\t<target_ids_csv_or_->\t<query_ids_semicolon_csv_or_->`
  if (!eval_logprobs_file.empty()) {
    if (out_logprobs_file.empty()) {
      std::cerr << "--eval-logprobs requires --out-logprobs FILE\n";
      engine.send_shutdown();
      return 2;
    }
    std::ifstream ifs(eval_logprobs_file);
    std::ofstream ofs(out_logprobs_file);
    if (!ifs || !ofs) {
      std::cerr << "cannot open eval-logprobs input/output files\n";
      engine.send_shutdown();
      return 1;
    }
    ofs << std::fixed << std::setprecision(6);
    std::string line;
    size_t count = 0;
    const auto tb0 = std::chrono::steady_clock::now();
    while (std::getline(ifs, line)) {
      if (line.empty()) continue;
      auto cols = split_tab(line);
      if (cols.size() < 6) continue;
      const std::string& row_id = cols[0];
      const double eff = std::strtod(cols[1].c_str(), nullptr);
      const std::string text = hex_decode(cols[2]);
      const int gen_max = std::atoi(cols[3].c_str());
      std::vector<int32_t> target_ids = parse_int_csv(cols[4]);

      const std::string formatted =
          bf::inkling2::Inkling2Engine::format_chat_prompt(system_prompt, text, eff);
      const auto u_ids = tok.encode(formatted, true);
      std::vector<int32_t> prompt_ids(u_ids.size());
      for (size_t i = 0; i < u_ids.size(); ++i) prompt_ids[i] = static_cast<int32_t>(u_ids[i]);

      if (target_ids.empty()) {
        bf::inkling2::Inkling2GenerateParams gp{};
        gp.max_tokens = gen_max > 0 ? gen_max : 64;
        gp.temperature = 0.0f;
        bf::inkling2::Inkling2GenerateStats st{};
        if (!engine.generate(prompt_ids, gp, target_ids, st, [](int32_t) { return true; }, err)) {
          std::cerr << "generate failed at row " << row_id << ": " << err << "\n";
          engine.send_shutdown();
          return 1;
        }
        if (target_ids.empty()) continue;
      }

      std::vector<std::vector<int32_t>> query_ids;
      if (!cols[5].empty() && cols[5] != "-") {
        std::stringstream ss(cols[5]);
        std::string seg;
        while (std::getline(ss, seg, ';')) {
          query_ids.push_back(parse_int_csv(seg));
        }
      }

      std::vector<float> t_logp, ent;
      std::vector<std::vector<int32_t>> top_ids;
      std::vector<std::vector<float>> top_logp, q_logp;
      if (!engine.eval_teacher_forced_logits(prompt_ids, target_ids, query_ids,
                                             t_logp, ent, top_ids, top_logp, q_logp,
                                             eval_top_k, err)) {
        std::cerr << "eval_teacher_forced_logits failed at row " << row_id << ": " << err << "\n";
        engine.send_shutdown();
        return 1;
      }

      ofs << "{\"id\":\"" << row_id << "\",\"n_prompt\":" << prompt_ids.size()
          << ",\"target_ids\":[";
      for (size_t i = 0; i < target_ids.size(); ++i) ofs << (i ? "," : "") << target_ids[i];
      ofs << "],\"target_logp\":[";
      for (size_t i = 0; i < t_logp.size(); ++i) ofs << (i ? "," : "") << t_logp[i];
      ofs << "],\"entropy\":[";
      for (size_t i = 0; i < ent.size(); ++i) ofs << (i ? "," : "") << ent[i];
      ofs << "]";
      if (eval_top_k > 0) {
        ofs << ",\"top_ids\":[";
        for (size_t t = 0; t < top_ids.size(); ++t) {
          ofs << (t ? ",[" : "[");
          for (size_t k = 0; k < top_ids[t].size(); ++k) ofs << (k ? "," : "") << top_ids[t][k];
          ofs << "]";
        }
        ofs << "],\"top_logp\":[";
        for (size_t t = 0; t < top_logp.size(); ++t) {
          ofs << (t ? ",[" : "[");
          for (size_t k = 0; k < top_logp[t].size(); ++k) ofs << (k ? "," : "") << top_logp[t][k];
          ofs << "]";
        }
        ofs << "]";
      }
      if (!query_ids.empty()) {
        ofs << ",\"query_logp\":[";
        for (size_t t = 0; t < q_logp.size(); ++t) {
          ofs << (t ? ",[" : "[");
          for (size_t k = 0; k < q_logp[t].size(); ++k) ofs << (k ? "," : "") << q_logp[t][k];
          ofs << "]";
        }
        ofs << "]";
      }
      ofs << "}\n";
      ++count;
    }
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count();
    std::cerr << "[eval-logprobs] DONE " << count << " rows in " << dt << " s\n";
    engine.send_shutdown();
    return 0;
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
