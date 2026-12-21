#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 16);
  for (unsigned char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", c);
      out += buf;
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  return out;
}

bool extract_json_str(const std::string& line, const std::string& key, std::string& val) {
  const std::string pat = "\"" + key + "\"";
  size_t p = line.find(pat);
  if (p == std::string::npos) return false;
  p = line.find(':', p + pat.size());
  if (p == std::string::npos) return false;
  ++p;
  while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
  if (p >= line.size() || line[p] != '"') return false;
  ++p;
  val.clear();
  while (p < line.size()) {
    char c = line[p++];
    if (c == '"') return true;
    if (c == '\\' && p < line.size()) {
      char e = line[p++];
      if (e == 'n') val.push_back('\n');
      else if (e == 'r') val.push_back('\r');
      else if (e == 't') val.push_back('\t');
      else if (e == '"' || e == '\\' || e == '/') val.push_back(e);
      else if (e == 'u' && p + 4 <= line.size()) {
        unsigned int cp = static_cast<unsigned int>(std::strtoul(line.substr(p, 4).c_str(), nullptr, 16));
        p += 4;
        if (cp < 0x80) {
          val.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
          val.push_back(static_cast<char>(0xC0 | (cp >> 6)));
          val.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
          val.push_back(static_cast<char>(0xE0 | (cp >> 12)));
          val.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
          val.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
      } else {
        val.push_back(e);
      }
    } else {
      val.push_back(c);
    }
  }
  return false;
}

bool extract_json_bool(const std::string& line, const std::string& key, bool def_val) {
  const std::string pat = "\"" + key + "\"";
  size_t p = line.find(pat);
  if (p == std::string::npos) return def_val;
  p = line.find(':', p + pat.size());
  if (p == std::string::npos) return def_val;
  ++p;
  while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
  if (line.compare(p, 4, "true") == 0) return true;
  if (line.compare(p, 5, "false") == 0) return false;
  return def_val;
}

int extract_json_int(const std::string& line, const std::string& key, int def_val) {
  const std::string pat = "\"" + key + "\"";
  size_t p = line.find(pat);
  if (p == std::string::npos) return def_val;
  p = line.find(':', p + pat.size());
  if (p == std::string::npos) return def_val;
  ++p;
  while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
  if (p >= line.size() || (!(line[p] >= '0' && line[p] <= '9') && line[p] != '-')) return def_val;
  return std::atoi(line.c_str() + p);
}

bool run_eval_logprobs_file(bf::glm5::Glm5Engine& engine, const std::string& eval_in,
                            const std::string& eval_out, std::string& err) {
  std::ifstream fin(eval_in, std::ios::binary);
  if (!fin) { err = "cannot open " + eval_in; return false; }
  uint32_t n_seq = 0, topk = 64;
  fin.read(reinterpret_cast<char*>(&n_seq), 4);
  fin.read(reinterpret_cast<char*>(&topk), 4);
  std::ofstream fout(eval_out, std::ios::binary | std::ios::trunc);
  if (!fout) { err = "cannot create " + eval_out; return false; }
  const uint32_t magic = 0x4C504456u;
  fout.write(reinterpret_cast<const char*>(&magic), 4);
  fout.write(reinterpret_cast<const char*>(&n_seq), 4);
  fout.write(reinterpret_cast<const char*>(&topk), 4);

  auto te = std::chrono::steady_clock::now();
  for (uint32_t s = 0; s < n_seq; ++s) {
    uint32_t plen = 0, tlen = 0;
    fin.read(reinterpret_cast<char*>(&plen), 4);
    fin.read(reinterpret_cast<char*>(&tlen), 4);
    std::vector<int32_t> tokens(tlen);
    fin.read(reinterpret_cast<char*>(tokens.data()),
             static_cast<std::streamsize>(tlen * sizeof(int32_t)));
    std::vector<int32_t> ids;
    std::vector<float> vals, lse, tlp;
    if (!engine.eval_teacher_forced_logits(tokens, plen, topk, ids, vals, lse, tlp, err)) {
      return false;
    }
    const uint32_t n_eval = static_cast<uint32_t>(lse.size());
    fout.write(reinterpret_cast<const char*>(&n_eval), 4);
    fout.write(reinterpret_cast<const char*>(ids.data()),
               static_cast<std::streamsize>(ids.size() * sizeof(int32_t)));
    fout.write(reinterpret_cast<const char*>(vals.data()),
               static_cast<std::streamsize>(vals.size() * sizeof(float)));
    fout.write(reinterpret_cast<const char*>(lse.data()),
               static_cast<std::streamsize>(lse.size() * sizeof(float)));
    fout.write(reinterpret_cast<const char*>(tlp.data()),
               static_cast<std::streamsize>(tlp.size() * sizeof(float)));
    if ((s + 1) % 10 == 0 || s + 1 == n_seq) {
      double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - te).count();
      std::fprintf(stderr, "eval_logprobs: %u/%u (%.1f s)\n", s + 1, n_seq, sec);
    }
  }
  fout.close();
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  bf::glm5::Glm5EngineOptions opts{};
  bf::glm5::Glm5GenerateParams params{};
  std::string prompt = "What is 37 * 43? Reply with just the number.";
  std::string system_prompt;
  bool thinking = false;
  bool raw_prompt = false;
  std::string dump_in, dump_out;
  std::string eval_in, eval_out, kl_bin_out;
  std::string batch_in, batch_out;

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
    else if (a == "--no-prefix-cache") opts.prefix_cache = false;
    else if (a == "--tp-rank" && i + 1 < argc) opts.rank = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--tp-world" && i + 1 < argc) opts.world = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--tp-master" && i + 1 < argc) opts.tp_master = argv[++i];
    else if (a == "--tp-port" && i + 1 < argc) opts.tp_port = static_cast<uint16_t>(std::atoi(argv[++i]));
    else if (a == "--rdma" && i + 1 < argc) opts.rdma_devices = split_csv(argv[++i]);
    else if (a == "--device" && i + 1 < argc) opts.device_id = std::atoi(argv[++i]);
    else if (a == "--use-nccl") opts.use_nccl = true;
    else if (a == "--dump-hidden-batch" && i + 1 < argc) dump_in = argv[++i];
    else if (a == "--dump-hidden-out" && i + 1 < argc) dump_out = argv[++i];
    else if (a == "--eval-logprobs" && i + 1 < argc) eval_in = argv[++i];
    else if (a == "--eval-logprobs-out" && i + 1 < argc) eval_out = argv[++i];
    else if (a == "--kl-bin-out" && i + 1 < argc) kl_bin_out = argv[++i];
    else if (a == "--batch-generate" && i + 1 < argc) batch_in = argv[++i];
    else if (a == "--batch-out" && i + 1 < argc) batch_out = argv[++i];
  }

  if (opts.model_dir.empty()) {
    std::cerr << "usage: blackfold-glm5-cli --model DIR [--drafter DIR] [--max-ctx 65536]\n"
                 "       [--tp-rank 0] [--tp-world 2] [--tp-master IP] [--tp-port 29640] [--rdma dev]\n"
                 "       [--dump-hidden-batch IN.jsonl --dump-hidden-out OUT.bin]\n"
                 "       [--eval-logprobs IN.bin --eval-logprobs-out OUT.bin]\n"
                 "       [--batch-generate IN.jsonl --batch-out OUT.jsonl [--kl-bin-out KL.bin --eval-logprobs-out LP.bin]]\n";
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

  bool ran_batch_mode = false;

  // Mode 1: Dump last-token hidden states across all 46 layers + final RMSNorm
  if (!dump_in.empty()) {
    ran_batch_mode = true;
    if (dump_out.empty()) {
      std::cerr << "--dump-hidden-out is required\n";
      engine.send_shutdown();
      return 2;
    }
    std::ifstream fin(dump_in);
    if (!fin) { std::cerr << "cannot open " << dump_in << "\n"; engine.send_shutdown(); return 1; }
    struct Item { std::string prompt; bool think; bool raw; };
    std::vector<Item> items;
    std::string line;
    while (std::getline(fin, line)) {
      if (line.empty()) continue;
      std::string p;
      if (!extract_json_str(line, "prompt", p)) continue;
      items.push_back({p, extract_json_bool(line, "thinking", thinking),
                       extract_json_bool(line, "raw", false)});
    }
    std::ofstream fout(dump_out, std::ios::binary | std::ios::trunc);
    if (!fout) { std::cerr << "cannot create " << dump_out << "\n"; engine.send_shutdown(); return 1; }
    const uint32_t magic = 0x48445356u;
    const uint32_t n_prompts = static_cast<uint32_t>(items.size());
    const uint32_t n_layers = engine.config().num_hidden_layers;
    const uint32_t hidden = engine.config().hidden_size;
    fout.write(reinterpret_cast<const char*>(&magic), 4);
    fout.write(reinterpret_cast<const char*>(&n_prompts), 4);
    fout.write(reinterpret_cast<const char*>(&n_layers), 4);
    fout.write(reinterpret_cast<const char*>(&hidden), 4);

    auto td = std::chrono::steady_clock::now();
    std::vector<float> lh, fh;
    for (size_t i = 0; i < items.size(); ++i) {
      const std::string formatted =
          items[i].raw ? items[i].prompt
                       : bf::glm5::Glm5Engine::format_chat_prompt(system_prompt, items[i].prompt, items[i].think);
      auto u_ids = tok.encode(formatted, true);
      std::vector<int32_t> p_ids(u_ids.size());
      for (size_t k = 0; k < u_ids.size(); ++k) p_ids[k] = static_cast<int32_t>(u_ids[k]);
      if (!engine.dump_prompt_hiddens(p_ids, lh, fh, err)) {
        std::cerr << "DUMP FAIL [" << i << "]: " << err << "\n";
        engine.send_shutdown();
        return 1;
      }
      fout.write(reinterpret_cast<const char*>(lh.data()),
                 static_cast<std::streamsize>(lh.size() * sizeof(float)));
      fout.write(reinterpret_cast<const char*>(fh.data()),
                 static_cast<std::streamsize>(fh.size() * sizeof(float)));
      if ((i + 1) % 32 == 0 || i + 1 == items.size()) {
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count();
        std::fprintf(stderr, "dump_hiddens: %zu/%zu (%.1f s)\n", i + 1, items.size(), sec);
      }
    }
    fout.close();
  }

  // Mode 2 (pre-batch): Exact teacher-forced logprobs when --eval-logprobs IN.bin is provided
  if (!eval_in.empty()) {
    ran_batch_mode = true;
    if (eval_out.empty()) {
      std::cerr << "--eval-logprobs-out is required\n";
      engine.send_shutdown();
      return 2;
    }
    if (!run_eval_logprobs_file(engine, eval_in, eval_out, err)) {
      std::cerr << "EVAL LOGPROBS FAIL: " << err << "\n";
      engine.send_shutdown();
      return 1;
    }
  }

  // Mode 3: Batch JSONL generation (optionally building --kl-bin-out and evaluating logprobs inline)
  if (!batch_in.empty()) {
    ran_batch_mode = true;
    if (batch_out.empty()) {
      std::cerr << "--batch-out is required\n";
      engine.send_shutdown();
      return 2;
    }
    std::ifstream fin(batch_in);
    if (!fin) { std::cerr << "cannot open " << batch_in << "\n"; engine.send_shutdown(); return 1; }
    std::ofstream fout(batch_out, std::ios::trunc);
    if (!fout) { std::cerr << "cannot create " << batch_out << "\n"; engine.send_shutdown(); return 1; }
    struct KlSeq { std::vector<int32_t> pids; std::vector<int32_t> oids; };
    std::vector<KlSeq> kl_seqs;

    auto tb = std::chrono::steady_clock::now();
    std::string line;
    size_t idx = 0;
    while (std::getline(fin, line)) {
      if (line.empty()) continue;
      std::string id = std::to_string(idx);
      std::string p;
      extract_json_str(line, "id", id);
      if (!extract_json_str(line, "prompt", p)) continue;
      const bool th = extract_json_bool(line, "thinking", thinking);
      const bool rw = extract_json_bool(line, "raw", false);
      const int mt = extract_json_int(line, "max_tokens", params.max_tokens);

      const std::string formatted =
          rw ? p : bf::glm5::Glm5Engine::format_chat_prompt(system_prompt, p, th);
      auto u_ids = tok.encode(formatted, true);
      std::vector<int32_t> p_ids(u_ids.size());
      for (size_t k = 0; k < u_ids.size(); ++k) p_ids[k] = static_cast<int32_t>(u_ids[k]);

      bf::glm5::Glm5GenerateParams gp = params;
      gp.max_tokens = mt;
      gp.temperature = 0.0f;

      std::vector<int32_t> out_ids;
      bf::glm5::Glm5GenerateStats st{};
      if (!engine.generate(p_ids, gp, out_ids, st, nullptr, err)) {
        std::cerr << "BATCH GEN FAIL [" << id << "]: " << err << "\n";
        engine.send_shutdown();
        return 1;
      }
      if (id.compare(0, 3, "kl_") == 0 && out_ids.size() >= 4) {
        kl_seqs.push_back({p_ids, out_ids});
      }
      std::vector<uint32_t> u_out(out_ids.size());
      for (size_t k = 0; k < out_ids.size(); ++k) u_out[k] = static_cast<uint32_t>(out_ids[k]);
      std::string text = tok.decode(u_out.data(), u_out.size(), true);
      const double wall_tok_s =
          (st.total_ms > 0.0) ? (static_cast<double>(st.generated_tokens) * 1000.0 / st.total_ms) : 0.0;

      fout << "{\"id\":\"" << json_escape(id) << "\",\"response\":\"" << json_escape(text)
           << "\",\"prompt_tokens\":" << st.prompt_tokens << ",\"gen_tokens\":" << st.generated_tokens
           << ",\"hit_eos\":" << (st.hit_eos ? "true" : "false")
           << ",\"tok_s\":" << wall_tok_s << ",\"prompt_ids\":[";
      for (size_t j = 0; j < p_ids.size(); ++j) { if (j) fout << ','; fout << p_ids[j]; }
      fout << "],\"out_ids\":[";
      for (size_t j = 0; j < out_ids.size(); ++j) { if (j) fout << ','; fout << out_ids[j]; }
      fout << "]}\n";
      fout.flush();
      ++idx;
      if (idx % 20 == 0) {
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
        std::fprintf(stderr, "batch_generate: %zu done (%.1f s, last %.1f tok/s)\n", idx, sec, wall_tok_s);
      }
    }
    fout.close();

    if (!kl_bin_out.empty() && !kl_seqs.empty()) {
      std::ofstream fkl(kl_bin_out, std::ios::binary | std::ios::trunc);
      const uint32_t nseq = static_cast<uint32_t>(kl_seqs.size());
      const uint32_t topk = 64;
      fkl.write(reinterpret_cast<const char*>(&nseq), 4);
      fkl.write(reinterpret_cast<const char*>(&topk), 4);
      for (const auto& ks : kl_seqs) {
        const uint32_t pl = static_cast<uint32_t>(ks.pids.size());
        const uint32_t tl = static_cast<uint32_t>(ks.pids.size() + ks.oids.size());
        fkl.write(reinterpret_cast<const char*>(&pl), 4);
        fkl.write(reinterpret_cast<const char*>(&tl), 4);
        fkl.write(reinterpret_cast<const char*>(ks.pids.data()), static_cast<std::streamsize>(ks.pids.size() * 4));
        fkl.write(reinterpret_cast<const char*>(ks.oids.data()), static_cast<std::streamsize>(ks.oids.size() * 4));
      }
      fkl.close();
      std::fprintf(stderr, "wrote %s (%u kl sequences)\n", kl_bin_out.c_str(), nseq);
      if (eval_in.empty() && !eval_out.empty()) {
        if (!run_eval_logprobs_file(engine, kl_bin_out, eval_out, err)) {
          std::cerr << "INLINE EVAL LOGPROBS FAIL: " << err << "\n";
          engine.send_shutdown();
          return 1;
        }
      }
    }
  }

  if (ran_batch_mode) {
    engine.send_shutdown();
    return 0;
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
