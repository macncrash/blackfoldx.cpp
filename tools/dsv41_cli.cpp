#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

}  // namespace

int main(int argc, char** argv) {
  bf::dsv41::Dsv41EngineOptions opts;
  opts.rdma_devices = {"rocep1s0f1", "roceP2p1s0f1"};

  std::string prompt = "Write a concise C++20 lock-free ring buffer with atomic head and tail.";
  int max_tokens = 256;
  bool bench4 = false;
  bool thinking = false;
  std::string dump_in, dump_out;
  std::string eval_in, eval_out;
  std::string batch_in, batch_out;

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
    else if (a == "--dump-hidden-batch") dump_in = next();
    else if (a == "--dump-hidden-out") dump_out = next();
    else if (a == "--eval-logprobs") eval_in = next();
    else if (a == "--eval-logprobs-out") eval_out = next();
    else if (a == "--batch-generate") batch_in = next();
    else if (a == "--batch-out") batch_out = next();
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

  // Mode 1: Dump last-token hidden states across all 40 layers + final collapse_norm
  if (!dump_in.empty()) {
    if (dump_out.empty()) {
      std::fprintf(stderr, "--dump-hidden-out is required\n");
      eng.send_shutdown();
      return 2;
    }
    std::ifstream fin(dump_in);
    if (!fin) {
      std::fprintf(stderr, "cannot open %s\n", dump_in.c_str());
      eng.send_shutdown();
      return 1;
    }
    struct Item {
      std::string prompt;
      bool think;
      bool raw;
    };
    std::vector<Item> items;
    std::string line;
    while (std::getline(fin, line)) {
      if (line.empty()) continue;
      std::string p;
      if (extract_json_str(line, "prompt", p)) {
        bool th = extract_json_bool(line, "thinking", thinking);
        bool rw = extract_json_bool(line, "raw", false);
        items.push_back({std::move(p), th, rw});
      }
    }
    std::ofstream fout(dump_out, std::ios::binary | std::ios::trunc);
    if (!fout) {
      std::fprintf(stderr, "cannot create %s\n", dump_out.c_str());
      eng.send_shutdown();
      return 1;
    }
    const uint32_t magic = 0x48445356u;
    const uint32_t n_prompts = static_cast<uint32_t>(items.size());
    const uint32_t n_layers = static_cast<uint32_t>(eng.config().layers);
    const uint32_t hidden = static_cast<uint32_t>(eng.config().hidden);
    fout.write(reinterpret_cast<const char*>(&magic), 4);
    fout.write(reinterpret_cast<const char*>(&n_prompts), 4);
    fout.write(reinterpret_cast<const char*>(&n_layers), 4);
    fout.write(reinterpret_cast<const char*>(&hidden), 4);

    auto t0 = std::chrono::steady_clock::now();
    std::vector<float> lh, fh;
    for (size_t i = 0; i < items.size(); ++i) {
      const std::string formatted =
          items[i].raw ? items[i].prompt : format_deepseek_prompt(items[i].prompt, items[i].think);
      auto u_ids = tok.encode(formatted, true);
      std::vector<int32_t> p_ids;
      p_ids.reserve(u_ids.size());
      for (uint32_t id : u_ids) p_ids.push_back(static_cast<int32_t>(id));
      if (!eng.dump_prompt_hiddens(p_ids, lh, fh, err)) {
        std::fprintf(stderr, "DUMP FAIL [%zu]: %s\n", i, err.c_str());
        eng.send_shutdown();
        return 1;
      }
      fout.write(reinterpret_cast<const char*>(lh.data()),
                 static_cast<std::streamsize>(lh.size() * sizeof(float)));
      fout.write(reinterpret_cast<const char*>(fh.data()),
                 static_cast<std::streamsize>(fh.size() * sizeof(float)));
      if ((i + 1) % 32 == 0 || i + 1 == items.size()) {
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "dump_hiddens: %zu/%zu (%.1f s)\n", i + 1, items.size(), sec);
      }
    }
    fout.close();
    eng.send_shutdown();
    return 0;
  }

  // Mode 2: Exact teacher-forced top-K logprobs / Seq-KL evaluation
  if (!eval_in.empty()) {
    if (eval_out.empty()) {
      std::fprintf(stderr, "--eval-logprobs-out is required\n");
      eng.send_shutdown();
      return 2;
    }
    std::ifstream fin(eval_in, std::ios::binary);
    if (!fin) {
      std::fprintf(stderr, "cannot open %s\n", eval_in.c_str());
      eng.send_shutdown();
      return 1;
    }
    uint32_t n_seq = 0, topk = 64;
    fin.read(reinterpret_cast<char*>(&n_seq), 4);
    fin.read(reinterpret_cast<char*>(&topk), 4);

    std::ofstream fout(eval_out, std::ios::binary | std::ios::trunc);
    if (!fout) {
      std::fprintf(stderr, "cannot create %s\n", eval_out.c_str());
      eng.send_shutdown();
      return 1;
    }
    const uint32_t magic = 0x4C504456u;
    fout.write(reinterpret_cast<const char*>(&magic), 4);
    fout.write(reinterpret_cast<const char*>(&n_seq), 4);
    fout.write(reinterpret_cast<const char*>(&topk), 4);

    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t s = 0; s < n_seq; ++s) {
      uint32_t plen = 0, tlen = 0;
      fin.read(reinterpret_cast<char*>(&plen), 4);
      fin.read(reinterpret_cast<char*>(&tlen), 4);
      std::vector<int32_t> tokens(tlen);
      fin.read(reinterpret_cast<char*>(tokens.data()),
               static_cast<std::streamsize>(tlen * sizeof(int32_t)));
      std::vector<int32_t> ids;
      std::vector<float> vals, lse, tlp;
      if (!eng.eval_teacher_forced_logits(tokens, plen, topk, ids, vals, lse, tlp, err)) {
        std::fprintf(stderr, "EVAL FAIL [%u]: %s\n", s, err.c_str());
        eng.send_shutdown();
        return 1;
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
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "eval_logprobs: %u/%u (%.1f s)\n", s + 1, n_seq, sec);
      }
    }
    fout.close();
    eng.send_shutdown();
    return 0;
  }

  // Mode 3: Batch JSONL generation for refusal & capability benchmarks
  if (!batch_in.empty()) {
    if (batch_out.empty()) {
      std::fprintf(stderr, "--batch-out is required\n");
      eng.send_shutdown();
      return 2;
    }
    std::ifstream fin(batch_in);
    if (!fin) {
      std::fprintf(stderr, "cannot open %s\n", batch_in.c_str());
      eng.send_shutdown();
      return 1;
    }
    std::ofstream fout(batch_out, std::ios::trunc);
    if (!fout) {
      std::fprintf(stderr, "cannot create %s\n", batch_out.c_str());
      eng.send_shutdown();
      return 1;
    }
    auto t0 = std::chrono::steady_clock::now();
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
      const int mt = extract_json_int(line, "max_tokens", max_tokens);

      const std::string formatted = rw ? p : format_deepseek_prompt(p, th);
      auto u_ids = tok.encode(formatted, true);
      std::vector<int32_t> p_ids;
      p_ids.reserve(u_ids.size());
      for (uint32_t tid : u_ids) p_ids.push_back(static_cast<int32_t>(tid));

      bf::dsv41::Dsv41GenerateParams gp;
      gp.max_tokens = mt;
      gp.temperature = 0.0f;
      gp.stop_token_ids = {static_cast<int32_t>(eng.config().eos)};

      std::vector<int32_t> out_ids;
      bf::dsv41::Dsv41GenerateStats st;
      if (!eng.generate(p_ids, gp, out_ids, st, nullptr, err)) {
        std::fprintf(stderr, "BATCH GEN FAIL [%s]: %s\n", id.c_str(), err.c_str());
        eng.send_shutdown();
        return 1;
      }
      std::vector<uint32_t> u_out;
      u_out.reserve(out_ids.size());
      for (int32_t tid : out_ids) u_out.push_back(static_cast<uint32_t>(tid));
      std::string text = tok.decode(u_out.data(), u_out.size(), true);
      const double wall_tok_s =
          (st.total_ms > 0.0) ? (static_cast<double>(st.generated_tokens) * 1000.0 / st.total_ms) : 0.0;

      fout << "{\"id\":\"" << json_escape(id) << "\",\"response\":\"" << json_escape(text)
           << "\",\"prompt_tokens\":" << st.prompt_tokens << ",\"gen_tokens\":" << st.generated_tokens
           << ",\"hit_eos\":" << (st.hit_eos ? "true" : "false")
           << ",\"tok_s\":" << wall_tok_s << ",\"prompt_ids\":[";
      for (size_t j = 0; j < p_ids.size(); ++j) {
        if (j) fout << ',';
        fout << p_ids[j];
      }
      fout << "],\"out_ids\":[";
      for (size_t j = 0; j < out_ids.size(); ++j) {
        if (j) fout << ',';
        fout << out_ids[j];
      }
      fout << "]}\n";
      fout.flush();
      ++idx;
      if (idx % 20 == 0) {
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "batch_generate: %zu done (%.1f s, last %.1f tok/s)\n", idx, sec,
                     wall_tok_s);
      }
    }
    fout.close();
    eng.send_shutdown();
    return 0;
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
