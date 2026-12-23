#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "blackfold/anthropic_api.hpp"
#include "blackfold/wire.hpp"

#define BF_CHECK(cond)                                                          \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__,   \
                   #cond);                                                      \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

namespace {

// Minimal standalone RFC 8259 JSON validator for verifying every emitted SSE
// and HTTP JSON response is 100% syntactically valid JSON.
struct TestJsonValidator {
  std::string_view s;
  size_t i = 0;

  void ws() {
    while (i < s.size() &&
           (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) {
      ++i;
    }
  }

  bool str() {
    ws();
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    while (i < s.size()) {
      const unsigned char c = static_cast<unsigned char>(s[i++]);
      if (c == '"') return true;
      if (c < 0x20u) return false;
      if (c == '\\') {
        if (i >= s.size()) return false;
        const char e = s[i++];
        if (e == 'u') {
          if (i + 4 > s.size()) return false;
          for (int k = 0; k < 4; ++k) {
            const char h = s[i++];
            const bool hex = (h >= '0' && h <= '9') ||
                             (h >= 'a' && h <= 'f') ||
                             (h >= 'A' && h <= 'F');
            if (!hex) return false;
          }
        } else if (e != '"' && e != '\\' && e != '/' && e != 'b' && e != 'f' &&
                   e != 'n' && e != 'r' && e != 't') {
          return false;
        }
      }
    }
    return false;
  }

  bool num() {
    ws();
    if (i < s.size() && s[i] == '-') ++i;
    if (i >= s.size()) return false;
    if (s[i] == '0') {
      ++i;
    } else if (s[i] >= '1' && s[i] <= '9') {
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    } else {
      return false;
    }
    if (i < s.size() && s[i] == '.') {
      ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
    }
    return true;
  }

  bool val(int depth = 0) {
    if (depth > 64) return false;
    ws();
    if (i >= s.size()) return false;
    const char c = s[i];
    if (c == '"') return str();
    if (c == '{') {
      ++i;
      ws();
      if (i < s.size() && s[i] == '}') {
        ++i;
        return true;
      }
      while (true) {
        if (!str()) return false;
        ws();
        if (i >= s.size() || s[i] != ':') return false;
        ++i;
        if (!val(depth + 1)) return false;
        ws();
        if (i < s.size() && s[i] == ',') {
          ++i;
          continue;
        }
        if (i < s.size() && s[i] == '}') {
          ++i;
          return true;
        }
        return false;
      }
    }
    if (c == '[') {
      ++i;
      ws();
      if (i < s.size() && s[i] == ']') {
        ++i;
        return true;
      }
      while (true) {
        if (!val(depth + 1)) return false;
        ws();
        if (i < s.size() && s[i] == ',') {
          ++i;
          continue;
        }
        if (i < s.size() && s[i] == ']') {
          ++i;
          return true;
        }
        return false;
      }
    }
    if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
    if (s.compare(i, 5, "false") == 0) { i += 5; return true; }
    if (s.compare(i, 4, "null") == 0) { i += 4; return true; }
    if (c == '-' || (c >= '0' && c <= '9')) return num();
    return false;
  }
};

bool is_valid_json(std::string_view s) {
  TestJsonValidator v{s, 0};
  if (!v.val()) return false;
  v.ws();
  return v.i == s.size();
}

struct SseFrame {
  std::string event;
  std::string data;
};

bool parse_sse_stream(std::string_view sse, std::vector<SseFrame>& frames) {
  frames.clear();
  size_t pos = 0;
  while (pos < sse.size()) {
    const size_t sep = sse.find("\n\n", pos);
    if (sep == std::string_view::npos) return false;
    const std::string_view block = sse.substr(pos, sep - pos);
    pos = sep + 2;

    const size_t nl = block.find('\n');
    if (nl == std::string_view::npos) return false;
    const std::string_view ev_line = block.substr(0, nl);
    const std::string_view data_line = block.substr(nl + 1);
    if (ev_line.substr(0, 7) != "event: ") return false;
    if (data_line.substr(0, 6) != "data: ") return false;

    SseFrame f;
    f.event.assign(ev_line.substr(7));
    f.data.assign(data_line.substr(6));
    if (!is_valid_json(f.data)) return false;
    frames.push_back(std::move(f));
  }
  return true;
}

struct CoalescedResult {
  std::string thinking;
  std::string text;
  std::vector<bf::StreamEvent> tools;
};

CoalescedResult run_parser(std::string_view input,
                           const std::vector<size_t>& chunk_sizes,
                           bool initial_in_think = false,
                           bool parse_tool_calls = true) {
  bf::StreamTagParser parser(initial_in_think, "toolu_bf_", parse_tool_calls);
  CoalescedResult res;
  auto consume = [&](const std::vector<bf::StreamEvent>& evs) {
    for (const auto& ev : evs) {
      if (ev.type == bf::StreamEventType::ThinkingDelta) {
        res.thinking += ev.text;
      } else if (ev.type == bf::StreamEventType::TextDelta) {
        res.text += ev.text;
      } else if (ev.type == bf::StreamEventType::ToolCall) {
        res.tools.push_back(ev);
      }
    }
  };

  size_t pos = 0;
  size_t ci = 0;
  while (pos < input.size()) {
    size_t n = chunk_sizes.empty() ? input.size() : chunk_sizes[ci % chunk_sizes.size()];
    if (n == 0) n = 1;
    if (pos + n > input.size()) n = input.size() - pos;
    consume(parser.feed(input.substr(pos, n)));
    pos += n;
    ++ci;
  }
  consume(parser.finish());
  return res;
}

int test_wire_sampling_header() {
  static_assert(sizeof(bf::FrameHeader) == 32u);
  static_assert(bf::kWireVersion == 1u);
  static_assert(bf::kSamplingHeaderBytes == 24u);
  static_assert(bf::wire_flags::kSampling == (1u << 6));

  // Round-trip valid sampling parameters.
  bf::SamplingWireHeader in{};
  in.temperature = 0.7f;
  in.top_p = 0.95f;
  in.top_k = 40;
  in.presence_penalty = 1.5f;
  in.seed = 0x1122334455667788ULL;

  const auto raw = bf::encode_sampling_header(in);
  BF_CHECK(raw.size() == 24u);

  bf::SamplingWireHeader out{};
  BF_CHECK(bf::decode_sampling_header(raw.data(), raw.size(), out));
  BF_CHECK(std::fabs(out.temperature - 0.7f) < 1e-6f);
  BF_CHECK(std::fabs(out.top_p - 0.95f) < 1e-6f);
  BF_CHECK(out.top_k == 40);
  BF_CHECK(std::fabs(out.presence_penalty - 1.5f) < 1e-6f);
  BF_CHECK(out.seed == 0x1122334455667788ULL);

  // Verify little-endian encoding of seed and top_k.
  BF_CHECK(raw[8] == 40 && raw[9] == 0 && raw[10] == 0 && raw[11] == 0);
  BF_CHECK(raw[16] == 0x88 && raw[23] == 0x11);

  // Verify short buffer & nullptr rejection.
  BF_CHECK(!bf::decode_sampling_header(nullptr, 24, out));
  BF_CHECK(!bf::decode_sampling_header(raw.data(), 0, out));
  BF_CHECK(!bf::decode_sampling_header(raw.data(), 23, out));

  // Verify NaN / Inf / negative / out-of-range sanitization.
  bf::SamplingWireHeader dirty{};
  dirty.temperature = std::numeric_limits<float>::quiet_NaN();
  dirty.top_p = std::numeric_limits<float>::infinity();
  dirty.top_k = -55;
  dirty.presence_penalty = -std::numeric_limits<float>::infinity();
  dirty.seed = 99;
  auto dirty_raw = bf::encode_sampling_header(dirty);
  BF_CHECK(bf::decode_sampling_header(dirty_raw.data(), dirty_raw.size(), out));
  BF_CHECK(out.temperature == 0.0f);
  BF_CHECK(out.top_p == 1.0f);
  BF_CHECK(out.top_k == 0);
  BF_CHECK(out.presence_penalty == 0.0f);
  BF_CHECK(out.seed == 99);

  // Extreme finite clamping.
  bf::SamplingWireHeader extreme{};
  extreme.temperature = 999.0f;
  extreme.top_p = -0.25f;
  extreme.top_k = 0;
  extreme.presence_penalty = 99.0f;
  auto ext_raw = bf::encode_sampling_header(extreme);
  BF_CHECK(bf::decode_sampling_header(ext_raw.data(), ext_raw.size(), out));
  BF_CHECK(out.temperature == 10.0f);
  BF_CHECK(out.top_p == 1.0f);
  BF_CHECK(out.top_k == 0);
  BF_CHECK(out.presence_penalty == 2.0f);

  // FrameHeader with kSampling flag round-trips cleanly.
  bf::FrameHeader fh{};
  fh.opcode = bf::Opcode::Req;
  fh.flags = bf::wire_flags::kText | bf::wire_flags::kSampling | bf::wire_flags::kReasoning;
  fh.payload_len = 24 + 100;
  auto fh_raw = bf::encode_header(fh);
  bf::FrameHeader fh_out{};
  BF_CHECK(bf::decode_header(fh_raw.data(), fh_out));
  BF_CHECK((fh_out.flags & bf::wire_flags::kSampling) != 0);
  BF_CHECK((fh_out.flags & bf::wire_flags::kText) != 0);
  BF_CHECK((fh_out.flags & bf::wire_flags::kReasoning) != 0);
  return 0;
}

int test_stream_tag_parser_basic_and_chunking() {
  const std::string full =
      "<think>Let me check <tool_call>{\"name\":\"ignored\"}</tool_call> and 1 < 2.</think>"
      "Sure, I will read both files.\n"
      "<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.cpp\"}}</tool_call>\n"
      "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"b.cpp\", \"lines\": 50}}\n</tool_call>";

  // Compare whole-buffer, 1-byte-at-a-time, and random chunk sizes.
  const CoalescedResult whole = run_parser(full, {});
  const CoalescedResult byte_by_byte = run_parser(full, {1});

  std::mt19937 rng(42);
  std::uniform_int_distribution<size_t> dist(1, 7);
  std::vector<size_t> rand_chunks;
  for (int i = 0; i < 64; ++i) rand_chunks.push_back(dist(rng));
  const CoalescedResult random_split = run_parser(full, rand_chunks);

  for (const CoalescedResult* r : {&whole, &byte_by_byte, &random_split}) {
    BF_CHECK(r->thinking == "Let me check <tool_call>{\"name\":\"ignored\"}</tool_call> and 1 < 2.");
    BF_CHECK(r->text == "Sure, I will read both files.\n");
    BF_CHECK(r->tools.size() == 2);
    BF_CHECK(r->tools[0].id == "toolu_bf_1");
    BF_CHECK(r->tools[0].name == "read_file");
    BF_CHECK(r->tools[0].arguments_json == "{\"path\": \"a.cpp\"}");
    BF_CHECK(r->tools[1].id == "toolu_bf_2");
    BF_CHECK(r->tools[1].name == "read_file");
    BF_CHECK(r->tools[1].arguments_json == "{\"path\": \"b.cpp\", \"lines\": 50}");
  }

  // Think block followed immediately by newline + tool_call (no spurious blank text).
  const std::string think_then_tool =
      "<think>Need weather.</think>\n\n<tool_call>{\"name\":\"weather\",\"arguments\":{\"city\":\"NYC\"}}</tool_call>\n";
  const CoalescedResult r2 = run_parser(think_then_tool, {1});
  BF_CHECK(r2.thinking == "Need weather.");
  BF_CHECK(r2.text.empty());
  BF_CHECK(r2.tools.size() == 1);
  BF_CHECK(r2.tools[0].name == "weather");
  BF_CHECK(r2.tools[0].arguments_json == "{\"city\":\"NYC\"}");

  // initial_in_think = true (prompt already ended with `<think>\n`).
  const std::string already_thinking = "step 1\nstep 2</think>Final answer!";
  const CoalescedResult r3 = run_parser(already_thinking, {1}, /*initial_in_think=*/true);
  BF_CHECK(r3.thinking == "step 1\nstep 2");
  BF_CHECK(r3.text == "Final answer!");
  BF_CHECK(r3.tools.empty());

  // Stringified arguments & omitted arguments.
  const std::string str_args =
      "<tool_call>{\"name\":\"ping\",\"arguments\":\"{\\\"host\\\":\\\"127.0.0.1\\\"}\"}</tool_call>"
      "<tool_call>{\"name\":\"status\"}</tool_call>";
  const CoalescedResult r4 = run_parser(str_args, {1});
  BF_CHECK(r4.tools.size() == 2);
  BF_CHECK(r4.tools[0].name == "ping");
  BF_CHECK(r4.tools[0].arguments_json == "{\"host\":\"127.0.0.1\"}");
  BF_CHECK(r4.tools[1].name == "status");
  BF_CHECK(r4.tools[1].arguments_json == "{}");

  return 0;
}

int test_stream_tag_parser_xml_and_edge_cases() {
  // Qwen XML-style tool call (multi-line & typed params).
  const std::string xml_tc =
      "<think>Call grep.</think>\n"
      "<tool_call>\n"
      "<function=grep_search>\n"
      "<parameter=query>\n"
      "FrameHeader\n"
      "</parameter>\n"
      "<parameter=max_results>\n"
      "25\n"
      "</parameter>\n"
      "<parameter=case_sensitive>\n"
      "true\n"
      "</parameter>\n"
      "<parameter=globs>\n"
      "[\"*.hpp\",\"*.cpp\"]\n"
      "</parameter>\n"
      "</function>\n"
      "</tool_call>";

  const CoalescedResult rx = run_parser(xml_tc, {1});
  BF_CHECK(rx.thinking == "Call grep.");
  BF_CHECK(rx.text.empty());
  BF_CHECK(rx.tools.size() == 1);
  BF_CHECK(rx.tools[0].name == "grep_search");
  BF_CHECK(is_valid_json(rx.tools[0].arguments_json));
  BF_CHECK(rx.tools[0].arguments_json ==
           "{\"query\":\"FrameHeader\",\"max_results\":25,\"case_sensitive\":true,\"globs\":[\"*.hpp\",\"*.cpp\"]}");

  // Single-line zero-param XML tool call.
  const CoalescedResult rx0 = run_parser("<tool_call><function=get_time></function></tool_call>", {1});
  BF_CHECK(rx0.tools.size() == 1);
  BF_CHECK(rx0.tools[0].name == "get_time");
  BF_CHECK(rx0.tools[0].arguments_json == "{}");

  // False-positive partial tag prefixes.
  const std::string false_pos = "<thinking>x</thinking> <t<think>real</think> <tool_c <tool_callx>";
  const CoalescedResult rfp = run_parser(false_pos, {1});
  BF_CHECK(rfp.thinking == "real");
  BF_CHECK(rfp.text == "<thinking>x</thinking> <t <tool_c <tool_callx>");
  BF_CHECK(rfp.tools.empty());

  // Unclosed <think> at EOS (with partial </thi at end).
  const CoalescedResult ru1 = run_parser("<think>still reasoning </thi", {1});
  BF_CHECK(ru1.thinking == "still reasoning </thi");
  BF_CHECK(ru1.text.empty());

  // Unclosed <tool_call> at EOS (flushes cleanly as text without dropping bytes).
  const CoalescedResult ru2 = run_parser("Hi <tool_call>{\"name\":\"cut_off\"", {1});
  BF_CHECK(ru2.tools.empty());
  BF_CHECK(ru2.text == "Hi <tool_call>{\"name\":\"cut_off\"");

  // Malformed JSON inside <tool_call> falls back cleanly to TextDelta.
  const std::string bad_tc = "Before <tool_call>{not valid json}</tool_call> After";
  const CoalescedResult rbad = run_parser(bad_tc, {1});
  BF_CHECK(rbad.tools.empty());
  BF_CHECK(rbad.text == bad_tc);

  // Malformed JSON with trailing garbage inside <tool_call> falls back cleanly.
  const std::string bad_tc2 = "<tool_call>{\"name\":\"f\",\"arguments\":{}} extra</tool_call>";
  const CoalescedResult rbad2 = run_parser(bad_tc2, {2});
  BF_CHECK(rbad2.tools.empty());
  BF_CHECK(rbad2.text == bad_tc2);

  return 0;
}

int test_anthropic_request_parsing_and_prompt() {
  // 1. System as array of blocks, thinking enabled, tools, multi-turn tool_use + tool_result,
  //    base64 image, sampling params, stop sequences, unknown Claude Code fields (cache_control).
  const std::string req_json = R"json({
    "model": "qwen4-35b-a3b",
    "max_tokens": 2048,
    "stream": true,
    "temperature": 0.6,
    "top_p": 0.9,
    "top_k": 20,
    "stop_sequences": ["</done>", "STOP"],
    "metadata": {"user_id": "cli-123"},
    "thinking": {"type": "enabled", "budget_tokens": 4096},
    "system": [
      {"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}},
      {"type": "text", "text": "Be concise."}
    ],
    "tools": [
      {
        "name": "bash",
        "description": "Run a shell command",
        "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
        "cache_control": {"type": "ephemeral"}
      }
    ],
    "tool_choice": {"type": "auto", "disable_parallel_tool_use": false},
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "text", "text": "Check the directory and image."},
          {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "SGVsbG8="}}
        ]
      },
      {
        "role": "assistant",
        "content": [
          {"type": "thinking", "thinking": "I should run ls.", "signature": "sig_0"},
          {"type": "text", "text": "Running ls now."},
          {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"cmd": "ls -la"}}
        ]
      },
      {
        "role": "user",
        "content": [
          {
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "is_error": false,
            "content": [{"type": "text", "text": "README.md\nsrc/"}]
          }
        ]
      }
    ]
  })json";

  bf::anthropic::AnthropicRequest req;
  std::string err;
  BF_CHECK(bf::anthropic::parse_messages_request(req_json, req, err));
  BF_CHECK(err.empty());
  BF_CHECK(req.model == "qwen4-35b-a3b");
  BF_CHECK(req.max_tokens == 2048);
  BF_CHECK(req.stream == true);
  BF_CHECK(req.has_temperature && std::fabs(req.temperature - 0.6f) < 1e-5f);
  BF_CHECK(req.has_top_p && std::fabs(req.top_p - 0.9f) < 1e-5f);
  BF_CHECK(req.has_top_k && req.top_k == 20);
  BF_CHECK(req.stop_sequences.size() == 2 && req.stop_sequences[0] == "</done>");
  BF_CHECK(req.thinking.enabled && req.thinking.budget_tokens == 4096);
  BF_CHECK(req.system == "You are Claude Code.\n\nBe concise.");
  BF_CHECK(req.tools.size() == 1 && req.tools[0].name == "bash");
  BF_CHECK(req.messages.size() == 3);
  BF_CHECK(req.images.size() == 1);
  BF_CHECK(std::string(req.images[0].begin(), req.images[0].end()) == "Hello");

  const bf::SamplingWireHeader sh = req.to_sampling_header();
  BF_CHECK(std::fabs(sh.temperature - 0.6f) < 1e-5f);
  BF_CHECK(std::fabs(sh.top_p - 0.9f) < 1e-5f);
  BF_CHECK(sh.top_k == 20);

  bool starts_in_think = false;
  const std::string prompt = bf::anthropic::build_qwen4_prompt(req, &starts_in_think);
  BF_CHECK(starts_in_think == true);
  BF_CHECK(prompt.find("<|im_start|>system\nYou are Claude Code.\n\nBe concise.") == 0);
  BF_CHECK(prompt.find("<tools>") != std::string::npos);
  BF_CHECK(prompt.find("\"name\": \"bash\"") != std::string::npos);
  BF_CHECK(prompt.find(bf::anthropic::kImageMarker) != std::string::npos);
  BF_CHECK(prompt.find("<think>\nI should run ls.\n</think>\n") != std::string::npos);
  BF_CHECK(prompt.find("<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"cmd\": \"ls -la\"}}\n</tool_call>") != std::string::npos);
  BF_CHECK(prompt.find("<tool_response>\nREADME.md\nsrc/\n</tool_response>") != std::string::npos);
  BF_CHECK(prompt.ends_with("<|im_start|>assistant\n<think>\n"));

  // 2. System as plain string, thinking disabled.
  const std::string req2_json = R"json({
    "model": "qwen4",
    "max_tokens": 128,
    "system": "System string.",
    "thinking": {"type": "disabled"},
    "messages": [{"role": "user", "content": "Hello"}]
  })json";
  bf::anthropic::AnthropicRequest req2;
  BF_CHECK(bf::anthropic::parse_messages_request(req2_json, req2, err));
  BF_CHECK(req2.system == "System string.");
  BF_CHECK(!req2.thinking.enabled);
  const std::string prompt2 = bf::anthropic::build_qwen4_prompt(req2, &starts_in_think);
  BF_CHECK(starts_in_think == false);
  BF_CHECK(prompt2.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

  // 3. Invalid JSON rejections.
  const char* bad_inputs[] = {
      "",
      "[]",
      "{bad}",
      R"({"messages": []})",
      R"({"model": "x"})",
      R"({"messages": [{"role": "user", "content": "hi"}],})",
      R"({"messages": [{"role": "system", "content": "hi"}]})",
      R"({"max_tokens": 0, "messages": [{"role": "user", "content": "hi"}]})",
      R"({"messages": [{"role": "user", "content": "hi"}]} trailing)",
      R"({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "%%%bad%%%"}}]}]})",
  };
  for (const char* bad : bad_inputs) {
    bf::anthropic::AnthropicRequest tmp;
    std::string e;
    BF_CHECK(!bf::anthropic::parse_messages_request(bad, tmp, e));
    BF_CHECK(!e.empty());
  }

  return 0;
}

int test_anthropic_sse_encoder_and_responses() {
  // Feed a realistic Qwen4 response (with special JSON-escaped chars) through
  // StreamTagParser -> AnthropicSseEncoder!
  const std::string model_out =
      "Thinking with \"quotes\" and\nnewlines\\slash</think>"
      "I'll run a check.\n"
      "<tool_call>{\"name\":\"bash\",\"arguments\":{\"cmd\":\"echo \\\"hi\\\"\\npwd\"}}</tool_call>";

  bf::StreamTagParser parser(/*initial_in_think=*/true);
  bf::anthropic::AnthropicSseEncoder enc("msg_01test", "Qwen4-35B-A3B", 150);

  std::string sse = enc.start();
  std::vector<bf::StreamEvent> all_events;
  for (size_t i = 0; i < model_out.size(); i += 3) {
    auto evs = parser.feed(std::string_view(model_out).substr(i, 3));
    sse += enc.push_events(evs);
    all_events.insert(all_events.end(), evs.begin(), evs.end());
  }
  {
    auto tail = parser.finish();
    sse += enc.push_events(tail);
    all_events.insert(all_events.end(), tail.begin(), tail.end());
  }
  sse += enc.finish(/*output_tokens=*/42);

  std::vector<SseFrame> frames;
  BF_CHECK(parse_sse_stream(sse, frames));
  BF_CHECK(enc.has_tool_use());
  BF_CHECK(enc.finished());

  // Verify exact ordering and block transitions:
  // message_start ->
  // content_block_start(0, thinking) -> thinking_delta... -> signature_delta(0) -> content_block_stop(0) ->
  // content_block_start(1, text) -> text_delta... -> content_block_stop(1) ->
  // content_block_start(2, tool_use) -> input_json_delta(2) -> content_block_stop(2) ->
  // message_delta(stop_reason=tool_use, output_tokens=42) ->
  // message_stop
  BF_CHECK(frames.size() >= 11);
  BF_CHECK(frames.front().event == "message_start");
  BF_CHECK(frames.front().data.find("\"input_tokens\":150") != std::string::npos);
  BF_CHECK(frames.back().event == "message_stop");

  const SseFrame& msg_delta = frames[frames.size() - 2];
  BF_CHECK(msg_delta.event == "message_delta");
  BF_CHECK(msg_delta.data.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
  BF_CHECK(msg_delta.data.find("\"output_tokens\":42") != std::string::npos);

  bool saw_think_start = false;
  bool saw_sig_before_think_stop = false;
  bool saw_think_stop = false;
  bool saw_text_start = false;
  bool saw_tool_start = false;
  bool saw_input_json_delta = false;
  bool saw_tool_stop = false;

  for (const auto& f : frames) {
    if (f.event == "content_block_start" &&
        f.data.find("\"index\":0") != std::string::npos &&
        f.data.find("\"type\":\"thinking\"") != std::string::npos &&
        f.data.find("\"signature\":\"\"") != std::string::npos) {
      saw_think_start = true;
    }
    if (f.event == "content_block_delta" &&
        f.data.find("\"index\":0") != std::string::npos &&
        f.data.find("\"type\":\"signature_delta\"") != std::string::npos) {
      BF_CHECK(!saw_think_stop);
      saw_sig_before_think_stop = true;
    }
    if (f.event == "content_block_stop" &&
        f.data.find("\"index\":0") != std::string::npos) {
      saw_think_stop = true;
    }
    if (f.event == "content_block_start" &&
        f.data.find("\"index\":1") != std::string::npos &&
        f.data.find("\"type\":\"text\"") != std::string::npos) {
      saw_text_start = true;
    }
    if (f.event == "content_block_start" &&
        f.data.find("\"index\":2") != std::string::npos &&
        f.data.find("\"type\":\"tool_use\"") != std::string::npos &&
        f.data.find("\"name\":\"bash\"") != std::string::npos) {
      saw_tool_start = true;
    }
    if (f.event == "content_block_delta" &&
        f.data.find("\"index\":2") != std::string::npos &&
        f.data.find("\"type\":\"input_json_delta\"") != std::string::npos) {
      saw_input_json_delta = true;
    }
    if (f.event == "content_block_stop" &&
        f.data.find("\"index\":2") != std::string::npos) {
      saw_tool_stop = true;
    }
  }
  BF_CHECK(saw_think_start && saw_sig_before_think_stop && saw_think_stop);
  BF_CHECK(saw_text_start && saw_tool_start && saw_input_json_delta && saw_tool_stop);

  // Stop reason override: stop_sequence.
  bf::anthropic::AnthropicSseEncoder enc2("msg_02", "Qwen4", 10);
  std::string sse2 = enc2.push_event({bf::StreamEventType::TextDelta, "hello", {}, {}, {}});
  sse2 += enc2.finish(5, "stop_sequence", "STOP");
  std::vector<SseFrame> frames2;
  BF_CHECK(parse_sse_stream(sse2, frames2));
  BF_CHECK(frames2[frames2.size() - 2].data.find("\"stop_reason\":\"stop_sequence\"") != std::string::npos);
  BF_CHECK(frames2[frames2.size() - 2].data.find("\"stop_sequence\":\"STOP\"") != std::string::npos);

  // Incremental ToolCallStart / ToolCallArgsDelta / ToolCallEnd.
  bf::anthropic::AnthropicSseEncoder enc3("msg_03", "Qwen4", 5);
  std::string sse3;
  sse3 += enc3.push_event({bf::StreamEventType::ToolCallStart, {}, "toolu_inc_1", "calc", {}});
  sse3 += enc3.push_event({bf::StreamEventType::ToolCallArgsDelta, "{\"x\":", {}, {}, {}});
  sse3 += enc3.push_event({bf::StreamEventType::ToolCallArgsDelta, "42}", {}, {}, {}});
  sse3 += enc3.push_event({bf::StreamEventType::ToolCallEnd, {}, {}, {}, {}});
  sse3 += enc3.finish(8);
  std::vector<SseFrame> frames3;
  BF_CHECK(parse_sse_stream(sse3, frames3));
  BF_CHECK(frames3[frames3.size() - 2].data.find("\"stop_reason\":\"tool_use\"") != std::string::npos);

  // Non-streaming format_messages_response.
  const std::string non_stream = bf::anthropic::format_messages_response(
      "msg_01test", "Qwen4-35B-A3B", all_events, 150, 42);
  BF_CHECK(is_valid_json(non_stream));
  BF_CHECK(non_stream.find("\"type\":\"thinking\"") != std::string::npos);
  BF_CHECK(non_stream.find("\"signature\":\"bf_sig_msg_01test_0\"") != std::string::npos);
  BF_CHECK(non_stream.find("\"type\":\"text\"") != std::string::npos);
  BF_CHECK(non_stream.find("\"type\":\"tool_use\"") != std::string::npos);
  BF_CHECK(non_stream.find("\"stop_reason\":\"tool_use\"") != std::string::npos);

  // /v1/messages/count_tokens helper.
  const std::string ct = bf::anthropic::format_count_tokens_response(321);
  BF_CHECK(is_valid_json(ct));
  BF_CHECK(ct == "{\"input_tokens\":321}");

  // /tokenize helpers.
  std::string tok_text, tok_err;
  BF_CHECK(bf::anthropic::parse_tokenize_request(R"({"content":"hello world"})", tok_text, tok_err));
  BF_CHECK(tok_text == "hello world");
  BF_CHECK(bf::anthropic::parse_tokenize_request(R"({"prompt":"abc"})", tok_text, tok_err));
  BF_CHECK(tok_text == "abc");
  BF_CHECK(!bf::anthropic::parse_tokenize_request(R"({"other":"x"})", tok_text, tok_err));
  const std::string tok_resp = bf::anthropic::format_tokenize_response({101, 202, 303});
  BF_CHECK(is_valid_json(tok_resp));
  BF_CHECK(tok_resp == "{\"tokens\":[101,202,303],\"count\":3}");
  BF_CHECK(bf::anthropic::estimate_token_count("hello world") == 3);

  // OpenAI tool_calls helpers.
  const std::string oai_delta = bf::anthropic::format_openai_tool_call_delta(
      0, "toolu_bf_1", "bash", "{\"cmd\":\"ls\"}");
  BF_CHECK(is_valid_json(oai_delta));
  BF_CHECK(oai_delta.find("\"type\":\"function\"") != std::string::npos);
  BF_CHECK(oai_delta.find("\"arguments\":\"{\\\"cmd\\\":\\\"ls\\\"}\"") != std::string::npos);

  const std::string oai_arr = bf::anthropic::format_openai_tool_calls_array(all_events);
  BF_CHECK(is_valid_json(oai_arr));
  BF_CHECK(oai_arr.find("\"id\":\"toolu_bf_1\"") != std::string::npos);
  BF_CHECK(oai_arr.find("\"name\":\"bash\"") != std::string::npos);

  return 0;
}

int test_utf8_stream_buffer_and_hardening() {
  // 1. Utf8StreamBuffer split 4-byte emoji (😀 = F0 9F 98 80), 3-byte CJK (中 = E4 B8 AD),
  //    2-byte Latin (é = C3 A9), and ASCII fed 1 byte at a time.
  const std::string emoji = "\xF0\x9F\x98\x80";
  const std::string cjk = "\xE4\xB8\xAD";
  const std::string latin = "\xC3\xA9";
  const std::string sample = "Hi " + emoji + "!" + cjk + latin + emoji;

  bf::Utf8StreamBuffer ubuf;
  std::string assembled;
  for (size_t i = 0; i < sample.size(); ++i) {
    const std::string out = ubuf.feed(std::string_view(sample.data() + i, 1));
    if (i == 3 || i == 4 || i == 5) {
      // First 3 bytes of 4-byte emoji must be held back.
      BF_CHECK(out.empty());
      BF_CHECK(ubuf.has_pending());
    } else if (i == 6) {
      // 4th byte completes the emoji and emits all 4 bytes together!
      BF_CHECK(out == emoji);
      BF_CHECK(!ubuf.has_pending());
    }
    assembled += out;
  }
  BF_CHECK(ubuf.finish().empty());
  BF_CHECK(assembled == sample);

  // Split 4-byte emoji across 2+2 byte token chunks.
  ubuf.reset();
  BF_CHECK(ubuf.feed("ok\xF0\x9F") == "ok");
  BF_CHECK(ubuf.has_pending());
  BF_CHECK(ubuf.feed("\x98\x80!") == emoji + "!");
  BF_CHECK(!ubuf.has_pending());

  // Trailing incomplete sequence flushed cleanly on finish().
  ubuf.reset();
  BF_CHECK(ubuf.feed("abc\xF0\x9F") == "abc");
  BF_CHECK(ubuf.has_pending());
  BF_CHECK(ubuf.finish() == "\xF0\x9F");
  BF_CHECK(!ubuf.has_pending());

  // 2. Literal `</tool_call>` inside a JSON string argument must NOT close prematurely!
  const std::string nested_close =
      "<tool_call>{\"name\":\"write_file\",\"arguments\":{"
      "\"path\":\"parser.cpp\","
      "\"content\":\"const char* tag = \\\"</tool_call>\\\";\\nif (s == \\\"</tool_call>\\\") return;\""
      "}}</tool_call>";
  for (const std::vector<size_t>& splits :
       {std::vector<size_t>{}, std::vector<size_t>{1}, std::vector<size_t>{3, 5, 2}}) {
    const CoalescedResult r = run_parser(nested_close, splits);
    BF_CHECK(r.text.empty());
    BF_CHECK(r.tools.size() == 1);
    BF_CHECK(r.tools[0].name == "write_file");
    BF_CHECK(is_valid_json(r.tools[0].arguments_json));
    BF_CHECK(r.tools[0].arguments_json.find("</tool_call>") != std::string::npos);
  }

  // 3. Raw unescaped newline, carriage return, and tab inside JSON string arguments.
  const std::string raw_ctrl =
      "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"code\":\"int main() {\n\treturn 0;\r\n}\"}}</tool_call>";
  for (const std::vector<size_t>& splits : {std::vector<size_t>{}, std::vector<size_t>{1}}) {
    const CoalescedResult r = run_parser(raw_ctrl, splits);
    BF_CHECK(r.text.empty());
    BF_CHECK(r.tools.size() == 1);
    BF_CHECK(r.tools[0].name == "edit_file");
    BF_CHECK(is_valid_json(r.tools[0].arguments_json));
    BF_CHECK(r.tools[0].arguments_json.find("\\n\\treturn 0;\\r\\n") != std::string::npos);
  }

  // 4. Unclosed valid `<tool_call>` at finish() emits ToolCall instead of plain text.
  const std::string unclosed_valid =
      "<think>Checking file.</think>\n<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"README.md\"}}";
  for (const std::vector<size_t>& splits : {std::vector<size_t>{}, std::vector<size_t>{1}}) {
    const CoalescedResult r = run_parser(unclosed_valid, splits);
    BF_CHECK(r.thinking == "Checking file.");
    BF_CHECK(r.text.empty());
    BF_CHECK(r.tools.size() == 1);
    BF_CHECK(r.tools[0].name == "read_file");
    BF_CHECK(r.tools[0].arguments_json == "{\"path\":\"README.md\"}");
  }

  // 4b. GLM-5 XML `<tool_call>func<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`.
  const std::string glm5_xml =
      "<tool_call>get_weather\n<arg_key>city</arg_key><arg_value>Paris</arg_value>"
      "<arg_key>days</arg_key><arg_value>3</arg_value></tool_call>";
  for (const std::vector<size_t>& splits : {std::vector<size_t>{}, std::vector<size_t>{1}, std::vector<size_t>{5}}) {
    const CoalescedResult r = run_parser(glm5_xml, splits);
    BF_CHECK(r.text.empty());
    BF_CHECK(r.tools.size() == 1);
    BF_CHECK(r.tools[0].name == "get_weather");
    BF_CHECK(is_valid_json(r.tools[0].arguments_json));
    BF_CHECK(r.tools[0].arguments_json == "{\"city\":\"Paris\",\"days\":3}");
  }

  // 5. `parse_tool_calls = false` passes `<tool_call>` through verbatim as TextDelta
  //    while `<think>...</think>` still parses normally.
  const std::string no_tools_stream =
      "<think>reasoning</think>"
      "Example: <tool_call>{\"name\":\"bash\",\"arguments\":{\"cmd\":\"ls\"}}</tool_call> done";
  for (const std::vector<size_t>& splits : {std::vector<size_t>{}, std::vector<size_t>{1}}) {
    const CoalescedResult r =
        run_parser(no_tools_stream, splits, /*initial_in_think=*/false, /*parse_tool_calls=*/false);
    BF_CHECK(r.thinking == "reasoning");
    BF_CHECK(r.tools.empty());
    BF_CHECK(r.text ==
             "Example: <tool_call>{\"name\":\"bash\",\"arguments\":{\"cmd\":\"ls\"}}</tool_call> done");
  }

  return 0;
}

int test_dsml_and_inkling2_tool_calls() {
  // 1. DeepSeek-V4.1 native `<｜DSML｜ calls>` with parallel invokes + string/non-string params.
  const std::string dsml_parallel =
      "Thinking first.</think>\n\n"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " calls>\n"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke name=\"run_cmd\">\n"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter name=\"cmd\" string=\"true\">ls -la /tmp; uptime</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter>\n"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter name=\"timeout\" string=\"false\">30</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter>\n"
      "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke>\n"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke name=\"get_weather\">\n"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter name=\"city\" string=\"true\">Boston</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter>\n"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter name=\"opts\" string=\"false\">{\"units\":\"c\",\"days\":[1,2]}</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter>\n"
      "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke>\n"
      "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " calls>";
  for (const std::vector<size_t>& splits :
       {std::vector<size_t>{}, std::vector<size_t>{1}, std::vector<size_t>{3, 7, 2}}) {
    const CoalescedResult r = run_parser(dsml_parallel, splits, /*initial_in_think=*/true);
    BF_CHECK(r.thinking == "Thinking first.");
    BF_CHECK(r.text.empty());
    BF_CHECK(r.tools.size() == 2);
    BF_CHECK(r.tools[0].name == "run_cmd");
    BF_CHECK(is_valid_json(r.tools[0].arguments_json));
    BF_CHECK(r.tools[0].arguments_json == "{\"cmd\":\"ls -la /tmp; uptime\",\"timeout\":30}");
    BF_CHECK(r.tools[1].name == "get_weather");
    BF_CHECK(is_valid_json(r.tools[1].arguments_json));
    BF_CHECK(r.tools[1].arguments_json ==
             "{\"city\":\"Boston\",\"opts\":{\"units\":\"c\",\"days\":[1,2]}}");
  }

  // 2. DeepSeek-V3.2 `<｜DSML｜function_calls>` and `<dsml:calls>` variants.
  const std::string dsml_variants =
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke name=\"ping\">"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "parameter name=\"host\" string=\"true\">10.0.0.1</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "parameter>"
      "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "invoke>"
      "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>\n"
      "<dsml:calls><dsml:invoke name=\"uptime\"></dsml:invoke></dsml:calls>";
  for (const std::vector<size_t>& splits : {std::vector<size_t>{}, std::vector<size_t>{1}}) {
    const CoalescedResult r = run_parser(dsml_variants, splits);
    BF_CHECK(r.text.empty());
    BF_CHECK(r.tools.size() == 2);
    BF_CHECK(r.tools[0].name == "ping");
    BF_CHECK(r.tools[0].arguments_json == "{\"host\":\"10.0.0.1\"}");
    BF_CHECK(r.tools[1].name == "uptime");
    BF_CHECK(r.tools[1].arguments_json == "{}");
  }

  // 3. Unclosed DSML block at EOS with completed invoke emits ToolCall cleanly.
  const std::string dsml_unclosed =
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " calls>\n"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke name=\"df\">\n"
      "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter name=\"path\" string=\"true\">/</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " parameter>\n"
      "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " invoke>";
  {
    const CoalescedResult r = run_parser(dsml_unclosed, {1});
    BF_CHECK(r.text.empty());
    BF_CHECK(r.tools.size() == 1);
    BF_CHECK(r.tools[0].name == "df");
    BF_CHECK(r.tools[0].arguments_json == "{\"path\":\"/\"}");
  }

  // 4. Inkling-2 JSON `{"name":"...","args":{...}}`, flattened keys, and stray trailing `}`.
  const std::string inkling_args =
      "<tool_call>{\"name\":\"terminal\",\"args\":{\"command\":\"ls -la\",\"workdir\":\"/tmp\"}}</tool_call>\n"
      "<tool_call>{\"name\":\"terminal\",\"description\":\"Check config\",\"workdir\":\"/Users/zachary\"}}</tool_call>";
  for (const std::vector<size_t>& splits : {std::vector<size_t>{}, std::vector<size_t>{1}}) {
    const CoalescedResult r = run_parser(inkling_args, splits);
    BF_CHECK(r.text.empty());
    BF_CHECK(r.tools.size() == 2);
    BF_CHECK(r.tools[0].name == "terminal");
    BF_CHECK(is_valid_json(r.tools[0].arguments_json));
    BF_CHECK(r.tools[0].arguments_json == "{\"command\":\"ls -la\",\"workdir\":\"/tmp\"}");
    BF_CHECK(r.tools[1].name == "terminal");
    BF_CHECK(is_valid_json(r.tools[1].arguments_json));
    BF_CHECK(r.tools[1].arguments_json ==
             "{\"description\":\"Check config\",\"workdir\":\"/Users/zachary\"}");
  }

  return 0;
}

}  // namespace

int main() {
  if (test_wire_sampling_header() != 0) return 1;
  if (test_stream_tag_parser_basic_and_chunking() != 0) return 1;
  if (test_stream_tag_parser_xml_and_edge_cases() != 0) return 1;
  if (test_dsml_and_inkling2_tool_calls() != 0) return 1;
  if (test_anthropic_request_parsing_and_prompt() != 0) return 1;
  if (test_anthropic_sse_encoder_and_responses() != 0) return 1;
  if (test_utf8_stream_buffer_and_hardening() != 0) return 1;

  std::printf("anthropic_api_test: PASS (all suites passed)\n");
  return 0;
}
