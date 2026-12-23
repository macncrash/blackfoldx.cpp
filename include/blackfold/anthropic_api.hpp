#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "blackfold/wire.hpp"

namespace bf {

enum class StreamEventType {
  ThinkingDelta,
  TextDelta,
  ToolCall,           // Complete validated tool call (id, name, arguments_json)
  ToolCallStart,      // Optional incremental start (id, name)
  ToolCallArgsDelta,  // Optional incremental arguments JSON fragment (text)
  ToolCallEnd,        // Optional incremental end
};

struct StreamEvent {
  StreamEventType type = StreamEventType::TextDelta;
  std::string text;            // For ThinkingDelta, TextDelta, ToolCallArgsDelta
  std::string id;              // For ToolCall, ToolCallStart
  std::string name;            // For ToolCall, ToolCallStart
  std::string arguments_json;  // For ToolCall (validated JSON object string)
};

// Buffers trailing incomplete UTF-8 multi-byte sequences across streaming token
// frames so downstream parsers and JSON encoders never emit split codepoints.
class Utf8StreamBuffer {
 public:
  std::string feed(std::string_view chunk);
  std::string finish();
  void reset() noexcept { pending_.clear(); }
  bool has_pending() const noexcept { return !pending_.empty(); }

 private:
  std::string pending_;
};

// Incremental streaming parser for `<think>...</think>` reasoning blocks and
// tool invocations across Qwen4 JSON/XML (`<tool_call>...</tool_call>`),
// GLM-5 XML (`<tool_call>fn<arg_key>...</arg_key><arg_value>...</arg_value></tool_call>`),
// Inkling-2 JSON (`{"name": "...", "args": {...}}`), and DeepSeek-V4.1 DSML
// (`<｜DSML｜ calls>`, `<｜DSML｜function_calls>`, `<dsml:calls>`, `<dsml:function_calls>`).
//
// Safe under arbitrary chunk boundaries (including 1-byte feeding), unclosed
// tags at EOS, and malformed tool_call payloads (clean fallback to TextDelta).
class StreamTagParser {
 public:
  explicit StreamTagParser(bool initial_in_think = false,
                           std::string tool_id_prefix = "toolu_bf_",
                           bool parse_tool_calls = true);

  std::vector<StreamEvent> feed(std::string_view chunk);
  std::vector<StreamEvent> finish();
  void reset(bool initial_in_think = false);

  bool in_think() const noexcept { return state_ == State::InThink; }
  bool in_tool_call() const noexcept { return state_ == State::InToolCall; }
  bool parse_tool_calls() const noexcept { return parse_tool_calls_; }
  uint64_t tool_call_count() const noexcept { return tool_seq_; }

 private:
  enum class State {
    Normal,
    InThink,
    InToolCall,
  };

  static constexpr size_t kMaxToolBufferBytes = 1024u * 1024u;
  static constexpr size_t kMaxPendingWsBytes = 64u;

  void reset_tool_scan_state() noexcept;
  void emit_text(std::vector<StreamEvent>& out, std::string_view text);
  void emit_thinking(std::vector<StreamEvent>& out, std::string_view text);
  void flush_pending_ws(std::vector<StreamEvent>& out);
  void handle_completed_tool_call(std::vector<StreamEvent>& out,
                                  std::string_view body);
  void handle_completed_dsml_calls(std::vector<StreamEvent>& out,
                                   std::string_view open_tag,
                                   std::string_view close_tag,
                                   std::string_view body);
  std::string next_tool_id();

  State state_ = State::Normal;
  bool parse_tool_calls_ = true;
  bool just_closed_block_ = false;
  bool tool_mode_decided_ = false;
  bool tool_is_json_ = false;
  bool tool_is_dsml_ = false;
  bool tool_json_in_string_ = false;
  bool tool_json_escape_ = false;
  int tool_json_depth_ = 0;
  size_t tool_scan_pos_ = 0;
  std::string_view tool_open_tag_;
  std::string_view tool_close_tag_;
  std::string carry_;
  std::string pending_ws_;
  std::string tool_buf_;
  std::string tool_id_prefix_;
  uint64_t tool_seq_ = 0;
};

namespace anthropic {

inline constexpr const char* kImageMarker = "<|blackfold_image|>";

// RFC 8259 JSON string escaping (without surrounding quotes).
std::string json_escape(std::string_view s);

// Standard Base64 decoder (ignores ASCII whitespace). Returns false on invalid input.
bool decode_base64(std::string_view in, std::vector<uint8_t>& out);

struct ContentBlock {
  std::string type;          // "text", "thinking", "tool_use", "tool_result", "image"
  std::string text;          // "text" content or extracted "tool_result" content
  std::string thinking;      // "thinking" content
  std::string signature;     // "thinking" signature
  std::string id;            // "tool_use" id
  std::string name;          // "tool_use" function name
  std::string input_json;    // "tool_use" raw JSON object string (default "{}")
  std::string tool_use_id;   // "tool_result" referenced tool_use id
  bool is_error = false;     // "tool_result" error flag
  std::string media_type;    // "image" MIME media type
  std::vector<uint8_t> image_bytes;  // Decoded base64 image bytes
};

struct Message {
  std::string role;  // "user" or "assistant"
  std::vector<ContentBlock> content;
};

struct ToolDefinition {
  std::string name;
  std::string description;
  std::string input_schema_json;  // Raw JSON object string (default "{}")
};

struct ToolChoice {
  std::string type = "auto";  // "auto", "any", "tool", "none"
  std::string name;           // Function name when type == "tool"
  bool disable_parallel_tool_use = false;
};

struct ThinkingConfig {
  bool enabled = false;
  int64_t budget_tokens = 0;
};

struct AnthropicRequest {
  std::string model;
  int64_t max_tokens = 4096;
  bool has_max_tokens = false;
  bool stream = false;

  float temperature = 0.0f;
  bool has_temperature = false;
  float top_p = 1.0f;
  bool has_top_p = false;
  int32_t top_k = 0;
  bool has_top_k = false;

  std::vector<std::string> stop_sequences;
  std::string system;
  std::vector<Message> messages;
  std::vector<ToolDefinition> tools;
  ToolChoice tool_choice;
  ThinkingConfig thinking;

  // All decoded images across messages in prompt appearance order.
  std::vector<std::vector<uint8_t>> images;

  SamplingWireHeader to_sampling_header() const noexcept;
};

// Parse an Anthropic `/v1/messages` (or `/v1/messages/count_tokens`) JSON request.
bool parse_messages_request(std::string_view json_body,
                            AnthropicRequest& out,
                            std::string& err);

// Build a Qwen4 ChatML prompt from a parsed AnthropicRequest.
// Injects tool definitions in Qwen `<tools>...</tools>` format, formats
// `tool_use` / `tool_result` history turns, and appends `<think>\n` when
// `req.thinking.enabled` is true (setting `*starts_in_think = true`).
std::string build_qwen4_prompt(const AnthropicRequest& req,
                               bool* starts_in_think = nullptr);

// Stateful SSE encoder emitting Anthropic Messages streaming protocol frames
// (`event: <type>\ndata: <json>\n\n`), compatible with Claude Code CLI.
class AnthropicSseEncoder {
 public:
  AnthropicSseEncoder(std::string msg_id, std::string model, int input_tokens);

  // Emits `message_start` if not already emitted (idempotent).
  std::string start();

  // Encodes a single StreamEvent into zero or more SSE frames.
  std::string push_event(const StreamEvent& ev);

  // Encodes a batch of StreamEvents into concatenated SSE frames.
  std::string push_events(const std::vector<StreamEvent>& events);

  // Closes any open block and emits `message_delta` + `message_stop` (idempotent).
  // `stop_reason_override`: optional ("max_tokens", "stop_sequence", "end_turn").
  // When empty or "end_turn", automatically selects "tool_use" if any tool call
  // was emitted, otherwise "end_turn".
  std::string finish(int output_tokens,
                     std::string_view stop_reason_override = {},
                     std::string_view stop_sequence = {});

  std::string ping() const;
  std::string error_event(std::string_view error_type,
                          std::string_view message) const;

  bool has_tool_use() const noexcept { return has_tool_use_; }
  bool started() const noexcept { return started_; }
  bool finished() const noexcept { return finished_; }

 private:
  enum class OpenBlock {
    None,
    Thinking,
    Text,
    ToolUse,
  };

  void append_start_if_needed(std::string& out);
  void close_open_block(std::string& out);
  std::string make_thinking_signature(int block_index) const;

  std::string msg_id_;
  std::string model_;
  int input_tokens_ = 0;
  int next_index_ = 0;
  int current_index_ = -1;
  OpenBlock open_block_ = OpenBlock::None;
  bool started_ = false;
  bool finished_ = false;
  bool has_tool_use_ = false;
};

// Build a complete non-streaming Anthropic `Message` JSON object from parsed StreamEvents.
std::string format_messages_response(
    std::string_view msg_id,
    std::string_view model,
    const std::vector<StreamEvent>& events,
    int input_tokens,
    int output_tokens,
    std::string_view stop_reason_override = {},
    std::string_view stop_sequence = {});

// Build `{"input_tokens":N}` for `/v1/messages/count_tokens`.
std::string format_count_tokens_response(int input_tokens);

// Build standard Anthropic JSON error body: `{"type":"error","error":{...}}`.
std::string format_error_response(std::string_view error_type,
                                  std::string_view message);

// `/tokenize` helpers (accepts `{"content":"..."}`, `{"text":"..."}`, or `{"prompt":"..."}`).
bool parse_tokenize_request(std::string_view json_body,
                            std::string& text_out,
                            std::string& err);
std::string format_tokenize_response(const std::vector<int32_t>& tokens);
int estimate_token_count(std::string_view text) noexcept;

// Shared OpenAI `/v1/chat/completions` tool_calls formatting helpers.
// `format_openai_tool_call_delta`: returns a `delta` JSON object containing `"tool_calls":[...]`.
std::string format_openai_tool_call_delta(int tool_index,
                                          std::string_view id,
                                          std::string_view name,
                                          std::string_view arguments_json);

// `format_openai_tool_calls_array`: extracts all ToolCall events and returns a
// JSON array `[ { "id": ..., "type": "function", "function": { "name": ..., "arguments": "..." } }, ... ]`.
std::string format_openai_tool_calls_array(const std::vector<StreamEvent>& events);

}  // namespace anthropic
}  // namespace bf
