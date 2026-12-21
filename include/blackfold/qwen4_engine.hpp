#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "blackfold/qwen4_vision.hpp"

namespace bf {

class IBatchedModelBackend;

struct SamplingParams {
  float temperature = 0.0f;       // <= 0.0f => exact deterministic greedy
  float top_p = 1.0f;
  int32_t top_k = 0;
  float presence_penalty = 0.0f;
  uint64_t seed = 0;
  float steering_scale = 0.0f;    // 0.0f => bit-exact stock model; != 0.0f => per-request steering
};

struct Qwen4EngineOptions {
  int max_ctx = 8192;            // KV cache capacity (tokens)
  int max_batch_rows = 0;        // 0 = auto (8192 on RTX PRO 6000 / high-SM Blackwell, 2048 on GB10)
  bool pin_pcores = true;        // Pin host thread to GB10 X925 P-cores (5-9,15-19)
  int override_top_k = 0;        // 0 = use config.json num_experts_per_tok (4 or 8)
  bool quantize_w8a16 = true;    // Online BF16 -> W8A16 INT8 for lm_head, HC, shared, routers
  bool quantize_w4a16_dense = false;  // Online BF16/MXFP8 -> ModelOpt NVFP4 for dense, HC, shared, lm_head
  bool quantize_w4a16_draft = false;  // Online BF16 -> NVFP4 for DFlash2 + shortlist (auto-on with w4a16_dense)
  bool use_cuda_graph = true;    // Capture static CUDA Graphs (W=1 decode + speculative rounds)
  bool zero_copy_ple = false;    // Legacy opt-in; parallel pinned staging is faster on GB10
  int upload_threads = 0;        // 0 = auto (up to 32 threads on discrete workstations, 8 on GB10)

  // Blackwell mxf4nvf4 prefill, FP8 KV cache, 2-pass / certified PCA lm_head, Dual-SAM, and prefix snapshots
  bool use_mxf4_prefill = true;  // Native SM120 mxf4nvf4 W4A4 prefill + Tensor-Core WY GDN
  bool fp8_kv = false;           // FP8 E4M3 QSA KV cache (auto-enabled when max_ctx > 65536)
  bool lm_head_2pass = false;    // 2-pass 1-bit sign-sketch lm_head with exact Pass 2 reranking
  bool lm_head_pca32 = false;    // Certified Rank-32 PCA lm_head (0.0000 ΔNLL, L2-resident on PRO 6000)
  bool dual_sam = true;          // Prompt-bounded Dual-SAM suffix continuation drafter
  int dual_sam_min_match = 8;    // Minimum suffix match length (tokens) to trigger Dual-SAM
  int dual_sam_max_k = 64;       // Maximum continuation tokens drafted per Dual-SAM step
  bool prefix_cache = true;      // In-memory LRU prefix state cache across requests
  size_t prefix_cache_max_bytes = 0;    // 0 = auto (up to 25% of host RAM / 64 GiB on discrete GPUs; 2 GiB on GB10)
  size_t prefix_cache_max_entries = 0;  // 0 = auto (256 on large-RAM workstations, 8 on GB10)
  std::string snap_dir;          // Optional directory for persistent NVMe .bfsnap snapshots
  int snap_min_tokens = 1024;    // Minimum prompt length to capture a prefix snapshot
  std::string lora_dir;          // Optional HuggingFace PEFT LoRA directory (native packed-NVFP4 fusion)
  std::string steering_path;     // Optional per-layer 1D steering vector .safetensors (zero-copy per-request)

  // M3/M4 DFlash2 speculative decoding options
  std::string drafter_dir;       // Path to RadixArk/Qwen4-35B-A3B-Dflash2 (empty = serial W=1)
  int draft_block_size = 0;      // 0 = use drafter config block_size (8)
  bool adaptive_w = true;        // Dynamically switch between W=8 and W=4 graphs based on acceptance
  int draft_shortlist_size = 65536;  // 0 = full 248K vocab on draft head; 65536 = lossless 64K shortlist
  std::string draft_shortlist_file;  // Optional custom shortlist file
  std::string tap_mode = "hc_mix_next";  // "hc_mix_next" | "hc_mix_same" | "mean_after"

  int max_slots = 1;  // 1 = single-slot DFlash2/CUDA-Graph mode; >1 = multi-slot continuous batching
  int device_id = 0;  // CUDA device ordinal (or use CUDA_VISIBLE_DEVICES)
  int moe_gpu_layers = -1;  // -1 = auto-fit VRAM & offload overflow MoE layers to mapped pinned host RAM; 0..L = explicit VRAM layer count
  bool enable_vision = true;  // Load 27L BF16 ViT encoder when model.visual.* weights are present
};

struct Qwen4Stats {
  double load_ms = 0.0;
  double graph_capture_ms = 0.0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  int prompt_tokens = 0;
  int generated_tokens = 0;
  int spec_rounds = 0;
  int spec_accepted_tokens = 0;
  double spec_avg_accept = 0.0;
  int prefix_cache_hit_tokens = 0;
  bool prefix_restored_from_disk = false;
  int dual_sam_steps = 0;
  int dual_sam_accepted_tokens = 0;
  size_t device_weight_bytes = 0;
  size_t host_offload_weight_bytes = 0;
  size_t device_kv_bytes = 0;
  int moe_gpu_layers_active = 0;
  int moe_offload_layers = 0;
  bool ple_zero_copy_active = false;
  bool cuda_graph_active = false;
  bool dflash2_active = false;
  bool spec_graph_active = false;
  bool draft_shortlist_active = false;
  bool vision_active = false;
  bool fp8_kv_active = false;
  bool lm_2pass_active = false;
  bool lm_pca32_active = false;
  bool mxf4_prefill_active = false;
  bool qsa_tc_prefill_active = false;
  int allocated_slots = 1;
  int effective_prefill_chunk = 2048;
  size_t prefix_cache_budget_bytes = 0;
  int lora_adapters_loaded = 0;
  int steering_layers_loaded = 0;
  uint64_t router_quarantines = 0;
};

class Qwen4Engine {
 public:
  Qwen4Engine();
  ~Qwen4Engine();
  Qwen4Engine(const Qwen4Engine&) = delete;
  Qwen4Engine& operator=(const Qwen4Engine&) = delete;

  bool load(const std::string& model_dir, const Qwen4EngineOptions& opts, std::string& err);
  void reset();

  // Feed a prompt (token IDs), returning the greedy next token ID after the last prompt token.
  bool prefill(const std::vector<uint32_t>& tokens, uint32_t& next_token, std::string& err);

  // Feed one token ID, returning the next greedy token ID.
  bool decode_step(uint32_t token_id, uint32_t& next_token, std::string& err);

  // Convenience greedy generation loop calling on_token(token_id) as each token is produced.
  bool generate_greedy(const std::vector<uint32_t>& prompt_tokens, int max_new_tokens,
                       const std::function<bool(uint32_t)>& on_token,
                       std::vector<uint32_t>& generated, std::string& err);

  // Exact 0-TV sampled generation (delegates to generate_greedy when temperature <= 0.0f).
  bool generate_sampled(const std::vector<uint32_t>& prompt_tokens, int max_new_tokens,
                        const SamplingParams& sampling,
                        const std::function<bool(uint32_t)>& on_token,
                        std::vector<uint32_t>& generated, std::string& err);

  // Multimodal vision support (qwen4_moe_vision ViT + 3D interleaved mRoPE).
  bool has_vision() const;
  bool encode_image(const uint8_t* data, size_t len, EncodedImage& out, std::string& err);
  bool prefill_multimodal(const std::vector<uint32_t>& tokens,
                          const std::vector<int32_t>& vis_slot_idx,
                          const std::vector<uint16_t>& vis_embeds_bf16,
                          const std::vector<int32_t>& mrope_pos_3d,
                          int32_t post_prefill_rope_delta,
                          uint32_t& next_token, std::string& err);
  bool generate_greedy_multimodal(const std::vector<uint32_t>& prompt_tokens,
                                  const std::vector<int32_t>& vis_slot_idx,
                                  const std::vector<uint16_t>& vis_embeds_bf16,
                                  const std::vector<int32_t>& mrope_pos_3d,
                                  int32_t post_prefill_rope_delta,
                                  int max_new_tokens,
                                  const std::function<bool(uint32_t)>& on_token,
                                  std::vector<uint32_t>& generated, std::string& err);
  bool generate_sampled_multimodal(const std::vector<uint32_t>& prompt_tokens,
                                   const std::vector<int32_t>& vis_slot_idx,
                                   const std::vector<uint16_t>& vis_embeds_bf16,
                                   const std::vector<int32_t>& mrope_pos_3d,
                                   int32_t post_prefill_rope_delta,
                                   int max_new_tokens,
                                   const SamplingParams& sampling,
                                   const std::function<bool(uint32_t)>& on_token,
                                   std::vector<uint32_t>& generated, std::string& err);

  const Qwen4Stats& stats() const;
  int vocab_size() const;
  int eos_token_id() const;
  int top_k() const;
  int max_slots() const;
  IBatchedModelBackend* batched_backend();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

#if defined(BLACKFOLD_HAS_XPU) && !defined(BLACKFOLD_HAS_CUDA)
inline bool Qwen4Engine::generate_sampled(const std::vector<uint32_t>& prompt_tokens,
                                          int max_new_tokens,
                                          const SamplingParams& /*sampling*/,
                                          const std::function<bool(uint32_t)>& on_token,
                                          std::vector<uint32_t>& generated,
                                          std::string& err) {
  return generate_greedy(prompt_tokens, max_new_tokens, on_token, generated, err);
}

inline bool Qwen4Engine::generate_sampled_multimodal(
    const std::vector<uint32_t>& prompt_tokens,
    const std::vector<int32_t>& vis_slot_idx,
    const std::vector<uint16_t>& vis_embeds_bf16,
    const std::vector<int32_t>& mrope_pos_3d,
    int32_t post_prefill_rope_delta,
    int max_new_tokens,
    const SamplingParams& /*sampling*/,
    const std::function<bool(uint32_t)>& on_token,
    std::vector<uint32_t>& generated,
    std::string& err) {
  return generate_greedy_multimodal(prompt_tokens, vis_slot_idx, vis_embeds_bf16, mrope_pos_3d,
                                    post_prefill_rope_delta, max_new_tokens, on_token,
                                    generated, err);
}

inline int Qwen4Engine::max_slots() const { return 1; }
inline IBatchedModelBackend* Qwen4Engine::batched_backend() { return nullptr; }
#endif

}  // namespace bf
