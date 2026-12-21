// M3 40-layer Qwen4-35B-A3B Blackwell CUDA engine:
//  - 8-thread P-core double-buffered parallel weight upload + online W8A16 quantization (<15s cold load)
//  - Full 5-layer DFlash2 speculative decoding with 64K lossless draft lm_head shortlist
//  - Unique-expert grouped NVFP4 MoE verify + zero-snapshot GDN/PLE/QSA verify & commit
//  - Single static CUDA Graph per speculative round (draft -> verify -> accept -> commit -> ctx append)
//  - 100% bit-exact to serial W=1 greedy decode
#include "blackfold/qwen4_engine.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "blackfold/dflash2.hpp"
#include "blackfold/dflash2_loader.hpp"
#include "blackfold/dual_sam.hpp"
#include "blackfold/host_resources.hpp"
#include "blackfold/kv_prefix_cache.hpp"
#include "blackfold/lm_head_pca.hpp"
#include "blackfold/lora_loader.hpp"
#include "blackfold/nvfp4_lora.hpp"
#include "blackfold/parallel_upload.hpp"
#include "blackfold/pcore_pin.hpp"
#include "blackfold/prefix_snapshot.hpp"
#include "blackfold/qwen4_kernels.hpp"
#include "blackfold/qwen4_prefill_kernels.hpp"
#include "blackfold/qwen4_qsa_tc.hpp"
#include "blackfold/safetensors.hpp"
#include "blackfold/session_pool.hpp"
#include "blackfold/steering.hpp"

namespace bf {
namespace {

static constexpr int kSampleTopM = 64;
static constexpr int kLm2PassTopCands = 512;
static constexpr uint32_t kNumericsEpoch = 1u;

std::string canonicalize_path(const std::string& p) {
  if (p.empty()) return p;
  char* resolved = ::realpath(p.c_str(), nullptr);
  if (!resolved) return p;
  std::string out(resolved);
  std::free(resolved);
  return out;
}

__global__ void mark_seen_tokens_kernel(uint8_t* __restrict__ seen,
                                        const int32_t* __restrict__ tokens, int count, int vocab) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count) {
    const int32_t t = tokens[idx];
    if (t >= 0 && t < vocab) {
      seen[t] = 1u;
    }
  }
}

__global__ void mark_seen_tokens_dev_kernel(uint8_t* __restrict__ seen,
                                            const int32_t* __restrict__ tokens,
                                            const int32_t* __restrict__ d_count, int max_count,
                                            int vocab) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = *d_count;
  const int lim = (count < max_count) ? count : max_count;
  if (idx < lim) {
    const int32_t t = tokens[idx];
    if (t >= 0 && t < vocab) {
      seen[t] = 1u;
    }
  }
}

int launch_mark_seen_tokens(uint8_t* seen, const int32_t* tokens, int count, int vocab,
                            cudaStream_t stream) {
  if (!seen || !tokens || count <= 0 || vocab <= 0) return 0;
  const int threads = (count < 256) ? ((count + 31) & ~31) : 256;
  const int blocks = (count + threads - 1) / threads;
  mark_seen_tokens_kernel<<<blocks, threads, 0, stream>>>(seen, tokens, count, vocab);
  return static_cast<int>(cudaGetLastError());
}

int launch_mark_seen_token_one(uint8_t* seen, const int32_t* d_tok, int vocab,
                               cudaStream_t stream) {
  return launch_mark_seen_tokens(seen, d_tok, 1, vocab, stream);
}

int launch_mark_seen_tokens_dev(uint8_t* seen, const int32_t* tokens, const int32_t* d_count,
                                int max_count, int vocab, cudaStream_t stream) {
  if (!seen || !tokens || !d_count || max_count <= 0 || vocab <= 0) return 0;
  const int threads = (max_count < 256) ? ((max_count + 31) & ~31) : 256;
  const int blocks = (max_count + threads - 1) / threads;
  mark_seen_tokens_dev_kernel<<<blocks, threads, 0, stream>>>(seen, tokens, d_count, max_count,
                                                              vocab);
  return static_cast<int>(cudaGetLastError());
}

__device__ __forceinline__ uint16_t bf16_order_key(uint16_t b) {
  if ((b & 0x7fffu) > 0x7f80u) return 0u;  // NaN -> lowest
  if ((b & 0x7fffu) == 0u) b = 0u;         // -0 == +0
  return (b & 0x8000u) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b | 0x8000u);
}

__device__ __forceinline__ float bf16_dev_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ int topm_block_excl_scan(int v, int* wsum, int& total) {
  const int lane = threadIdx.x & 31;
  const int w = threadIdx.x >> 5;
  const int nw = blockDim.x >> 5;
  int inc = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += n;
  }
  if (lane == 31) wsum[w] = inc;
  __syncthreads();
  if (w == 0) {
    int s = (lane < nw) ? wsum[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, s, o);
      if (lane >= o) s += n;
    }
    wsum[lane] = s;
  }
  __syncthreads();
  const int prefix = (w > 0) ? wsum[w - 1] : 0;
  total = wsum[nw - 1];
  __syncthreads();
  return prefix + inc - v;
}

// Exact 2-pass BF16 radix select + deterministic descending sort of top-M logits per row.
// Used when sampled decoding is active without 2-pass sign-sketch lm_head.
__global__ void __launch_bounds__(256) extract_topm_bf16_kernel(
    const uint16_t* __restrict__ logits, int32_t* __restrict__ out_ids,
    float* __restrict__ out_logits, int32_t* __restrict__ out_argmax, int vocab, int M) {
  __shared__ unsigned hist[256];
  __shared__ int wsum[32];
  __shared__ unsigned s_hi_bin;
  __shared__ unsigned s_thresh;
  __shared__ int s_need;
  __shared__ int32_t s_ids[64];
  __shared__ float s_vals[64];

  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const uint16_t* row = logits + static_cast<long long>(r) * vocab;
  const int eff_m = (M < vocab) ? M : vocab;

  // Pass 1: upper 8 bits of bf16_order_key
  hist[tid] = 0u;
  __syncthreads();
  for (int v = tid; v < vocab; v += 256) {
    const uint16_t k = bf16_order_key(row[v]);
    atomicAdd(&hist[k >> 8], 1u);
  }
  __syncthreads();
  if (tid == 0) {
    unsigned cum = 0u;
    const unsigned need = static_cast<unsigned>(eff_m);
    s_hi_bin = 0u;
    s_need = eff_m;
    for (int bin = 255; bin >= 0; --bin) {
      const unsigned hc = hist[bin];
      if (cum + hc >= need) {
        s_hi_bin = static_cast<unsigned>(bin);
        s_need = static_cast<int>(need - cum);
        break;
      }
      cum += hc;
    }
  }
  __syncthreads();

  // Pass 2: lower 8 bits among elements matching hi_bin
  const unsigned hi_bin = s_hi_bin;
  hist[tid] = 0u;
  __syncthreads();
  for (int v = tid; v < vocab; v += 256) {
    const uint16_t k = bf16_order_key(row[v]);
    if (static_cast<unsigned>(k >> 8) == hi_bin) {
      atomicAdd(&hist[k & 0xffu], 1u);
    }
  }
  __syncthreads();
  if (tid == 0) {
    unsigned cum = 0u;
    const unsigned need = static_cast<unsigned>(s_need);
    s_thresh = hi_bin << 8;
    for (int bin = 255; bin >= 0; --bin) {
      const unsigned hc = hist[bin];
      if (cum + hc >= need) {
        s_thresh = (hi_bin << 8) | static_cast<unsigned>(bin);
        s_need = static_cast<int>(need - cum);
        break;
      }
      cum += hc;
    }
  }
  __syncthreads();

  // Pass 3: deterministic collection (lowest token IDs win ties at threshold T)
  const uint16_t T = static_cast<uint16_t>(s_thresh);
  const int take_eq = s_need;
  int carry_eq = 0;
  int carry_sel = 0;
  for (int base = 0; base < vocab; base += 256) {
    const int v = base + tid;
    const uint16_t raw = (v < vocab) ? row[v] : 0u;
    const uint16_t k = (v < vocab) ? bf16_order_key(raw) : 0u;
    const int is_eq = (v < vocab && k == T) ? 1 : 0;
    int tot_eq = 0, tot_sel = 0;
    const int eq_rank = carry_eq + topm_block_excl_scan(is_eq, wsum, tot_eq);
    const int sel = (v < vocab && (k > T || (is_eq && eq_rank < take_eq))) ? 1 : 0;
    const int idx = carry_sel + topm_block_excl_scan(sel, wsum, tot_sel);
    if (sel && idx < eff_m) {
      s_ids[idx] = v;
      s_vals[idx] = bf16_dev_to_f32(raw);
    }
    carry_eq += tot_eq;
    carry_sel += tot_sel;
  }
  __syncthreads();

  // Pass 4: deterministic descending insertion sort on thread 0 (eff_m <= 64)
  if (tid == 0) {
    auto better = [](float la, int32_t ia, float lb, int32_t ib) {
      const bool na = isnan(la), nb = isnan(lb);
      if (na != nb) return !na;
      if (la != lb) return la > lb;
      return ia < ib;
    };
    for (int i = 1; i < eff_m; ++i) {
      const float vl = s_vals[i];
      const int32_t vi = s_ids[i];
      int j = i - 1;
      while (j >= 0 && better(vl, vi, s_vals[j], s_ids[j])) {
        s_vals[j + 1] = s_vals[j];
        s_ids[j + 1] = s_ids[j];
        --j;
      }
      s_vals[j + 1] = vl;
      s_ids[j + 1] = vi;
    }
    for (int i = eff_m; i < M; ++i) {
      s_ids[i] = 0;
      s_vals[i] = -__int_as_float(0x7f800000);
    }
    if (out_argmax) out_argmax[r] = (eff_m > 0) ? s_ids[0] : 0;
  }
  __syncthreads();

  if (tid < M) {
    if (out_ids) out_ids[static_cast<long long>(r) * M + tid] = s_ids[tid];
    if (out_logits) out_logits[static_cast<long long>(r) * M + tid] = s_vals[tid];
  }
}

int launch_extract_topm_bf16(const uint16_t* logits, int32_t* out_ids, float* out_logits,
                             int32_t* out_argmax, int rows, int vocab, int M, cudaStream_t stream) {
  if (!logits || rows <= 0 || vocab <= 0 || M <= 0 || M > 64) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  extract_topm_bf16_kernel<<<rows, 256, 0, stream>>>(logits, out_ids, out_logits, out_argmax, vocab,
                                                     M);
  return static_cast<int>(cudaGetLastError());
}

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

float bf16_bits_to_f32(uint16_t b) noexcept {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

struct DevAlloc {
  void* ptr = nullptr;
  void* host_ptr = nullptr;
  size_t bytes = 0;
  bool mapped_host = false;

  DevAlloc() = default;
  ~DevAlloc() { reset(); }
  DevAlloc(const DevAlloc&) = delete;
  DevAlloc& operator=(const DevAlloc&) = delete;
  DevAlloc(DevAlloc&& o) noexcept
      : ptr(o.ptr), host_ptr(o.host_ptr), bytes(o.bytes), mapped_host(o.mapped_host) {
    o.ptr = nullptr;
    o.host_ptr = nullptr;
    o.bytes = 0;
    o.mapped_host = false;
  }
  DevAlloc& operator=(DevAlloc&&) = delete;

  void swap(DevAlloc& o) noexcept {
    std::swap(ptr, o.ptr);
    std::swap(host_ptr, o.host_ptr);
    std::swap(bytes, o.bytes);
    std::swap(mapped_host, o.mapped_host);
  }

  void reset() {
    if (mapped_host) {
      if (host_ptr) cudaFreeHost(host_ptr);
      host_ptr = nullptr;
      ptr = nullptr;
      bytes = 0;
      mapped_host = false;
    } else if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
      bytes = 0;
    }
  }

  bool alloc(size_t n, std::string& err) {
    reset();
    if (n == 0) return true;
    cudaError_t ce = cudaMalloc(&ptr, n);
    if (ce != cudaSuccess) {
      err = std::string("cudaMalloc(") + std::to_string(n) + ") failed: " + cudaGetErrorString(ce);
      return false;
    }
    bytes = n;
    return true;
  }

  bool alloc_mapped_host(size_t n, std::string& err) {
    reset();
    if (n == 0) return true;
    cudaError_t ce = cudaHostAlloc(&host_ptr, n, cudaHostAllocMapped | cudaHostAllocPortable);
    if (ce != cudaSuccess) {
      err = std::string("cudaHostAlloc(") + std::to_string(n) +
            ") failed: " + cudaGetErrorString(ce);
      return false;
    }
    ce = cudaHostGetDevicePointer(&ptr, host_ptr, 0);
    if (ce != cudaSuccess) {
      cudaFreeHost(host_ptr);
      host_ptr = nullptr;
      ptr = nullptr;
      err = std::string("cudaHostGetDevicePointer failed: ") + cudaGetErrorString(ce);
      return false;
    }
    bytes = n;
    mapped_host = true;
    return true;
  }
};

struct HcWeights {
  const uint16_t* norm_w = nullptr;
  qwen4::Weight down;
  qwen4::Weight up;
  qwen4::Weight inject;
  bool has_inject = false;
};

struct GdnWeights {
  qwen4::Weight in_qkv;
  qwen4::Weight in_z;
  qwen4::Weight in_a;
  qwen4::Weight in_b;
  qwen4::Weight out_proj;
  qwen4::LoraAdapterWeight qkv_lora;
  qwen4::LoraAdapterWeight z_lora;
  qwen4::LoraAdapterWeight out_lora;
  const void* conv_w = nullptr;
  const float* a_log = nullptr;
  const float* dt_bias = nullptr;
  const void* norm_w = nullptr;
  int flags = 0;
};

struct QsaWeights {
  qwen4::Weight q_proj;
  qwen4::Weight k_proj;
  qwen4::Weight v_proj;
  qwen4::Weight o_proj;
  qwen4::Weight index_qk;
  qwen4::LoraAdapterWeight q_lora;
  qwen4::LoraAdapterWeight k_lora;
  qwen4::LoraAdapterWeight v_lora;
  qwen4::LoraAdapterWeight o_lora;
  const uint16_t* q_norm = nullptr;
  const uint16_t* k_norm = nullptr;
  const uint16_t* idx_q_norm = nullptr;
  const uint16_t* idx_k_norm = nullptr;
};

struct PleWeights {
  bool present = false;
  qwen4::Weight key_proj;
  qwen4::Weight value_proj;
  const float* norm_key = nullptr;
  const float* norm_query = nullptr;
  const float* norm_conv = nullptr;
  const float* conv_w = nullptr;
  qwen4::PleTable table;
};

struct LayerWeights {
  bool is_qsa = false;
  HcWeights attn_hc;
  HcWeights mlp_hc;
  GdnWeights gdn;
  QsaWeights qsa;
  PleWeights ple;
  qwen4::Weight router;
  qwen4::Weight shared_gate;
  qwen4::Weight shared_up;
  qwen4::Weight shared_down;
  qwen4::Weight shared_expert_gate;
  qwen4::ExpertTable experts;
};

struct GdnState {
  DevAlloc conv_tail;  // [3, C] BF16
  DevAlloc state;      // [NV, 128, 128] FP32
  // Tiny per-GDN-layer verify buffers for zero-snapshot commit
  DevAlloc v_qkv;  // [B, C] BF16
  DevAlloc v_a;    // [B, NV] BF16
  DevAlloc v_b;    // [B, NV] BF16
};

struct QsaState {
  DevAlloc k_cache;      // [kv_heads, max_ctx, head_dim] BF16 (when !use_fp8_kv)
  DevAlloc v_cache;      // [kv_heads, max_ctx, head_dim] BF16 (when !use_fp8_kv)
  DevAlloc k_cache_fp8;  // [kv_heads, max_ctx, head_dim] FP8 E4M3 (when use_fp8_kv)
  DevAlloc v_cache_fp8;  // [kv_heads, max_ctx, head_dim] FP8 E4M3 (when use_fp8_kv)
  DevAlloc k_scale;      // [kv_heads, max_ctx] FP32 (when use_fp8_kv)
  DevAlloc v_scale;      // [kv_heads, max_ctx] FP32 (when use_fp8_kv)
  DevAlloc idx_k_cache;  // [max_ctx, idx_dim] BF16
};

struct PleState {
  DevAlloc conv_tail;  // [(taps-1)*dilation, streams*hidden] BF16
  int32_t hist[2] = {0, 0};
};

struct SessionSlot {
  // Slot 0 aliases Impl's primary gdn_states/qsa_states/ple_state/d_gen_seen (owns_storage=false).
  // Slots 1..allocated_slots-1 own independent per-slot KV/GDN/PLE/seen buffers.
  std::vector<GdnState> gdn_states;
  std::vector<QsaState> qsa_states;
  PleState ple_state;
  DevAlloc d_gen_seen;
  DevAlloc d_router_nonfinite;  // isolated per-slot [1] uint32 router quarantine flag
  int pos = 0;
  int32_t ple_hist[2] = {0, 0};
  uint64_t step_idx = 0;
  int snap_target = -1;
  bool owns_storage = false;
  // Cross-slot GPU prefix sharing metadata (tracks intact, quarantine-verified QSA KV in this slot).
  std::vector<int32_t> qsa_kv_tokens;
  int qsa_kv_verified_len = 0;
  uint64_t qsa_kv_aux = 0;
  int pool_ckpt_targets[2] = {-1, -1};
  bool prefill_poisoned = false;
  // Single-slot speculative fast-path state (Dual-SAM history + DFlash2 adaptive W).
  std::vector<int32_t> spec_history;
  int32_t spec_prompt_len = 0;
  int spec_cur_w = 0;
  double spec_ewma_acc = 0.0;
  int spec_sam_cooldown = 0;
};

struct DFlash2LayerWeights {
  const uint16_t* input_norm = nullptr;
  const uint16_t* post_norm = nullptr;
  const uint16_t* attn_conv_base = nullptr;
  qwen4::Weight attn_conv_proj;
  const uint16_t* mlp_conv_base = nullptr;
  qwen4::Weight mlp_conv_proj;
  qwen4::Weight q_proj;
  qwen4::Weight k_proj;
  qwen4::Weight v_proj;
  qwen4::Weight o_proj;
  const uint16_t* q_norm = nullptr;
  const uint16_t* k_norm = nullptr;
  qwen4::Weight gate_proj;
  qwen4::Weight up_proj;
  qwen4::Weight down_proj;
};

struct DFlash2LayerState {
  DevAlloc k_ring;  // [ring_size, kv_heads, head_dim] BF16
  DevAlloc v_ring;  // [ring_size, kv_heads, head_dim] BF16
};

// Lightweight recurrent-only checkpoint for Tier-1 zero-copy GPU QSA KV prefix caching.
// Stores ONLY non-append-only state (GDN state + GDN conv_tail + PLE conv_tail + DFlash2 rings),
// leaving all gigabytes of append-only QSA KV cache completely untouched in GPU VRAM!
struct Qwen4RecurrentCkpt {
  std::vector<uint8_t> gdn_state;
  std::vector<uint8_t> gdn_conv_tail;
  std::vector<uint8_t> ple_conv_tail;
  std::vector<uint8_t> dflash2_ring;
  int32_t rope_delta = 0;
  int32_t ple_hist[2] = {0, 0};
};

enum class TapMode : int {
  HcMixNext = 0,
  HcMixSame = 1,
  MeanAfter = 2,
};

struct StagedUploadPlan {
  std::vector<UploadJob> raw_jobs;
  std::vector<QuantJob> quant_jobs;
  std::vector<Nvfp4QuantJob> nvfp4_jobs;
  // Keep host-synthesized buffers alive until upload_batch completes
  std::vector<std::vector<uint8_t>> host_keep;

  const void* keep_copy(const void* data, size_t nbytes) {
    std::vector<uint8_t> buf(nbytes);
    if (nbytes > 0) std::memcpy(buf.data(), data, nbytes);
    const void* p = buf.data();
    host_keep.push_back(std::move(buf));
    return p;
  }
};

}  // namespace

struct Qwen4Engine::Impl {
  SafetensorsStore store;
  RuntimeModelConfig cfg;
  Qwen4EngineOptions opts;
  Qwen4Stats stats;

  cudaStream_t stream = nullptr;
  std::vector<DevAlloc> pool;
  std::vector<void*> registered_host_ptrs;

  // Pinned host scalars for low-latency decode & speculative round I/O
  int32_t* h_tok_in = nullptr;
  int32_t* h_tok_out = nullptr;
  int32_t* h_spec_out = nullptr;   // [1 + max_verify_rows] int32: [0]=accepted_count, [1..B]=tokens
  int32_t* h_verify_in = nullptr;  // [max_verify_rows] int32: [anchor, sam_draft[0..k-1]]

  // Track A/B active runtime configuration
  bool use_fp8_kv = false;
  bool use_lm_2pass = false;
  bool use_lm_pca32 = false;
  bool use_mxf4_prefill = false;
  bool poisoned = false;
  bool ple_hist_dirty = false;
  int cc_major = 0;
  int cc_minor = 0;
  GpuProfile gpu_prof;
  int max_verify_rows = 1;
  int qsa_max_rows = 1;
  int qsa_tc_max_rows = 1;
  int allocated_slots = 1;
  int num_gdn_layers = 0;
  int num_qsa_layers = 0;
  std::vector<int> layer_gdn_idx;
  std::vector<int> layer_qsa_idx;
  std::string loaded_model_dir;

  // Static CUDA Graphs
  cudaGraph_t decode_graph = nullptr;
  cudaGraphExec_t decode_graph_exec = nullptr;
  cudaGraph_t spec_graph = nullptr;
  cudaGraphExec_t spec_graph_exec = nullptr;
  cudaGraph_t spec_graph_w4 = nullptr;
  cudaGraphExec_t spec_graph_exec_w4 = nullptr;

  // Lazy-captured per-(B, qsa_bucket, sampled, steered) CUDA Graphs for batched decode.
  struct BatchedDecodeGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    uint64_t last_use = 0;
    uint32_t hits = 0;
    bool capture_failed = false;
  };
  static constexpr size_t kMaxBatDecodeGraphs = 64;
  std::unordered_map<int, BatchedDecodeGraph> bat_decode_graphs;
  uint64_t bat_graph_lru_clock = 0;

  void destroy_bat_decode_graphs() {
    if (stream && !bat_decode_graphs.empty()) {
      (void)cudaStreamSynchronize(stream);
    }
    for (auto& kv : bat_decode_graphs) {
      if (kv.second.exec) cudaGraphExecDestroy(kv.second.exec);
      if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
    }
    bat_decode_graphs.clear();
  }

  const uint16_t* embed_w = nullptr;
  qwen4::Weight lm_head;
  HcWeights readout_hc;
  std::vector<LayerWeights> layers;

  std::vector<GdnState> gdn_states;
  std::vector<QsaState> qsa_states;
  PleState ple_state;
  int ple_layer = -1;
  int top_k = 8;
  int pos = 0;

  Qwen4VisionEncoder vision;
  int32_t rope_delta = 0;

  // Device-resident decode state (for static CUDA Graph replay)
  DevAlloc d_pos;           // [1] int32
  DevAlloc d_rope_delta;    // [1] int32 (post-prefill mRoPE offset for multimodal decode)
  DevAlloc d_ple_hist2;     // [2] int32
  DevAlloc d_mrope_pos;     // [R * 3] int32 (3D mRoPE (T, H, W) per row during multimodal prefill)
  DevAlloc d_vis_slot_idx;  // [R] int32 (index into d_vis_embeds or -1)
  DevAlloc d_vis_embeds;    // [total_vis_tokens, D] BF16 (grown dynamically)
  DevAlloc d_tokens;      // [R] int32
  DevAlloc d_ngram_toks;  // [R * 3] int32
  DevAlloc d_h;           // [R, S*D] BF16
  DevAlloc d_normed;      // [R, S*D] BF16
  DevAlloc d_hc_down;     // [R, lowrank] BF16
  DevAlloc d_hc_low;      // [R, lowrank] BF16
  DevAlloc d_hc_up;       // [R, S*D] BF16
  DevAlloc d_hc_inj_raw;  // [R, S] BF16
  DevAlloc d_hc_inj;      // [R, S] BF16
  DevAlloc d_mixed;       // [R, D] BF16
  DevAlloc d_branch;      // [R, D] BF16
  DevAlloc d_qkv;         // [R, max(C_gdn, 2*H*D)] BF16
  DevAlloc d_z;           // [R, max(NV*128, H*D)] BF16
  DevAlloc d_a;           // [R, NV] BF16
  DevAlloc d_b;           // [R, NV] BF16
  DevAlloc d_k_new;       // [R, kv_heads*head_dim] BF16
  DevAlloc d_v_new;       // [R, kv_heads*head_dim] BF16
  DevAlloc d_idx_qk;      // [R, (idx_h+1)*idx_dim] BF16
  DevAlloc d_router_log;  // [R, E] BF16
  DevAlloc d_picks;       // [R, top_k] int32
  DevAlloc d_weights;     // [R, top_k] BF16
  DevAlloc d_logits;      // [max_verify_rows, vocab] BF16 (only allocated when !use_lm_2pass)
  DevAlloc d_argmax_id;   // [max_verify_rows] int32
  DevAlloc d_qsa_ws;      // max(qsa_workspace_bytes, qsa_prefill_tc_workspace_bytes)
  DevAlloc d_ple_ws;
  DevAlloc d_prefill_ws;  // shared 256B-aligned workspace for mxf4 GEMM, MoE, and WY/TC GDN
  DevAlloc d_lora_ws;     // [R, max_lora_rank] FP32 scratch when --lora is active
  int max_lora_rank = 0;
  std::vector<const uint16_t*> steering_vecs;  // [L] optional per-layer 1D BF16 steering vector
  uint64_t steering_digest = 0;                // FNV-1a digest of loaded steering vectors
  float active_steering_scale = 0.0f;          // per-request steering scale (0.0 = bit-exact stock)
  DevAlloc d_bat_steer_scale;                  // [allocated_slots] FP32 per-row steering scale
  float* h_bat_steer_scale = nullptr;
  DevAlloc d_router_nonfinite;                 // [1] uint32 warp-wide non-finite router quarantine flag
  DevAlloc d_bat_router_nonfinite;             // [1] uint32 isolated decode_batch router flag (no slot race)
  uint32_t* h_router_nonfinite = nullptr;      // pinned host mirror read alongside h_tok_out (0 extra syncs)

  // Track 2: shared pre-quantized NVFP4 activation buffers [R, max(D, NV*128)]
  DevAlloc d_x_q4;      // [R, max_pq_k / 8] uint32
  DevAlloc d_x_s4;      // [R, max_pq_k / 64] uint32
  DevAlloc d_x_tok_sc;  // [R] FP32

  // Track 3: multi-slot continuous batching state pool & pointer tables (only when max_slots > 1)
  std::vector<SessionSlot> slot_pool;
  DevAlloc d_bat_gdn_state;  // [num_gdn_layers * allocated_slots] float*
  DevAlloc d_bat_gdn_conv;   // [num_gdn_layers * allocated_slots] uint16_t*
  DevAlloc d_bat_qsa_k;       // [num_qsa_layers * allocated_slots] uint16_t* (BF16 KV)
  DevAlloc d_bat_qsa_v;       // [num_qsa_layers * allocated_slots] uint16_t* (BF16 KV)
  DevAlloc d_bat_qsa_k_fp8;   // [num_qsa_layers * allocated_slots] uint8_t*  (FP8 KV)
  DevAlloc d_bat_qsa_v_fp8;   // [num_qsa_layers * allocated_slots] uint8_t*  (FP8 KV)
  DevAlloc d_bat_qsa_ks;      // [num_qsa_layers * allocated_slots] float*    (FP8 KV)
  DevAlloc d_bat_qsa_vs;      // [num_qsa_layers * allocated_slots] float*    (FP8 KV)
  DevAlloc d_bat_qsa_ik;      // [num_qsa_layers * allocated_slots] uint16_t*
  DevAlloc d_bat_qsa_pos;     // [allocated_slots] int32_t
  DevAlloc d_bat_ple_tail;    // [allocated_slots] uint16_t*

  float** h_bat_gdn_state = nullptr;
  uint16_t** h_bat_gdn_conv = nullptr;
  uint16_t** h_bat_qsa_k = nullptr;
  uint16_t** h_bat_qsa_v = nullptr;
  uint8_t** h_bat_qsa_k_fp8 = nullptr;
  uint8_t** h_bat_qsa_v_fp8 = nullptr;
  float** h_bat_qsa_ks = nullptr;
  float** h_bat_qsa_vs = nullptr;
  uint16_t** h_bat_qsa_ik = nullptr;
  int32_t* h_bat_qsa_pos = nullptr;
  uint16_t** h_bat_ple_tail = nullptr;
  int32_t* h_bat_tok_in = nullptr;
  int32_t* h_bat_tok_out = nullptr;
  int32_t* h_bat_ngrams = nullptr;

  std::unique_ptr<IBatchedModelBackend> batched_backend_ptr;

  // 2-pass sign-sketch / certified Rank-32 PCA lm_head + top-M sampling buffers
  qwen4::LmHeadSignSketch lm_sketch;
  DevAlloc d_lm_sketch_bits;   // [V, D/32] uint32
  DevAlloc d_lm_sketch_norms;  // [V] FP32
  DevAlloc d_lm_2pass_ws;      // lm_head_2pass_workspace_bytes(max_verify_rows, V, kLm2PassTopCands)
  qwen4::LmHeadPca32 lm_pca;
  DevAlloc d_lm_pca_u;         // [V, 32] FP16
  DevAlloc d_lm_pca_v;         // [32, D] FP32
  DevAlloc d_lm_pca_r;         // [V] FP32
  DevAlloc d_lm_pca_ws;        // lm_head_pca32_workspace_bytes(max_verify_rows, V, kLm2PassTopCands)
  DevAlloc d_lm_top_ids;       // [max_verify_rows, kSampleTopM] int32
  DevAlloc d_lm_top_logits;    // [max_verify_rows, kSampleTopM] FP32
  DevAlloc d_gen_seen;         // [V] uint8 bitmap of generated tokens for exact 0-TV presence_penalty

  // Track B: Dual-SAM suffix drafter + Tier-1 In-Place GPU KV tracker + Tier-2 PrefixSnapshotStore
  DualSamDrafter sam_drafter;
  KvPrefixTracker<Qwen4RecurrentCkpt> live_kv_tracker{4};
  bool pending_reset = false;
  bool live_df_valid = false;
  // Cross-slot GPU-to-GPU shared prefix pool (for multi-slot continuous batching on e.g. x42).
  // Stores bounded recurrent-only checkpoints (~60 MiB each); QSA KV lives in donor slots' VRAM
  // and is reused 0-copy (same slot) or via async GDDR7 D2D copy (~0.05 ms for 4K tokens).
  struct SlotPrefixEntry {
    std::vector<int32_t> tokens;
    uint64_t aux_digest = 0;
    uint64_t last_use = 0;
    Qwen4RecurrentCkpt payload;
  };
  static constexpr size_t kMaxSlotPrefixEntries = 16;
  std::vector<SlotPrefixEntry> slot_prefix_pool;
  uint64_t slot_prefix_lru_clock = 0;
  std::unique_ptr<PrefixSnapshotStore> snap_store;
  SnapshotCompatKey snap_compat_key;
  static constexpr size_t kSnapStageBytes = 8ull * 1024ull * 1024ull;  // 2 x 8 MiB double-buffered PCIe DMA
  uint8_t* h_snap_stage[2] = {nullptr, nullptr};
  cudaEvent_t ev_snap_stage[2] = {nullptr, nullptr};
  size_t max_single_snap_bytes = 4ull << 30;

  // M3 DFlash2 drafter weights, state, and workspaces
  bool dflash2_ready = false;
  int dflash2_owner_slot = -1;
  int dflash2_synced_pos = -1;
  std::vector<int32_t> spec_sam_draft_buf;
  std::vector<int32_t> spec_round_toks;
  DFlash2ModelFiles df_files;
  DFlash2Config df_cfg;
  int draft_block = 8;
  TapMode tap_mode = TapMode::HcMixNext;
  std::vector<int> tap_layer_slot;  // [L] -> tap slot index or -1
  int num_taps = 0;

  qwen4::Weight df_fc;
  const uint16_t* df_hidden_norm = nullptr;
  const uint16_t* df_norm = nullptr;
  qwen4::Weight df_sel_proj;
  const uint16_t* df_pred_cb = nullptr;
  const uint16_t* df_succ_cb = nullptr;
  std::vector<DFlash2LayerWeights> df_layers;
  std::vector<DFlash2LayerState> df_states;

  // Draft lm_head (either 64K lossless shortlist or target lm_head)
  qwen4::Weight df_lm_head;
  const uint32_t* d_df_shortlist_ids = nullptr;
  int df_head_vocab = 0;

  // Speculative verify + draft buffers
  DevAlloc d_anchor;          // [1] int32
  DevAlloc d_next_anchor;     // [1] int32
  DevAlloc d_spec_out;        // [1 + B] int32: [0]=accepted_count, [1..B]=accepted_tokens
  DevAlloc d_ple_emb;         // [B, 2048] BF16
  DevAlloc d_ple_keys;        // [B, S*D] BF16
  DevAlloc d_ple_vals;        // [B, D] BF16
  DevAlloc d_ple_norm_gated;  // [B, S*D] BF16

  DevAlloc d_taps;           // [R, num_taps * D] BF16
  DevAlloc d_df_ctx_fc;      // [R, D] BF16
  DevAlloc d_df_ctx_h;       // [R, D] BF16
  DevAlloc d_df_ctx_k;       // [R, kv_heads * head_dim] BF16
  DevAlloc d_df_ctx_v;       // [R, kv_heads * head_dim] BF16
  DevAlloc d_df_in_ids;      // [B] int32
  DevAlloc d_df_h;           // [B, D] BF16
  DevAlloc d_df_norm;        // [B, D] BF16
  DevAlloc d_df_dyn;         // [B, 4 * groups] BF16
  DevAlloc d_df_conv_in;     // [B, D] BF16
  DevAlloc d_df_q_raw;       // [B, QH * HD] BF16
  DevAlloc d_df_k_raw;       // [B, KVH * HD] BF16
  DevAlloc d_df_v_raw;       // [B, KVH * HD] BF16
  DevAlloc d_df_q;           // [B, QH * HD] BF16
  DevAlloc d_df_k_blk;       // [B, KVH * HD] BF16
  DevAlloc d_df_v_blk;       // [B, KVH * HD] BF16
  DevAlloc d_df_attn_out;    // [B, QH * HD] BF16
  DevAlloc d_df_attn_part;   // sliding_gqa_partial_bytes
  DevAlloc d_df_o_out;       // [B, D] BF16
  DevAlloc d_df_gate;        // [B, inter] BF16
  DevAlloc d_df_up;          // [B, inter] BF16
  DevAlloc d_df_act;         // [B, inter] BF16
  DevAlloc d_df_final;       // [B-1, D] BF16
  DevAlloc d_df_logits;      // [B-1, df_head_vocab] BF16
  DevAlloc d_df_uvals;       // [B-1, top_k] FP32
  DevAlloc d_df_uids;        // [B-1, top_k] uint32
  DevAlloc d_df_hsel;        // [B-1, rank] BF16

  qwen4::QsaConfig qsa_cfg;

  ~Impl() {
    destroy_bat_decode_graphs();
    if (spec_graph_exec_w4) cudaGraphExecDestroy(spec_graph_exec_w4);
    if (spec_graph_w4) cudaGraphDestroy(spec_graph_w4);
    if (spec_graph_exec) cudaGraphExecDestroy(spec_graph_exec);
    if (spec_graph) cudaGraphDestroy(spec_graph);
    if (decode_graph_exec) cudaGraphExecDestroy(decode_graph_exec);
    if (decode_graph) cudaGraphDestroy(decode_graph);
    if (stream) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
    for (int s = 0; s < 2; ++s) {
      if (ev_snap_stage[s]) cudaEventDestroy(ev_snap_stage[s]);
      if (h_snap_stage[s]) cudaFreeHost(h_snap_stage[s]);
    }
    if (h_tok_in) cudaFreeHost(h_tok_in);
    if (h_tok_out) cudaFreeHost(h_tok_out);
    if (h_spec_out) cudaFreeHost(h_spec_out);
    if (h_verify_in) cudaFreeHost(h_verify_in);
    if (h_bat_gdn_state) cudaFreeHost(h_bat_gdn_state);
    if (h_bat_gdn_conv) cudaFreeHost(h_bat_gdn_conv);
    if (h_bat_qsa_k) cudaFreeHost(h_bat_qsa_k);
    if (h_bat_qsa_v) cudaFreeHost(h_bat_qsa_v);
    if (h_bat_qsa_k_fp8) cudaFreeHost(h_bat_qsa_k_fp8);
    if (h_bat_qsa_v_fp8) cudaFreeHost(h_bat_qsa_v_fp8);
    if (h_bat_qsa_ks) cudaFreeHost(h_bat_qsa_ks);
    if (h_bat_qsa_vs) cudaFreeHost(h_bat_qsa_vs);
    if (h_bat_qsa_ik) cudaFreeHost(h_bat_qsa_ik);
    if (h_bat_qsa_pos) cudaFreeHost(h_bat_qsa_pos);
    if (h_bat_ple_tail) cudaFreeHost(h_bat_ple_tail);
    if (h_bat_tok_in) cudaFreeHost(h_bat_tok_in);
    if (h_bat_tok_out) cudaFreeHost(h_bat_tok_out);
    if (h_bat_ngrams) cudaFreeHost(h_bat_ngrams);
    if (h_bat_steer_scale) cudaFreeHost(h_bat_steer_scale);
    if (h_router_nonfinite) cudaFreeHost(h_router_nonfinite);
    for (void* p : registered_host_ptrs) {
      cudaHostUnregister(p);
    }
  }

  template <typename T>
  const T* stage_raw(const void* src, size_t bytes, bool copy_host, StagedUploadPlan& plan,
                     std::string& err) {
    DevAlloc a;
    if (!a.alloc(bytes, err)) return nullptr;
    const T* p = static_cast<const T*>(a.ptr);
    if (bytes > 0) {
      const void* hsrc = copy_host ? plan.keep_copy(src, bytes) : src;
      plan.raw_jobs.push_back(UploadJob{hsrc, a.ptr, bytes});
    }
    stats.device_weight_bytes += bytes;
    pool.push_back(std::move(a));
    return p;
  }

  const uint16_t* stage_bf16_tensor(const SafetensorsStore& st, const std::string& key,
                                    StagedUploadPlan& plan, std::string& err) {
    const TensorView* tv = st.find(key);
    if (!tv) {
      err = "missing tensor: " + key;
      return nullptr;
    }
    if (tv->dtype != DType::BF16) {
      err = "expected BF16 for " + key;
      return nullptr;
    }
    return stage_raw<uint16_t>(tv->data, tv->nbytes, /*copy_host=*/false, plan, err);
  }

  const float* stage_as_f32(const SafetensorsStore& st, const std::string& key, bool add_one,
                            StagedUploadPlan& plan, std::string& err) {
    const TensorView* tv = st.find(key);
    if (!tv) {
      err = "missing tensor: " + key;
      return nullptr;
    }
    size_t count = 1;
    for (int64_t d : tv->shape) count *= static_cast<size_t>(d);
    std::vector<float> tmp(count);
    if (tv->dtype == DType::F32) {
      std::memcpy(tmp.data(), tv->data, count * sizeof(float));
      if (add_one) {
        for (float& v : tmp) v += 1.0f;
      }
    } else if (tv->dtype == DType::BF16) {
      const auto* src = reinterpret_cast<const uint16_t*>(tv->data);
      for (size_t i = 0; i < count; ++i) {
        tmp[i] = bf16_bits_to_f32(src[i]) + (add_one ? 1.0f : 0.0f);
      }
    } else {
      err = "unsupported dtype for f32 conversion: " + key;
      return nullptr;
    }
    return stage_raw<float>(tmp.data(), count * sizeof(float), /*copy_host=*/true, plan, err);
  }

  bool stage_linear_tv(const TensorView* w, const SafetensorsStore& st, const std::string& prefix,
                       qwen4::Weight& out, bool allow_w8a16, bool allow_nvfp4,
                       StagedUploadPlan& plan, std::string& err) {
    if (!w) {
      err = "missing weight: " + prefix + ".weight";
      return false;
    }
    if (w->dtype == DType::BF16) {
      if (allow_nvfp4 && w->shape.size() == 2 && w->shape[0] >= 64 && w->shape[1] >= 256 &&
          (w->shape[1] % 16) == 0) {
        const int n = static_cast<int>(w->shape[0]);
        const int k = static_cast<int>(w->shape[1]);
        DevAlloc aq, asc;
        if (!aq.alloc(static_cast<size_t>(n) * (k / 2), err) ||
            !asc.alloc(static_cast<size_t>(n) * (k / 16), err)) {
          return false;
        }
        out.format = qwen4::WeightFormat::NVFP4;
        out.weight = aq.ptr;
        out.scale = static_cast<const uint8_t*>(asc.ptr);
        out.global_scale = 1.0f;
        out.row_scale = nullptr;
        plan.nvfp4_jobs.push_back(Nvfp4QuantJob{/*is_mxfp8=*/false, w->data, nullptr,
                                                static_cast<uint8_t*>(aq.ptr),
                                                static_cast<uint8_t*>(asc.ptr), &out.global_scale,
                                                n, k});
        stats.device_weight_bytes += aq.bytes + asc.bytes;
        pool.push_back(std::move(aq));
        pool.push_back(std::move(asc));
        return true;
      }
      if (allow_w8a16 && opts.quantize_w8a16 && w->shape.size() == 2 && w->shape[0] >= 64 &&
          w->shape[1] >= 256) {
        const int n = static_cast<int>(w->shape[0]);
        const int k = static_cast<int>(w->shape[1]);
        DevAlloc aq, asc;
        if (!aq.alloc(static_cast<size_t>(n) * k, err) ||
            !asc.alloc(static_cast<size_t>(n) * sizeof(float), err)) {
          return false;
        }
        plan.quant_jobs.push_back(QuantJob{w->data, static_cast<int8_t*>(aq.ptr),
                                           static_cast<float*>(asc.ptr), n, k});
        out.format = qwen4::WeightFormat::W8A16;
        out.weight = aq.ptr;
        out.scale = nullptr;
        out.global_scale = 1.0f;
        out.row_scale = static_cast<const float*>(asc.ptr);
        stats.device_weight_bytes += aq.bytes + asc.bytes;
        pool.push_back(std::move(aq));
        pool.push_back(std::move(asc));
        return true;
      }

      out.format = qwen4::WeightFormat::BF16;
      out.weight = stage_raw<uint16_t>(w->data, w->nbytes, /*copy_host=*/false, plan, err);
      out.scale = nullptr;
      out.global_scale = 1.0f;
      out.row_scale = nullptr;
      return out.weight != nullptr;
    }
    if (w->dtype == DType::F8_E4M3) {
      const TensorView* s = st.find(prefix + ".weight_scale");
      if (!s || s->dtype != DType::U8) {
        err = "missing MXFP8 U8 weight_scale for " + prefix;
        return false;
      }
      if (allow_nvfp4 && w->shape.size() == 2 && w->shape[0] >= 64 && w->shape[1] >= 256 &&
          (w->shape[1] % 32) == 0) {
        const int n = static_cast<int>(w->shape[0]);
        const int k = static_cast<int>(w->shape[1]);
        DevAlloc aq, asc;
        if (!aq.alloc(static_cast<size_t>(n) * (k / 2), err) ||
            !asc.alloc(static_cast<size_t>(n) * (k / 16), err)) {
          return false;
        }
        out.format = qwen4::WeightFormat::NVFP4;
        out.weight = aq.ptr;
        out.scale = static_cast<const uint8_t*>(asc.ptr);
        out.global_scale = 1.0f;
        out.row_scale = nullptr;
        plan.nvfp4_jobs.push_back(Nvfp4QuantJob{/*is_mxfp8=*/true, w->data, s->data,
                                                static_cast<uint8_t*>(aq.ptr),
                                                static_cast<uint8_t*>(asc.ptr), &out.global_scale,
                                                n, k});
        stats.device_weight_bytes += aq.bytes + asc.bytes;
        pool.push_back(std::move(aq));
        pool.push_back(std::move(asc));
        return true;
      }
      out.format = qwen4::WeightFormat::MXFP8;
      out.weight = stage_raw<uint8_t>(w->data, w->nbytes, /*copy_host=*/false, plan, err);
      if (!out.weight) return false;
      out.scale = stage_raw<uint8_t>(s->data, s->nbytes, /*copy_host=*/false, plan, err);
      out.global_scale = 1.0f;
      out.row_scale = nullptr;
      return out.scale != nullptr;
    }
    if (w->dtype == DType::U8) {
      const TensorView* s = st.find(prefix + ".weight_scale");
      const TensorView* s2 = st.find(prefix + ".weight_scale_2");
      if (!s || s->dtype != DType::F8_E4M3 || !s2 || s2->dtype != DType::F32) {
        err = "missing NVFP4 weight_scale / weight_scale_2 for " + prefix;
        return false;
      }
      out.format = qwen4::WeightFormat::NVFP4;
      out.weight = stage_raw<uint8_t>(w->data, w->nbytes, /*copy_host=*/false, plan, err);
      if (!out.weight) return false;
      out.scale = stage_raw<uint8_t>(s->data, s->nbytes, /*copy_host=*/false, plan, err);
      if (!out.scale) return false;
      std::memcpy(&out.global_scale, s2->data, sizeof(float));
      out.row_scale = nullptr;
      return true;
    }
    err = "unsupported weight dtype for " + prefix;
    return false;
  }

  bool stage_linear(const std::string& prefix, qwen4::Weight& out, bool allow_w8a16,
                    StagedUploadPlan& plan, std::string& err, bool allow_nvfp4_override = true) {
    const bool use_nvfp4 = allow_w8a16 && allow_nvfp4_override && opts.quantize_w4a16_dense;
    return stage_linear_tv(store.find(prefix + ".weight"), store, prefix, out, allow_w8a16,
                           use_nvfp4, plan, err);
  }

  bool stage_hc(const std::string& prefix, bool has_inject, HcWeights& hc, StagedUploadPlan& plan,
                std::string& err) {
    hc.norm_w = stage_bf16_tensor(store, prefix + ".hc_norm.weight", plan, err);
    if (!hc.norm_w) return false;
    if (!stage_linear(prefix + ".input_mix_weight_down", hc.down, /*allow_w8a16=*/true, plan, err))
      return false;
    if (!stage_linear(prefix + ".input_mix_weight_up", hc.up, /*allow_w8a16=*/true, plan, err))
      return false;
    hc.has_inject = has_inject;
    if (has_inject) {
      if (!stage_linear(prefix + ".block_inject_weight", hc.inject, /*allow_w8a16=*/false, plan,
                        err))
        return false;
    }
    return true;
  }

  // Parallel multi-threaded staging + async H2D upload across all 40 layers of NVFP4 experts!
  bool load_all_experts_parallel(const std::string& pre, int L, StagedUploadPlan& ptr_plan,
                                 std::string& err) {
    const int E = static_cast<int>(cfg.num_experts);
    const char* projs[3] = {"gate_proj", "up_proj", "down_proj"};

    struct LayerExpertPlan {
      DevAlloc w_dev[3];
      DevAlloc s_dev[3];
      std::vector<const uint8_t*> w_ptrs[3];
      std::vector<const uint8_t*> s_ptrs[3];
      std::vector<float> gs[3];
      std::vector<const TensorView*> wtv[3];
      std::vector<const TensorView*> stv[3];
      size_t total_w[3] = {0, 0, 0};
      size_t total_s[3] = {0, 0, 0};
      bool offload_host = false;
    };

    std::vector<LayerExpertPlan> plans(L);
    for (int i = 0; i < L; ++i) {
      std::string lpre = pre + "layers." + std::to_string(i);
      auto& pl = plans[i];
      for (int p = 0; p < 3; ++p) {
        pl.w_ptrs[p].resize(E);
        pl.s_ptrs[p].resize(E);
        pl.gs[p].resize(E);
        pl.wtv[p].resize(E);
        pl.stv[p].resize(E);
        for (int e = 0; e < E; ++e) {
          std::string key = lpre + ".mlp.experts." + std::to_string(e) + "." + projs[p];
          pl.wtv[p][e] = store.find(key + ".weight");
          pl.stv[p][e] = store.find(key + ".weight_scale");
          const TensorView* s2 = store.find(key + ".weight_scale_2");
          if (!pl.wtv[p][e] || !pl.stv[p][e] || !s2) {
            err = "missing expert NVFP4 tensor: " + key;
            return false;
          }
          std::memcpy(&pl.gs[p][e], s2->data, sizeof(float));
          pl.total_w[p] += pl.wtv[p][e]->nbytes;
          pl.total_s[p] += pl.stv[p][e]->nbytes;
        }
      }
    }

    // Decide how many MoE layers reside in device VRAM vs mapped pinned host RAM.
    int gpu_layers = L;
    if (opts.moe_gpu_layers >= 0) {
      gpu_layers = std::clamp(opts.moe_gpu_layers, 0, L);
    } else if (!gpu_prof.integrated) {
      size_t cur_free = 0, cur_total = 0;
      if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess && cur_total > 0) {
        constexpr size_t kGiB = size_t{1} << 30;
        const size_t headroom =
            (cur_total <= 10 * kGiB) ? (size_t{1280} << 20) : (size_t{2560} << 20);
        const size_t budget = (cur_free > headroom) ? (cur_free - headroom) : 0;
        size_t used = 0;
        int fit = 0;
        for (int i = 0; i < L; ++i) {
          const size_t layer_b = plans[i].total_w[0] + plans[i].total_s[0] +
                                 plans[i].total_w[1] + plans[i].total_s[1] +
                                 plans[i].total_w[2] + plans[i].total_s[2];
          if (used + layer_b <= budget) {
            used += layer_b;
            ++fit;
          } else {
            break;
          }
        }
        gpu_layers = fit;
      }
    }

    stats.moe_gpu_layers_active = gpu_layers;
    stats.moe_offload_layers = L - gpu_layers;
    if (stats.moe_offload_layers > 0) {
      std::fprintf(stderr,
                   "blackfold: MoE hybrid placement: %d/%d layers in VRAM, %d/%d layers in "
                   "mapped pinned host RAM\n",
                   gpu_layers, L, L - gpu_layers, L);
    }

    for (int i = 0; i < L; ++i) {
      auto& pl = plans[i];
      pl.offload_host = (i >= gpu_layers);
      for (int p = 0; p < 3; ++p) {
        if (pl.offload_host) {
          if (!pl.w_dev[p].alloc_mapped_host(pl.total_w[p], err) ||
              !pl.s_dev[p].alloc_mapped_host(pl.total_s[p], err)) {
            return false;
          }
          stats.host_offload_weight_bytes += pl.total_w[p] + pl.total_s[p];
        } else {
          if (!pl.w_dev[p].alloc(pl.total_w[p], err) || !pl.s_dev[p].alloc(pl.total_s[p], err)) {
            return false;
          }
          stats.device_weight_bytes += pl.total_w[p] + pl.total_s[p];
        }
      }
    }

    const int nthreads = std::min(std::max(1, opts.upload_threads), L);
    std::atomic<int> next_layer{0};
    std::atomic<bool> failed{false};

    auto worker_fn = [&]() {
      if (opts.pin_pcores) pin_to_gb10_pcores(false);
      cudaSetDevice(opts.device_id);
      cudaStream_t local_stream = nullptr;
      if (cudaStreamCreateWithFlags(&local_stream, cudaStreamNonBlocking) != cudaSuccess) {
        failed.store(true);
        return;
      }
      uint8_t* stage_w = nullptr;
      uint8_t* stage_s = nullptr;
      size_t stage_w_cap = 0, stage_s_cap = 0;

      while (!failed.load()) {
        int i = next_layer.fetch_add(1);
        if (i >= L) break;
        auto& pl = plans[i];
        for (int p = 0; p < 3; ++p) {
          auto* wbase = static_cast<uint8_t*>(pl.w_dev[p].ptr);
          auto* sbase = static_cast<uint8_t*>(pl.s_dev[p].ptr);
          if (pl.offload_host) {
            auto* whost = static_cast<uint8_t*>(pl.w_dev[p].host_ptr);
            auto* shost = static_cast<uint8_t*>(pl.s_dev[p].host_ptr);
            size_t wo = 0, so = 0;
            for (int e = 0; e < E; ++e) {
              std::memcpy(whost + wo, pl.wtv[p][e]->data, pl.wtv[p][e]->nbytes);
              std::memcpy(shost + so, pl.stv[p][e]->data, pl.stv[p][e]->nbytes);
              pl.w_ptrs[p][e] = wbase + wo;
              pl.s_ptrs[p][e] = sbase + so;
              wo += pl.wtv[p][e]->nbytes;
              so += pl.stv[p][e]->nbytes;
            }
            continue;
          }
          if (pl.total_w[p] > stage_w_cap) {
            if (stage_w) cudaFreeHost(stage_w);
            if (cudaMallocHost(&stage_w, pl.total_w[p]) != cudaSuccess) {
              failed.store(true);
              break;
            }
            stage_w_cap = pl.total_w[p];
          }
          if (pl.total_s[p] > stage_s_cap) {
            if (stage_s) cudaFreeHost(stage_s);
            if (cudaMallocHost(&stage_s, pl.total_s[p]) != cudaSuccess) {
              failed.store(true);
              break;
            }
            stage_s_cap = pl.total_s[p];
          }
          size_t wo = 0, so = 0;
          for (int e = 0; e < E; ++e) {
            std::memcpy(stage_w + wo, pl.wtv[p][e]->data, pl.wtv[p][e]->nbytes);
            std::memcpy(stage_s + so, pl.stv[p][e]->data, pl.stv[p][e]->nbytes);
            pl.w_ptrs[p][e] = wbase + wo;
            pl.s_ptrs[p][e] = sbase + so;
            wo += pl.wtv[p][e]->nbytes;
            so += pl.stv[p][e]->nbytes;
          }
          if (cudaMemcpyAsync(wbase, stage_w, pl.total_w[p], cudaMemcpyHostToDevice,
                              local_stream) != cudaSuccess ||
              cudaMemcpyAsync(sbase, stage_s, pl.total_s[p], cudaMemcpyHostToDevice,
                              local_stream) != cudaSuccess ||
              cudaStreamSynchronize(local_stream) != cudaSuccess) {
            failed.store(true);
            break;
          }
        }
      }
      if (stage_w) cudaFreeHost(stage_w);
      if (stage_s) cudaFreeHost(stage_s);
      cudaStreamDestroy(local_stream);
    };

    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    for (int t = 0; t < nthreads; ++t) threads.emplace_back(worker_fn);
    for (auto& th : threads) th.join();
    if (failed.load()) {
      err = "parallel NVFP4 expert upload failed";
      return false;
    }

    for (int i = 0; i < L; ++i) {
      auto& pl = plans[i];
      auto& tbl = layers[i].experts;
      tbl.num_experts = E;
      for (int p = 0; p < 3; ++p) {
        pool.push_back(std::move(pl.w_dev[p]));
        pool.push_back(std::move(pl.s_dev[p]));
      }
      tbl.gate_w = stage_raw<const uint8_t*>(pl.w_ptrs[0].data(), E * sizeof(const uint8_t*), true,
                                             ptr_plan, err);
      tbl.gate_s = stage_raw<const uint8_t*>(pl.s_ptrs[0].data(), E * sizeof(const uint8_t*), true,
                                             ptr_plan, err);
      tbl.gate_gs = stage_raw<float>(pl.gs[0].data(), E * sizeof(float), true, ptr_plan, err);
      tbl.up_w = stage_raw<const uint8_t*>(pl.w_ptrs[1].data(), E * sizeof(const uint8_t*), true,
                                           ptr_plan, err);
      tbl.up_s = stage_raw<const uint8_t*>(pl.s_ptrs[1].data(), E * sizeof(const uint8_t*), true,
                                           ptr_plan, err);
      tbl.up_gs = stage_raw<float>(pl.gs[1].data(), E * sizeof(float), true, ptr_plan, err);
      tbl.down_w = stage_raw<const uint8_t*>(pl.w_ptrs[2].data(), E * sizeof(const uint8_t*), true,
                                             ptr_plan, err);
      tbl.down_s = stage_raw<const uint8_t*>(pl.s_ptrs[2].data(), E * sizeof(const uint8_t*), true,
                                             ptr_plan, err);
      tbl.down_gs = stage_raw<float>(pl.gs[2].data(), E * sizeof(float), true, ptr_plan, err);
      if (!tbl.gate_w || !tbl.down_gs) return false;
    }
    return true;
  }

  bool stage_ple(const std::string& lpre, PleWeights& ple, StagedUploadPlan& plan,
                 std::string& err) {
    const std::string ppre = lpre + ".ple";
    if (!stage_linear(ppre + ".key_proj", ple.key_proj, /*allow_w8a16=*/true, plan, err))
      return false;
    if (!stage_linear(ppre + ".value_proj", ple.value_proj, /*allow_w8a16=*/true, plan, err))
      return false;
    ple.norm_key = stage_as_f32(store, ppre + ".norm_key.weight", /*add_one=*/true, plan, err);
    ple.norm_query = stage_as_f32(store, ppre + ".norm_query.weight", /*add_one=*/true, plan, err);
    ple.norm_conv = stage_as_f32(store, ppre + ".norm_conv.weight", /*add_one=*/true, plan, err);
    ple.conv_w = stage_as_f32(store, ppre + ".conv1d.weight", /*add_one=*/false, plan, err);
    if (!ple.norm_key || !ple.norm_query || !ple.norm_conv || !ple.conv_w) return false;

    const std::string epre = ppre + ".ple_embedding";
    const TensorView* mult = store.find(epre + ".layer_multipliers");
    const TensorView* offs = store.find(epre + ".ngram_heads_offsets");
    const TensorView* vszs = store.find(epre + ".ngram_heads_vocab_sizes");
    const TensorView* gs2 = store.find(epre + ".ngram_embedding.weight_scale_2");
    if (!mult || !offs || !vszs || !gs2) {
      err = "missing PLE metadata tensors under " + epre;
      return false;
    }

    const int n_shards = static_cast<int>(cfg.split_ngram_parts > 0 ? cfg.split_ngram_parts : 128);
    const int heads = static_cast<int>(offs->shape[0]);
    const int max_n = static_cast<int>(mult->shape[0]);
    const int hpn = static_cast<int>(cfg.heads_per_ngram > 0 ? cfg.heads_per_ngram : 8);

    float global_scale = 1.0f;
    std::memcpy(&global_scale, gs2->data, sizeof(float));
    std::vector<float> shard_gs(n_shards, global_scale);
    std::vector<int32_t> head_order(heads);
    for (int h = 0; h < heads; ++h) head_order[h] = 2 + (h / hpn);

    // Upload all 128 PLE shards (~10.7 GiB NVFP4). On low-VRAM GPUs (<=24 GiB) or when
    // --zero-copy-ple is requested, place PLE tables in GPU-mapped pinned host RAM (PLE reads
    // only a single 64-byte row per token, so PCIe latency is negligible while saving ~11 GiB VRAM).
    std::vector<const TensorView*> tw_list(n_shards), ts_list(n_shards);
    size_t total_ple_w = 0, total_ple_s = 0;
    long long rows_per_shard = 0;
    for (int s = 0; s < n_shards; ++s) {
      std::string sp = epre + ".ngram_embedding.shard_" + std::to_string(s);
      tw_list[s] = store.find(sp + ".weight");
      ts_list[s] = store.find(sp + ".weight_scale");
      if (!tw_list[s] || !ts_list[s]) {
        err = "missing PLE shard " + sp;
        return false;
      }
      if (s == 0) rows_per_shard = tw_list[s]->shape[0];
      total_ple_w += tw_list[s]->nbytes;
      total_ple_s += ts_list[s]->nbytes;
    }

    bool offload_ple_host = opts.zero_copy_ple;
    if (!offload_ple_host && !gpu_prof.integrated) {
      size_t cur_free = 0, cur_total = 0;
      if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess && cur_total > 0) {
        constexpr size_t kGiB = size_t{1} << 30;
        // Keep PLE on host unless GPU has ample VRAM for PLE + dense + experts (>36 GiB total).
        if (cur_total < 36 * kGiB || cur_free < total_ple_w + total_ple_s + 6 * kGiB) {
          offload_ple_host = true;
        }
      }
    }

    std::vector<const uint8_t*> sw(n_shards), ss(n_shards);
    if (offload_ple_host) {
      DevAlloc ple_w_buf, ple_s_buf;
      if (!ple_w_buf.alloc_mapped_host(total_ple_w, err) ||
          !ple_s_buf.alloc_mapped_host(total_ple_s, err)) {
        return false;
      }
      auto* whost = static_cast<uint8_t*>(ple_w_buf.host_ptr);
      auto* wdev = static_cast<uint8_t*>(ple_w_buf.ptr);
      auto* shost = static_cast<uint8_t*>(ple_s_buf.host_ptr);
      auto* sdev = static_cast<uint8_t*>(ple_s_buf.ptr);
      size_t wo = 0, so = 0;
      for (int s = 0; s < n_shards; ++s) {
        std::memcpy(whost + wo, tw_list[s]->data, tw_list[s]->nbytes);
        std::memcpy(shost + so, ts_list[s]->data, ts_list[s]->nbytes);
        sw[s] = wdev + wo;
        ss[s] = sdev + so;
        wo += tw_list[s]->nbytes;
        so += ts_list[s]->nbytes;
      }
      pool.push_back(std::move(ple_w_buf));
      pool.push_back(std::move(ple_s_buf));
      stats.host_offload_weight_bytes += total_ple_w + total_ple_s;
      stats.ple_zero_copy_active = true;
      std::fprintf(stderr,
                   "blackfold: PLE N-gram table (%.2f GiB, %d shards) placed in mapped pinned "
                   "host RAM\n",
                   static_cast<double>(total_ple_w + total_ple_s) / (1024.0 * 1024.0 * 1024.0),
                   n_shards);
    } else {
      for (int s = 0; s < n_shards; ++s) {
        sw[s] = stage_raw<uint8_t>(tw_list[s]->data, tw_list[s]->nbytes, /*copy_host=*/false, plan,
                                   err);
        if (!sw[s]) return false;
        ss[s] = stage_raw<uint8_t>(ts_list[s]->data, ts_list[s]->nbytes, /*copy_host=*/false, plan,
                                   err);
        if (!ss[s]) return false;
      }
      stats.ple_zero_copy_active = false;
    }

    ple.table.shard_weight = stage_raw<const uint8_t*>(sw.data(), n_shards * sizeof(const uint8_t*),
                                                       true, plan, err);
    ple.table.shard_scale = stage_raw<const uint8_t*>(ss.data(), n_shards * sizeof(const uint8_t*),
                                                      true, plan, err);
    ple.table.shard_global_scale =
        stage_raw<float>(shard_gs.data(), n_shards * sizeof(float), true, plan, err);
    ple.table.multipliers = stage_raw<int64_t>(mult->data, mult->nbytes, false, plan, err);
    ple.table.offsets = stage_raw<int64_t>(offs->data, offs->nbytes, false, plan, err);
    ple.table.vocab_sizes = stage_raw<int64_t>(vszs->data, vszs->nbytes, false, plan, err);
    ple.table.head_order =
        stage_raw<int32_t>(head_order.data(), heads * sizeof(int32_t), true, plan, err);
    ple.table.heads = heads;
    ple.table.head_dim = 128;
    ple.table.max_n = max_n;
    ple.table.n_shards = n_shards;
    ple.table.rows_per_shard = rows_per_shard;
    ple.present = true;
    return ple.table.shard_weight && ple.table.head_order;
  }

  bool stage_dflash2(StagedUploadPlan& plan, std::string& err) {
    if (!df_files.open(opts.drafter_dir, err)) return false;
    if (!df_files.validate_tensors(err)) return false;
    df_cfg = df_files.cfg;

    if (df_cfg.hidden_size != static_cast<int>(cfg.hidden_size) ||
        df_cfg.vocab_size != static_cast<int>(cfg.vocab_size)) {
      err = "DFlash2 drafter hidden_size/vocab_size mismatch with target model";
      return false;
    }

    draft_block = opts.draft_block_size > 0 ? opts.draft_block_size : df_cfg.block_size;
    if (draft_block < 2 || draft_block > 16) {
      err = "draft_block must be in [2, 16]";
      return false;
    }

    if (opts.tap_mode == "hc_mix_next") {
      tap_mode = TapMode::HcMixNext;
    } else if (opts.tap_mode == "hc_mix_same") {
      tap_mode = TapMode::HcMixSame;
    } else if (opts.tap_mode == "mean_after") {
      tap_mode = TapMode::MeanAfter;
    } else {
      err = "unsupported tap_mode (expected hc_mix_next, hc_mix_same, or mean_after): " +
            opts.tap_mode;
      return false;
    }

    const int L = static_cast<int>(cfg.num_hidden_layers);
    tap_layer_slot.assign(L, -1);
    num_taps = static_cast<int>(df_cfg.target_layer_ids.size());
    for (int idx = 0; idx < num_taps; ++idx) {
      int tid = df_cfg.target_layer_ids[idx];
      int capture_l = (tap_mode == TapMode::HcMixNext) ? (tid + 1) : tid;
      if (capture_l < 0 || capture_l >= L) {
        err = "DFlash2 target_layer_id out of range for target layers";
        return false;
      }
      tap_layer_slot[capture_l] = idx;
    }

    auto df_bf16 = [&](const std::string& suffix) -> const uint16_t* {
      const TensorView* tv = df_files.find_tensor(suffix);
      if (!tv || tv->dtype != DType::BF16) {
        err = "missing BF16 DFlash2 tensor: " + suffix;
        return nullptr;
      }
      return stage_raw<uint16_t>(tv->data, tv->nbytes, false, plan, err);
    };
    auto df_lin = [&](const std::string& suffix, qwen4::Weight& out, bool allow_w8a16) -> bool {
      const TensorView* tv = df_files.find_tensor(suffix + ".weight");
      if (!tv) {
        err = "missing DFlash2 linear: " + suffix + ".weight";
        return false;
      }
      return stage_linear_tv(tv, df_files.store, suffix, out, allow_w8a16,
                             allow_w8a16 && opts.quantize_w4a16_draft, plan, err);
    };

    if (!df_lin("fc", df_fc, true)) return false;
    df_hidden_norm = df_bf16("hidden_norm.weight");
    df_norm = df_bf16("norm.weight");
    if (!df_hidden_norm || !df_norm) return false;

    if (df_cfg.selector_rank > 0) {
      if (!df_lin("candidate_selector.hidden_projection", df_sel_proj, true)) return false;
      df_pred_cb = df_bf16("candidate_selector.predecessor_codebook");
      df_succ_cb = df_bf16("candidate_selector.successor_codebook");
      if (!df_pred_cb || !df_succ_cb) return false;
    }

    const int DL = df_cfg.num_hidden_layers;
    df_layers.resize(DL);
    df_states.resize(DL);
    const size_t ring_bytes = static_cast<size_t>(df_cfg.sliding_window) *
                              df_cfg.num_key_value_heads * df_cfg.head_dim * sizeof(uint16_t);
    for (int dl = 0; dl < DL; ++dl) {
      const std::string lp = "layers." + std::to_string(dl);
      auto& lw = df_layers[dl];
      lw.input_norm = df_bf16(lp + ".input_layernorm.weight");
      lw.post_norm = df_bf16(lp + ".post_attention_layernorm.weight");
      lw.attn_conv_base = df_bf16(lp + ".attention_conv.base_kernel");
      lw.mlp_conv_base = df_bf16(lp + ".mlp_conv.base_kernel");
      lw.q_norm = df_bf16(lp + ".self_attn.q_norm.weight");
      lw.k_norm = df_bf16(lp + ".self_attn.k_norm.weight");
      if (!lw.input_norm || !lw.post_norm || !lw.attn_conv_base || !lw.mlp_conv_base ||
          !lw.q_norm || !lw.k_norm)
        return false;
      if (!df_lin(lp + ".attention_conv.kernel_projection", lw.attn_conv_proj, true)) return false;
      if (!df_lin(lp + ".mlp_conv.kernel_projection", lw.mlp_conv_proj, true)) return false;
      if (!df_lin(lp + ".self_attn.q_proj", lw.q_proj, true)) return false;
      if (!df_lin(lp + ".self_attn.k_proj", lw.k_proj, true)) return false;
      if (!df_lin(lp + ".self_attn.v_proj", lw.v_proj, true)) return false;
      if (!df_lin(lp + ".self_attn.o_proj", lw.o_proj, true)) return false;
      if (!df_lin(lp + ".mlp.gate_proj", lw.gate_proj, true)) return false;
      if (!df_lin(lp + ".mlp.up_proj", lw.up_proj, true)) return false;
      if (!df_lin(lp + ".mlp.down_proj", lw.down_proj, true)) return false;

      if (!df_states[dl].k_ring.alloc(ring_bytes, err) ||
          !df_states[dl].v_ring.alloc(ring_bytes, err))
        return false;
      stats.device_kv_bytes += 2 * ring_bytes;
    }

    // Build lossless 64K draft lm_head shortlist (or share full target lm_head when disabled)
    const int V = static_cast<int>(cfg.vocab_size);
    const int D = static_cast<int>(cfg.hidden_size);
    std::vector<uint32_t> sl_ids =
        build_draft_shortlist_ids(V, opts.draft_shortlist_size, opts.draft_shortlist_file, err);
    if (!err.empty()) return false;

    const TensorView* lm_tv = store.find("lm_head.weight");
    if (!sl_ids.empty() && lm_tv && lm_tv->dtype == DType::BF16) {
      const int SL = static_cast<int>(sl_ids.size());
      const size_t row_bytes = static_cast<size_t>(D) * sizeof(uint16_t);
      const size_t total_bf16 = static_cast<size_t>(SL) * row_bytes;
      std::vector<uint8_t> sl_bf16(total_bf16);
      const auto* src_base = static_cast<const uint8_t*>(lm_tv->data);
      for (int r = 0; r < SL; ++r) {
        std::memcpy(sl_bf16.data() + static_cast<size_t>(r) * row_bytes,
                    src_base + static_cast<size_t>(sl_ids[r]) * row_bytes, row_bytes);
      }
      const void* kept_bf16 = plan.keep_copy(sl_bf16.data(), total_bf16);
      if (opts.quantize_w4a16_draft && (D % 16) == 0) {
        DevAlloc aq, asc;
        if (!aq.alloc(static_cast<size_t>(SL) * (D / 2), err) ||
            !asc.alloc(static_cast<size_t>(SL) * (D / 16), err))
          return false;
        df_lm_head.format = qwen4::WeightFormat::NVFP4;
        df_lm_head.weight = aq.ptr;
        df_lm_head.scale = static_cast<const uint8_t*>(asc.ptr);
        df_lm_head.global_scale = 1.0f;
        df_lm_head.row_scale = nullptr;
        plan.nvfp4_jobs.push_back(Nvfp4QuantJob{/*is_mxfp8=*/false, kept_bf16, nullptr,
                                                static_cast<uint8_t*>(aq.ptr),
                                                static_cast<uint8_t*>(asc.ptr),
                                                &df_lm_head.global_scale, SL, D});
        stats.device_weight_bytes += aq.bytes + asc.bytes;
        pool.push_back(std::move(aq));
        pool.push_back(std::move(asc));
      } else if (opts.quantize_w8a16) {
        DevAlloc aq, asc;
        if (!aq.alloc(static_cast<size_t>(SL) * D, err) ||
            !asc.alloc(static_cast<size_t>(SL) * sizeof(float), err))
          return false;
        plan.quant_jobs.push_back(QuantJob{kept_bf16, static_cast<int8_t*>(aq.ptr),
                                           static_cast<float*>(asc.ptr), SL, D});
        df_lm_head.format = qwen4::WeightFormat::W8A16;
        df_lm_head.weight = aq.ptr;
        df_lm_head.row_scale = static_cast<const float*>(asc.ptr);
        stats.device_weight_bytes += aq.bytes + asc.bytes;
        pool.push_back(std::move(aq));
        pool.push_back(std::move(asc));
      } else {
        df_lm_head.format = qwen4::WeightFormat::BF16;
        df_lm_head.weight = stage_raw<uint16_t>(kept_bf16, total_bf16, false, plan, err);
        if (!df_lm_head.weight) return false;
      }
      d_df_shortlist_ids =
          stage_raw<uint32_t>(sl_ids.data(), sl_ids.size() * sizeof(uint32_t), true, plan, err);
      if (!d_df_shortlist_ids) return false;
      df_head_vocab = SL;
      stats.draft_shortlist_active = true;
    } else {
      df_lm_head = lm_head;
      d_df_shortlist_ids = nullptr;
      df_head_vocab = V;
      stats.draft_shortlist_active = false;
    }

    dflash2_ready = true;
    stats.dflash2_active = true;
    return true;
  }

  SnapshotCompatKey build_compat_key() const {
    SnapshotCompatKey k{};
    const int L = static_cast<int>(cfg.num_hidden_layers);
    int n_qsa = 0;
    int n_gdn = 0;
    for (int i = 0; i < L; ++i) {
      if (layers[i].is_qsa)
        ++n_qsa;
      else
        ++n_gdn;
    }
    k.num_layers = static_cast<uint32_t>(L);
    k.num_qsa_layers = static_cast<uint32_t>(n_qsa);
    k.num_gdn_layers = static_cast<uint32_t>(n_gdn);
    k.vocab_size = static_cast<uint32_t>(cfg.vocab_size);
    k.kv_heads = static_cast<uint32_t>(qsa_cfg.kv_heads);
    k.head_dim = static_cast<uint32_t>(qsa_cfg.head_dim);
    k.idx_dim = static_cast<uint32_t>(qsa_cfg.index_head_dim);
    k.gdn_nv = static_cast<uint32_t>(cfg.linear_num_value_heads);
    k.gdn_dk = 128u;
    if (ple_layer >= 0) {
      const int taps =
          static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
      const int dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
      k.ple_tail_rows = static_cast<uint32_t>((taps - 1) * dil);
      k.ple_width = static_cast<uint32_t>(cfg.hc_count * cfg.hidden_size);
    }
    uint32_t fl = 0u;
    if (use_fp8_kv) fl |= snapshot_flags::kFp8Kv;
    if (dflash2_ready) fl |= snapshot_flags::kHasDflash2;
    if (opts.quantize_w4a16_dense) fl |= snapshot_flags::kW4A16Dense;
    if (ple_layer >= 0) fl |= snapshot_flags::kHasPle;
    k.flags = fl;

    const std::string canon_model_dir = canonicalize_path(loaded_model_dir);
    std::string fp = canon_model_dir + "|EPOCH=" + std::to_string(kNumericsEpoch) +
                     "|CC=" + std::to_string(cc_major) + "." + std::to_string(cc_minor) +
                     "|MXF4=" + std::to_string(opts.use_mxf4_prefill ? 1 : 0) + ":" +
                     std::to_string(stats.mxf4_prefill_active ? 1 : 0) +
                     "|MBR=" + std::to_string(opts.max_batch_rows) +
                     "|H=" + std::to_string(cfg.hidden_size) +
                     "|S=" + std::to_string(cfg.hc_count) +
                     "|E=" + std::to_string(cfg.num_experts) + "|K=" + std::to_string(top_k) +
                     "|NK=" + std::to_string(cfg.linear_num_key_heads) +
                     "|W8=" + std::to_string(opts.quantize_w8a16 ? 1 : 0);

    auto append_store_fingerprint = [](const SafetensorsStore& st, const char* tag,
                                       std::string& out) {
      auto shards = st.mapped_shards();
      std::sort(shards.begin(), shards.end(), [](const MappedShard& a, const MappedShard& b) {
        return a.filename < b.filename;
      });
      out += std::string("|") + tag + "SC=" + std::to_string(st.shard_count()) + "|TC=" +
             std::to_string(st.tensor_count());
      for (const auto& sh : shards) {
        out += "|SH=" + sh.filename + ":" + std::to_string(sh.len);
        if (sh.base != nullptr && sh.len >= 8) {
          const auto* bytes = static_cast<const uint8_t*>(sh.base);
          uint64_t hdr_len = 0;
          std::memcpy(&hdr_len, bytes, sizeof(hdr_len));
          // Hash the safetensors JSON header (all tensor names, dtypes, shapes, byte offsets).
          const size_t hbytes = (hdr_len <= sh.len - 8)
                                    ? static_cast<size_t>(std::min<uint64_t>(hdr_len, 4ull << 20))
                                    : 0;
          const uint64_t h_hdr = compute_payload_crc64(bytes, 8 + hbytes);
          // Also sample start/mid/end 64B of shard data (already paged in by load()) to detect
          // in-place weight replacements with identical tensor shapes.
          uint64_t h_data = 0;
          const size_t data_off = 8 + ((hdr_len <= sh.len - 8) ? static_cast<size_t>(hdr_len) : 0);
          if (data_off < sh.len) {
            const size_t data_len = sh.len - data_off;
            const uint8_t* dp = bytes + data_off;
            uint8_t sample[192] = {};
            const size_t s1 = std::min<size_t>(64, data_len);
            const size_t mid = data_len / 2;
            const size_t s2 = std::min<size_t>(64, data_len - mid);
            const size_t end_off = (data_len > 64) ? (data_len - 64) : 0;
            const size_t s3 = std::min<size_t>(64, data_len - end_off);
            std::memcpy(sample, dp, s1);
            std::memcpy(sample + 64, dp + mid, s2);
            std::memcpy(sample + 128, dp + end_off, s3);
            h_data = compute_payload_crc64(sample, sizeof(sample));
          }
          out += ":" + std::to_string(h_hdr) + ":" + std::to_string(h_data);
        }
      }
    };

    append_store_fingerprint(store, "M", fp);
    for (const char* key : {"model.language_model.embed_tokens.weight", "lm_head.weight"}) {
      if (const TensorView* tv = store.find(key)) {
        fp += "|KV=" + std::to_string(static_cast<uint32_t>(tv->dtype)) + ":" +
              std::to_string(tv->nbytes);
        for (int64_t dim : tv->shape) fp += "x" + std::to_string(dim);
      }
    }
    if (dflash2_ready) {
      fp += "|DF=" + canonicalize_path(opts.drafter_dir) + ":" + opts.tap_mode + ":" +
            std::to_string(df_cfg.sliding_window);
      append_store_fingerprint(df_files.store, "D", fp);
    } else {
      fp += "|DF=none";
    }
    if (!opts.lora_dir.empty()) {
      fp += "|LORA=" + canonicalize_path(opts.lora_dir) + ":" +
            std::to_string(stats.lora_adapters_loaded);
    }
    k.model_fingerprint = compute_payload_crc64(fp.data(), fp.size());
    return k;
  }

  SnapshotCompatKey active_compat_key(bool include_dflash2 = true) const {
    SnapshotCompatKey k = snap_compat_key;
    if (!include_dflash2) {
      k.flags &= ~snapshot_flags::kHasDflash2;
    }
    if (active_steering_scale != 0.0f && stats.steering_layers_loaded > 0) {
      uint32_t sbits = 0;
      std::memcpy(&sbits, &active_steering_scale, sizeof(sbits));
      k.model_fingerprint ^= (static_cast<uint64_t>(sbits) * 0x9E3779B97F4A7C15ULL) ^
                             steering_digest ^ 0x5354454552ULL;
    }
    return k;
  }

  void clear_router_quarantine() {
    if (h_router_nonfinite) *h_router_nonfinite = 0u;
    if (d_router_nonfinite.ptr) {
      (void)cudaMemsetAsync(d_router_nonfinite.ptr, 0, sizeof(uint32_t), stream);
    }
  }

  // Fail-closed check: returns true if router NaN/Inf tripped OR if reading the flag failed.
  bool consume_router_quarantine() {
    if (!d_router_nonfinite.ptr) return false;
    uint32_t flag = 0;
    if (cudaMemcpyAsync(&flag, d_router_nonfinite.ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      ++stats.router_quarantines;
      return true;
    }
    if (flag != 0) {
      ++stats.router_quarantines;
      clear_router_quarantine();
      return true;
    }
    return false;
  }

  bool ensure_snap_staging() {
    if (gpu_prof.integrated) return false;  // Unified-memory SoCs (GB10) don't benefit from extra staging copies
    if (h_snap_stage[0] && h_snap_stage[1] && ev_snap_stage[0] && ev_snap_stage[1]) return true;
    for (int s = 0; s < 2; ++s) {
      if (!h_snap_stage[s] && cudaMallocHost(&h_snap_stage[s], kSnapStageBytes) != cudaSuccess) {
        return false;
      }
      if (!ev_snap_stage[s] &&
          cudaEventCreateWithFlags(&ev_snap_stage[s], cudaEventDisableTiming) != cudaSuccess) {
        return false;
      }
    }
    return true;
  }

  bool restore_prefix_snapshot(const PrefixSnapshotStore::RestoredView& view, std::string& err,
                               bool include_dflash2 = true) {
    const int P = view.matched_tokens;
    if (P <= 0 || P >= opts.max_ctx) return false;

    const int L = static_cast<int>(cfg.num_hidden_layers);
    const int NK = static_cast<int>(cfg.linear_num_key_heads);
    const int NV = static_cast<int>(cfg.linear_num_value_heads);
    const int C_gdn = 2 * NK * 128 + NV * 128;
    const size_t gdn_st_each = static_cast<size_t>(NV) * 128 * 128 * sizeof(float);
    const size_t gdn_ct_each = static_cast<size_t>(3) * C_gdn * sizeof(uint16_t);
    const size_t kv_heads = static_cast<size_t>(qsa_cfg.kv_heads);
    const size_t head_dim = static_cast<size_t>(qsa_cfg.head_dim);
    const size_t idx_dim = static_cast<size_t>(qsa_cfg.index_head_dim);
    const size_t max_ctx_sz = static_cast<size_t>(opts.max_ctx);
    const size_t p_sz = static_cast<size_t>(P);

    size_t n_gdn = 0, n_qsa = 0;
    for (int i = 0; i < L; ++i) {
      if (layers[i].is_qsa)
        ++n_qsa;
      else
        ++n_gdn;
    }

    const size_t exp_gdn_st = n_gdn * gdn_st_each;
    const size_t exp_gdn_ct = n_gdn * gdn_ct_each;
    const size_t exp_ple_ct = (ple_layer >= 0) ? ple_state.conv_tail.bytes : 0;
    const size_t exp_qsa_kv_layer =
        use_fp8_kv ? (2 * kv_heads * p_sz * (head_dim * sizeof(uint8_t) + sizeof(float)))
                   : (2 * kv_heads * p_sz * head_dim * sizeof(uint16_t));
    const size_t exp_qsa_kv = n_qsa * exp_qsa_kv_layer;
    const size_t exp_qsa_ik = n_qsa * p_sz * idx_dim * sizeof(uint16_t);
    size_t exp_df_ring = 0;
    if (include_dflash2 && dflash2_ready) {
      for (const auto& st : df_states) {
        exp_df_ring += st.k_ring.bytes + st.v_ring.bytes;
      }
    }

    if (view.gdn_state.size() != exp_gdn_st || view.gdn_conv_tail.size() != exp_gdn_ct ||
        view.ple_conv_tail.size() != exp_ple_ct || view.qsa_kv.size() != exp_qsa_kv ||
        view.qsa_idx_k.size() != exp_qsa_ik || view.dflash2_ring.size() != exp_df_ring) {
      return false;
    }

    // On discrete PCIe Gen5 GPUs (e.g. RTX PRO 6000), stream through 2 x 8 MiB pinned staging
    // slabs so CPU memcpy overlaps true pinned DMA (~45-55 GB/s vs ~10-14 GB/s pageable).
    const bool use_pinned = ensure_snap_staging();
    int stage_slot = 0;
    size_t stage_used = 0;
    bool stage_armed[2] = {false, false};
    auto flip_h2d_slot = [&]() -> bool {
      if (cudaEventRecord(ev_snap_stage[stage_slot], stream) != cudaSuccess) return false;
      stage_armed[stage_slot] = true;
      stage_slot ^= 1;
      if (stage_armed[stage_slot]) {
        if (cudaEventSynchronize(ev_snap_stage[stage_slot]) != cudaSuccess) return false;
        stage_armed[stage_slot] = false;
      }
      stage_used = 0;
      return true;
    };

    auto h2d = [&](void* dst, const uint8_t* src, size_t nbytes, const char* what) -> bool {
      if (nbytes == 0) return true;
      if (!use_pinned) {
        cudaError_t ce = cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) {
          err = std::string("snapshot H2D (") + what + ") failed: " + cudaGetErrorString(ce);
          return false;
        }
        return true;
      }
      auto* dst_u8 = static_cast<uint8_t*>(dst);
      size_t off = 0;
      while (off < nbytes) {
        if (stage_used == kSnapStageBytes) {
          if (!flip_h2d_slot()) {
            err = std::string("snapshot pinned H2D sync (") + what + ") failed";
            return false;
          }
        }
        const size_t chunk = std::min(nbytes - off, kSnapStageBytes - stage_used);
        uint8_t* sp = h_snap_stage[stage_slot] + stage_used;
        std::memcpy(sp, src + off, chunk);
        cudaError_t ce = cudaMemcpyAsync(dst_u8 + off, sp, chunk, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) {
          err = std::string("snapshot pinned H2D (") + what + ") failed: " + cudaGetErrorString(ce);
          return false;
        }
        stage_used += chunk;
        off += chunk;
      }
      return true;
    };

    bool ok = true;
    size_t off_gdn_st = 0;
    size_t off_gdn_ct = 0;
    size_t off_qsa_kv = 0;
    size_t off_qsa_ik = 0;
    for (int i = 0; i < L && ok; ++i) {
      if (layers[i].is_qsa) {
        auto& qs = qsa_states[i];
        if (use_fp8_kv) {
          const size_t head_kv_bytes = p_sz * head_dim * sizeof(uint8_t);
          const size_t head_kv_stride = max_ctx_sz * head_dim * sizeof(uint8_t);
          const size_t head_sc_bytes = p_sz * sizeof(float);
          const size_t head_sc_stride = max_ctx_sz * sizeof(float);
          auto* k_dst = static_cast<uint8_t*>(qs.k_cache_fp8.ptr);
          auto* v_dst = static_cast<uint8_t*>(qs.v_cache_fp8.ptr);
          auto* ks_dst = static_cast<uint8_t*>(qs.k_scale.ptr);
          auto* vs_dst = static_cast<uint8_t*>(qs.v_scale.ptr);
          for (size_t h = 0; h < kv_heads && ok; ++h) {
            if (!h2d(k_dst + h * head_kv_stride, view.qsa_kv.data() + off_qsa_kv, head_kv_bytes,
                     "qsa_k_fp8"))
              ok = false;
            off_qsa_kv += head_kv_bytes;
          }
          for (size_t h = 0; h < kv_heads && ok; ++h) {
            if (!h2d(v_dst + h * head_kv_stride, view.qsa_kv.data() + off_qsa_kv, head_kv_bytes,
                     "qsa_v_fp8"))
              ok = false;
            off_qsa_kv += head_kv_bytes;
          }
          for (size_t h = 0; h < kv_heads && ok; ++h) {
            if (!h2d(ks_dst + h * head_sc_stride, view.qsa_kv.data() + off_qsa_kv, head_sc_bytes,
                     "qsa_k_scale"))
              ok = false;
            off_qsa_kv += head_sc_bytes;
          }
          for (size_t h = 0; h < kv_heads && ok; ++h) {
            if (!h2d(vs_dst + h * head_sc_stride, view.qsa_kv.data() + off_qsa_kv, head_sc_bytes,
                     "qsa_v_scale"))
              ok = false;
            off_qsa_kv += head_sc_bytes;
          }
        } else {
          const size_t head_kv_bytes = p_sz * head_dim * sizeof(uint16_t);
          const size_t head_kv_stride = max_ctx_sz * head_dim * sizeof(uint16_t);
          auto* k_dst = static_cast<uint8_t*>(qs.k_cache.ptr);
          auto* v_dst = static_cast<uint8_t*>(qs.v_cache.ptr);
          for (size_t h = 0; h < kv_heads && ok; ++h) {
            if (!h2d(k_dst + h * head_kv_stride, view.qsa_kv.data() + off_qsa_kv, head_kv_bytes,
                     "qsa_k"))
              ok = false;
            off_qsa_kv += head_kv_bytes;
          }
          for (size_t h = 0; h < kv_heads && ok; ++h) {
            if (!h2d(v_dst + h * head_kv_stride, view.qsa_kv.data() + off_qsa_kv, head_kv_bytes,
                     "qsa_v"))
              ok = false;
            off_qsa_kv += head_kv_bytes;
          }
        }
        const size_t ik_bytes = p_sz * idx_dim * sizeof(uint16_t);
        if (ok && !h2d(qs.idx_k_cache.ptr, view.qsa_idx_k.data() + off_qsa_ik, ik_bytes,
                       "qsa_idx_k"))
          ok = false;
        off_qsa_ik += ik_bytes;
      } else {
        auto& gs = gdn_states[i];
        if (!h2d(gs.state.ptr, view.gdn_state.data() + off_gdn_st, gdn_st_each, "gdn_state"))
          ok = false;
        off_gdn_st += gdn_st_each;
        if (ok && !h2d(gs.conv_tail.ptr, view.gdn_conv_tail.data() + off_gdn_ct, gdn_ct_each,
                       "gdn_conv_tail"))
          ok = false;
        off_gdn_ct += gdn_ct_each;
      }
    }

    if (ok && ple_layer >= 0 && exp_ple_ct > 0) {
      if (!h2d(ple_state.conv_tail.ptr, view.ple_conv_tail.data(), exp_ple_ct, "ple_conv_tail"))
        ok = false;
    }

    if (ok && include_dflash2 && dflash2_ready && exp_df_ring > 0) {
      size_t off_df = 0;
      for (auto& st : df_states) {
        if (!h2d(st.k_ring.ptr, view.dflash2_ring.data() + off_df, st.k_ring.bytes, "df_k_ring")) {
          ok = false;
          break;
        }
        off_df += st.k_ring.bytes;
        if (!h2d(st.v_ring.ptr, view.dflash2_ring.data() + off_df, st.v_ring.bytes, "df_v_ring")) {
          ok = false;
          break;
        }
        off_df += st.v_ring.bytes;
      }
    }

    if (!ok) {
      // Drain any already-enqueued async H2D transfers before returning so host buffers/staging stay safe.
      (void)cudaStreamSynchronize(stream);
      (void)cudaGetLastError();
      return false;
    }

    pos = P;
    rope_delta = view.rope_delta;
    ple_state.hist[0] = view.ple_hist[0];
    ple_state.hist[1] = view.ple_hist[1];
    ple_hist_dirty = false;
    sync_dev_state_from_host();
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      err = std::string("snapshot restore sync failed: ") + cudaGetErrorString(ce);
      return false;
    }
    return true;
  }

  // Returns false if router non-finite quarantine tripped (callers must discard Tier-1 cache).
  bool capture_and_enqueue_snapshot(const std::vector<int32_t>& i32_tokens,
                                    bool include_dflash2 = true) {
    if (!snap_store) return true;
    const int P = static_cast<int>(i32_tokens.size());
    if (P <= 0 || P != pos || P > opts.max_ctx) return true;

    const int L = static_cast<int>(cfg.num_hidden_layers);
    const int NK = static_cast<int>(cfg.linear_num_key_heads);
    const int NV = static_cast<int>(cfg.linear_num_value_heads);
    const int C_gdn = 2 * NK * 128 + NV * 128;
    const size_t gdn_st_each = static_cast<size_t>(NV) * 128 * 128 * sizeof(float);
    const size_t gdn_ct_each = static_cast<size_t>(3) * C_gdn * sizeof(uint16_t);
    const size_t kv_heads = static_cast<size_t>(qsa_cfg.kv_heads);
    const size_t head_dim = static_cast<size_t>(qsa_cfg.head_dim);
    const size_t idx_dim = static_cast<size_t>(qsa_cfg.index_head_dim);
    const size_t max_ctx_sz = static_cast<size_t>(opts.max_ctx);
    const size_t p_sz = static_cast<size_t>(P);

    size_t n_gdn = 0, n_qsa = 0;
    for (int i = 0; i < L; ++i) {
      if (layers[i].is_qsa)
        ++n_qsa;
      else
        ++n_gdn;
    }

    // Compute exact expected snapshot size BEFORE allocating host vectors or issuing any D2H copy.
    const size_t sz_tokens = p_sz * sizeof(int32_t);
    const size_t sz_gdn_st = n_gdn * gdn_st_each;
    const size_t sz_gdn_ct = n_gdn * gdn_ct_each;
    const size_t sz_ple_ct = (ple_layer >= 0) ? ple_state.conv_tail.bytes : 0;
    const size_t qsa_kv_layer =
        use_fp8_kv ? (2 * kv_heads * p_sz * (head_dim * sizeof(uint8_t) + sizeof(float)))
                   : (2 * kv_heads * p_sz * head_dim * sizeof(uint16_t));
    const size_t sz_qsa_kv = n_qsa * qsa_kv_layer;
    const size_t sz_qsa_ik = n_qsa * p_sz * idx_dim * sizeof(uint16_t);
    size_t sz_df_ring = 0;
    if (include_dflash2 && dflash2_ready) {
      for (const auto& st : df_states) sz_df_ring += st.k_ring.bytes + st.v_ring.bytes;
    }
    const size_t est_bytes =
        sz_tokens + sz_gdn_st + sz_gdn_ct + sz_ple_ct + sz_qsa_kv + sz_qsa_ik + sz_df_ring;

    if (est_bytes > max_single_snap_bytes) {
      return true;
    }
    const size_t max_mem_bytes = snap_store->options().max_mem_bytes;
    if (opts.snap_dir.empty() && max_mem_bytes > 0 && est_bytes > max_mem_bytes) {
      return true;
    }

    auto blob = std::make_shared<PrefixStateBlob>();
    blob->tokens = i32_tokens;
    blob->rope_delta = rope_delta;
    blob->ple_hist[0] = ple_state.hist[0];
    blob->ple_hist[1] = ple_state.hist[1];

    blob->gdn_state.resize(sz_gdn_st);
    blob->gdn_conv_tail.resize(sz_gdn_ct);
    if (sz_ple_ct > 0) blob->ple_conv_tail.resize(sz_ple_ct);
    blob->qsa_kv.resize(sz_qsa_kv);
    blob->qsa_idx_k.resize(sz_qsa_ik);
    if (sz_df_ring > 0) blob->dflash2_ring.resize(sz_df_ring);

    const bool use_pinned = ensure_snap_staging();
    struct PendingD2H {
      uint8_t* dst;
      size_t stage_off;
      size_t len;
    };
    std::vector<PendingD2H> pending[2];
    int stage_slot = 0;
    size_t stage_used = 0;
    bool stage_armed[2] = {false, false};
    auto drain_d2h_slot = [&](int s) -> bool {
      if (stage_armed[s]) {
        if (cudaEventSynchronize(ev_snap_stage[s]) != cudaSuccess) return false;
        stage_armed[s] = false;
      }
      for (const auto& pc : pending[s]) {
        std::memcpy(pc.dst, h_snap_stage[s] + pc.stage_off, pc.len);
      }
      pending[s].clear();
      return true;
    };
    auto flip_d2h_slot = [&]() -> bool {
      if (cudaEventRecord(ev_snap_stage[stage_slot], stream) != cudaSuccess) return false;
      stage_armed[stage_slot] = true;
      stage_slot ^= 1;
      if (!drain_d2h_slot(stage_slot)) return false;
      stage_used = 0;
      return true;
    };

    auto d2h = [&](uint8_t* dst, const void* src, size_t nbytes) -> bool {
      if (nbytes == 0) return true;
      if (!use_pinned) {
        return cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
      }
      const auto* src_u8 = static_cast<const uint8_t*>(src);
      size_t off = 0;
      while (off < nbytes) {
        if (stage_used == kSnapStageBytes) {
          if (!flip_d2h_slot()) return false;
        }
        const size_t chunk = std::min(nbytes - off, kSnapStageBytes - stage_used);
        if (cudaMemcpyAsync(h_snap_stage[stage_slot] + stage_used, src_u8 + off, chunk,
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
          return false;
        }
        pending[stage_slot].push_back(PendingD2H{dst + off, stage_used, chunk});
        stage_used += chunk;
        off += chunk;
      }
      return true;
    };

    bool ok = true;
    size_t off_gdn_st = 0;
    size_t off_gdn_ct = 0;
    size_t off_qsa_kv = 0;
    size_t off_qsa_ik = 0;
    for (int i = 0; i < L && ok; ++i) {
      if (layers[i].is_qsa) {
        const auto& qs = qsa_states[i];
        if (use_fp8_kv) {
          const size_t head_kv_bytes = p_sz * head_dim * sizeof(uint8_t);
          const size_t head_kv_stride = max_ctx_sz * head_dim * sizeof(uint8_t);
          const size_t head_sc_bytes = p_sz * sizeof(float);
          const size_t head_sc_stride = max_ctx_sz * sizeof(float);
          const auto* k_src = static_cast<const uint8_t*>(qs.k_cache_fp8.ptr);
          const auto* v_src = static_cast<const uint8_t*>(qs.v_cache_fp8.ptr);
          const auto* ks_src = static_cast<const uint8_t*>(qs.k_scale.ptr);
          const auto* vs_src = static_cast<const uint8_t*>(qs.v_scale.ptr);
          for (size_t h = 0; h < kv_heads && ok; ++h) {
            if (!d2h(blob->qsa_kv.data() + off_qsa_kv, k_src + h * head_kv_stride, head_kv_bytes))
              ok = false;
            off_qsa_kv += head_kv_bytes;
          }
          for (size_t h = 0; h < kv_heads && ok; ++h) {
            if (!d2h(blob->qsa_kv.data() + off_qsa_kv, v_src + h * head_kv_stride, head_kv_bytes))
              ok = false;
            off_qsa_kv += head_kv_bytes;
          }
          for (size_t h = 0; h < kv_heads && ok; ++h) {
            if (!d2h(blob->qsa_kv.data() + off_qsa_kv, ks_src + h * head_sc_stride, head_sc_bytes))
              ok = false;
            off_qsa_kv += head_sc_bytes;
          }
          for (size_t h = 0; h < kv_heads && ok; ++h) {
            if (!d2h(blob->qsa_kv.data() + off_qsa_kv, vs_src + h * head_sc_stride, head_sc_bytes))
              ok = false;
            off_qsa_kv += head_sc_bytes;
          }
        } else {
          const size_t head_kv_bytes = p_sz * head_dim * sizeof(uint16_t);
          const size_t head_kv_stride = max_ctx_sz * head_dim * sizeof(uint16_t);
          const auto* k_src = static_cast<const uint8_t*>(qs.k_cache.ptr);
          const auto* v_src = static_cast<const uint8_t*>(qs.v_cache.ptr);
          for (size_t h = 0; h < kv_heads && ok; ++h) {
            if (!d2h(blob->qsa_kv.data() + off_qsa_kv, k_src + h * head_kv_stride, head_kv_bytes))
              ok = false;
            off_qsa_kv += head_kv_bytes;
          }
          for (size_t h = 0; h < kv_heads && ok; ++h) {
            if (!d2h(blob->qsa_kv.data() + off_qsa_kv, v_src + h * head_kv_stride, head_kv_bytes))
              ok = false;
            off_qsa_kv += head_kv_bytes;
          }
        }
        const size_t ik_bytes = p_sz * idx_dim * sizeof(uint16_t);
        if (ok && !d2h(blob->qsa_idx_k.data() + off_qsa_ik, qs.idx_k_cache.ptr, ik_bytes))
          ok = false;
        off_qsa_ik += ik_bytes;
      } else {
        const auto& gs = gdn_states[i];
        if (!d2h(blob->gdn_state.data() + off_gdn_st, gs.state.ptr, gdn_st_each)) ok = false;
        off_gdn_st += gdn_st_each;
        if (ok && !d2h(blob->gdn_conv_tail.data() + off_gdn_ct, gs.conv_tail.ptr, gdn_ct_each))
          ok = false;
        off_gdn_ct += gdn_ct_each;
      }
    }

    if (ok && ple_layer >= 0 && !blob->ple_conv_tail.empty()) {
      if (!d2h(blob->ple_conv_tail.data(), ple_state.conv_tail.ptr, blob->ple_conv_tail.size()))
        ok = false;
    }

    if (ok && include_dflash2 && dflash2_ready && !blob->dflash2_ring.empty()) {
      size_t off_df = 0;
      for (const auto& st : df_states) {
        if (!d2h(blob->dflash2_ring.data() + off_df, st.k_ring.ptr, st.k_ring.bytes)) {
          ok = false;
          break;
        }
        off_df += st.k_ring.bytes;
        if (!d2h(blob->dflash2_ring.data() + off_df, st.v_ring.ptr, st.v_ring.bytes)) {
          ok = false;
          break;
        }
        off_df += st.v_ring.bytes;
      }
    }

    // Must finish all D2H copies before freeing/handing off host buffers (even on error!).
    if (ok) {
      if (use_pinned) {
        if (stage_used > 0) {
          if (cudaEventRecord(ev_snap_stage[stage_slot], stream) != cudaSuccess) ok = false;
          stage_armed[stage_slot] = true;
        }
        if (ok && (!drain_d2h_slot(stage_slot ^ 1) || !drain_d2h_slot(stage_slot))) ok = false;
      } else {
        if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
      }
    }
    if (!ok) {
      (void)cudaStreamSynchronize(stream);
      (void)cudaGetLastError();
      return false;
    }
    // Never pollute prefix cache with KV state from a request that tripped router NaN quarantine!
    if (consume_router_quarantine()) {
      std::fprintf(stderr, "blackfold: router non-finite quarantine skipped prefix snapshot save\n");
      return false;
    }
    snap_store->enqueue_save(active_compat_key(include_dflash2), std::move(blob));
    return true;
  }

  uint64_t live_kv_aux_digest(bool include_dflash2 = true) const {
    const SnapshotCompatKey ck = active_compat_key(include_dflash2);
    uint64_t h = ck.model_fingerprint;
    h ^= static_cast<uint64_t>(ck.flags) * 0x9E3779B97F4A7C15ULL;
    return h;
  }

  // Non-destructive stream-ordered read of router non-finite quarantine flag.
  bool peek_router_quarantine() const {
    if (!d_router_nonfinite.ptr) return false;
    uint32_t flag = 0;
    if (cudaMemcpyAsync(&flag, d_router_nonfinite.ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      return true;
    }
    return flag != 0u;
  }

  void clear_slot_prefix_pool() {
    slot_prefix_pool.clear();
    for (auto& sl : slot_pool) {
      sl.qsa_kv_tokens.clear();
      sl.qsa_kv_verified_len = 0;
      sl.qsa_kv_aux = 0;
      sl.pool_ckpt_targets[0] = -1;
      sl.pool_ckpt_targets[1] = -1;
      sl.prefill_poisoned = false;
    }
  }

  void invalidate_slot0_donor() {
    dflash2_owner_slot = -1;
    dflash2_synced_pos = -1;
    if (!slot_pool.empty()) {
      slot_pool[0].qsa_kv_tokens.clear();
      slot_pool[0].qsa_kv_verified_len = 0;
      slot_pool[0].qsa_kv_aux = 0;
    }
  }

  // Capture ONLY the small recurrent state (GDN + PLE + optional DFlash2 rings; ZERO QSA KV copy!)
  // of the currently bound slot into `pl`. Returns false on CUDA error or router NaN quarantine.
  bool capture_recurrent_payload(Qwen4RecurrentCkpt& pl, bool include_dflash2) {
    const int L = static_cast<int>(cfg.num_hidden_layers);
    const int NK = static_cast<int>(cfg.linear_num_key_heads);
    const int NV = static_cast<int>(cfg.linear_num_value_heads);
    const int C_gdn = 2 * NK * 128 + NV * 128;
    const size_t gdn_st_each = static_cast<size_t>(NV) * 128 * 128 * sizeof(float);
    const size_t gdn_ct_each = static_cast<size_t>(3) * C_gdn * sizeof(uint16_t);
    size_t n_gdn = 0;
    for (int i = 0; i < L; ++i) {
      if (!layers[i].is_qsa) ++n_gdn;
    }
    const size_t sz_gdn_st = n_gdn * gdn_st_each;
    const size_t sz_gdn_ct = n_gdn * gdn_ct_each;
    const size_t sz_ple_ct = (ple_layer >= 0) ? ple_state.conv_tail.bytes : 0;
    size_t sz_df_ring = 0;
    if (include_dflash2 && dflash2_ready) {
      for (const auto& st : df_states) sz_df_ring += st.k_ring.bytes + st.v_ring.bytes;
    }

    if (ple_hist_dirty && pos > 0 && ple_layer >= 0) {
      if (cudaMemcpyAsync(ple_state.hist, d_ple_hist2.ptr, 2 * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
      }
      ple_hist_dirty = false;
    }

    pl.rope_delta = rope_delta;
    pl.ple_hist[0] = ple_state.hist[0];
    pl.ple_hist[1] = ple_state.hist[1];
    pl.gdn_state.resize(sz_gdn_st);
    pl.gdn_conv_tail.resize(sz_gdn_ct);
    pl.ple_conv_tail.resize(sz_ple_ct);
    pl.dflash2_ring.resize(sz_df_ring);

    const bool use_pinned = ensure_snap_staging();
    struct PendingD2H {
      uint8_t* dst;
      size_t stage_off;
      size_t len;
    };
    std::vector<PendingD2H> pending[2];
    int stage_slot = 0;
    size_t stage_used = 0;
    bool stage_armed[2] = {false, false};
    auto drain_d2h_slot = [&](int s) -> bool {
      if (stage_armed[s]) {
        if (cudaEventSynchronize(ev_snap_stage[s]) != cudaSuccess) return false;
        stage_armed[s] = false;
      }
      for (const auto& pc : pending[s]) {
        std::memcpy(pc.dst, h_snap_stage[s] + pc.stage_off, pc.len);
      }
      pending[s].clear();
      return true;
    };
    auto flip_d2h_slot = [&]() -> bool {
      if (cudaEventRecord(ev_snap_stage[stage_slot], stream) != cudaSuccess) return false;
      stage_armed[stage_slot] = true;
      stage_slot ^= 1;
      if (!drain_d2h_slot(stage_slot)) return false;
      stage_used = 0;
      return true;
    };
    auto d2h = [&](uint8_t* dst, const void* src, size_t nbytes) -> bool {
      if (nbytes == 0) return true;
      if (!use_pinned) {
        return cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
      }
      const auto* src_u8 = static_cast<const uint8_t*>(src);
      size_t off = 0;
      while (off < nbytes) {
        if (stage_used == kSnapStageBytes) {
          if (!flip_d2h_slot()) return false;
        }
        const size_t chunk = std::min(nbytes - off, kSnapStageBytes - stage_used);
        if (cudaMemcpyAsync(h_snap_stage[stage_slot] + stage_used, src_u8 + off, chunk,
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
          return false;
        }
        pending[stage_slot].push_back(PendingD2H{dst + off, stage_used, chunk});
        stage_used += chunk;
        off += chunk;
      }
      return true;
    };

    bool ok = true;
    size_t off_st = 0;
    size_t off_ct = 0;
    for (int i = 0; i < L && ok; ++i) {
      if (layers[i].is_qsa) continue;
      const auto& gs = gdn_states[i];
      if (!d2h(pl.gdn_state.data() + off_st, gs.state.ptr, gdn_st_each)) ok = false;
      off_st += gdn_st_each;
      if (ok && !d2h(pl.gdn_conv_tail.data() + off_ct, gs.conv_tail.ptr, gdn_ct_each)) ok = false;
      off_ct += gdn_ct_each;
    }
    if (ok && sz_ple_ct > 0) {
      if (!d2h(pl.ple_conv_tail.data(), ple_state.conv_tail.ptr, sz_ple_ct)) ok = false;
    }
    if (ok && sz_df_ring > 0) {
      size_t off_df = 0;
      for (const auto& st : df_states) {
        if (!d2h(pl.dflash2_ring.data() + off_df, st.k_ring.ptr, st.k_ring.bytes)) {
          ok = false;
          break;
        }
        off_df += st.k_ring.bytes;
        if (!d2h(pl.dflash2_ring.data() + off_df, st.v_ring.ptr, st.v_ring.bytes)) {
          ok = false;
          break;
        }
        off_df += st.v_ring.bytes;
      }
    }
    if (ok) {
      if (use_pinned) {
        if (stage_used > 0) {
          if (cudaEventRecord(ev_snap_stage[stage_slot], stream) != cudaSuccess) ok = false;
          stage_armed[stage_slot] = true;
        }
        if (ok && (!drain_d2h_slot(stage_slot ^ 1) || !drain_d2h_slot(stage_slot))) ok = false;
      } else {
        if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
      }
    } else if (use_pinned) {
      (void)cudaStreamSynchronize(stream);
    }
    if (!ok || peek_router_quarantine()) {
      return false;
    }
    return true;
  }

  // Restore ONLY recurrent state from `pl` into the currently bound slot; QSA KV stays untouched.
  bool restore_recurrent_payload(const Qwen4RecurrentCkpt& pl, int P, bool restore_dflash2,
                                 std::string& err) {
    if (P <= 0 || P >= opts.max_ctx) return false;

    const int L = static_cast<int>(cfg.num_hidden_layers);
    const int NK = static_cast<int>(cfg.linear_num_key_heads);
    const int NV = static_cast<int>(cfg.linear_num_value_heads);
    const int C_gdn = 2 * NK * 128 + NV * 128;
    const size_t gdn_st_each = static_cast<size_t>(NV) * 128 * 128 * sizeof(float);
    const size_t gdn_ct_each = static_cast<size_t>(3) * C_gdn * sizeof(uint16_t);
    size_t n_gdn = 0;
    for (int i = 0; i < L; ++i) {
      if (!layers[i].is_qsa) ++n_gdn;
    }
    const size_t exp_gdn_st = n_gdn * gdn_st_each;
    const size_t exp_gdn_ct = n_gdn * gdn_ct_each;
    const size_t exp_ple_ct = (ple_layer >= 0) ? ple_state.conv_tail.bytes : 0;
    size_t exp_df_ring = 0;
    if (restore_dflash2 && dflash2_ready) {
      for (const auto& st : df_states) exp_df_ring += st.k_ring.bytes + st.v_ring.bytes;
    }

    if (pl.gdn_state.size() != exp_gdn_st || pl.gdn_conv_tail.size() != exp_gdn_ct ||
        pl.ple_conv_tail.size() != exp_ple_ct ||
        (restore_dflash2 && dflash2_ready && pl.dflash2_ring.size() != exp_df_ring)) {
      return false;
    }

    const bool use_pinned = ensure_snap_staging();
    int stage_slot = 0;
    size_t stage_used = 0;
    bool stage_armed[2] = {false, false};
    auto flip_h2d_slot = [&]() -> bool {
      if (cudaEventRecord(ev_snap_stage[stage_slot], stream) != cudaSuccess) return false;
      stage_armed[stage_slot] = true;
      stage_slot ^= 1;
      if (stage_armed[stage_slot]) {
        if (cudaEventSynchronize(ev_snap_stage[stage_slot]) != cudaSuccess) return false;
        stage_armed[stage_slot] = false;
      }
      stage_used = 0;
      return true;
    };
    auto h2d = [&](void* dst, const uint8_t* src, size_t nbytes, const char* what) -> bool {
      if (nbytes == 0) return true;
      if (!use_pinned) {
        cudaError_t ce = cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) {
          err = std::string("recurrent ckpt H2D (") + what + ") failed: " + cudaGetErrorString(ce);
          return false;
        }
        return true;
      }
      auto* dst_u8 = static_cast<uint8_t*>(dst);
      size_t off = 0;
      while (off < nbytes) {
        if (stage_used == kSnapStageBytes) {
          if (!flip_h2d_slot()) {
            err = std::string("recurrent ckpt pinned H2D sync (") + what + ") failed";
            return false;
          }
        }
        const size_t chunk = std::min(nbytes - off, kSnapStageBytes - stage_used);
        uint8_t* sp = h_snap_stage[stage_slot] + stage_used;
        std::memcpy(sp, src + off, chunk);
        cudaError_t ce = cudaMemcpyAsync(dst_u8 + off, sp, chunk, cudaMemcpyHostToDevice, stream);
        if (ce != cudaSuccess) {
          err = std::string("recurrent ckpt pinned H2D (") + what + ") failed: " +
                cudaGetErrorString(ce);
          return false;
        }
        stage_used += chunk;
        off += chunk;
      }
      return true;
    };

    bool ok = true;
    size_t off_st = 0;
    size_t off_ct = 0;
    for (int i = 0; i < L && ok; ++i) {
      if (layers[i].is_qsa) continue;
      auto& gs = gdn_states[i];
      if (!h2d(gs.state.ptr, pl.gdn_state.data() + off_st, gdn_st_each, "gdn_state")) ok = false;
      off_st += gdn_st_each;
      if (ok &&
          !h2d(gs.conv_tail.ptr, pl.gdn_conv_tail.data() + off_ct, gdn_ct_each, "gdn_conv_tail")) {
        ok = false;
      }
      off_ct += gdn_ct_each;
    }
    if (ok && exp_ple_ct > 0) {
      if (!h2d(ple_state.conv_tail.ptr, pl.ple_conv_tail.data(), exp_ple_ct, "ple_conv_tail"))
        ok = false;
    }
    if (ok && exp_df_ring > 0) {
      size_t off_df = 0;
      for (auto& st : df_states) {
        if (!h2d(st.k_ring.ptr, pl.dflash2_ring.data() + off_df, st.k_ring.bytes, "df_k_ring")) {
          ok = false;
          break;
        }
        off_df += st.k_ring.bytes;
        if (!h2d(st.v_ring.ptr, pl.dflash2_ring.data() + off_df, st.v_ring.bytes, "df_v_ring")) {
          ok = false;
          break;
        }
        off_df += st.v_ring.bytes;
      }
    }
    if (!ok) {
      if (use_pinned) (void)cudaStreamSynchronize(stream);
      return false;
    }

    pos = P;
    rope_delta = pl.rope_delta;
    ple_state.hist[0] = pl.ple_hist[0];
    ple_state.hist[1] = pl.ple_hist[1];
    ple_hist_dirty = false;
    sync_dev_state_from_host();
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      err = std::string("recurrent ckpt restore sync failed: ") + cudaGetErrorString(ce);
      return false;
    }
    return true;
  }

  // Capture ONLY the small recurrent state (GDN + PLE + DFlash2 rings; ZERO QSA KV copy!)
  // at the current exact `pos` so subsequent warm turns reuse GPU QSA KV zero-copy in-place.
  bool capture_recurrent_checkpoint(size_t target_pos, bool df_valid, uint64_t aux_digest) {
    if (!opts.prefix_cache || allocated_slots != 1) return false;
    if (target_pos == 0 || static_cast<int>(target_pos) != pos || pos > opts.max_ctx) return false;

    const uint32_t slot = live_kv_tracker.choose_checkpoint_slot(target_pos);
    // Stage into a fresh or reused checkpoint slot buffer (preserving vector capacity across hits).
    auto& ck = live_kv_tracker.upsert_checkpoint(slot, target_pos, df_valid && dflash2_ready,
                                                 aux_digest);
    if (!capture_recurrent_payload(ck.payload, df_valid && dflash2_ready)) {
      live_kv_tracker.erase_checkpoint_slot(slot);
      return false;
    }
    return true;
  }

  // Restore ONLY recurrent state from a Tier-1 checkpoint; QSA KV stays 100% zero-copy in VRAM!
  bool restore_recurrent_checkpoint(const KvPrefixCheckpoint<Qwen4RecurrentCkpt>& ck,
                                    std::string& err) {
    if (!restore_recurrent_payload(ck.payload, static_cast<int>(ck.pos),
                                   ck.drafter_valid && dflash2_ready, err)) {
      return false;
    }
    live_df_valid = ck.drafter_valid && dflash2_ready;
    return true;
  }

  // GPU-to-GPU D2D copy of intact QSA KV [0..P-1] from donor `src_slot` to `dst_slot`.
  // MUST be called BEFORE constructing SlotBindGuard so every slot owns its canonical device ptrs!
  bool copy_qsa_kv_slot_to_slot(int src_slot, int dst_slot, int P, std::string& err) {
    if (src_slot == dst_slot || P <= 0) return true;
    if (src_slot < 0 || src_slot >= allocated_slots || dst_slot < 0 ||
        dst_slot >= allocated_slots || P >= opts.max_ctx) {
      err = "invalid slot/length for QSA KV D2D copy";
      return false;
    }
    const int L = static_cast<int>(cfg.num_hidden_layers);
    const size_t kv_heads = static_cast<size_t>(qsa_cfg.kv_heads);
    const size_t head_dim = static_cast<size_t>(qsa_cfg.head_dim);
    const size_t idx_dim = static_cast<size_t>(qsa_cfg.index_head_dim);
    const size_t max_ctx_sz = static_cast<size_t>(opts.max_ctx);
    const size_t p_sz = static_cast<size_t>(P);

    auto d2d = [&](void* dst, const void* src, size_t nbytes, const char* what) -> bool {
      if (nbytes == 0) return true;
      cudaError_t ce = cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, stream);
      if (ce != cudaSuccess) {
        err = std::string("slot QSA D2D (") + what + ") failed: " + cudaGetErrorString(ce);
        return false;
      }
      return true;
    };

    for (int i = 0; i < L; ++i) {
      if (!layers[i].is_qsa) continue;
      const auto& src = slot_qsa(src_slot, i);
      auto& dst = slot_qsa(dst_slot, i);
      if (use_fp8_kv) {
        const size_t head_kv_bytes = p_sz * head_dim * sizeof(uint8_t);
        const size_t head_kv_stride = max_ctx_sz * head_dim * sizeof(uint8_t);
        const size_t head_sc_bytes = p_sz * sizeof(float);
        const size_t head_sc_stride = max_ctx_sz * sizeof(float);
        const auto* k_s = static_cast<const uint8_t*>(src.k_cache_fp8.ptr);
        const auto* v_s = static_cast<const uint8_t*>(src.v_cache_fp8.ptr);
        const auto* ks_s = static_cast<const uint8_t*>(src.k_scale.ptr);
        const auto* vs_s = static_cast<const uint8_t*>(src.v_scale.ptr);
        auto* k_d = static_cast<uint8_t*>(dst.k_cache_fp8.ptr);
        auto* v_d = static_cast<uint8_t*>(dst.v_cache_fp8.ptr);
        auto* ks_d = static_cast<uint8_t*>(dst.k_scale.ptr);
        auto* vs_d = static_cast<uint8_t*>(dst.v_scale.ptr);
        for (size_t h = 0; h < kv_heads; ++h) {
          if (!d2d(k_d + h * head_kv_stride, k_s + h * head_kv_stride, head_kv_bytes, "k_fp8") ||
              !d2d(v_d + h * head_kv_stride, v_s + h * head_kv_stride, head_kv_bytes, "v_fp8") ||
              !d2d(ks_d + h * head_sc_stride, ks_s + h * head_sc_stride, head_sc_bytes,
                   "k_scale") ||
              !d2d(vs_d + h * head_sc_stride, vs_s + h * head_sc_stride, head_sc_bytes, "v_scale"))
            return false;
        }
      } else {
        const size_t head_kv_bytes = p_sz * head_dim * sizeof(uint16_t);
        const size_t head_kv_stride = max_ctx_sz * head_dim * sizeof(uint16_t);
        const auto* k_s = static_cast<const uint8_t*>(src.k_cache.ptr);
        const auto* v_s = static_cast<const uint8_t*>(src.v_cache.ptr);
        auto* k_d = static_cast<uint8_t*>(dst.k_cache.ptr);
        auto* v_d = static_cast<uint8_t*>(dst.v_cache.ptr);
        for (size_t h = 0; h < kv_heads; ++h) {
          if (!d2d(k_d + h * head_kv_stride, k_s + h * head_kv_stride, head_kv_bytes, "k_bf16") ||
              !d2d(v_d + h * head_kv_stride, v_s + h * head_kv_stride, head_kv_bytes, "v_bf16"))
            return false;
        }
      }
      const size_t ik_bytes = p_sz * idx_dim * sizeof(uint16_t);
      if (!d2d(dst.idx_k_cache.ptr, src.idx_k_cache.ptr, ik_bytes, "idx_k")) return false;
    }
    return true;
  }

  // Capture ONLY the DFlash2 context KV rings (preserving existing verified GDN/PLE bytes).
  bool capture_dflash2_ring_only(std::vector<uint8_t>& out) {
    if (!dflash2_ready) return false;
    size_t sz_df_ring = 0;
    for (const auto& st : df_states) sz_df_ring += st.k_ring.bytes + st.v_ring.bytes;
    if (sz_df_ring == 0) return false;
    std::vector<uint8_t> buf(sz_df_ring);
    size_t off_df = 0;
    for (const auto& st : df_states) {
      if (cudaMemcpyAsync(buf.data() + off_df, st.k_ring.ptr, st.k_ring.bytes,
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(stream);
        return false;
      }
      off_df += st.k_ring.bytes;
      if (cudaMemcpyAsync(buf.data() + off_df, st.v_ring.ptr, st.v_ring.bytes,
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(stream);
        return false;
      }
      off_df += st.v_ring.bytes;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess || peek_router_quarantine()) {
      return false;
    }
    out = std::move(buf);
    return true;
  }

  // Capture recurrent-only checkpoint of the currently bound batched slot into `slot_prefix_pool`.
  bool capture_slot_prefix_checkpoint(const int32_t* tokens, int P, uint64_t aux_digest,
                                      bool include_dflash2 = false) {
    if (!opts.prefix_cache || allocated_slots <= 1 || P <= 0 || P != pos || P >= opts.max_ctx) {
      return false;
    }
    // Always verify this slot's isolated router quarantine flag BEFORE returning true on dedup!
    if (peek_router_quarantine()) {
      return false;
    }
    const bool can_capture_df =
        (include_dflash2 && dflash2_ready && dflash2_owner_slot == 0 && dflash2_synced_pos == P);
    // Deduplicate: if this exact prefix is already cached, refresh its LRU timestamp and
    // optionally upgrade ONLY its DFlash2 ring bytes when slot 0 hits the same prefix
    // (preserving the original verified GDN/PLE checkpoint bytes intact).
    for (auto& e : slot_prefix_pool) {
      if (e.aux_digest == aux_digest && static_cast<int>(e.tokens.size()) == P &&
          std::memcmp(e.tokens.data(), tokens, static_cast<size_t>(P) * sizeof(int32_t)) == 0) {
        if (can_capture_df && e.payload.dflash2_ring.empty()) {
          (void)capture_dflash2_ring_only(e.payload.dflash2_ring);
        }
        e.last_use = ++slot_prefix_lru_clock;
        return true;
      }
    }
    size_t idx = slot_prefix_pool.size();
    bool appended = false;
    for (size_t i = 0; i < slot_prefix_pool.size(); ++i) {
      if (slot_prefix_pool[i].tokens.empty()) {
        idx = i;
        break;
      }
    }
    if (idx == slot_prefix_pool.size()) {
      if (slot_prefix_pool.size() < kMaxSlotPrefixEntries) {
        slot_prefix_pool.emplace_back();
        appended = true;
      } else {
        idx = 0;
        for (size_t i = 1; i < slot_prefix_pool.size(); ++i) {
          if (slot_prefix_pool[i].last_use < slot_prefix_pool[idx].last_use) idx = i;
        }
      }
    }
    auto& e = slot_prefix_pool[idx];
    if (!capture_recurrent_payload(e.payload, can_capture_df)) {
      if (appended) {
        slot_prefix_pool.pop_back();
      } else {
        e.tokens.clear();
        e.aux_digest = 0;
        e.last_use = 0;
      }
      return false;
    }
    e.tokens.assign(tokens, tokens + P);
    e.aux_digest = aux_digest;
    e.last_use = ++slot_prefix_lru_clock;
    return true;
  }

  bool load(const std::string& model_dir, const Qwen4EngineOptions& options, std::string& err) {
    auto t0 = Clock::now();
    opts = options;
    if (opts.device_id < 0) opts.device_id = 0;
    if (cudaError_t ce = cudaSetDevice(opts.device_id); ce != cudaSuccess) {
      err = std::string("cudaSetDevice(") + std::to_string(opts.device_id) + ") failed: " +
            cudaGetErrorString(ce);
      return false;
    }
    loaded_model_dir = model_dir;
    if (opts.max_ctx <= 0) opts.max_ctx = 8192;

    // Probe GPU capabilities early so prefill chunking, upload threads, and host-RAM prefix cache
    // scale automatically on discrete Blackwell workstations (RTX PRO 6000) without regressing GB10.
    cc_major = 0;
    cc_minor = 0;
    int sm_count = 0;
    int l2_bytes = 0;
    int integrated = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, opts.device_id);
    cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, opts.device_id);
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, opts.device_id);
    cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, opts.device_id);
    cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, opts.device_id);
    size_t vram_free = 0, vram_total = 0;
    (void)cudaMemGetInfo(&vram_free, &vram_total);
    gpu_prof.cc_major = cc_major;
    gpu_prof.cc_minor = cc_minor;
    gpu_prof.sm_count = sm_count;
    gpu_prof.l2_bytes = l2_bytes;
    gpu_prof.vram_bytes = vram_total;
    gpu_prof.integrated = (integrated != 0);

    if (opts.max_batch_rows <= 0) {
      opts.max_batch_rows = auto_prefill_chunk(gpu_prof, opts.max_ctx);
    }
    if (opts.upload_threads <= 0) {
      opts.upload_threads = auto_upload_threads(detect_cpu_threads(), gpu_prof.integrated);
    }
    stats.effective_prefill_chunk = opts.max_batch_rows;
    if (opts.pin_pcores) pin_to_gb10_pcores(true);

    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
      err = "cudaStreamCreateWithFlags failed";
      return false;
    }
    if (cudaMallocHost(&h_tok_in, sizeof(int32_t)) != cudaSuccess ||
        cudaMallocHost(&h_tok_out, sizeof(int32_t)) != cudaSuccess) {
      err = "cudaMallocHost failed for decode scalars";
      return false;
    }
    if (!store.open(model_dir, err)) return false;
    cfg = store.config();
    if (cfg.hidden_size <= 0 || cfg.num_hidden_layers <= 0) {
      err = "invalid config.json dimensions";
      return false;
    }

    use_mxf4_prefill = opts.use_mxf4_prefill;
    stats.mxf4_prefill_active = opts.use_mxf4_prefill && (cc_major >= 12);

    const int clamped_slots = std::clamp(opts.max_slots, 1, 64);
    opts.max_slots = clamped_slots;
    allocated_slots = clamped_slots;
    stats.allocated_slots = allocated_slots;

    const bool auto_fp8_kv = (!opts.fp8_kv && opts.max_ctx > 65536);
    use_fp8_kv = opts.fp8_kv || auto_fp8_kv;
    if (auto_fp8_kv) {
      std::fprintf(stderr, "blackfold: auto-enabled FP8 E4M3 KV cache (max_ctx=%d > 65536, slots=%d)\n",
                   opts.max_ctx, allocated_slots);
    }
    stats.fp8_kv_active = use_fp8_kv;

    top_k = opts.override_top_k > 0
                ? opts.override_top_k
                : static_cast<int>(cfg.num_experts_per_tok > 0 ? cfg.num_experts_per_tok : 8);

    StagedUploadPlan plan;

    const std::string pre = "model.language_model.";
    embed_w = stage_bf16_tensor(store, pre + "embed_tokens.weight", plan, err);
    if (!embed_w) return false;
    if (!stage_linear("lm_head", lm_head, /*allow_w8a16=*/true, plan, err)) return false;
    if (!stage_hc(pre + "hyper_connection_mixer", /*has_inject=*/false, readout_hc, plan, err))
      return false;

    const int L = static_cast<int>(cfg.num_hidden_layers);
    layers.resize(L);
    gdn_states.resize(L);
    qsa_states.resize(L);
    layer_gdn_idx.assign(L, -1);
    layer_qsa_idx.assign(L, -1);
    num_gdn_layers = 0;
    num_qsa_layers = 0;

    const int NK = static_cast<int>(cfg.linear_num_key_heads);
    const int NV = static_cast<int>(cfg.linear_num_value_heads);
    const int C_gdn = 2 * NK * 128 + NV * 128;

    qsa_cfg.heads = static_cast<int>(cfg.num_attention_heads);
    qsa_cfg.kv_heads = static_cast<int>(cfg.num_key_value_heads);
    qsa_cfg.head_dim = static_cast<int>(cfg.head_dim);
    qsa_cfg.rotary_dim = static_cast<int>(std::llround(cfg.head_dim * cfg.partial_rotary_factor));
    qsa_cfg.rope_theta = static_cast<float>(cfg.rope_theta > 0 ? cfg.rope_theta : 10000000.0);
    qsa_cfg.index_heads = static_cast<int>(cfg.indexer_n_heads);
    qsa_cfg.index_head_dim = static_cast<int>(cfg.indexer_head_dim);
    qsa_cfg.budget = static_cast<int>(cfg.indexer_budget);
    qsa_cfg.compress_ratio = static_cast<int>(cfg.indexer_compress_ratio);
    qsa_cfg.eps = static_cast<float>(cfg.rms_norm_eps);
    qsa_cfg.centered_norm = 1;
    stats.qsa_tc_prefill_active =
        opts.use_mxf4_prefill && (qsa_cfg.head_dim <= 256) && ((qsa_cfg.head_dim % 16) == 0);

    // 1. Stage all dense, HC, PLE (128 shards), GDN, QSA, router, and shared expert weights
    for (int i = 0; i < L; ++i) {
      std::string lpre = pre + "layers." + std::to_string(i);
      LayerWeights& lw = layers[i];
      lw.is_qsa =
          (i < static_cast<int>(cfg.layer_types.size()) && cfg.layer_types[i] == "full_attention");

      if (!stage_hc(lpre + ".attn_hyper_connection", true, lw.attn_hc, plan, err)) return false;
      if (!stage_hc(lpre + ".mlp_hyper_connection", true, lw.mlp_hc, plan, err)) return false;

      if (lw.is_qsa) {
        layer_qsa_idx[i] = num_qsa_layers++;
        std::string sp = lpre + ".self_attn";
        if (!stage_linear(sp + ".q_proj", lw.qsa.q_proj, true, plan, err)) return false;
        if (!stage_linear(sp + ".k_proj", lw.qsa.k_proj, true, plan, err)) return false;
        if (!stage_linear(sp + ".v_proj", lw.qsa.v_proj, true, plan, err)) return false;
        if (!stage_linear(sp + ".o_proj", lw.qsa.o_proj, true, plan, err)) return false;
        if (!stage_linear(sp + ".indexer.index_qk_proj", lw.qsa.index_qk, true, plan, err))
          return false;
        lw.qsa.q_norm = stage_bf16_tensor(store, sp + ".q_norm.weight", plan, err);
        lw.qsa.k_norm = stage_bf16_tensor(store, sp + ".k_norm.weight", plan, err);
        lw.qsa.idx_q_norm = stage_bf16_tensor(store, sp + ".indexer.q_layernorm.weight", plan, err);
        lw.qsa.idx_k_norm = stage_bf16_tensor(store, sp + ".indexer.k_layernorm.weight", plan, err);
        if (!lw.qsa.q_norm || !lw.qsa.k_norm || !lw.qsa.idx_q_norm || !lw.qsa.idx_k_norm)
          return false;

        const size_t ik_bytes =
            static_cast<size_t>(opts.max_ctx) * qsa_cfg.index_head_dim * sizeof(uint16_t);
        if (!qsa_states[i].idx_k_cache.alloc(ik_bytes, err)) return false;
        if (use_fp8_kv) {
          const size_t kv_fp8_bytes = static_cast<size_t>(qsa_cfg.kv_heads) * opts.max_ctx *
                                      qsa_cfg.head_dim * sizeof(uint8_t);
          const size_t sc_bytes =
              static_cast<size_t>(qsa_cfg.kv_heads) * opts.max_ctx * sizeof(float);
          if (!qsa_states[i].k_cache_fp8.alloc(kv_fp8_bytes, err) ||
              !qsa_states[i].v_cache_fp8.alloc(kv_fp8_bytes, err) ||
              !qsa_states[i].k_scale.alloc(sc_bytes, err) ||
              !qsa_states[i].v_scale.alloc(sc_bytes, err))
            return false;
          stats.device_kv_bytes += 2 * kv_fp8_bytes + 2 * sc_bytes + ik_bytes;
        } else {
          const size_t kv_bytes = static_cast<size_t>(qsa_cfg.kv_heads) * opts.max_ctx *
                                  qsa_cfg.head_dim * sizeof(uint16_t);
          if (!qsa_states[i].k_cache.alloc(kv_bytes, err) ||
              !qsa_states[i].v_cache.alloc(kv_bytes, err))
            return false;
          stats.device_kv_bytes += 2 * kv_bytes + ik_bytes;
        }
      } else {
        layer_gdn_idx[i] = num_gdn_layers++;
        std::string lp = lpre + ".linear_attn";
        if (!stage_linear(lp + ".in_proj_qkv", lw.gdn.in_qkv, true, plan, err)) return false;
        if (!stage_linear(lp + ".in_proj_z", lw.gdn.in_z, true, plan, err)) return false;
        if (!stage_linear(lp + ".in_proj_a", lw.gdn.in_a, false, plan, err)) return false;
        if (!stage_linear(lp + ".in_proj_b", lw.gdn.in_b, false, plan, err)) return false;
        if (!stage_linear(lp + ".out_proj", lw.gdn.out_proj, true, plan, err)) return false;
        const TensorView* cw = store.find(lp + ".conv1d.weight");
        const TensorView* nw = store.find(lp + ".norm.weight");
        if (!cw || !nw) {
          err = "missing GDN conv/norm at layer " + std::to_string(i);
          return false;
        }
        lw.gdn.conv_w = stage_raw<uint8_t>(cw->data, cw->nbytes, false, plan, err);
        lw.gdn.norm_w = stage_raw<uint8_t>(nw->data, nw->nbytes, false, plan, err);
        lw.gdn.a_log = stage_as_f32(store, lp + ".A_log", false, plan, err);
        lw.gdn.dt_bias = stage_as_f32(store, lp + ".dt_bias", false, plan, err);
        if (!lw.gdn.conv_w || !lw.gdn.norm_w || !lw.gdn.a_log || !lw.gdn.dt_bias) return false;
        lw.gdn.flags = (cw->dtype == DType::F32 ? 1 : 8) | (nw->dtype == DType::F32 ? 2 : 0);

        size_t ct_bytes = static_cast<size_t>(3) * C_gdn * sizeof(uint16_t);
        size_t st_bytes = static_cast<size_t>(NV) * 128 * 128 * sizeof(float);
        if (!gdn_states[i].conv_tail.alloc(ct_bytes, err) ||
            !gdn_states[i].state.alloc(st_bytes, err))
          return false;
        stats.device_kv_bytes += ct_bytes + st_bytes;
      }

      if (store.find(lpre + ".ple.key_proj.weight") != nullptr) {
        if (!stage_ple(lpre, lw.ple, plan, err)) return false;
        ple_layer = i;
        int taps = static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
        int dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
        size_t pt_bytes =
            static_cast<size_t>((taps - 1) * dil) * cfg.hc_count * cfg.hidden_size * sizeof(uint16_t);
        if (!ple_state.conv_tail.alloc(pt_bytes, err)) return false;
        stats.device_kv_bytes += pt_bytes;
      }

      if (!stage_linear(lpre + ".mlp.gate", lw.router, /*allow_w8a16=*/true, plan, err,
                        /*allow_nvfp4_override=*/false))
        return false;
      if (!stage_linear(lpre + ".mlp.shared_expert.gate_proj", lw.shared_gate, true, plan, err))
        return false;
      if (!stage_linear(lpre + ".mlp.shared_expert.up_proj", lw.shared_up, true, plan, err))
        return false;
      if (!stage_linear(lpre + ".mlp.shared_expert.down_proj", lw.shared_down, true, plan, err))
        return false;
      if (!stage_linear(lpre + ".mlp.shared_expert_gate", lw.shared_expert_gate, false, plan, err))
        return false;
    }

    // Optional M3 DFlash2 drafter staging (uploads in the same parallel pass!)
    if (!opts.drafter_dir.empty()) {
      if (!stage_dflash2(plan, err)) return false;
    }

    // 2. Execute ALL raw H2D uploads (incl. 11.5 GB PLE shards!) + W8A16 + NVFP4 quantizations in parallel!
    {
      ParallelUploader uploader;
      if (!uploader.init(opts.upload_threads, 0, err)) return false;
      if (!uploader.upload_batch(plan.raw_jobs, err)) return false;
      if (!uploader.upload_and_quantize_w8a16_batch(plan.quant_jobs, err)) return false;
      if (!uploader.upload_and_quantize_nvfp4_batch(plan.nvfp4_jobs, err)) return false;
      plan.raw_jobs.clear();
      plan.quant_jobs.clear();
      plan.nvfp4_jobs.clear();
      plan.host_keep.clear();

      // 3. Parallel multi-threaded upload of all 40 layers of NVFP4 experts
      if (!load_all_experts_parallel(pre, L, plan, err)) return false;
      if (!uploader.upload_batch(plan.raw_jobs, err)) return false;
      uploader.shutdown();
    }

    // 4. Allocate reusable activation & workspace buffers
    const int B_df = dflash2_ready ? draft_block : 1;
    const int sam_cap = opts.dual_sam ? (std::clamp(opts.dual_sam_max_k, 8, 160) + 1) : 1;
    max_verify_rows = std::max({B_df, sam_cap, (dflash2_ready || opts.dual_sam) ? 16 : 1});
    max_verify_rows = std::min(max_verify_rows, std::max(opts.max_batch_rows, B_df));
    if (allocated_slots > 1) {
      max_verify_rows = std::max(max_verify_rows, allocated_slots);
    }

    const int R = std::max(opts.max_batch_rows, max_verify_rows);
    const int D = static_cast<int>(cfg.hidden_size);
    const int S = static_cast<int>(cfg.hc_count);
    const int V = static_cast<int>(cfg.vocab_size);
    const int W = D * S;
    const int LR = static_cast<int>(cfg.hc_lowrank);
    const int E = static_cast<int>(cfg.num_experts);
    const int MI = static_cast<int>(cfg.moe_intermediate_size);
    const int SI = static_cast<int>(cfg.shared_expert_intermediate_size);

    if (cudaMallocHost(&h_spec_out, static_cast<size_t>(1 + max_verify_rows) * sizeof(int32_t)) !=
            cudaSuccess ||
        cudaMallocHost(&h_verify_in, static_cast<size_t>(max_verify_rows) * sizeof(int32_t)) !=
            cudaSuccess) {
      err = "cudaMallocHost failed for speculative verify I/O buffers";
      return false;
    }

    // Cap QSA prefill micro-chunk rows so d_qsa_ws stays bounded (128 MiB on GB10, 256 MiB on >=64 GiB discrete),
    // while always supporting at least max_verify_rows in a single launch.
    qsa_max_rows = R;
    const size_t qsa_ws_soft_cap = auto_qsa_ws_cap_bytes(gpu_prof);
    while (qsa_max_rows > max_verify_rows &&
           qwen4::qsa_workspace_bytes(qsa_max_rows, opts.max_ctx, qsa_cfg) > qsa_ws_soft_cap) {
      qsa_max_rows = std::max(max_verify_rows, qsa_max_rows / 2);
    }

    // Track 1: Flash-QSA Tensor-Core prefill workspace (256 MiB on GB10, 512 MiB on >=64 GiB discrete).
    qsa_tc_max_rows = R;
    const size_t qsa_tc_ws_soft_cap = auto_qsa_tc_ws_cap_bytes(gpu_prof);
    size_t qsa_tc_ws = qwen4::qsa_prefill_tc_workspace_bytes(qsa_tc_max_rows, opts.max_ctx, qsa_cfg);
    while (qsa_tc_max_rows > 16 && qsa_tc_ws > qsa_tc_ws_soft_cap) {
      qsa_tc_max_rows = std::max(16, (qsa_tc_max_rows / 2) & ~15);
      qsa_tc_ws = qwen4::qsa_prefill_tc_workspace_bytes(qsa_tc_max_rows, opts.max_ctx, qsa_cfg);
    }
    const size_t qsa_ws_bytes =
        std::max(qwen4::qsa_workspace_bytes(qsa_max_rows, opts.max_ctx, qsa_cfg), qsa_tc_ws);

    // Track 2: shared pre-quantized NVFP4 activation buffers [R, max(D, NV*128)] (~4.5 MiB).
    const int max_pq_k = ((std::max(D, NV * 128) + 63) / 64) * 64;

    // Unified 256B-aligned prefill/MoE/GDN workspace covering mxf4 GEMM, MoE, and WY/TC GDN
    int max_k = std::max({W, D, C_gdn, NV * 128, qsa_cfg.heads * qsa_cfg.head_dim, SI, MI, 2048});
    if (dflash2_ready) max_k = std::max(max_k, num_taps * D);
    size_t prefill_ws_bytes = qwen4::moe_prefill_mxf4_workspace_bytes(R, D, MI, SI, top_k, E);
    prefill_ws_bytes =
        std::max(prefill_ws_bytes, qwen4::gemm_nvfp4_mxf4_workspace_bytes(R, max_k));
    if (use_mxf4_prefill) {
      prefill_ws_bytes =
          std::max(prefill_ws_bytes, qwen4::gdn_prefill_tc_workspace_bytes(R, NK, NV));
    } else {
      prefill_ws_bytes =
          std::max(prefill_ws_bytes, qwen4::gdn_prefill_workspace_bytes(R, NK, NV));
    }

    // Optional Certified Rank-32 PCA lm_head (0.0000 ΔNLL, L2-resident on RTX PRO 6000, CUDA-Graph-safe)
    use_lm_pca32 = false;
    if (opts.lm_head_pca32 && D >= kLmPcaRank) {
      const TensorView* tv_lm = store.find("lm_head.weight");
      const TensorView* tv_lm_sc = store.find("lm_head.weight_scale");
      LmHeadPca32Host pca_host;
      auto t_pca = Clock::now();
      bool built = false;
      if (lm_head.format == qwen4::WeightFormat::BF16 && tv_lm && tv_lm->dtype == DType::BF16) {
        const auto* w_bf16 = reinterpret_cast<const uint16_t*>(tv_lm->data);
        built = build_lm_head_pca32(
            V, D, opts.upload_threads,
            [w_bf16, D](int v, float* dst) { dequant_row_bf16(w_bf16, v, D, dst); }, pca_host, err);
      } else if (lm_head.format == qwen4::WeightFormat::W8A16 && tv_lm &&
                 tv_lm->dtype == DType::BF16) {
        const auto* w_bf16 = reinterpret_cast<const uint16_t*>(tv_lm->data);
        built = build_lm_head_pca32(
            V, D, opts.upload_threads,
            [w_bf16, D](int v, float* dst) { dequant_row_w8a16_from_bf16(w_bf16, v, D, dst); },
            pca_host, err);
      } else if (lm_head.format == qwen4::WeightFormat::MXFP8 && tv_lm && tv_lm_sc &&
                 tv_lm->dtype == DType::F8_E4M3) {
        const auto* w_fp8 = reinterpret_cast<const uint8_t*>(tv_lm->data);
        const auto* s_u8 = reinterpret_cast<const uint8_t*>(tv_lm_sc->data);
        built = build_lm_head_pca32(
            V, D, opts.upload_threads,
            [w_fp8, s_u8, D](int v, float* dst) { dequant_row_mxfp8(w_fp8, s_u8, v, D, dst); },
            pca_host, err);
      } else if (lm_head.format == qwen4::WeightFormat::NVFP4) {
        const float gs = lm_head.global_scale;
        if (tv_lm && tv_lm_sc && tv_lm->dtype == DType::U8) {
          const auto* w_u8 = reinterpret_cast<const uint8_t*>(tv_lm->data);
          const auto* s_u8 = reinterpret_cast<const uint8_t*>(tv_lm_sc->data);
          built = build_lm_head_pca32(
              V, D, opts.upload_threads,
              [w_u8, s_u8, gs, D](int v, float* dst) {
                dequant_row_nvfp4(w_u8, s_u8, gs, v, D, dst);
              },
              pca_host, err);
        } else if (lm_head.weight && lm_head.scale) {
          // Online-quantized NVFP4 lm_head: one-time D2H copy (~5 ms on PCIe Gen5) for bit-exact PCA.
          std::vector<uint8_t> h_w(static_cast<size_t>(V) * (D / 2));
          std::vector<uint8_t> h_s(static_cast<size_t>(V) * (D / 16));
          if (cudaMemcpy(h_w.data(), lm_head.weight, h_w.size(), cudaMemcpyDeviceToHost) ==
                  cudaSuccess &&
              cudaMemcpy(h_s.data(), lm_head.scale, h_s.size(), cudaMemcpyDeviceToHost) ==
                  cudaSuccess) {
            const uint8_t* w_u8 = h_w.data();
            const uint8_t* s_u8 = h_s.data();
            built = build_lm_head_pca32(
                V, D, opts.upload_threads,
                [w_u8, s_u8, gs, D](int v, float* dst) {
                  dequant_row_nvfp4(w_u8, s_u8, gs, v, D, dst);
                },
                pca_host, err);
          }
        }
      }
      if (!built) {
        if (err.empty()) err = "failed to build certified Rank-32 PCA for lm_head";
        return false;
      }
      const size_t u_bytes = pca_host.u_f16.size() * sizeof(uint16_t);
      const size_t v_bytes = pca_host.v_basis.size() * sizeof(float);
      const size_t r_bytes = pca_host.r_norm.size() * sizeof(float);
      if (!d_lm_pca_u.alloc(u_bytes, err) || !d_lm_pca_v.alloc(v_bytes, err) ||
          !d_lm_pca_r.alloc(r_bytes, err) ||
          !d_lm_pca_ws.alloc(
              qwen4::lm_head_pca32_workspace_bytes(max_verify_rows, V, kLm2PassTopCands), err)) {
        return false;
      }
      if (cudaMemcpyAsync(d_lm_pca_u.ptr, pca_host.u_f16.data(), u_bytes, cudaMemcpyHostToDevice,
                          stream) != cudaSuccess ||
          cudaMemcpyAsync(d_lm_pca_v.ptr, pca_host.v_basis.data(), v_bytes, cudaMemcpyHostToDevice,
                          stream) != cudaSuccess ||
          cudaMemcpyAsync(d_lm_pca_r.ptr, pca_host.r_norm.data(), r_bytes, cudaMemcpyHostToDevice,
                          stream) != cudaSuccess ||
          cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "failed to upload Certified Rank-32 PCA lm_head tensors";
        return false;
      }
      lm_pca.u_f16 = static_cast<const uint16_t*>(d_lm_pca_u.ptr);
      lm_pca.v_basis = static_cast<const float*>(d_lm_pca_v.ptr);
      lm_pca.r_norm = static_cast<const float*>(d_lm_pca_r.ptr);
      lm_pca.eps_u = pca_host.eps_u;
      lm_pca.vocab = V;
      lm_pca.hidden = D;
      use_lm_pca32 = true;
      stats.device_weight_bytes += u_bytes + v_bytes + r_bytes;
      std::fprintf(stderr,
                   "blackfold: built certified Rank-32 PCA lm_head in %.0f ms (%d threads, "
                   "%.1f MiB, eps_u=%.2e)\n",
                   elapsed_ms(t_pca), opts.upload_threads,
                   static_cast<double>(u_bytes + v_bytes + r_bytes) / (1024.0 * 1024.0),
                   static_cast<double>(lm_pca.eps_u));
    }
    stats.lm_pca32_active = use_lm_pca32;

    // Optional 2-pass 1-bit sign-sketch lm_head (disabled if certified PCA32 is active)
    use_lm_2pass = !use_lm_pca32 && opts.lm_head_2pass && ((D % 32) == 0);
    if (use_lm_2pass) {
      const size_t bits_bytes = static_cast<size_t>(V) * (D / 32) * sizeof(uint32_t);
      const size_t norms_bytes = static_cast<size_t>(V) * sizeof(float);
      if (!d_lm_sketch_bits.alloc(bits_bytes, err) ||
          !d_lm_sketch_norms.alloc(norms_bytes, err) ||
          !d_lm_2pass_ws.alloc(
              qwen4::lm_head_2pass_workspace_bytes(max_verify_rows, V, kLm2PassTopCands), err)) {
        return false;
      }
      lm_sketch.bits = static_cast<uint32_t*>(d_lm_sketch_bits.ptr);
      lm_sketch.row_norms = static_cast<float*>(d_lm_sketch_norms.ptr);
      const int rc = qwen4::launch_quantize_lm_1bit(lm_head, lm_sketch, V, D, stream);
      if (rc != 0) {
        err = "launch_quantize_lm_1bit failed (cuda rc=" + std::to_string(rc) + ")";
        return false;
      }
      stats.device_weight_bytes += bits_bytes + norms_bytes;
    }
    stats.lm_2pass_active = use_lm_2pass;

    if (!d_pos.alloc(sizeof(int32_t), err) || !d_rope_delta.alloc(sizeof(int32_t), err) ||
        !d_ple_hist2.alloc(2 * sizeof(int32_t), err) ||
        !d_anchor.alloc(sizeof(int32_t), err) || !d_next_anchor.alloc(sizeof(int32_t), err) ||
        !d_spec_out.alloc(static_cast<size_t>(1 + max_verify_rows) * sizeof(int32_t), err) ||
        !d_mrope_pos.alloc(static_cast<size_t>(R) * 3 * sizeof(int32_t), err) ||
        !d_vis_slot_idx.alloc(static_cast<size_t>(R) * sizeof(int32_t), err) ||
        !d_tokens.alloc(static_cast<size_t>(R) * sizeof(int32_t), err) ||
        !d_ngram_toks.alloc(static_cast<size_t>(R) * 3 * sizeof(int32_t), err) ||
        !d_h.alloc(static_cast<size_t>(R) * W * 2, err) ||
        !d_normed.alloc(static_cast<size_t>(R) * W * 2, err) ||
        !d_hc_down.alloc(static_cast<size_t>(R) * LR * 2, err) ||
        !d_hc_low.alloc(static_cast<size_t>(R) * LR * 2, err) ||
        !d_hc_up.alloc(static_cast<size_t>(R) * W * 2, err) ||
        !d_hc_inj_raw.alloc(static_cast<size_t>(R) * S * 2, err) ||
        !d_hc_inj.alloc(static_cast<size_t>(R) * S * 2, err) ||
        !d_mixed.alloc(static_cast<size_t>(R) * D * 2, err) ||
        !d_branch.alloc(static_cast<size_t>(R) * D * 2, err) ||
        !d_qkv.alloc(static_cast<size_t>(R) * std::max(C_gdn, 2 * qsa_cfg.heads * qsa_cfg.head_dim) * 2,
                     err) ||
        !d_z.alloc(static_cast<size_t>(R) * std::max(NV * 128, qsa_cfg.heads * qsa_cfg.head_dim) * 2,
                   err) ||
        !d_a.alloc(static_cast<size_t>(R) * NV * 2, err) ||
        !d_b.alloc(static_cast<size_t>(R) * NV * 2, err) ||
        !d_k_new.alloc(static_cast<size_t>(R) * qsa_cfg.kv_heads * qsa_cfg.head_dim * 2, err) ||
        !d_v_new.alloc(static_cast<size_t>(R) * qsa_cfg.kv_heads * qsa_cfg.head_dim * 2, err) ||
        !d_idx_qk.alloc(static_cast<size_t>(R) * (qsa_cfg.index_heads + 1) * qsa_cfg.index_head_dim * 2,
                        err) ||
        !d_router_log.alloc(static_cast<size_t>(R) * E * 2, err) ||
        !d_picks.alloc(static_cast<size_t>(R) * top_k * sizeof(int32_t), err) ||
        !d_weights.alloc(static_cast<size_t>(R) * top_k * 2, err) ||
        (!use_lm_2pass && !use_lm_pca32 &&
         !d_logits.alloc(static_cast<size_t>(max_verify_rows) * V * 2, err)) ||
        !d_argmax_id.alloc(static_cast<size_t>(max_verify_rows) * sizeof(int32_t), err) ||
        !d_lm_top_ids.alloc(static_cast<size_t>(max_verify_rows) * kSampleTopM * sizeof(int32_t),
                            err) ||
        !d_lm_top_logits.alloc(static_cast<size_t>(max_verify_rows) * kSampleTopM * sizeof(float),
                               err) ||
        !d_gen_seen.alloc(static_cast<size_t>(V), err) ||
        !d_qsa_ws.alloc(qsa_ws_bytes, err) ||
        !d_ple_ws.alloc(qwen4::ple_step_workspace_bytes(R, S, D, 2048), err) ||
        !d_prefill_ws.alloc(prefill_ws_bytes, err) ||
        !d_x_q4.alloc(static_cast<size_t>(R) * (max_pq_k / 8) * sizeof(uint32_t), err) ||
        !d_x_s4.alloc(static_cast<size_t>(R) * (max_pq_k / 64) * sizeof(uint32_t), err) ||
        !d_x_tok_sc.alloc(static_cast<size_t>(R) * sizeof(float), err) ||
        !d_router_nonfinite.alloc(sizeof(uint32_t), err)) {
      return false;
    }
    if (cudaMallocHost(&h_router_nonfinite, sizeof(uint32_t)) != cudaSuccess) {
      err = "cudaMallocHost failed for h_router_nonfinite";
      return false;
    }
    clear_router_quarantine();

    // 5a. Allocate zero-snapshot verify buffers whenever DFlash2 OR Dual-SAM is enabled
    if (dflash2_ready || opts.dual_sam) {
      for (int i = 0; i < L; ++i) {
        if (!layers[i].is_qsa) {
          if (!gdn_states[i].v_qkv.alloc(static_cast<size_t>(max_verify_rows) * C_gdn * 2, err) ||
              !gdn_states[i].v_a.alloc(static_cast<size_t>(max_verify_rows) * NV * 2, err) ||
              !gdn_states[i].v_b.alloc(static_cast<size_t>(max_verify_rows) * NV * 2, err))
            return false;
        }
      }
      if (ple_layer >= 0) {
        if (!d_ple_emb.alloc(static_cast<size_t>(max_verify_rows) * 2048 * 2, err) ||
            !d_ple_keys.alloc(static_cast<size_t>(max_verify_rows) * W * 2, err) ||
            !d_ple_vals.alloc(static_cast<size_t>(max_verify_rows) * D * 2, err) ||
            !d_ple_norm_gated.alloc(static_cast<size_t>(max_verify_rows) * W * 2, err)) {
          return false;
        }
      }
    }

    // 5b. Allocate DFlash2-specific draft scratch buffers
    if (dflash2_ready) {
      const int B = draft_block;
      const int slots = B - 1;
      const int df_qh = df_cfg.num_attention_heads;
      const int df_kvh = df_cfg.num_key_value_heads;
      const int df_hd = df_cfg.head_dim;
      const int df_groups = df_cfg.hidden_size / df_cfg.conv_group_size;
      const int df_inter = df_cfg.intermediate_size;
      const int df_topk = df_cfg.selector_top_k;
      const int df_rank = std::max(1, df_cfg.selector_rank);

      if (!d_taps.alloc(static_cast<size_t>(R) * num_taps * D * 2, err) ||
          !d_df_ctx_fc.alloc(static_cast<size_t>(R) * D * 2, err) ||
          !d_df_ctx_h.alloc(static_cast<size_t>(R) * D * 2, err) ||
          !d_df_ctx_k.alloc(static_cast<size_t>(R) * df_kvh * df_hd * 2, err) ||
          !d_df_ctx_v.alloc(static_cast<size_t>(R) * df_kvh * df_hd * 2, err) ||
          !d_df_in_ids.alloc(static_cast<size_t>(B) * sizeof(int32_t), err) ||
          !d_df_h.alloc(static_cast<size_t>(B) * D * 2, err) ||
          !d_df_norm.alloc(static_cast<size_t>(B) * D * 2, err) ||
          !d_df_dyn.alloc(static_cast<size_t>(B) * 4 * df_groups * 2, err) ||
          !d_df_conv_in.alloc(static_cast<size_t>(B) * D * 2, err) ||
          !d_df_q_raw.alloc(static_cast<size_t>(B) * df_qh * df_hd * 2, err) ||
          !d_df_k_raw.alloc(static_cast<size_t>(B) * df_kvh * df_hd * 2, err) ||
          !d_df_v_raw.alloc(static_cast<size_t>(B) * df_kvh * df_hd * 2, err) ||
          !d_df_q.alloc(static_cast<size_t>(B) * df_qh * df_hd * 2, err) ||
          !d_df_k_blk.alloc(static_cast<size_t>(B) * df_kvh * df_hd * 2, err) ||
          !d_df_v_blk.alloc(static_cast<size_t>(B) * df_kvh * df_hd * 2, err) ||
          !d_df_attn_out.alloc(static_cast<size_t>(B) * df_qh * df_hd * 2, err) ||
          !d_df_attn_part.alloc(
              dflash2::sliding_gqa_partial_bytes(B, df_qh, df_kvh, df_hd, df_cfg.sliding_window),
              err) ||
          !d_df_o_out.alloc(static_cast<size_t>(B) * D * 2, err) ||
          !d_df_gate.alloc(static_cast<size_t>(B) * df_inter * 2, err) ||
          !d_df_up.alloc(static_cast<size_t>(B) * df_inter * 2, err) ||
          !d_df_act.alloc(static_cast<size_t>(B) * df_inter * 2, err) ||
          !d_df_final.alloc(static_cast<size_t>(slots) * D * 2, err) ||
          !d_df_logits.alloc(static_cast<size_t>(slots) * df_head_vocab * 2, err) ||
          !d_df_uvals.alloc(static_cast<size_t>(slots) * df_topk * sizeof(float), err) ||
          !d_df_uids.alloc(static_cast<size_t>(slots) * df_topk * sizeof(uint32_t), err) ||
          !d_df_hsel.alloc(static_cast<size_t>(slots) * df_rank * 2, err)) {
        return false;
      }
    }

    // 5c. Prefix Cache / Persistent NVMe .bfsnap store (auto-scales with host RAM on discrete GPUs)
    live_kv_tracker.set_max_checkpoints(gpu_prof.integrated ? 4 : 8);
    if (opts.prefix_cache || !opts.snap_dir.empty()) {
      PrefixSnapshotOptions sopts;
      sopts.snap_dir = opts.snap_dir;
      size_t auto_bytes = 0, auto_entries = 0;
      auto_prefix_cache_budget(detect_host_ram_bytes(), gpu_prof, auto_bytes, auto_entries);
      sopts.max_mem_bytes = opts.prefix_cache_max_bytes > 0 ? opts.prefix_cache_max_bytes : auto_bytes;
      sopts.max_mem_entries =
          opts.prefix_cache_max_entries > 0 ? opts.prefix_cache_max_entries : auto_entries;
      max_single_snap_bytes =
          auto_max_single_snapshot_bytes(sopts.max_mem_bytes, gpu_prof.integrated);
      stats.prefix_cache_budget_bytes = sopts.max_mem_bytes;
      snap_store = std::make_unique<PrefixSnapshotStore>(std::move(sopts));
      snap_compat_key = build_compat_key();
    }

    // 5d. Track 3: Multi-slot state pool & batched decode pointer tables (only when max_slots > 1)
    if (allocated_slots > 1) {
      slot_pool.resize(allocated_slots);
      slot_pool[0].owns_storage = false;
      const size_t ik_bytes =
          static_cast<size_t>(opts.max_ctx) * qsa_cfg.index_head_dim * sizeof(uint16_t);
      const size_t kv_bytes = static_cast<size_t>(qsa_cfg.kv_heads) * opts.max_ctx *
                              qsa_cfg.head_dim * sizeof(uint16_t);
      const size_t kv_fp8_bytes =
          static_cast<size_t>(qsa_cfg.kv_heads) * opts.max_ctx * qsa_cfg.head_dim * sizeof(uint8_t);
      const size_t kv_sc_bytes =
          static_cast<size_t>(qsa_cfg.kv_heads) * opts.max_ctx * sizeof(float);
      const size_t ct_bytes = static_cast<size_t>(3) * C_gdn * sizeof(uint16_t);
      const size_t st_bytes = static_cast<size_t>(NV) * 128 * 128 * sizeof(float);
      const int ple_taps =
          static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
      const int ple_dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
      const size_t pt_bytes =
          static_cast<size_t>((ple_taps - 1) * ple_dil) * cfg.hc_count * cfg.hidden_size *
          sizeof(uint16_t);

      for (int s = 1; s < allocated_slots; ++s) {
        auto& sl = slot_pool[s];
        sl.owns_storage = true;
        sl.gdn_states.resize(L);
        sl.qsa_states.resize(L);
        for (int i = 0; i < L; ++i) {
          if (layers[i].is_qsa) {
            if (!sl.qsa_states[i].idx_k_cache.alloc(ik_bytes, err)) return false;
            if (use_fp8_kv) {
              if (!sl.qsa_states[i].k_cache_fp8.alloc(kv_fp8_bytes, err) ||
                  !sl.qsa_states[i].v_cache_fp8.alloc(kv_fp8_bytes, err) ||
                  !sl.qsa_states[i].k_scale.alloc(kv_sc_bytes, err) ||
                  !sl.qsa_states[i].v_scale.alloc(kv_sc_bytes, err)) {
                return false;
              }
              stats.device_kv_bytes += 2 * (kv_fp8_bytes + kv_sc_bytes) + ik_bytes;
            } else {
              if (!sl.qsa_states[i].k_cache.alloc(kv_bytes, err) ||
                  !sl.qsa_states[i].v_cache.alloc(kv_bytes, err)) {
                return false;
              }
              stats.device_kv_bytes += 2 * kv_bytes + ik_bytes;
            }
          } else {
            if (!sl.gdn_states[i].conv_tail.alloc(ct_bytes, err) ||
                !sl.gdn_states[i].state.alloc(st_bytes, err)) {
              return false;
            }
            stats.device_kv_bytes += ct_bytes + st_bytes;
          }
        }
        if (ple_layer >= 0) {
          if (!sl.ple_state.conv_tail.alloc(pt_bytes, err)) return false;
          stats.device_kv_bytes += pt_bytes;
        }
        if (!sl.d_gen_seen.alloc(static_cast<size_t>(V), err) ||
            !sl.d_router_nonfinite.alloc(sizeof(uint32_t), err))
          return false;
      }

      const size_t gdn_tab_elems =
          static_cast<size_t>(std::max(1, num_gdn_layers)) * allocated_slots;
      const size_t qsa_tab_elems =
          static_cast<size_t>(std::max(1, num_qsa_layers)) * allocated_slots;
      const size_t slot_elems = static_cast<size_t>(allocated_slots);

      if (!d_bat_gdn_state.alloc(gdn_tab_elems * sizeof(float*), err) ||
          !d_bat_gdn_conv.alloc(gdn_tab_elems * sizeof(uint16_t*), err) ||
          !d_bat_qsa_ik.alloc(qsa_tab_elems * sizeof(uint16_t*), err) ||
          !d_bat_qsa_pos.alloc(slot_elems * sizeof(int32_t), err) ||
          !d_bat_ple_tail.alloc(slot_elems * sizeof(uint16_t*), err) ||
          !d_bat_steer_scale.alloc(slot_elems * sizeof(float), err) ||
          !d_bat_router_nonfinite.alloc(sizeof(uint32_t), err)) {
        return false;
      }
      if (use_fp8_kv) {
        if (!d_bat_qsa_k_fp8.alloc(qsa_tab_elems * sizeof(uint8_t*), err) ||
            !d_bat_qsa_v_fp8.alloc(qsa_tab_elems * sizeof(uint8_t*), err) ||
            !d_bat_qsa_ks.alloc(qsa_tab_elems * sizeof(float*), err) ||
            !d_bat_qsa_vs.alloc(qsa_tab_elems * sizeof(float*), err)) {
          return false;
        }
      } else {
        if (!d_bat_qsa_k.alloc(qsa_tab_elems * sizeof(uint16_t*), err) ||
            !d_bat_qsa_v.alloc(qsa_tab_elems * sizeof(uint16_t*), err)) {
          return false;
        }
      }
      if (cudaMallocHost(&h_bat_gdn_state, gdn_tab_elems * sizeof(float*)) != cudaSuccess ||
          cudaMallocHost(&h_bat_gdn_conv, gdn_tab_elems * sizeof(uint16_t*)) != cudaSuccess ||
          cudaMallocHost(&h_bat_qsa_ik, qsa_tab_elems * sizeof(uint16_t*)) != cudaSuccess ||
          cudaMallocHost(&h_bat_qsa_pos, slot_elems * sizeof(int32_t)) != cudaSuccess ||
          cudaMallocHost(&h_bat_ple_tail, slot_elems * sizeof(uint16_t*)) != cudaSuccess ||
          cudaMallocHost(&h_bat_tok_in, slot_elems * sizeof(int32_t)) != cudaSuccess ||
          cudaMallocHost(&h_bat_tok_out, slot_elems * sizeof(int32_t)) != cudaSuccess ||
          cudaMallocHost(&h_bat_ngrams, slot_elems * 3 * sizeof(int32_t)) != cudaSuccess ||
          cudaMallocHost(&h_bat_steer_scale, slot_elems * sizeof(float)) != cudaSuccess ||
          (use_fp8_kv
               ? (cudaMallocHost(&h_bat_qsa_k_fp8, qsa_tab_elems * sizeof(uint8_t*)) != cudaSuccess ||
                  cudaMallocHost(&h_bat_qsa_v_fp8, qsa_tab_elems * sizeof(uint8_t*)) != cudaSuccess ||
                  cudaMallocHost(&h_bat_qsa_ks, qsa_tab_elems * sizeof(float*)) != cudaSuccess ||
                  cudaMallocHost(&h_bat_qsa_vs, qsa_tab_elems * sizeof(float*)) != cudaSuccess)
               : (cudaMallocHost(&h_bat_qsa_k, qsa_tab_elems * sizeof(uint16_t*)) != cudaSuccess ||
                  cudaMallocHost(&h_bat_qsa_v, qsa_tab_elems * sizeof(uint16_t*)) != cudaSuccess))) {
        err = "cudaMallocHost failed for multi-slot batched decode staging buffers";
        return false;
      }
      init_batched_backend();
    }

    // 5e. Load optional HuggingFace PEFT LoRA adapter (zero-unpack packed-NVFP4 fusion)
    if (!opts.lora_dir.empty()) {
      PeftLoraConfig lcfg;
      if (!load_peft_lora_config(opts.lora_dir, lcfg, err)) return false;
      SafetensorsStore lora_store;
      const std::string st_path = opts.lora_dir + "/adapter_model.safetensors";
      if (!lora_store.open(st_path, err)) return false;

      auto upload_lora_bf16 = [&](const TensorView* tv, int exp_rows, int exp_cols,
                                  const uint16_t*& dev_out) -> bool {
        if (!tv || tv->shape.size() != 2 || tv->shape[0] != exp_rows || tv->shape[1] != exp_cols) {
          err = "LoRA tensor shape mismatch for " + (tv ? tv->name : std::string("<null>"));
          return false;
        }
        const size_t n_elems = static_cast<size_t>(exp_rows) * static_cast<size_t>(exp_cols);
        std::vector<uint16_t> host_bf16(n_elems);
        if (tv->dtype == DType::BF16) {
          std::memcpy(host_bf16.data(), tv->data, n_elems * sizeof(uint16_t));
        } else if (tv->dtype == DType::F32) {
          const auto* src = reinterpret_cast<const float*>(tv->data);
          for (size_t k = 0; k < n_elems; ++k) host_bf16[k] = lora_f32_to_bf16(src[k]);
        } else if (tv->dtype == DType::F16) {
          const auto* src = reinterpret_cast<const uint16_t*>(tv->data);
          for (size_t k = 0; k < n_elems; ++k) host_bf16[k] = lora_f16_to_bf16(src[k]);
        } else {
          err = "unsupported LoRA dtype in " + tv->name;
          return false;
        }
        DevAlloc buf;
        if (!buf.alloc(n_elems * sizeof(uint16_t), err)) return false;
        cudaError_t ce =
            cudaMemcpy(buf.ptr, host_bf16.data(), buf.bytes, cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
          err = std::string("LoRA cudaMemcpy failed: ") + cudaGetErrorString(ce);
          return false;
        }
        stats.device_weight_bytes += buf.bytes;
        dev_out = static_cast<const uint16_t*>(buf.ptr);
        pool.push_back(std::move(buf));
        return true;
      };

      auto try_bind_lora = [&](const std::string& suffix, int in_f, int out_f,
                               qwen4::LoraAdapterWeight& dst) -> bool {
        std::string ka, kb;
        if (!find_peft_lora_pair([&](std::string_view k) { return lora_store.find(k) != nullptr; },
                                 suffix, ka, kb)) {
          return true;  // target not adapted
        }
        const TensorView* tva = lora_store.find(ka);
        const TensorView* tvb = lora_store.find(kb);
        const int r = (tva && tva->shape.size() == 2) ? static_cast<int>(tva->shape[0]) : lcfg.rank;
        const uint16_t* da = nullptr;
        const uint16_t* db = nullptr;
        if (!upload_lora_bf16(tva, r, in_f, da) || !upload_lora_bf16(tvb, out_f, r, db)) {
          return false;
        }
        dst.a_bf16 = da;
        dst.b_bf16 = db;
        dst.rank = r;
        dst.in_features = in_f;
        dst.out_features = out_f;
        dst.scale = (r == lcfg.rank) ? lcfg.scale() : (lcfg.lora_alpha / static_cast<float>(r));
        if (r > max_lora_rank) max_lora_rank = r;
        ++stats.lora_adapters_loaded;
        return true;
      };

      const int H = qsa_cfg.heads;
      const int KV = qsa_cfg.kv_heads;
      const int HD = qsa_cfg.head_dim;
      for (int i = 0; i < L; ++i) {
        const std::string lp = "layers." + std::to_string(i) + ".";
        if (layers[i].is_qsa) {
          if (!try_bind_lora(lp + "self_attn.q_proj", D, 2 * H * HD, layers[i].qsa.q_lora) ||
              !try_bind_lora(lp + "self_attn.k_proj", D, KV * HD, layers[i].qsa.k_lora) ||
              !try_bind_lora(lp + "self_attn.v_proj", D, KV * HD, layers[i].qsa.v_lora) ||
              !try_bind_lora(lp + "self_attn.o_proj", H * HD, D, layers[i].qsa.o_lora)) {
            return false;
          }
        } else {
          if (!try_bind_lora(lp + "linear_attn.in_proj_qkv", D, C_gdn, layers[i].gdn.qkv_lora) ||
              !try_bind_lora(lp + "linear_attn.in_proj_z", D, NV * 128, layers[i].gdn.z_lora) ||
              !try_bind_lora(lp + "linear_attn.out_proj", NV * 128, D, layers[i].gdn.out_lora)) {
            return false;
          }
        }
      }
      if (max_lora_rank > 0) {
        if (!d_lora_ws.alloc(qwen4::lora_forward_workspace_bytes(R, max_lora_rank), err)) {
          return false;
        }
        if (snap_store) snap_compat_key = build_compat_key();
        std::fprintf(stderr,
                     "blackfold: loaded %d PEFT LoRA adapters (max_rank=%d, alpha=%.1f) from %s\n",
                     stats.lora_adapters_loaded, max_lora_rank, lcfg.lora_alpha,
                     opts.lora_dir.c_str());
      } else {
        std::fprintf(stderr, "blackfold: warning: 0 matching Qwen4 LoRA adapters found in %s\n",
                     opts.lora_dir.c_str());
      }
    }

    // 5e-2. Load optional per-layer 1D steering vectors (zero-copy per-request activation steering)
    if (!opts.steering_path.empty()) {
      SteeringVectorsHost sv;
      if (!load_steering_vectors_safetensors(opts.steering_path, L, D, sv, err)) return false;
      steering_vecs.assign(static_cast<size_t>(L), nullptr);
      for (int i = 0; i < L; ++i) {
        const auto& v = sv.layer_bf16[static_cast<size_t>(i)];
        if (v.empty()) continue;
        DevAlloc buf;
        if (!buf.alloc(v.size() * sizeof(uint16_t), err)) return false;
        cudaError_t ce = cudaMemcpy(buf.ptr, v.data(), buf.bytes, cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
          err = std::string("steering cudaMemcpy failed: ") + cudaGetErrorString(ce);
          return false;
        }
        stats.device_weight_bytes += buf.bytes;
        steering_vecs[static_cast<size_t>(i)] = static_cast<const uint16_t*>(buf.ptr);
        pool.push_back(std::move(buf));
      }
      stats.steering_layers_loaded = sv.active_layers;
      steering_digest = sv.content_digest;
      std::fprintf(stderr, "blackfold: loaded %d/%d steering layers (%.1f KiB) from %s\n",
                   sv.active_layers, L,
                   static_cast<double>(sv.active_layers) * D * 2.0 / 1024.0,
                   opts.steering_path.c_str());
    }

    // 5f. Load native Qwen4 ViT vision encoder if model.visual.* weights are present
    if (opts.enable_vision) {
      if (!vision.load(store, err)) return false;
      stats.vision_active = vision.is_loaded();
      stats.device_weight_bytes += vision.device_bytes();
    } else {
      stats.vision_active = false;
    }

    hard_reset();
    cudaDeviceSynchronize();
    stats.load_ms = elapsed_ms(t0);

    // 6. Pre-capture static CUDA Graphs (W=1 decode + full DFlash2 speculative round!)
    if (opts.use_cuda_graph) {
      auto tg0 = Clock::now();
      if (!capture_decode_graph(err)) {
        std::fprintf(stderr, "blackfold: W=1 CUDA Graph capture fallback (%s)\n", err.c_str());
        err.clear();
        stats.cuda_graph_active = false;
      } else {
        stats.cuda_graph_active = true;
      }
      hard_reset();

      if (dflash2_ready) {
        if (!capture_spec_graph(draft_block, spec_graph, spec_graph_exec, err)) {
          std::fprintf(stderr, "blackfold: DFlash2 spec CUDA Graph capture fallback (%s)\n",
                       err.c_str());
          err.clear();
          stats.spec_graph_active = false;
        } else {
          stats.spec_graph_active = true;
        }
        hard_reset();
        if (stats.spec_graph_active && opts.adaptive_w && draft_block > 4) {
          if (!capture_spec_graph(4, spec_graph_w4, spec_graph_exec_w4, err)) {
            std::fprintf(stderr, "blackfold: DFlash2 W=4 graph fallback (%s)\n", err.c_str());
            err.clear();
          }
          hard_reset();
        }
      }
      stats.graph_capture_ms = elapsed_ms(tg0);
    }

    return true;
  }

  bool check_not_poisoned(std::string& err) const {
    if (poisoned) {
      err = "engine state poisoned after prior CUDA error; call reset() first";
      return false;
    }
    return true;
  }

  void sync_dev_state_from_host() {
    int32_t p32 = static_cast<int32_t>(pos);
    cudaMemcpyAsync(d_pos.ptr, &p32, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_rope_delta.ptr, &rope_delta, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_ple_hist2.ptr, ple_state.hist, 2 * sizeof(int32_t), cudaMemcpyHostToDevice,
                    stream);
  }

  void reset_active_state() {
    ple_hist_dirty = false;
    pos = 0;
    rope_delta = 0;
    const int32_t eos = static_cast<int32_t>(cfg.eos_token_id >= 0 ? cfg.eos_token_id : 248044);
    ple_state.hist[0] = eos;
    ple_state.hist[1] = eos;
    if (d_gen_seen.ptr) {
      cudaMemsetAsync(d_gen_seen.ptr, 0, d_gen_seen.bytes, stream);
    }
    if (ple_state.conv_tail.ptr) {
      cudaMemsetAsync(ple_state.conv_tail.ptr, 0, ple_state.conv_tail.bytes, stream);
    }
    for (auto& g : gdn_states) {
      if (g.conv_tail.ptr) cudaMemsetAsync(g.conv_tail.ptr, 0, g.conv_tail.bytes, stream);
      if (g.state.ptr) cudaMemsetAsync(g.state.ptr, 0, g.state.bytes, stream);
    }
    clear_router_quarantine();
    sync_dev_state_from_host();
  }

  void flush_pending_reset() {
    if (!pending_reset) return;
    pending_reset = false;
    live_df_valid = false;
    live_kv_tracker.clear();
    reset_active_state();
  }

  void clear_dflash2_rings() {
    if (!dflash2_ready) return;
    for (auto& st : df_states) {
      if (st.k_ring.ptr &&
          cudaMemsetAsync(st.k_ring.ptr, 0, st.k_ring.bytes, stream) != cudaSuccess) {
        poisoned = true;
      }
      if (st.v_ring.ptr &&
          cudaMemsetAsync(st.v_ring.ptr, 0, st.v_ring.bytes, stream) != cudaSuccess) {
        poisoned = true;
      }
    }
  }

  bool sync_ple_hist_from_dev(std::string& err) {
    if (ple_layer < 0) {
      ple_hist_dirty = false;
      return true;
    }
    cudaError_t hce = cudaMemcpyAsync(ple_state.hist, d_ple_hist2.ptr, 2 * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream);
    if (hce != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
      poisoned = true;
      err = "failed to sync d_ple_hist2 to host after speculative round";
      return false;
    }
    ple_hist_dirty = false;
    return true;
  }

  void hard_reset() {
    poisoned = false;
    pending_reset = false;
    live_df_valid = false;
    dflash2_owner_slot = -1;
    dflash2_synced_pos = -1;
    clear_dflash2_rings();
    live_kv_tracker.clear();
    clear_slot_prefix_pool();
    sam_drafter.clear_all();
    (void)cudaGetLastError();
    stats.spec_rounds = 0;
    stats.spec_accepted_tokens = 0;
    stats.spec_avg_accept = 0.0;
    stats.prefix_cache_hit_tokens = 0;
    stats.prefix_restored_from_disk = false;
    stats.dual_sam_steps = 0;
    stats.dual_sam_accepted_tokens = 0;
    reset_active_state();
    if (!slot_pool.empty()) {
      const int32_t eos = static_cast<int32_t>(cfg.eos_token_id >= 0 ? cfg.eos_token_id : 248044);
      slot_pool[0].pos = 0;
      slot_pool[0].step_idx = 0;
      slot_pool[0].ple_hist[0] = eos;
      slot_pool[0].ple_hist[1] = eos;
      slot_pool[0].spec_history.clear();
      slot_pool[0].spec_prompt_len = 0;
      slot_pool[0].spec_cur_w = draft_block;
      slot_pool[0].spec_ewma_acc = static_cast<double>(draft_block) * 0.5;
      slot_pool[0].spec_sam_cooldown = 0;
      for (int s = 1; s < allocated_slots; ++s) {
        release_slot(s);
      }
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      poisoned = true;
    }
  }

  void reset() {
    if (!poisoned && allocated_slots == 1 && opts.prefix_cache && cudaGetLastError() == cudaSuccess) {
      // Lazy reset: keep live GPU QSA KV + recurrent state intact until the next prefill decides
      // between zero-copy LiveInPlace, zero-QSA-copy Checkpoint restore, or cold reset!
      stats.spec_rounds = 0;
      stats.spec_accepted_tokens = 0;
      stats.spec_avg_accept = 0.0;
      stats.prefix_cache_hit_tokens = 0;
      stats.prefix_restored_from_disk = false;
      stats.dual_sam_steps = 0;
      stats.dual_sam_accepted_tokens = 0;
      pending_reset = true;
      return;
    }
    hard_reset();
  }

  int launch_linear(const qwen4::Weight& w, const uint16_t* x, uint16_t* y, int rows, int N, int K,
                    bool prefill_mxf4) {
    if (prefill_mxf4 && use_mxf4_prefill && rows >= 16 && w.format == qwen4::WeightFormat::NVFP4 &&
        (K % 64) == 0 && d_prefill_ws.ptr != nullptr) {
      return qwen4::launch_gemm_nvfp4_mxf4(x, w, y, nullptr, d_prefill_ws.ptr, rows, N, K, stream);
    }
    return qwen4::launch_gemv(w, x, y, nullptr, rows, N, K, stream);
  }

  int launch_linear_prequant(const qwen4::Weight& w, const uint32_t* x_q4, const uint32_t* x_s4,
                             const float* x_tok_sc, const uint16_t* x_bf16, uint16_t* y, int rows,
                             int N, int K, bool prefill_mxf4) {
    if (prefill_mxf4 && use_mxf4_prefill && rows >= 16 &&
        w.format == qwen4::WeightFormat::NVFP4 && w.scale != nullptr && (K % 64) == 0 &&
        cc_major >= 12 && x_q4 != nullptr && x_s4 != nullptr && x_tok_sc != nullptr &&
        ((reinterpret_cast<uintptr_t>(w.weight) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(w.scale) & 3u) == 0)) {
      return qwen4::launch_gemm_nvfp4_mxf4_prequant(x_q4, x_s4, x_tok_sc, w, y, nullptr, rows, N,
                                                    K, stream);
    }
    if (rows >= 32 && N <= 8) {
      return qwen4::launch_prefill_tiny_linear(w, x_bf16, y, rows, N, K, stream);
    }
    return launch_linear(w, x_bf16, y, rows, N, K, prefill_mxf4);
  }

  int maybe_add_lora(const qwen4::LoraAdapterWeight& lora, const uint16_t* x, uint16_t* y,
                     int rows) {
    if (!lora.active()) return 0;
    return qwen4::launch_lora_add_bf16(x, lora, y, d_lora_ws.ptr, rows, stream);
  }

  int maybe_add_steering(int layer_idx, int rows, int hidden, int hc_streams) {
    if (active_steering_scale == 0.0f || steering_vecs.empty()) return 0;
    const uint16_t* vec = steering_vecs[static_cast<size_t>(layer_idx)];
    if (!vec) return 0;
    return qwen4::launch_steering_add_bf16(static_cast<uint16_t*>(d_h.ptr), vec,
                                           active_steering_scale, rows, hidden, hc_streams, stream);
  }

  bool enqueue_lm_head_readout(int rows, bool need_topm, std::string& err) {
    const int D = static_cast<int>(cfg.hidden_size);
    const int V = static_cast<int>(cfg.vocab_size);
    auto check = [&](int rc, const char* what) -> bool {
      if (rc == 0) return true;
      err = std::string(what) + " failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    };
    if (use_lm_pca32) {
      return check(qwen4::launch_lm_head_pca32(
                       static_cast<const uint16_t*>(d_mixed.ptr), lm_head, lm_pca,
                       static_cast<int32_t*>(d_lm_top_ids.ptr),
                       static_cast<float*>(d_lm_top_logits.ptr),
                       static_cast<int32_t*>(d_argmax_id.ptr), d_lm_pca_ws.ptr, rows, V, D,
                       kLm2PassTopCands, stream, kSampleTopM, need_topm),
                   "lm_head_pca32");
    }
    if (use_lm_2pass) {
      return check(qwen4::launch_lm_head_2pass(
                       static_cast<const uint16_t*>(d_mixed.ptr), lm_head, lm_sketch,
                       static_cast<int32_t*>(d_lm_top_ids.ptr),
                       static_cast<float*>(d_lm_top_logits.ptr),
                       static_cast<int32_t*>(d_argmax_id.ptr), d_lm_2pass_ws.ptr, rows, V, D,
                       kLm2PassTopCands, stream, kSampleTopM),
                   "lm_head_2pass");
    }
    if (!check(qwen4::launch_gemv(lm_head, static_cast<const uint16_t*>(d_mixed.ptr),
                                  static_cast<uint16_t*>(d_logits.ptr), nullptr, rows, V, D,
                                  stream),
               "lm_head"))
      return false;
    if (need_topm) {
      return check(launch_extract_topm_bf16(static_cast<const uint16_t*>(d_logits.ptr),
                                            static_cast<int32_t*>(d_lm_top_ids.ptr),
                                            static_cast<float*>(d_lm_top_logits.ptr),
                                            static_cast<int32_t*>(d_argmax_id.ptr), rows, V,
                                            kSampleTopM, stream),
                   "extract_topm_bf16");
    }
    return check(qwen4::launch_argmax_bf16(static_cast<const uint16_t*>(d_logits.ptr),
                                           static_cast<int32_t*>(d_argmax_id.ptr), rows, V,
                                           stream),
                 "argmax");
  }

  bool run_hc(const HcWeights& hc, int rows, std::string& err, bool prefill_mxf4 = false,
              bool is_prefill = false) {
    const int D = static_cast<int>(cfg.hidden_size);
    const int S = static_cast<int>(cfg.hc_count);
    const int W = D * S;
    const int LR = static_cast<int>(cfg.hc_lowrank);
    const float eps = static_cast<float>(cfg.rms_norm_eps);

    auto check = [&](int rc, const char* what) -> bool {
      if (rc == 0) return true;
      err = std::string(what) + " failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    };

    if (!check(qwen4::launch_hc_norm_streams(static_cast<const uint16_t*>(d_h.ptr), hc.norm_w,
                                             static_cast<uint16_t*>(d_normed.ptr), rows, D, S, eps,
                                             1, stream),
               "hc_norm_streams"))
      return false;
    if (!check(launch_linear(hc.down, static_cast<const uint16_t*>(d_normed.ptr),
                             static_cast<uint16_t*>(d_hc_down.ptr), rows, LR, W, prefill_mxf4),
               "hc_down"))
      return false;
    if (!check(qwen4::launch_hc_act(static_cast<const uint16_t*>(d_hc_down.ptr),
                                    static_cast<uint16_t*>(d_hc_low.ptr),
                                    static_cast<long long>(rows) * LR, S, 0, stream),
               "hc_act_low"))
      return false;
    if (!prefill_mxf4 && qwen4::can_hc_up_mix_gated(hc.up, LR)) {
      if (!check(qwen4::launch_hc_up_mix_gated(
                     hc.up, static_cast<const uint16_t*>(d_hc_low.ptr),
                     static_cast<const uint16_t*>(d_normed.ptr),
                     static_cast<uint16_t*>(d_mixed.ptr), rows, D, S, LR, stream),
                 "hc_up_mix_gated"))
        return false;
    } else {
      if (!check(launch_linear(hc.up, static_cast<const uint16_t*>(d_hc_low.ptr),
                               static_cast<uint16_t*>(d_hc_up.ptr), rows, W, LR, prefill_mxf4),
                 "hc_up"))
        return false;
      if (!check(qwen4::launch_hc_mix_gated(static_cast<const uint16_t*>(d_normed.ptr),
                                            static_cast<const uint16_t*>(d_hc_up.ptr),
                                            static_cast<uint16_t*>(d_mixed.ptr), rows, D, S, stream),
                 "hc_mix_gated"))
        return false;
    }
    if (hc.has_inject) {
      if (is_prefill && rows >= 32 && S <= 8) {
        if (!check(qwen4::launch_prefill_tiny_linear(
                       hc.inject, static_cast<const uint16_t*>(d_normed.ptr),
                       static_cast<uint16_t*>(d_hc_inj_raw.ptr), rows, S, W, stream),
                   "hc_inject_tiny"))
          return false;
        if (!check(qwen4::launch_hc_act(static_cast<const uint16_t*>(d_hc_inj_raw.ptr),
                                        static_cast<uint16_t*>(d_hc_inj.ptr),
                                        static_cast<long long>(rows) * S, S, 1, stream),
                   "hc_act_inj"))
          return false;
      } else if (hc.inject.format == qwen4::WeightFormat::BF16) {
        if (!check(qwen4::launch_hc_fused_inject_act(
                       static_cast<const uint16_t*>(d_normed.ptr),
                       static_cast<const uint16_t*>(hc.inject.weight),
                       static_cast<uint16_t*>(d_hc_inj.ptr), rows, W, S, stream),
                   "hc_fused_inject_act"))
          return false;
      } else {
        if (!check(launch_linear(hc.inject, static_cast<const uint16_t*>(d_normed.ptr),
                                 static_cast<uint16_t*>(d_hc_inj_raw.ptr), rows, S, W,
                                 prefill_mxf4),
                   "hc_inject"))
          return false;
        if (!check(qwen4::launch_hc_act(static_cast<const uint16_t*>(d_hc_inj_raw.ptr),
                                        static_cast<uint16_t*>(d_hc_inj.ptr),
                                        static_cast<long long>(rows) * S, S, 1, stream),
                   "hc_act_inj"))
          return false;
      }
    }
    return true;
  }

  // Append `rows` target taps (in d_taps) into all 5 DFlash2 context KV rings.
  // If d_pos0 != nullptr, uses device position + optional device row count d_rows (CUDA Graph safe).
  bool enqueue_dflash2_ctx_append(const int32_t* d_pos0, int pos0_host, const int32_t* d_rows,
                                  int rows, std::string& err) {
    const int D = df_cfg.hidden_size;
    const int kvh = df_cfg.num_key_value_heads;
    const int hd = df_cfg.head_dim;
    const int kv_dim = kvh * hd;
    const int ring = df_cfg.sliding_window;
    const float eps = df_cfg.rms_norm_eps;
    const float theta = df_cfg.rope_theta;
    const bool prefill_mxf4 = (d_pos0 == nullptr && rows >= 16 && use_mxf4_prefill);

    auto check = [&](int rc, const char* what) -> bool {
      if (rc == 0) return true;
      err = std::string(what) + " failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    };

    if (!check(launch_linear(df_fc, static_cast<const uint16_t*>(d_taps.ptr),
                             static_cast<uint16_t*>(d_df_ctx_fc.ptr), rows, D, num_taps * D,
                             prefill_mxf4),
               "df_fc"))
      return false;
    if (!check(dflash2::launch_rmsnorm(static_cast<const uint16_t*>(d_df_ctx_fc.ptr),
                                       df_hidden_norm, static_cast<uint16_t*>(d_df_ctx_h.ptr), rows,
                                       D, eps, stream),
               "df_hidden_norm"))
      return false;

    for (int dl = 0; dl < df_cfg.num_hidden_layers; ++dl) {
      const auto& lw = df_layers[dl];
      auto& st = df_states[dl];
      if (!prefill_mxf4) {
        const qwen4::MultiGemvOutput kv_outs[2] = {
            {&lw.k_proj, static_cast<uint16_t*>(d_df_ctx_k.ptr), kv_dim},
            {&lw.v_proj, static_cast<uint16_t*>(d_df_ctx_v.ptr), kv_dim},
        };
        if (!check(qwen4::launch_gemv_multi(static_cast<const uint16_t*>(d_df_ctx_h.ptr), kv_outs,
                                            2, rows, D, stream),
                   "df_ctx_kv"))
          return false;
      } else {
        if (!check(launch_linear(lw.k_proj, static_cast<const uint16_t*>(d_df_ctx_h.ptr),
                                 static_cast<uint16_t*>(d_df_ctx_k.ptr), rows, kv_dim, D,
                                 prefill_mxf4),
                   "df_ctx_k"))
          return false;
        if (!check(launch_linear(lw.v_proj, static_cast<const uint16_t*>(d_df_ctx_h.ptr),
                                 static_cast<uint16_t*>(d_df_ctx_v.ptr), rows, kv_dim, D,
                                 prefill_mxf4),
                   "df_ctx_v"))
          return false;
      }
      if (!check(dflash2::launch_ctx_kv_append(
                     static_cast<const uint16_t*>(d_df_ctx_k.ptr),
                     static_cast<const uint16_t*>(d_df_ctx_v.ptr), lw.k_norm,
                     static_cast<uint16_t*>(st.k_ring.ptr), static_cast<uint16_t*>(st.v_ring.ptr),
                     d_pos0, pos0_host, d_rows, rows, kvh, hd, ring, eps, theta, stream),
                 "df_ctx_kv_append"))
        return false;
    }
    return true;
  }

  // Enqueues the full 40-layer forward pass for `rows` (prefill or W=1 decode).
  bool enqueue_forward(int rows, bool devpos_decode, bool compute_next, bool capture_taps,
                       std::string& err, bool has_vis_chunk = false, bool has_mrope_chunk = false,
                       bool need_topm = false) {
    const int D = static_cast<int>(cfg.hidden_size);
    const int S = static_cast<int>(cfg.hc_count);
    const int V = static_cast<int>(cfg.vocab_size);
    const int L = static_cast<int>(cfg.num_hidden_layers);
    const int NK = static_cast<int>(cfg.linear_num_key_heads);
    const int NV = static_cast<int>(cfg.linear_num_value_heads);
    const int C_gdn = 2 * NK * 128 + NV * 128;
    const int E = static_cast<int>(cfg.num_experts);
    const int MI = static_cast<int>(cfg.moe_intermediate_size);
    const int SI = static_cast<int>(cfg.shared_expert_intermediate_size);
    const float eps = static_cast<float>(cfg.rms_norm_eps);
    const int32_t eos = static_cast<int32_t>(cfg.eos_token_id >= 0 ? cfg.eos_token_id : 248044);
    const bool is_prefill = !devpos_decode;
    const bool prefill_mxf4 = is_prefill && rows >= 16 && use_mxf4_prefill;
    const bool can_prequant =
        prefill_mxf4 && cc_major >= 12 && ((D % 64) == 0) && d_x_q4.ptr && d_x_s4.ptr &&
        d_x_tok_sc.ptr;
    const bool use_qsa_tc = is_prefill && rows >= 16 && opts.use_mxf4_prefill &&
                            qsa_cfg.head_dim <= 256 && ((qsa_cfg.head_dim % 16) == 0);

    auto check = [&](int rc, const char* what) -> bool {
      if (rc == 0) return true;
      err = std::string(what) + " failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    };

    if (devpos_decode && ple_layer >= 0) {
      if (!check(qwen4::launch_ple_decode_prep(static_cast<const int32_t*>(d_tokens.ptr),
                                               static_cast<int32_t*>(d_ple_hist2.ptr),
                                               static_cast<int32_t*>(d_ngram_toks.ptr), eos,
                                               stream),
                 "ple_decode_prep"))
        return false;
    }

    if (!check(qwen4::launch_embed_lookup(static_cast<const int32_t*>(d_tokens.ptr), embed_w,
                                          static_cast<uint16_t*>(d_h.ptr), rows, D, S, V, stream),
               "embed"))
      return false;
    if (has_vis_chunk) {
      if (!check(qwen4::launch_inject_vision_embeds(
                     static_cast<const int32_t*>(d_vis_slot_idx.ptr),
                     static_cast<const uint16_t*>(d_vis_embeds.ptr),
                     static_cast<uint16_t*>(d_h.ptr), rows, D, S, stream),
                 "inject_vision_embeds"))
        return false;
    }

    static const bool kProfPf = (std::getenv("BLACKFOLD_PROFILE_PREFILL") != nullptr &&
                                 std::getenv("BLACKFOLD_PROFILE_PREFILL")[0] == '1');
    const bool prof_pf = kProfPf && !devpos_decode && rows >= 256;
    cudaEvent_t pf_ev0 = nullptr, pf_ev1 = nullptr;
    double pf_ple = 0, pf_hc = 0, pf_qsa_proj = 0, pf_qsa_kern = 0;
    double pf_gdn_proj = 0, pf_gdn_kern = 0, pf_router = 0, pf_moe = 0, pf_wb = 0;
    if (prof_pf) {
      cudaEventCreate(&pf_ev0);
      cudaEventCreate(&pf_ev1);
    }
    auto pf_start = [&]() {
      if (prof_pf) cudaEventRecord(pf_ev0, stream);
    };
    auto pf_add = [&](double& acc) {
      if (!prof_pf) return;
      cudaEventRecord(pf_ev1, stream);
      cudaEventSynchronize(pf_ev1);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, pf_ev0, pf_ev1);
      acc += ms;
    };

    for (int i = 0; i < L; ++i) {
      const LayerWeights& lw = layers[i];
      if (lw.ple.present) {
        pf_start();
        int taps = static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
        int dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
        if (!check(qwen4::launch_ple_step(static_cast<const int32_t*>(d_ngram_toks.ptr),
                                          lw.ple.table, lw.ple.key_proj, lw.ple.value_proj,
                                          static_cast<const uint16_t*>(d_h.ptr), lw.ple.norm_key,
                                          lw.ple.norm_query, lw.ple.norm_conv, lw.ple.conv_w,
                                          static_cast<uint16_t*>(ple_state.conv_tail.ptr),
                                          static_cast<uint16_t*>(d_h.ptr), d_ple_ws.ptr, eps, rows,
                                          S, D, taps, dil, stream),
                   "ple_step"))
          return false;
        pf_add(pf_ple);
      }

      pf_start();
      if (!run_hc(lw.attn_hc, rows, err, prefill_mxf4, is_prefill)) return false;
      pf_add(pf_hc);

      if (capture_taps && tap_mode != TapMode::MeanAfter && tap_layer_slot[i] >= 0) {
        if (!check(qwen4::launch_tap_copy_slot(static_cast<const uint16_t*>(d_mixed.ptr),
                                               static_cast<uint16_t*>(d_taps.ptr), rows, D,
                                               num_taps, tap_layer_slot[i], stream),
                   "tap_copy"))
          return false;
      }

      if (lw.is_qsa) {
        const auto& q = lw.qsa;
        auto& qs = qsa_states[i];
        const int H = qsa_cfg.heads;
        const int KV = qsa_cfg.kv_heads;
        const int HD = qsa_cfg.head_dim;
        const int IH = qsa_cfg.index_heads;
        const int ID = qsa_cfg.index_head_dim;
        pf_start();
        const uint32_t* xq4 = nullptr;
        const uint32_t* xs4 = nullptr;
        const float* xsc = nullptr;
        if (can_prequant &&
            (q.q_proj.format == qwen4::WeightFormat::NVFP4 ||
             q.k_proj.format == qwen4::WeightFormat::NVFP4 ||
             q.v_proj.format == qwen4::WeightFormat::NVFP4 ||
             q.index_qk.format == qwen4::WeightFormat::NVFP4)) {
          if (!check(qwen4::launch_quant_bf16_to_nvfp4(
                         static_cast<const uint16_t*>(d_mixed.ptr),
                         static_cast<uint32_t*>(d_x_q4.ptr), static_cast<uint32_t*>(d_x_s4.ptr),
                         static_cast<float*>(d_x_tok_sc.ptr), rows, D, stream),
                     "qsa_quant_x"))
            return false;
          xq4 = static_cast<const uint32_t*>(d_x_q4.ptr);
          xs4 = static_cast<const uint32_t*>(d_x_s4.ptr);
          xsc = static_cast<const float*>(d_x_tok_sc.ptr);
        }
        if (!prefill_mxf4) {
          const qwen4::MultiGemvOutput qsa_outs[4] = {
              {&q.q_proj, static_cast<uint16_t*>(d_qkv.ptr), 2 * H * HD},
              {&q.k_proj, static_cast<uint16_t*>(d_k_new.ptr), KV * HD},
              {&q.v_proj, static_cast<uint16_t*>(d_v_new.ptr), KV * HD},
              {&q.index_qk, static_cast<uint16_t*>(d_idx_qk.ptr), (IH + 1) * ID},
          };
          if (!check(qwen4::launch_gemv_multi(static_cast<const uint16_t*>(d_mixed.ptr), qsa_outs,
                                              4, rows, D, stream),
                     "qsa_qkv_idx"))
            return false;
          if (!check(maybe_add_lora(q.q_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_qkv.ptr), rows),
                     "qsa_q_lora") ||
              !check(maybe_add_lora(q.k_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_k_new.ptr), rows),
                     "qsa_k_lora") ||
              !check(maybe_add_lora(q.v_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_v_new.ptr), rows),
                     "qsa_v_lora"))
            return false;
        } else {
          if (!check(launch_linear_prequant(q.q_proj, xq4, xs4, xsc,
                                            static_cast<const uint16_t*>(d_mixed.ptr),
                                            static_cast<uint16_t*>(d_qkv.ptr), rows, 2 * H * HD, D,
                                            prefill_mxf4),
                     "qsa_q") ||
              !check(maybe_add_lora(q.q_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_qkv.ptr), rows),
                     "qsa_q_lora"))
            return false;
          if (!check(launch_linear_prequant(q.k_proj, xq4, xs4, xsc,
                                            static_cast<const uint16_t*>(d_mixed.ptr),
                                            static_cast<uint16_t*>(d_k_new.ptr), rows, KV * HD, D,
                                            prefill_mxf4),
                     "qsa_k") ||
              !check(maybe_add_lora(q.k_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_k_new.ptr), rows),
                     "qsa_k_lora"))
            return false;
          if (!check(launch_linear_prequant(q.v_proj, xq4, xs4, xsc,
                                            static_cast<const uint16_t*>(d_mixed.ptr),
                                            static_cast<uint16_t*>(d_v_new.ptr), rows, KV * HD, D,
                                            prefill_mxf4),
                     "qsa_v") ||
              !check(maybe_add_lora(q.v_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_v_new.ptr), rows),
                     "qsa_v_lora"))
            return false;
          if (!check(launch_linear_prequant(q.index_qk, xq4, xs4, xsc,
                                            static_cast<const uint16_t*>(d_mixed.ptr),
                                            static_cast<uint16_t*>(d_idx_qk.ptr), rows,
                                            (IH + 1) * ID, D, prefill_mxf4),
                     "qsa_idx"))
            return false;
        }
        pf_add(pf_qsa_proj);
        pf_start();
        if (devpos_decode) {
          if (use_fp8_kv) {
            if (!check(qwen4::launch_qsa_decode_devpos_fp8(
                           static_cast<const uint16_t*>(d_qkv.ptr),
                           static_cast<const uint16_t*>(d_k_new.ptr),
                           static_cast<const uint16_t*>(d_v_new.ptr),
                           static_cast<const uint16_t*>(d_idx_qk.ptr), q.q_norm, q.k_norm,
                           q.idx_q_norm, q.idx_k_norm, static_cast<uint8_t*>(qs.k_cache_fp8.ptr),
                           static_cast<uint8_t*>(qs.v_cache_fp8.ptr),
                           static_cast<float*>(qs.k_scale.ptr),
                           static_cast<float*>(qs.v_scale.ptr),
                           static_cast<uint16_t*>(qs.idx_k_cache.ptr),
                           static_cast<uint16_t*>(d_z.ptr), d_qsa_ws.ptr,
                           static_cast<const int32_t*>(d_pos.ptr), opts.max_ctx, qsa_cfg, stream,
                           static_cast<const int32_t*>(d_rope_delta.ptr)),
                       "qsa_decode_devpos_fp8"))
              return false;
          } else {
            if (!check(qwen4::launch_qsa_decode_devpos(
                           static_cast<const uint16_t*>(d_qkv.ptr),
                           static_cast<const uint16_t*>(d_k_new.ptr),
                           static_cast<const uint16_t*>(d_v_new.ptr),
                           static_cast<const uint16_t*>(d_idx_qk.ptr), q.q_norm, q.k_norm,
                           q.idx_q_norm, q.idx_k_norm, static_cast<uint16_t*>(qs.k_cache.ptr),
                           static_cast<uint16_t*>(qs.v_cache.ptr),
                           static_cast<uint16_t*>(qs.idx_k_cache.ptr),
                           static_cast<uint16_t*>(d_z.ptr), d_qsa_ws.ptr,
                           static_cast<const int32_t*>(d_pos.ptr), opts.max_ctx, qsa_cfg, stream,
                           static_cast<const int32_t*>(d_rope_delta.ptr)),
                       "qsa_decode_devpos"))
              return false;
          }
        } else if (use_qsa_tc) {
          // Track 1: Flash-QSA BF16 Tensor-Core prefill (chunks of qsa_tc_max_rows).
          for (int r0 = 0; r0 < rows; r0 += qsa_tc_max_rows) {
            const int sub = std::min(qsa_tc_max_rows, rows - r0);
            const uint16_t* qg_p =
                static_cast<const uint16_t*>(d_qkv.ptr) + static_cast<size_t>(r0) * 2 * H * HD;
            const uint16_t* kn_p =
                static_cast<const uint16_t*>(d_k_new.ptr) + static_cast<size_t>(r0) * KV * HD;
            const uint16_t* vn_p =
                static_cast<const uint16_t*>(d_v_new.ptr) + static_cast<size_t>(r0) * KV * HD;
            const uint16_t* iq_p = static_cast<const uint16_t*>(d_idx_qk.ptr) +
                                   static_cast<size_t>(r0) * (IH + 1) * ID;
            uint16_t* out_p = static_cast<uint16_t*>(d_z.ptr) + static_cast<size_t>(r0) * H * HD;
            const int32_t* mr_p =
                has_mrope_chunk
                    ? (static_cast<const int32_t*>(d_mrope_pos.ptr) + static_cast<size_t>(r0) * 3)
                    : nullptr;
            if (use_fp8_kv) {
              if (!check(qwen4::launch_qsa_prefill_tc_fp8(
                             qg_p, kn_p, vn_p, iq_p, q.q_norm, q.k_norm, q.idx_q_norm, q.idx_k_norm,
                             static_cast<uint8_t*>(qs.k_cache_fp8.ptr),
                             static_cast<uint8_t*>(qs.v_cache_fp8.ptr),
                             static_cast<float*>(qs.k_scale.ptr),
                             static_cast<float*>(qs.v_scale.ptr),
                             static_cast<uint16_t*>(qs.idx_k_cache.ptr), out_p, d_qsa_ws.ptr, sub,
                             pos + r0, opts.max_ctx, qsa_cfg, stream, mr_p,
                             static_cast<const int32_t*>(d_rope_delta.ptr)),
                         "qsa_prefill_tc_fp8"))
                return false;
            } else {
              if (!check(qwen4::launch_qsa_prefill_tc(
                             qg_p, kn_p, vn_p, iq_p, q.q_norm, q.k_norm, q.idx_q_norm, q.idx_k_norm,
                             static_cast<uint16_t*>(qs.k_cache.ptr),
                             static_cast<uint16_t*>(qs.v_cache.ptr),
                             static_cast<uint16_t*>(qs.idx_k_cache.ptr), out_p, d_qsa_ws.ptr, sub,
                             pos + r0, opts.max_ctx, qsa_cfg, stream, mr_p,
                             static_cast<const int32_t*>(d_rope_delta.ptr)),
                         "qsa_prefill_tc"))
                return false;
            }
          }
        } else {
          // Micro-chunk QSA prefill to keep d_qsa_ws bounded at 131K-1M context lengths.
          for (int r0 = 0; r0 < rows; r0 += qsa_max_rows) {
            const int sub = std::min(qsa_max_rows, rows - r0);
            const uint16_t* qg_p =
                static_cast<const uint16_t*>(d_qkv.ptr) + static_cast<size_t>(r0) * 2 * H * HD;
            const uint16_t* kn_p =
                static_cast<const uint16_t*>(d_k_new.ptr) + static_cast<size_t>(r0) * KV * HD;
            const uint16_t* vn_p =
                static_cast<const uint16_t*>(d_v_new.ptr) + static_cast<size_t>(r0) * KV * HD;
            const uint16_t* iq_p = static_cast<const uint16_t*>(d_idx_qk.ptr) +
                                   static_cast<size_t>(r0) * (IH + 1) * ID;
            uint16_t* out_p = static_cast<uint16_t*>(d_z.ptr) + static_cast<size_t>(r0) * H * HD;
            const int32_t* mr_p =
                has_mrope_chunk
                    ? (static_cast<const int32_t*>(d_mrope_pos.ptr) + static_cast<size_t>(r0) * 3)
                    : nullptr;
            if (use_fp8_kv) {
              if (!check(qwen4::launch_qsa_step_fp8(
                             qg_p, kn_p, vn_p, iq_p, q.q_norm, q.k_norm, q.idx_q_norm, q.idx_k_norm,
                             static_cast<uint8_t*>(qs.k_cache_fp8.ptr),
                             static_cast<uint8_t*>(qs.v_cache_fp8.ptr),
                             static_cast<float*>(qs.k_scale.ptr),
                             static_cast<float*>(qs.v_scale.ptr),
                             static_cast<uint16_t*>(qs.idx_k_cache.ptr), out_p, nullptr, nullptr,
                             d_qsa_ws.ptr, sub, pos + r0, opts.max_ctx, qsa_cfg, stream, mr_p,
                             static_cast<const int32_t*>(d_rope_delta.ptr)),
                         "qsa_step_fp8"))
                return false;
            } else {
              if (!check(qwen4::launch_qsa_step(
                             qg_p, kn_p, vn_p, iq_p, q.q_norm, q.k_norm, q.idx_q_norm, q.idx_k_norm,
                             static_cast<uint16_t*>(qs.k_cache.ptr),
                             static_cast<uint16_t*>(qs.v_cache.ptr),
                             static_cast<uint16_t*>(qs.idx_k_cache.ptr), out_p, nullptr, nullptr,
                             d_qsa_ws.ptr, sub, pos + r0, opts.max_ctx, qsa_cfg, stream, mr_p,
                             static_cast<const int32_t*>(d_rope_delta.ptr)),
                         "qsa_step"))
                return false;
            }
          }
        }
        pf_add(pf_qsa_kern);
        pf_start();
        if (!check(launch_linear(q.o_proj, static_cast<const uint16_t*>(d_z.ptr),
                                 static_cast<uint16_t*>(d_branch.ptr), rows, D, H * HD,
                                 prefill_mxf4),
                   "qsa_o") ||
            !check(maybe_add_lora(q.o_lora, static_cast<const uint16_t*>(d_z.ptr),
                                  static_cast<uint16_t*>(d_branch.ptr), rows),
                   "qsa_o_lora"))
          return false;
        pf_add(pf_qsa_proj);
      } else {
        const auto& g = lw.gdn;
        auto& gs = gdn_states[i];
        pf_start();
        const uint32_t* xq4 = nullptr;
        const uint32_t* xs4 = nullptr;
        const float* xsc = nullptr;
        if (can_prequant &&
            (g.in_qkv.format == qwen4::WeightFormat::NVFP4 ||
             g.in_z.format == qwen4::WeightFormat::NVFP4)) {
          if (!check(qwen4::launch_quant_bf16_to_nvfp4(
                         static_cast<const uint16_t*>(d_mixed.ptr),
                         static_cast<uint32_t*>(d_x_q4.ptr), static_cast<uint32_t*>(d_x_s4.ptr),
                         static_cast<float*>(d_x_tok_sc.ptr), rows, D, stream),
                     "gdn_quant_x"))
            return false;
          xq4 = static_cast<const uint32_t*>(d_x_q4.ptr);
          xs4 = static_cast<const uint32_t*>(d_x_s4.ptr);
          xsc = static_cast<const float*>(d_x_tok_sc.ptr);
        }
        if (!prefill_mxf4) {
          const qwen4::MultiGemvOutput gdn_outs[4] = {
              {&g.in_qkv, static_cast<uint16_t*>(d_qkv.ptr), C_gdn},
              {&g.in_z, static_cast<uint16_t*>(d_z.ptr), NV * 128},
              {&g.in_a, static_cast<uint16_t*>(d_a.ptr), NV},
              {&g.in_b, static_cast<uint16_t*>(d_b.ptr), NV},
          };
          if (!check(qwen4::launch_gemv_multi(static_cast<const uint16_t*>(d_mixed.ptr), gdn_outs,
                                              4, rows, D, stream),
                     "gdn_in_all"))
            return false;
          if (!check(maybe_add_lora(g.qkv_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_qkv.ptr), rows),
                     "gdn_qkv_lora") ||
              !check(maybe_add_lora(g.z_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_z.ptr), rows),
                     "gdn_z_lora"))
            return false;
        } else {
          if (!check(launch_linear_prequant(g.in_qkv, xq4, xs4, xsc,
                                            static_cast<const uint16_t*>(d_mixed.ptr),
                                            static_cast<uint16_t*>(d_qkv.ptr), rows, C_gdn, D,
                                            prefill_mxf4),
                     "gdn_qkv") ||
              !check(maybe_add_lora(g.qkv_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_qkv.ptr), rows),
                     "gdn_qkv_lora"))
            return false;
          if (!check(launch_linear_prequant(g.in_z, xq4, xs4, xsc,
                                            static_cast<const uint16_t*>(d_mixed.ptr),
                                            static_cast<uint16_t*>(d_z.ptr), rows, NV * 128, D,
                                            prefill_mxf4),
                     "gdn_z") ||
              !check(maybe_add_lora(g.z_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_z.ptr), rows),
                     "gdn_z_lora"))
            return false;
          if (is_prefill && rows >= 32 && NV <= 8) {
            if (!check(qwen4::launch_prefill_tiny_linear(
                           g.in_a, static_cast<const uint16_t*>(d_mixed.ptr),
                           static_cast<uint16_t*>(d_a.ptr), rows, NV, D, stream),
                       "gdn_a_tiny"))
              return false;
            if (!check(qwen4::launch_prefill_tiny_linear(
                           g.in_b, static_cast<const uint16_t*>(d_mixed.ptr),
                           static_cast<uint16_t*>(d_b.ptr), rows, NV, D, stream),
                       "gdn_b_tiny"))
              return false;
          } else if (g.in_a.format != qwen4::WeightFormat::NVFP4 &&
                     g.in_b.format != qwen4::WeightFormat::NVFP4) {
            const qwen4::MultiGemvOutput ab_outs[2] = {
                {&g.in_a, static_cast<uint16_t*>(d_a.ptr), NV},
                {&g.in_b, static_cast<uint16_t*>(d_b.ptr), NV},
            };
            if (!check(qwen4::launch_gemv_multi(static_cast<const uint16_t*>(d_mixed.ptr), ab_outs,
                                                2, rows, D, stream),
                       "gdn_ab"))
              return false;
          } else {
            if (!check(launch_linear(g.in_a, static_cast<const uint16_t*>(d_mixed.ptr),
                                     static_cast<uint16_t*>(d_a.ptr), rows, NV, D, prefill_mxf4),
                       "gdn_a"))
              return false;
            if (!check(launch_linear(g.in_b, static_cast<const uint16_t*>(d_mixed.ptr),
                                     static_cast<uint16_t*>(d_b.ptr), rows, NV, D, prefill_mxf4),
                       "gdn_b"))
              return false;
          }
        }
        pf_add(pf_gdn_proj);
        pf_start();
        if (!devpos_decode && rows >= 16 && use_mxf4_prefill) {
          if (!check(qwen4::launch_gdn_prefill_tc(
                         static_cast<const uint16_t*>(d_qkv.ptr),
                         static_cast<const uint16_t*>(d_z.ptr),
                         static_cast<const uint16_t*>(d_b.ptr),
                         static_cast<const uint16_t*>(d_a.ptr),
                         static_cast<uint16_t*>(gs.conv_tail.ptr), g.conv_w, g.a_log, g.dt_bias,
                         g.norm_w, eps, static_cast<float*>(gs.state.ptr),
                         static_cast<uint16_t*>(d_z.ptr), d_prefill_ws.ptr, rows, NK, NV,
                         /*gate_sigmoid=*/1, g.flags, stream),
                     "gdn_prefill_tc"))
            return false;
        } else if (!devpos_decode && rows >= 32) {
          if (!check(qwen4::launch_gdn_prefill(
                         static_cast<const uint16_t*>(d_qkv.ptr),
                         static_cast<const uint16_t*>(d_z.ptr),
                         static_cast<const uint16_t*>(d_b.ptr),
                         static_cast<const uint16_t*>(d_a.ptr),
                         static_cast<uint16_t*>(gs.conv_tail.ptr), g.conv_w, g.a_log, g.dt_bias,
                         g.norm_w, eps, static_cast<float*>(gs.state.ptr),
                         static_cast<uint16_t*>(d_z.ptr), d_prefill_ws.ptr, rows, NK, NV,
                         /*gate_sigmoid=*/1, g.flags, stream),
                     "gdn_prefill"))
            return false;
        } else {
          if (!check(qwen4::launch_gdn_step(
                         static_cast<const uint16_t*>(d_qkv.ptr),
                         static_cast<const uint16_t*>(d_z.ptr),
                         static_cast<const uint16_t*>(d_b.ptr),
                         static_cast<const uint16_t*>(d_a.ptr),
                         static_cast<uint16_t*>(gs.conv_tail.ptr), g.conv_w, g.a_log, g.dt_bias,
                         g.norm_w, eps, static_cast<float*>(gs.state.ptr), nullptr,
                         static_cast<uint16_t*>(d_z.ptr), rows, NK, NV, /*gate_sigmoid=*/1, g.flags,
                         stream),
                     "gdn_step"))
            return false;
        }
        pf_add(pf_gdn_kern);
        pf_start();
        if (!check(launch_linear(g.out_proj, static_cast<const uint16_t*>(d_z.ptr),
                                 static_cast<uint16_t*>(d_branch.ptr), rows, D, NV * 128,
                                 prefill_mxf4),
                   "gdn_out") ||
            !check(maybe_add_lora(g.out_lora, static_cast<const uint16_t*>(d_z.ptr),
                                  static_cast<uint16_t*>(d_branch.ptr), rows),
                   "gdn_out_lora"))
          return false;
        pf_add(pf_gdn_proj);
      }

      pf_start();
      if (!check(qwen4::launch_hc_writeback(
                     static_cast<const uint16_t*>(d_h.ptr),
                     static_cast<const uint16_t*>(d_branch.ptr),
                     static_cast<const uint16_t*>(d_hc_inj.ptr), static_cast<uint16_t*>(d_h.ptr),
                     rows, D, S, /*round_mid=*/0, stream),
                 "attn_writeback"))
        return false;
      if (!check(maybe_add_steering(i, rows, D, S), "steering_add")) return false;
      pf_add(pf_wb);

      pf_start();
      if (!run_hc(lw.mlp_hc, rows, err, prefill_mxf4, is_prefill)) return false;
      pf_add(pf_hc);

      pf_start();
      if (!check(launch_linear(lw.router, static_cast<const uint16_t*>(d_mixed.ptr),
                               static_cast<uint16_t*>(d_router_log.ptr), rows, E, D, prefill_mxf4),
                 "moe_router"))
        return false;
      if (!check(qwen4::launch_moe_route(static_cast<const uint16_t*>(d_router_log.ptr),
                                         static_cast<int32_t*>(d_picks.ptr),
                                         static_cast<uint16_t*>(d_weights.ptr), rows, E, top_k,
                                         stream,
                                         static_cast<uint32_t*>(d_router_nonfinite.ptr)),
                 "moe_route"))
        return false;
      pf_add(pf_router);
      pf_start();
      if (can_prequant && ((MI % 64) == 0) && E <= 4096) {
        if (!check(qwen4::launch_quant_bf16_to_nvfp4(
                       static_cast<const uint16_t*>(d_mixed.ptr),
                       static_cast<uint32_t*>(d_x_q4.ptr), static_cast<uint32_t*>(d_x_s4.ptr),
                       static_cast<float*>(d_x_tok_sc.ptr), rows, D, stream),
                   "moe_quant_x"))
          return false;
        if (!check(qwen4::launch_moe_nvfp4_prefill_mxf4_prequant(
                       static_cast<const uint32_t*>(d_x_q4.ptr),
                       static_cast<const uint32_t*>(d_x_s4.ptr),
                       static_cast<const float*>(d_x_tok_sc.ptr),
                       static_cast<const uint16_t*>(d_mixed.ptr),
                       static_cast<const int32_t*>(d_picks.ptr),
                       static_cast<const uint16_t*>(d_weights.ptr), lw.experts, lw.shared_gate,
                       lw.shared_up, lw.shared_down, lw.shared_expert_gate,
                       static_cast<uint16_t*>(d_branch.ptr), d_prefill_ws.ptr, rows, D, MI, SI,
                       top_k, stream),
                   "moe_prefill_mxf4_prequant"))
          return false;
      } else if (prefill_mxf4) {
        if (!check(qwen4::launch_moe_nvfp4_prefill_mxf4(
                       static_cast<const uint16_t*>(d_mixed.ptr),
                       static_cast<const int32_t*>(d_picks.ptr),
                       static_cast<const uint16_t*>(d_weights.ptr), lw.experts, lw.shared_gate,
                       lw.shared_up, lw.shared_down, lw.shared_expert_gate,
                       static_cast<uint16_t*>(d_branch.ptr), d_prefill_ws.ptr, rows, D, MI, SI,
                       top_k, stream),
                   "moe_prefill_mxf4"))
          return false;
      } else {
        if (!check(qwen4::launch_moe_nvfp4_forward(
                       static_cast<const uint16_t*>(d_mixed.ptr),
                       static_cast<const int32_t*>(d_picks.ptr),
                       static_cast<const uint16_t*>(d_weights.ptr), lw.experts, lw.shared_gate,
                       lw.shared_up, lw.shared_down, lw.shared_expert_gate,
                       static_cast<uint16_t*>(d_branch.ptr), d_prefill_ws.ptr, rows, D, MI, SI,
                       top_k, stream),
                   "moe_forward"))
          return false;
      }
      pf_add(pf_moe);
      pf_start();
      if (!check(qwen4::launch_hc_writeback(
                     static_cast<const uint16_t*>(d_h.ptr),
                     static_cast<const uint16_t*>(d_branch.ptr),
                     static_cast<const uint16_t*>(d_hc_inj.ptr), static_cast<uint16_t*>(d_h.ptr),
                     rows, D, S, /*round_mid=*/0, stream),
                 "mlp_writeback"))
        return false;
      pf_add(pf_wb);

      if (capture_taps && tap_mode == TapMode::MeanAfter && tap_layer_slot[i] >= 0) {
        if (!check(qwen4::launch_tap_mean_streams_slot(
                       static_cast<const uint16_t*>(d_h.ptr), static_cast<uint16_t*>(d_taps.ptr),
                       rows, D, S, num_taps, tap_layer_slot[i], stream),
                   "tap_mean"))
          return false;
      }
    }
    if (prof_pf) {
      const double pf_tot = pf_ple + pf_hc + pf_qsa_proj + pf_qsa_kern + pf_gdn_proj +
                            pf_gdn_kern + pf_router + pf_moe + pf_wb;
      std::fprintf(stderr,
                   "PREFILL_PROFILE_MS (rows=%d pos=%d): total=%.1f (%.1f tok/s) | "
                   "ple=%.1f hc=%.1f qsa_proj=%.1f qsa_kern=%.1f gdn_proj=%.1f gdn_kern=%.1f "
                   "router=%.1f moe=%.1f wb=%.1f\n",
                   rows, pos, pf_tot, pf_tot > 0 ? (rows * 1000.0 / pf_tot) : 0.0, pf_ple, pf_hc,
                   pf_qsa_proj, pf_qsa_kern, pf_gdn_proj, pf_gdn_kern, pf_router, pf_moe, pf_wb);
      cudaEventDestroy(pf_ev0);
      cudaEventDestroy(pf_ev1);
    }

    if (devpos_decode) {
      if (!check(qwen4::launch_advance_pos(static_cast<int32_t*>(d_pos.ptr), 1, stream),
                 "advance_pos"))
        return false;
    }

    if (!compute_next) return true;

    if (rows > 1) {
      const uint16_t* last_h =
          static_cast<const uint16_t*>(d_h.ptr) + static_cast<size_t>(rows - 1) * S * D;
      cudaMemcpyAsync(d_h.ptr, last_h, static_cast<size_t>(S) * D * 2, cudaMemcpyDeviceToDevice,
                      stream);
    }
    if (!run_hc(readout_hc, 1, err)) return false;
    if (!enqueue_lm_head_readout(1, need_topm, err)) return false;
    return true;
  }

  // Enqueues DFlash2 5-layer draft + 64K shortlist topk + bigram selector walk -> d_tokens[0..B-1].
  bool enqueue_dflash2_draft(int B, std::string& err) {
    const int slots = B - 1;
    const int D = static_cast<int>(cfg.hidden_size);
    const int V = static_cast<int>(cfg.vocab_size);
    const int df_qh = df_cfg.num_attention_heads;
    const int df_kvh = df_cfg.num_key_value_heads;
    const int df_hd = df_cfg.head_dim;
    const int df_qdim = df_qh * df_hd;
    const int df_kvdim = df_kvh * df_hd;
    const int df_groups = df_cfg.hidden_size / df_cfg.conv_group_size;
    const int df_inter = df_cfg.intermediate_size;
    const int df_ring = df_cfg.sliding_window;
    const float df_eps = df_cfg.rms_norm_eps;
    const float df_theta = df_cfg.rope_theta;

    auto check = [&](int rc, const char* what) -> bool {
      if (rc == 0) return true;
      err = std::string(what) + " failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    };

    if (!check(dflash2::launch_prepare_draft_ids(static_cast<const int32_t*>(d_anchor.ptr),
                                                 static_cast<int32_t*>(d_df_in_ids.ptr), B,
                                                 df_cfg.mask_token_id, stream),
               "df_prep_ids"))
      return false;
    if (!check(qwen4::launch_embed_lookup(static_cast<const int32_t*>(d_df_in_ids.ptr), embed_w,
                                          static_cast<uint16_t*>(d_df_h.ptr), B, D, /*streams=*/1,
                                          V, stream),
               "df_embed"))
      return false;

    for (int dl = 0; dl < df_cfg.num_hidden_layers; ++dl) {
      const auto& lw = df_layers[dl];
      const auto& st = df_states[dl];
      // Attention stage
      if (!check(dflash2::launch_rmsnorm(static_cast<const uint16_t*>(d_df_h.ptr), lw.input_norm,
                                         static_cast<uint16_t*>(d_df_norm.ptr), B, D, df_eps,
                                         stream),
                 "df_in_norm"))
        return false;
      if (!check(qwen4::launch_gemv(lw.attn_conv_proj, static_cast<const uint16_t*>(d_df_norm.ptr),
                                    static_cast<uint16_t*>(d_df_dyn.ptr), nullptr, B,
                                    4 * df_groups, D, stream),
                 "df_attn_conv_proj"))
        return false;
      if (!check(dflash2::launch_grouped_conv(static_cast<const uint16_t*>(d_df_norm.ptr),
                                              static_cast<const uint16_t*>(d_df_dyn.ptr),
                                              lw.attn_conv_base, nullptr,
                                              static_cast<uint16_t*>(d_df_conv_in.ptr), B, D, B,
                                              df_groups, /*side=*/0, stream),
                 "df_attn_conv0"))
        return false;
      if (!check(qwen4::launch_gemv(lw.q_proj, static_cast<const uint16_t*>(d_df_conv_in.ptr),
                                    static_cast<uint16_t*>(d_df_q_raw.ptr), nullptr, B, df_qdim, D,
                                    stream),
                 "df_q"))
        return false;
      if (!check(qwen4::launch_gemv(lw.k_proj, static_cast<const uint16_t*>(d_df_conv_in.ptr),
                                    static_cast<uint16_t*>(d_df_k_raw.ptr), nullptr, B, df_kvdim, D,
                                    stream),
                 "df_k"))
        return false;
      if (!check(qwen4::launch_gemv(lw.v_proj, static_cast<const uint16_t*>(d_df_conv_in.ptr),
                                    static_cast<uint16_t*>(d_df_v_raw.ptr), nullptr, B, df_kvdim, D,
                                    stream),
                 "df_v"))
        return false;
      if (!check(dflash2::launch_block_qkv_prep(
                     static_cast<const uint16_t*>(d_df_q_raw.ptr),
                     static_cast<const uint16_t*>(d_df_k_raw.ptr),
                     static_cast<const uint16_t*>(d_df_v_raw.ptr), lw.q_norm, lw.k_norm,
                     static_cast<uint16_t*>(d_df_q.ptr), static_cast<uint16_t*>(d_df_k_blk.ptr),
                     static_cast<uint16_t*>(d_df_v_blk.ptr), static_cast<const int32_t*>(d_pos.ptr),
                     B, df_qh, df_kvh, df_hd, df_eps, df_theta, stream),
                 "df_block_qkv"))
        return false;
      if (!check(dflash2::launch_sliding_gqa(
                     static_cast<const uint16_t*>(d_df_q.ptr),
                     static_cast<const uint16_t*>(d_df_k_blk.ptr),
                     static_cast<const uint16_t*>(d_df_v_blk.ptr),
                     static_cast<const uint16_t*>(st.k_ring.ptr),
                     static_cast<const uint16_t*>(st.v_ring.ptr),
                     static_cast<uint16_t*>(d_df_attn_out.ptr),
                     static_cast<float*>(d_df_attn_part.ptr),
                     static_cast<const int32_t*>(d_pos.ptr), B, df_qh, df_kvh, df_hd,
                     df_cfg.sliding_window, df_ring, df_cfg.is_causal ? 1 : 0, stream),
                 "df_sliding_gqa"))
        return false;
      if (!check(qwen4::launch_gemv(lw.o_proj, static_cast<const uint16_t*>(d_df_attn_out.ptr),
                                    static_cast<uint16_t*>(d_df_o_out.ptr), nullptr, B, D, df_qdim,
                                    stream),
                 "df_o"))
        return false;
      if (!check(dflash2::launch_grouped_conv(static_cast<const uint16_t*>(d_df_o_out.ptr),
                                              static_cast<const uint16_t*>(d_df_dyn.ptr),
                                              lw.attn_conv_base,
                                              static_cast<const uint16_t*>(d_df_h.ptr),
                                              static_cast<uint16_t*>(d_df_h.ptr), B, D, B,
                                              df_groups, /*side=*/1, stream),
                 "df_attn_conv1"))
        return false;

      // MLP stage
      if (!check(dflash2::launch_rmsnorm(static_cast<const uint16_t*>(d_df_h.ptr), lw.post_norm,
                                         static_cast<uint16_t*>(d_df_norm.ptr), B, D, df_eps,
                                         stream),
                 "df_post_norm"))
        return false;
      if (!check(qwen4::launch_gemv(lw.mlp_conv_proj, static_cast<const uint16_t*>(d_df_norm.ptr),
                                    static_cast<uint16_t*>(d_df_dyn.ptr), nullptr, B,
                                    4 * df_groups, D, stream),
                 "df_mlp_conv_proj"))
        return false;
      if (!check(dflash2::launch_grouped_conv(static_cast<const uint16_t*>(d_df_norm.ptr),
                                              static_cast<const uint16_t*>(d_df_dyn.ptr),
                                              lw.mlp_conv_base, nullptr,
                                              static_cast<uint16_t*>(d_df_conv_in.ptr), B, D, B,
                                              df_groups, /*side=*/0, stream),
                 "df_mlp_conv0"))
        return false;
      if (!check(qwen4::launch_gemv(lw.gate_proj, static_cast<const uint16_t*>(d_df_conv_in.ptr),
                                    static_cast<uint16_t*>(d_df_gate.ptr), nullptr, B, df_inter, D,
                                    stream),
                 "df_gate"))
        return false;
      if (!check(qwen4::launch_gemv(lw.up_proj, static_cast<const uint16_t*>(d_df_conv_in.ptr),
                                    static_cast<uint16_t*>(d_df_up.ptr), nullptr, B, df_inter, D,
                                    stream),
                 "df_up"))
        return false;
      if (!check(dflash2::launch_silu_mul(static_cast<const uint16_t*>(d_df_gate.ptr),
                                          static_cast<const uint16_t*>(d_df_up.ptr),
                                          static_cast<uint16_t*>(d_df_act.ptr), B * df_inter,
                                          stream),
                 "df_silu_mul"))
        return false;
      if (!check(qwen4::launch_gemv(lw.down_proj, static_cast<const uint16_t*>(d_df_act.ptr),
                                    static_cast<uint16_t*>(d_df_o_out.ptr), nullptr, B, D, df_inter,
                                    stream),
                 "df_down"))
        return false;
      if (!check(dflash2::launch_grouped_conv(static_cast<const uint16_t*>(d_df_o_out.ptr),
                                              static_cast<const uint16_t*>(d_df_dyn.ptr),
                                              lw.mlp_conv_base,
                                              static_cast<const uint16_t*>(d_df_h.ptr),
                                              static_cast<uint16_t*>(d_df_h.ptr), B, D, B,
                                              df_groups, /*side=*/1, stream),
                 "df_mlp_conv1"))
        return false;
    }

    // Mask rows [1 .. B-1] -> final norm -> draft head (64K shortlist or full) -> topk16 -> walk
    const uint16_t* mask_rows = static_cast<const uint16_t*>(d_df_h.ptr) + static_cast<size_t>(D);
    if (!check(dflash2::launch_rmsnorm(mask_rows, df_norm, static_cast<uint16_t*>(d_df_final.ptr),
                                       slots, D, df_eps, stream),
               "df_final_norm"))
      return false;
    if (!check(qwen4::launch_gemv(df_lm_head, static_cast<const uint16_t*>(d_df_final.ptr),
                                  static_cast<uint16_t*>(d_df_logits.ptr), nullptr, slots,
                                  df_head_vocab, D, stream),
               "df_lm_head"))
      return false;
    if (!check(dflash2::launch_topk16_bf16(static_cast<const uint16_t*>(d_df_logits.ptr),
                                           d_df_shortlist_ids, static_cast<float*>(d_df_uvals.ptr),
                                           static_cast<uint32_t*>(d_df_uids.ptr), slots,
                                           df_head_vocab, df_cfg.selector_top_k, stream),
               "df_topk16"))
      return false;
    if (df_pred_cb != nullptr && df_succ_cb != nullptr && df_cfg.selector_rank > 0) {
      if (!check(qwen4::launch_gemv(df_sel_proj, static_cast<const uint16_t*>(d_df_final.ptr),
                                    static_cast<uint16_t*>(d_df_hsel.ptr), nullptr, slots,
                                    df_cfg.selector_rank, D, stream),
                 "df_sel_proj"))
        return false;
    }
    if (!check(dflash2::launch_selector_walk(
                   static_cast<const float*>(d_df_uvals.ptr),
                   static_cast<const uint32_t*>(d_df_uids.ptr),
                   static_cast<const uint16_t*>(d_df_hsel.ptr), df_pred_cb, df_succ_cb,
                   static_cast<const int32_t*>(d_anchor.ptr), static_cast<int32_t*>(d_tokens.ptr),
                   slots, df_cfg.selector_rank, df_cfg.selector_top_k, V,
                   df_cfg.final_logit_softcapping, stream),
               "df_selector_walk"))
      return false;
    return true;
  }

  // Enqueues Target 40-layer read-only verify + acceptance + zero-snapshot commit for `d_tokens[0..B-1]`.
  // Shared by:
  //   - DFlash2 greedy CUDA Graph (`sample_cfg == nullptr`)
  //   - DFlash2 exact 0-TV sampled speculative rounds (`sample_cfg != nullptr`, Dirac q=1.0)
  //   - Dual-SAM eager verify rounds (both greedy and exact 0-TV sampled with Dirac q=1.0)
  //
  // Proof of 0-TV exactness for Dirac point-mass q(d) = 1.0 (draft_probs == nullptr):
  //   In Leviathan/Chen rejection sampling with q(d)=1, draft d is accepted w.p. min(1, p(d)/1) = p(d),
  //   and on reject (prob 1 - p(d)) a token is drawn from residual r(x) = max(0, p(x) - 1_{x=d}) / (1 - p(d)),
  //   so r(d) = 0 and r(x != d) = p(x) / (1 - p(d)). The marginal probability of every token x is
  //   P(x=d) = p(d) + (1-p(d))*0 = p(d), and P(x!=d) = (1-p(d)) * p(x)/(1-p(d)) = p(x). TV distance == 0!
  bool enqueue_target_verify_and_commit(int B, const qwen4::SamplingConfig* sample_cfg,
                                        std::string& err, cudaEvent_t* ev = nullptr,
                                        bool detail_prof = false, bool update_dflash2 = true) {
    const int D = static_cast<int>(cfg.hidden_size);
    const int S = static_cast<int>(cfg.hc_count);
    const int V = static_cast<int>(cfg.vocab_size);
    const int L = static_cast<int>(cfg.num_hidden_layers);
    const int NK = static_cast<int>(cfg.linear_num_key_heads);
    const int NV = static_cast<int>(cfg.linear_num_value_heads);
    const int C_gdn = 2 * NK * 128 + NV * 128;
    const int E = static_cast<int>(cfg.num_experts);
    const int MI = static_cast<int>(cfg.moe_intermediate_size);
    const int SI = static_cast<int>(cfg.shared_expert_intermediate_size);
    const float eps = static_cast<float>(cfg.rms_norm_eps);
    const int32_t eos = static_cast<int32_t>(cfg.eos_token_id >= 0 ? cfg.eos_token_id : 248044);
    const bool capture_taps = dflash2_ready && update_dflash2;

    auto check = [&](int rc, const char* what) -> bool {
      if (rc == 0) return true;
      err = std::string(what) + " failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    };

    // --- 2. Target 40-Layer Read-Only Verify (rows = B, bit-exact to W=1!) ---
    if (ev) cudaEventRecord(ev[1], stream);
    if (ple_layer >= 0) {
      if (!check(qwen4::launch_ple_verify_prep(static_cast<const int32_t*>(d_tokens.ptr),
                                               static_cast<const int32_t*>(d_ple_hist2.ptr),
                                               static_cast<int32_t*>(d_ngram_toks.ptr), B, eos,
                                               stream),
                 "ple_verify_prep"))
        return false;
    }
    if (!check(qwen4::launch_embed_lookup(static_cast<const int32_t*>(d_tokens.ptr), embed_w,
                                          static_cast<uint16_t*>(d_h.ptr), B, D, S, V, stream),
               "verify_embed"))
      return false;

    double t_ple = 0, t_hc = 0, t_qsa_proj = 0, t_qsa_kern = 0, t_gdn_proj = 0, t_gdn_kern = 0,
           t_router = 0, t_moe_fwd = 0, t_wb = 0;
    auto mark = [&](double& acc_ms, auto&& fn) -> bool {
      if (!detail_prof) return fn();
      cudaEvent_t a, b;
      cudaEventCreate(&a);
      cudaEventCreate(&b);
      cudaEventRecord(a, stream);
      bool ok = fn();
      cudaEventRecord(b, stream);
      cudaEventSynchronize(b);
      float dt = 0.0f;
      cudaEventElapsedTime(&dt, a, b);
      acc_ms += dt;
      cudaEventDestroy(a);
      cudaEventDestroy(b);
      return ok;
    };

    for (int i = 0; i < L; ++i) {
      const LayerWeights& lw = layers[i];
      if (lw.ple.present) {
        if (!mark(t_ple, [&]() {
          int taps = static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
          int dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
          if (!check(qwen4::launch_ple_gather(static_cast<const int32_t*>(d_ngram_toks.ptr),
                                              lw.ple.table, static_cast<uint16_t*>(d_ple_emb.ptr), B,
                                              stream),
                     "ple_v_gather"))
            return false;
          if (!check(qwen4::launch_gemv(lw.ple.key_proj, static_cast<const uint16_t*>(d_ple_emb.ptr),
                                        static_cast<uint16_t*>(d_ple_keys.ptr), nullptr, B, S * D,
                                        2048, stream),
                     "ple_v_key"))
            return false;
          if (!check(qwen4::launch_gemv(lw.ple.value_proj,
                                        static_cast<const uint16_t*>(d_ple_emb.ptr),
                                        static_cast<uint16_t*>(d_ple_vals.ptr), nullptr, B, D, 2048,
                                        stream),
                     "ple_v_val"))
            return false;
          if (!check(qwen4::launch_ple_mix_readonly(
                         static_cast<const uint16_t*>(d_ple_keys.ptr),
                         static_cast<const uint16_t*>(d_ple_vals.ptr),
                         static_cast<const uint16_t*>(d_h.ptr), lw.ple.norm_key, lw.ple.norm_query,
                         lw.ple.norm_conv, lw.ple.conv_w,
                         static_cast<const uint16_t*>(ple_state.conv_tail.ptr),
                         static_cast<uint16_t*>(d_ple_norm_gated.ptr),
                         static_cast<uint16_t*>(d_h.ptr), d_ple_ws.ptr, eps, B, S, D, taps, dil,
                         stream),
                     "ple_v_mix_ro"))
            return false;
          return true;
        })) return false;
      }

      if (!mark(t_hc, [&]() { return run_hc(lw.attn_hc, B, err); })) return false;

      if (capture_taps && tap_mode != TapMode::MeanAfter && tap_layer_slot[i] >= 0) {
        if (!check(qwen4::launch_tap_copy_slot(static_cast<const uint16_t*>(d_mixed.ptr),
                                               static_cast<uint16_t*>(d_taps.ptr), B, D, num_taps,
                                               tap_layer_slot[i], stream),
                   "v_tap_copy"))
          return false;
      }

      if (lw.is_qsa) {
        const auto& q = lw.qsa;
        auto& qs = qsa_states[i];
        if (!mark(t_qsa_proj, [&]() {
          const qwen4::MultiGemvOutput qsa_outs[4] = {
              {&q.q_proj, static_cast<uint16_t*>(d_qkv.ptr), 2 * qsa_cfg.heads * qsa_cfg.head_dim},
              {&q.k_proj, static_cast<uint16_t*>(d_k_new.ptr), qsa_cfg.kv_heads * qsa_cfg.head_dim},
              {&q.v_proj, static_cast<uint16_t*>(d_v_new.ptr), qsa_cfg.kv_heads * qsa_cfg.head_dim},
              {&q.index_qk, static_cast<uint16_t*>(d_idx_qk.ptr),
               (qsa_cfg.index_heads + 1) * qsa_cfg.index_head_dim},
          };
          if (!check(qwen4::launch_gemv_multi(static_cast<const uint16_t*>(d_mixed.ptr), qsa_outs,
                                              4, B, D, stream),
                     "v_qsa_qkv_idx"))
            return false;
          if (!check(maybe_add_lora(q.q_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_qkv.ptr), B),
                     "v_qsa_q_lora") ||
              !check(maybe_add_lora(q.k_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_k_new.ptr), B),
                     "v_qsa_k_lora") ||
              !check(maybe_add_lora(q.v_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_v_new.ptr), B),
                     "v_qsa_v_lora"))
            return false;
          return true;
        })) return false;
        if (!mark(t_qsa_kern, [&]() {
          if (use_fp8_kv) {
            return check(qwen4::launch_qsa_verify_devpos_fp8(
                             static_cast<const uint16_t*>(d_qkv.ptr),
                             static_cast<const uint16_t*>(d_k_new.ptr),
                             static_cast<const uint16_t*>(d_v_new.ptr),
                             static_cast<const uint16_t*>(d_idx_qk.ptr), q.q_norm, q.k_norm,
                             q.idx_q_norm, q.idx_k_norm, static_cast<uint8_t*>(qs.k_cache_fp8.ptr),
                             static_cast<uint8_t*>(qs.v_cache_fp8.ptr),
                             static_cast<float*>(qs.k_scale.ptr),
                             static_cast<float*>(qs.v_scale.ptr),
                             static_cast<uint16_t*>(qs.idx_k_cache.ptr),
                             static_cast<uint16_t*>(d_z.ptr), d_qsa_ws.ptr,
                             static_cast<const int32_t*>(d_pos.ptr), B, opts.max_ctx, qsa_cfg,
                             stream, static_cast<const int32_t*>(d_rope_delta.ptr)),
                         "qsa_verify_devpos_fp8");
          }
          return check(qwen4::launch_qsa_verify_devpos(
                           static_cast<const uint16_t*>(d_qkv.ptr),
                           static_cast<const uint16_t*>(d_k_new.ptr),
                           static_cast<const uint16_t*>(d_v_new.ptr),
                           static_cast<const uint16_t*>(d_idx_qk.ptr), q.q_norm, q.k_norm,
                           q.idx_q_norm, q.idx_k_norm, static_cast<uint16_t*>(qs.k_cache.ptr),
                           static_cast<uint16_t*>(qs.v_cache.ptr),
                           static_cast<uint16_t*>(qs.idx_k_cache.ptr),
                           static_cast<uint16_t*>(d_z.ptr), d_qsa_ws.ptr,
                           static_cast<const int32_t*>(d_pos.ptr), B, opts.max_ctx, qsa_cfg, stream,
                           static_cast<const int32_t*>(d_rope_delta.ptr)),
                       "qsa_verify_devpos");
        })) return false;
        if (!mark(t_qsa_proj, [&]() {
          return check(qwen4::launch_gemv(q.o_proj, static_cast<const uint16_t*>(d_z.ptr),
                                        static_cast<uint16_t*>(d_branch.ptr), nullptr, B, D,
                                        qsa_cfg.heads * qsa_cfg.head_dim, stream),
                     "v_qsa_o") &&
                 check(maybe_add_lora(q.o_lora, static_cast<const uint16_t*>(d_z.ptr),
                                      static_cast<uint16_t*>(d_branch.ptr), B),
                       "v_qsa_o_lora");
        })) return false;
      } else {
        const auto& g = lw.gdn;
        auto& gs = gdn_states[i];
        if (!mark(t_gdn_proj, [&]() {
          const qwen4::MultiGemvOutput gdn_outs[4] = {
              {&g.in_qkv, static_cast<uint16_t*>(gs.v_qkv.ptr), C_gdn},
              {&g.in_z, static_cast<uint16_t*>(d_z.ptr), NV * 128},
              {&g.in_a, static_cast<uint16_t*>(gs.v_a.ptr), NV},
              {&g.in_b, static_cast<uint16_t*>(gs.v_b.ptr), NV},
          };
          if (!check(qwen4::launch_gemv_multi(static_cast<const uint16_t*>(d_mixed.ptr), gdn_outs,
                                              4, B, D, stream),
                     "v_gdn_in_all"))
            return false;
          if (!check(maybe_add_lora(g.qkv_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(gs.v_qkv.ptr), B),
                     "v_gdn_qkv_lora") ||
              !check(maybe_add_lora(g.z_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                    static_cast<uint16_t*>(d_z.ptr), B),
                     "v_gdn_z_lora"))
            return false;
          return true;
        })) return false;
        if (!mark(t_gdn_kern, [&]() {
          return check(qwen4::launch_gdn_verify(
                         static_cast<const uint16_t*>(gs.v_qkv.ptr),
                         static_cast<const uint16_t*>(d_z.ptr),
                         static_cast<const uint16_t*>(gs.v_b.ptr),
                         static_cast<const uint16_t*>(gs.v_a.ptr),
                         static_cast<const uint16_t*>(gs.conv_tail.ptr), g.conv_w, g.a_log, g.dt_bias,
                         g.norm_w, eps, static_cast<const float*>(gs.state.ptr),
                         static_cast<uint16_t*>(d_z.ptr), B, NK, NV, /*gate_sigmoid=*/1, g.flags,
                         stream),
                     "gdn_verify");
        })) return false;
        if (!mark(t_gdn_proj, [&]() {
          return check(qwen4::launch_gemv(g.out_proj, static_cast<const uint16_t*>(d_z.ptr),
                                        static_cast<uint16_t*>(d_branch.ptr), nullptr, B, D, NV * 128,
                                        stream),
                     "v_gdn_out") &&
                 check(maybe_add_lora(g.out_lora, static_cast<const uint16_t*>(d_z.ptr),
                                      static_cast<uint16_t*>(d_branch.ptr), B),
                       "v_gdn_out_lora");
        })) return false;
      }

      if (!mark(t_wb, [&]() {
        return check(qwen4::launch_hc_writeback(
                       static_cast<const uint16_t*>(d_h.ptr),
                       static_cast<const uint16_t*>(d_branch.ptr),
                       static_cast<const uint16_t*>(d_hc_inj.ptr), static_cast<uint16_t*>(d_h.ptr), B,
                       D, S, /*round_mid=*/0, stream),
                   "v_attn_wb") &&
               check(maybe_add_steering(i, B, D, S), "v_steering_add");
      })) return false;

      if (!mark(t_hc, [&]() { return run_hc(lw.mlp_hc, B, err); })) return false;

      if (!mark(t_router, [&]() {
        if (!check(qwen4::launch_gemv(lw.router, static_cast<const uint16_t*>(d_mixed.ptr),
                                      static_cast<uint16_t*>(d_router_log.ptr), nullptr, B, E, D,
                                      stream),
                   "v_moe_router"))
          return false;
        return check(qwen4::launch_moe_route(static_cast<const uint16_t*>(d_router_log.ptr),
                                           static_cast<int32_t*>(d_picks.ptr),
                                           static_cast<uint16_t*>(d_weights.ptr), B, E, top_k,
                                           stream,
                                           static_cast<uint32_t*>(d_router_nonfinite.ptr)),
                   "v_moe_route");
      })) return false;
      if (!mark(t_moe_fwd, [&]() {
        return check(qwen4::launch_moe_nvfp4_forward(
                       static_cast<const uint16_t*>(d_mixed.ptr),
                       static_cast<const int32_t*>(d_picks.ptr),
                       static_cast<const uint16_t*>(d_weights.ptr), lw.experts, lw.shared_gate,
                       lw.shared_up, lw.shared_down, lw.shared_expert_gate,
                       static_cast<uint16_t*>(d_branch.ptr), d_prefill_ws.ptr, B, D, MI, SI, top_k,
                       stream),
                   "v_moe_forward");
      })) return false;
      if (!mark(t_wb, [&]() {
        return check(qwen4::launch_hc_writeback(
                       static_cast<const uint16_t*>(d_h.ptr),
                       static_cast<const uint16_t*>(d_branch.ptr),
                       static_cast<const uint16_t*>(d_hc_inj.ptr), static_cast<uint16_t*>(d_h.ptr), B,
                       D, S, /*round_mid=*/0, stream),
                   "v_mlp_wb");
      })) return false;

      if (capture_taps && tap_mode == TapMode::MeanAfter && tap_layer_slot[i] >= 0) {
        if (!check(qwen4::launch_tap_mean_streams_slot(
                       static_cast<const uint16_t*>(d_h.ptr), static_cast<uint16_t*>(d_taps.ptr), B,
                       D, S, num_taps, tap_layer_slot[i], stream),
                   "v_tap_mean"))
          return false;
      }
    }
    if (detail_prof) {
      std::fprintf(stderr,
                   "VERIFY_LAYERS_BREAKDOWN_MS: ple=%.2f hc=%.2f gdn_proj=%.2f gdn_kern=%.2f "
                   "qsa_proj=%.2f qsa_kern=%.2f router=%.2f moe_fwd=%.2f wb=%.2f\n",
                   t_ple, t_hc, t_gdn_proj, t_gdn_kern, t_qsa_proj, t_qsa_kern, t_router,
                   t_moe_fwd, t_wb);
    }

    // Target readout for ALL B rows (2-pass sign-sketch or full GEMV + argmax/top-M)
    if (ev) cudaEventRecord(ev[2], stream);
    if (!run_hc(readout_hc, B, err)) return false;
    if (!enqueue_lm_head_readout(B, /*need_topm=*/(sample_cfg != nullptr), err)) return false;

    // --- 3. Acceptance (Exact Greedy OR Exact 0-TV Leviathan/Chen Rejection Sampling) ---
    if (ev) cudaEventRecord(ev[3], stream);
    auto* d_acc_cnt = static_cast<int32_t*>(d_spec_out.ptr);
    auto* d_acc_toks = d_acc_cnt + 1;
    if (sample_cfg != nullptr) {
      if (!check(qwen4::launch_spec_verify_sampled(
                     static_cast<const int32_t*>(d_lm_top_ids.ptr),
                     static_cast<const float*>(d_lm_top_logits.ptr), kSampleTopM,
                     static_cast<const int32_t*>(d_tokens.ptr), /*draft_probs=*/nullptr, B,
                     *sample_cfg, d_acc_cnt, stream, static_cast<int32_t*>(d_next_anchor.ptr),
                     static_cast<const uint8_t*>(d_gen_seen.ptr), V),
                 "spec_verify_sampled"))
        return false;
      if (!check(launch_mark_seen_tokens_dev(static_cast<uint8_t*>(d_gen_seen.ptr), d_acc_toks,
                                             d_acc_cnt, B, V, stream),
                 "mark_seen_tokens_dev"))
        return false;
    } else {
      if (!check(qwen4::launch_spec_accept_greedy(
                     static_cast<const int32_t*>(d_tokens.ptr),
                     static_cast<const int32_t*>(d_argmax_id.ptr), d_acc_cnt, d_acc_toks,
                     static_cast<int32_t*>(d_next_anchor.ptr), B, stream),
                 "spec_accept"))
        return false;
    }

    // --- 4. Zero-Snapshot Commit + Optional DFlash2 Context KV Append + Advance Position ---
    for (int i = 0; i < L; ++i) {
      if (!layers[i].is_qsa) {
        const auto& g = layers[i].gdn;
        auto& gs = gdn_states[i];
        if (!check(qwen4::launch_gdn_commit(
                       static_cast<const uint16_t*>(gs.v_qkv.ptr),
                       static_cast<const uint16_t*>(gs.v_b.ptr),
                       static_cast<const uint16_t*>(gs.v_a.ptr),
                       static_cast<uint16_t*>(gs.conv_tail.ptr), g.conv_w, g.a_log, g.dt_bias,
                       static_cast<float*>(gs.state.ptr), d_acc_cnt, B, NK, NV, g.flags, stream),
                   "gdn_commit"))
          return false;
      }
    }
    if (ple_layer >= 0) {
      int taps = static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
      int dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
      if (!check(qwen4::launch_ple_commit(static_cast<const int32_t*>(d_tokens.ptr),
                                          static_cast<const uint16_t*>(d_ple_norm_gated.ptr),
                                          d_acc_cnt, static_cast<int32_t*>(d_ple_hist2.ptr),
                                          static_cast<uint16_t*>(ple_state.conv_tail.ptr), B, S, D,
                                          taps, dil, stream),
                 "ple_commit"))
        return false;
    }

    // Append accepted target taps into DFlash2 context KV rings at positions [*d_pos .. *d_pos + acc - 1]
    if (ev) cudaEventRecord(ev[4], stream);
    if (capture_taps) {
      if (!enqueue_dflash2_ctx_append(static_cast<const int32_t*>(d_pos.ptr), 0, d_acc_cnt, B, err))
        return false;
    }

    // Advance *d_pos += accepted and copy next anchor for next round!
    if (!check(qwen4::launch_advance_pos_dev(static_cast<int32_t*>(d_pos.ptr), d_acc_cnt, stream),
               "advance_pos_dev"))
      return false;
    if (!check(qwen4::launch_copy_token(static_cast<const int32_t*>(d_next_anchor.ptr),
                                        static_cast<int32_t*>(d_anchor.ptr), stream),
               "copy_next_anchor"))
      return false;
    if (ev) cudaEventRecord(ev[5], stream);
    return true;
  }

  // Enqueues ONE complete DFlash2 greedy speculative round (100% device-driven, CUDA Graph capturable!).
  bool enqueue_spec_round(int B, std::string& err, cudaEvent_t* ev = nullptr,
                          bool detail_prof = false) {
    if (!enqueue_dflash2_draft(B, err)) return false;
    return enqueue_target_verify_and_commit(B, /*sample_cfg=*/nullptr, err, ev, detail_prof);
  }

  bool capture_decode_graph(std::string& err) {
    cudaStreamSynchronize(stream);
    *h_tok_in = 0;
    cudaMemcpyAsync(d_tokens.ptr, h_tok_in, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (!enqueue_forward(1, /*devpos_decode=*/true, /*compute_next=*/true, /*capture_taps=*/false,
                         err))
      return false;
    cudaStreamSynchronize(stream);
    hard_reset();

    cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    if (ce != cudaSuccess) {
      err = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(ce);
      return false;
    }
    bool ok = enqueue_forward(1, /*devpos_decode=*/true, /*compute_next=*/true,
                              /*capture_taps=*/false, err);
    ce = cudaStreamEndCapture(stream, &decode_graph);
    if (!ok || ce != cudaSuccess || !decode_graph) {
      if (err.empty()) err = std::string("cudaStreamEndCapture failed: ") + cudaGetErrorString(ce);
      return false;
    }
    ce = cudaGraphInstantiate(&decode_graph_exec, decode_graph, 0);
    if (ce != cudaSuccess) {
      err = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(ce);
      cudaGraphDestroy(decode_graph);
      decode_graph = nullptr;
      return false;
    }
    return true;
  }

  bool capture_spec_graph(int B, cudaGraph_t& out_graph, cudaGraphExec_t& out_exec,
                          std::string& err) {
    cudaStreamSynchronize(stream);
    // Warm up eagerly once with pos=1 so all modules/lazy loads are resolved
    *h_tok_in = 0;
    int32_t p1 = 1;
    cudaMemcpyAsync(d_pos.ptr, &p1, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_anchor.ptr, h_tok_in, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    if (!enqueue_spec_round(B, err)) return false;
    cudaStreamSynchronize(stream);
    hard_reset();

    cudaError_t ce = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    if (ce != cudaSuccess) {
      err = std::string("cudaStreamBeginCapture(spec) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    bool ok = enqueue_spec_round(B, err);
    ce = cudaStreamEndCapture(stream, &out_graph);
    if (!ok || ce != cudaSuccess || !out_graph) {
      if (err.empty())
        err = std::string("cudaStreamEndCapture(spec) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    ce = cudaGraphInstantiate(&out_exec, out_graph, 0);
    if (ce != cudaSuccess) {
      err = std::string("cudaGraphInstantiate(spec) failed: ") + cudaGetErrorString(ce);
      cudaGraphDestroy(out_graph);
      out_graph = nullptr;
      return false;
    }
    return true;
  }

  bool prefill_chunk(const uint32_t* tokens, int rows, bool compute_next, uint32_t& next_token,
                     std::string& err, const int32_t* vis_slot_chunk = nullptr,
                     const int32_t* mrope_chunk = nullptr, bool need_topm = false,
                     bool allow_dflash2 = true) {
    if (!check_not_poisoned(err)) return false;
    if (rows <= 0 || rows > opts.max_batch_rows || pos + rows > opts.max_ctx) {
      err = "invalid chunk rows or max_ctx exceeded";
      return false;
    }
    // Synchronize host ple_state.hist from device d_ple_hist2 whenever a prior device-side
    // decode/spec/SAM step may have updated d_ple_hist2 (zero extra sync between prefill chunks!).
    if (ple_hist_dirty && pos > 0 && ple_layer >= 0) {
      cudaError_t hce = cudaMemcpyAsync(ple_state.hist, d_ple_hist2.ptr, 2 * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, stream);
      if (hce != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
        poisoned = true;
        err = "failed to sync d_ple_hist2 to host before prefill_chunk";
        return false;
      }
      ple_hist_dirty = false;
    }
    const int32_t eos = static_cast<int32_t>(cfg.eos_token_id >= 0 ? cfg.eos_token_id : 248044);
    std::vector<int32_t> h_toks(rows);
    std::vector<int32_t> h_ngrams(static_cast<size_t>(rows) * 3);
    for (int r = 0; r < rows; ++r) {
      int32_t tok = static_cast<int32_t>(tokens[r]);
      h_toks[r] = tok;
      h_ngrams[r * 3 + 0] = tok;
      bool cut = false;
      for (int j = 1; j < 3; ++j) {
        int32_t old = ple_state.hist[2 - j];
        h_ngrams[r * 3 + j] = cut ? eos : old;
        cut = cut || (old == eos);
      }
      ple_state.hist[0] = ple_state.hist[1];
      ple_state.hist[1] = tok;
    }

    const int chunk_pos0 = pos;
    cudaMemcpyAsync(d_tokens.ptr, h_toks.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice,
                    stream);
    if (ple_layer >= 0) {
      cudaMemcpyAsync(d_ngram_toks.ptr, h_ngrams.data(), rows * 3 * sizeof(int32_t),
                      cudaMemcpyHostToDevice, stream);
    }
    if (vis_slot_chunk != nullptr) {
      cudaMemcpyAsync(d_vis_slot_idx.ptr, vis_slot_chunk, rows * sizeof(int32_t),
                      cudaMemcpyHostToDevice, stream);
    }
    if (mrope_chunk != nullptr) {
      cudaMemcpyAsync(d_mrope_pos.ptr, mrope_chunk, static_cast<size_t>(rows) * 3 * sizeof(int32_t),
                      cudaMemcpyHostToDevice, stream);
    }
    const bool use_df = allow_dflash2 && dflash2_ready;
    if (!enqueue_forward(rows, /*devpos_decode=*/false, compute_next,
                         /*capture_taps=*/use_df, err, vis_slot_chunk != nullptr,
                         mrope_chunk != nullptr, need_topm)) {
      poisoned = true;
      return false;
    }
    if (use_df) {
      if (!enqueue_dflash2_ctx_append(nullptr, chunk_pos0, nullptr, rows, err)) {
        poisoned = true;
        return false;
      }
    }
    pos += rows;

    if (!compute_next) {
      sync_dev_state_from_host();
      return true;
    }

    sync_dev_state_from_host();
    cudaMemcpyAsync(h_tok_out, d_argmax_id.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      poisoned = true;
      err = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(ce);
      return false;
    }
    next_token = static_cast<uint32_t>(*h_tok_out);
    return true;
  }

  bool sample_from_last_topm(int32_t anchor_tok, const qwen4::SamplingConfig& scfg,
                             uint32_t& sampled_token, std::string& err) {
    if (!check_not_poisoned(err)) return false;
    const int V = static_cast<int>(cfg.vocab_size);
    *h_tok_in = anchor_tok;
    cudaMemcpyAsync(d_anchor.ptr, h_tok_in, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    int rc = qwen4::launch_spec_verify_sampled(
        static_cast<const int32_t*>(d_lm_top_ids.ptr),
        static_cast<const float*>(d_lm_top_logits.ptr), kSampleTopM,
        static_cast<const int32_t*>(d_anchor.ptr), /*draft_probs=*/nullptr, /*block_size=*/1, scfg,
        static_cast<int32_t*>(d_spec_out.ptr), stream, static_cast<int32_t*>(d_next_anchor.ptr),
        static_cast<const uint8_t*>(d_gen_seen.ptr), V);
    if (rc != 0) {
      poisoned = true;
      err = "launch_spec_verify_sampled(prefill) failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    }
    rc = launch_mark_seen_token_one(static_cast<uint8_t*>(d_gen_seen.ptr),
                                    static_cast<const int32_t*>(d_next_anchor.ptr), V, stream);
    if (rc != 0) {
      poisoned = true;
      err = "launch_mark_seen_token_one(prefill) failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    }
    cudaMemcpyAsync(h_tok_out, d_next_anchor.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      poisoned = true;
      err = std::string("cudaStreamSynchronize(sample_prefill) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    sampled_token = static_cast<uint32_t>(*h_tok_out);
    return true;
  }

  bool decode_one(uint32_t token_id, uint32_t& next_token, std::string& err) {
    if (!check_not_poisoned(err)) return false;
    flush_pending_reset();
    if (pos + 1 > opts.max_ctx) {
      err = "max_ctx exceeded";
      return false;
    }
    *h_tok_in = static_cast<int32_t>(token_id);
    cudaMemcpyAsync(d_tokens.ptr, h_tok_in, sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    const bool steered = (active_steering_scale != 0.0f && !steering_vecs.empty());
    if (decode_graph_exec && !steered) {
      cudaError_t ce = cudaGraphLaunch(decode_graph_exec, stream);
      if (ce != cudaSuccess) {
        poisoned = true;
        err = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(ce);
        return false;
      }
    } else {
      if (!enqueue_forward(1, /*devpos_decode=*/true, /*compute_next=*/true,
                           /*capture_taps=*/false, err)) {
        poisoned = true;
        return false;
      }
    }

    cudaMemcpyAsync(h_tok_out, d_argmax_id.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (h_router_nonfinite && d_router_nonfinite.ptr) {
      cudaMemcpyAsync(h_router_nonfinite, d_router_nonfinite.ptr, sizeof(uint32_t),
                      cudaMemcpyDeviceToHost, stream);
    }
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      poisoned = true;
      err = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(ce);
      return false;
    }
    if (h_router_nonfinite && *h_router_nonfinite != 0u) {
      ++stats.router_quarantines;
      clear_router_quarantine();
      live_kv_tracker.clear();
      reset_active_state();
      err = "router non-finite logits quarantined";
      return false;
    }
    live_df_valid = false;
    live_kv_tracker.invalidate_live_only();
    ple_state.hist[0] = ple_state.hist[1];
    ple_state.hist[1] = static_cast<int32_t>(token_id);
    ++pos;
    next_token = static_cast<uint32_t>(*h_tok_out);
    return true;
  }

  bool decode_one_sampled(uint32_t token_id, const qwen4::SamplingConfig& scfg,
                          uint32_t& next_token, std::string& err) {
    if (!check_not_poisoned(err)) return false;
    flush_pending_reset();
    if (pos + 1 > opts.max_ctx) {
      err = "max_ctx exceeded";
      return false;
    }
    const int V = static_cast<int>(cfg.vocab_size);
    *h_tok_in = static_cast<int32_t>(token_id);
    cudaMemcpyAsync(d_tokens.ptr, h_tok_in, sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    const bool steered = (active_steering_scale != 0.0f && !steering_vecs.empty());
    if (use_lm_2pass && decode_graph_exec && !steered) {
      // Captured W=1 graph with 2-pass lm_head already populates d_lm_top_ids / d_lm_top_logits.
      cudaError_t ce = cudaGraphLaunch(decode_graph_exec, stream);
      if (ce != cudaSuccess) {
        poisoned = true;
        err = std::string("cudaGraphLaunch(sampled) failed: ") + cudaGetErrorString(ce);
        return false;
      }
    } else {
      if (!enqueue_forward(1, /*devpos_decode=*/true, /*compute_next=*/true,
                           /*capture_taps=*/false, err, false, false, /*need_topm=*/true)) {
        poisoned = true;
        return false;
      }
    }

    int rc = qwen4::launch_spec_verify_sampled(
        static_cast<const int32_t*>(d_lm_top_ids.ptr),
        static_cast<const float*>(d_lm_top_logits.ptr), kSampleTopM,
        static_cast<const int32_t*>(d_tokens.ptr), /*draft_probs=*/nullptr, /*block_size=*/1, scfg,
        static_cast<int32_t*>(d_spec_out.ptr), stream, static_cast<int32_t*>(d_next_anchor.ptr),
        static_cast<const uint8_t*>(d_gen_seen.ptr), V);
    if (rc != 0) {
      poisoned = true;
      err = "launch_spec_verify_sampled(decode) failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    }
    rc = launch_mark_seen_token_one(static_cast<uint8_t*>(d_gen_seen.ptr),
                                    static_cast<const int32_t*>(d_next_anchor.ptr), V, stream);
    if (rc != 0) {
      poisoned = true;
      err = "launch_mark_seen_token_one(decode) failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    }

    cudaMemcpyAsync(h_tok_out, d_next_anchor.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      poisoned = true;
      err = std::string("cudaStreamSynchronize(sampled) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    live_df_valid = false;
    live_kv_tracker.invalidate_live_only();
    ple_state.hist[0] = ple_state.hist[1];
    ple_state.hist[1] = static_cast<int32_t>(token_id);
    ++pos;
    next_token = static_cast<uint32_t>(*h_tok_out);
    return true;
  }

  bool run_spec_round_once(int cur_w, int& accepted_out, int32_t* out_tokens, std::string& err) {
    if (!check_not_poisoned(err)) return false;
    static const bool kProf = (std::getenv("BLACKFOLD_PROFILE_ROUND") != nullptr &&
                               std::getenv("BLACKFOLD_PROFILE_ROUND")[0] == '1');
    if (kProf && stats.spec_rounds == 1) {
      // Measure eager stage breakdown once on Round 2 (warm caches)
      cudaEvent_t ev[6];
      for (int i = 0; i < 6; ++i) cudaEventCreate(&ev[i]);
      cudaEventRecord(ev[0], stream);
      if (!enqueue_spec_round(cur_w, err, ev, /*detail_prof=*/true)) {
        for (int i = 0; i < 6; ++i) cudaEventDestroy(ev[i]);
        poisoned = true;
        return false;
      }
      cudaMemcpyAsync(h_spec_out, d_spec_out.ptr,
                      static_cast<size_t>(1 + cur_w) * sizeof(int32_t),
                      cudaMemcpyDeviceToHost, stream);
      cudaError_t pce = cudaStreamSynchronize(stream);
      float ms[5] = {};
      if (pce == cudaSuccess) {
        for (int i = 0; i < 5; ++i) cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
      }
      for (int i = 0; i < 6; ++i) cudaEventDestroy(ev[i]);
      if (pce != cudaSuccess) {
        poisoned = true;
        err = std::string("cudaStreamSynchronize(spec_prof) failed: ") + cudaGetErrorString(pce);
        return false;
      }
      std::fprintf(stderr,
                   "ROUND_PROFILE_MS: draft=%.2f verify_layers=%.2f verify_head=%.2f "
                   "commit_gdn_ple=%.2f ctx_append=%.2f total=%.2f (W=%d acc=%d)\n",
                   ms[0], ms[1], ms[2], ms[3], ms[4], ms[0] + ms[1] + ms[2] + ms[3] + ms[4],
                   cur_w, h_spec_out[0]);
      int acc = h_spec_out[0];
      if (acc < 1 || acc > cur_w) {
        poisoned = true;
        err = "invalid speculative accepted count: " + std::to_string(acc);
        return false;
      }
      accepted_out = acc;
      for (int i = 0; i < acc; ++i) out_tokens[i] = h_spec_out[1 + i];
      ple_hist_dirty = true;
      pos += acc;
      stats.spec_rounds += 1;
      stats.spec_accepted_tokens += acc;
      stats.spec_avg_accept =
          static_cast<double>(stats.spec_accepted_tokens) / static_cast<double>(stats.spec_rounds);
      return true;
    }
    const bool steered = (active_steering_scale != 0.0f && !steering_vecs.empty());
    cudaGraphExec_t exec = steered ? nullptr
                           : ((cur_w == 4 && spec_graph_exec_w4) ? spec_graph_exec_w4
                              : (cur_w == draft_block ? spec_graph_exec : nullptr));
    if (exec) {
      cudaError_t ce = cudaGraphLaunch(exec, stream);
      if (ce != cudaSuccess) {
        poisoned = true;
        err = std::string("cudaGraphLaunch(spec) failed: ") + cudaGetErrorString(ce);
        return false;
      }
    } else {
      if (!enqueue_spec_round(cur_w, err, nullptr)) {
        poisoned = true;
        return false;
      }
    }
    cudaMemcpyAsync(h_spec_out, d_spec_out.ptr, static_cast<size_t>(1 + cur_w) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      poisoned = true;
      err = std::string("cudaStreamSynchronize(spec) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    int acc = h_spec_out[0];
    if (acc < 1 || acc > cur_w) {
      poisoned = true;
      err = "invalid speculative accepted count: " + std::to_string(acc);
      return false;
    }
    accepted_out = acc;
    for (int i = 0; i < acc; ++i) out_tokens[i] = h_spec_out[1 + i];
    ple_hist_dirty = true;
    pos += acc;
    stats.spec_rounds += 1;
    stats.spec_accepted_tokens += acc;
    stats.spec_avg_accept =
        static_cast<double>(stats.spec_accepted_tokens) / static_cast<double>(stats.spec_rounds);
    return true;
  }

  // Exact 0-TV sampled DFlash2 speculative round (eager, Dirac q(d)=1.0 on greedy-walked drafts).
  bool run_dflash2_sampled_round(int cur_w, const qwen4::SamplingConfig& scfg, int& accepted_out,
                                 int32_t* out_tokens, std::string& err) {
    if (!check_not_poisoned(err)) return false;
    if (!enqueue_dflash2_draft(cur_w, err)) {
      poisoned = true;
      return false;
    }
    if (!enqueue_target_verify_and_commit(cur_w, &scfg, err, nullptr, false)) {
      poisoned = true;
      return false;
    }
    cudaMemcpyAsync(h_spec_out, d_spec_out.ptr, static_cast<size_t>(1 + cur_w) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      poisoned = true;
      err = std::string("cudaStreamSynchronize(spec_sampled) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    int acc = h_spec_out[0];
    if (acc < 1 || acc > cur_w) {
      poisoned = true;
      err = "invalid sampled speculative accepted count: " + std::to_string(acc);
      return false;
    }
    accepted_out = acc;
    for (int i = 0; i < acc; ++i) out_tokens[i] = h_spec_out[1 + i];
    ple_hist_dirty = true;
    pos += acc;
    stats.spec_rounds += 1;
    stats.spec_accepted_tokens += acc;
    stats.spec_avg_accept =
        static_cast<double>(stats.spec_accepted_tokens) / static_cast<double>(stats.spec_rounds);
    return true;
  }

  // Eager Dual-SAM verification round for B = k + 1 tokens ([anchor, sam_draft[0..k-1]]).
  // Reuses the exact zero-snapshot target verify + commit path (and updates DFlash2 rings if active).
  bool run_sam_verify_round(uint32_t anchor_tok, const int32_t* sam_draft, int k,
                            const qwen4::SamplingConfig* sample_cfg, int& accepted_out,
                            int32_t* out_tokens, std::string& err, bool update_dflash2 = true) {
    if (!check_not_poisoned(err)) return false;
    const int B = k + 1;
    if (B < 2 || B > max_verify_rows || pos + B > opts.max_ctx) {
      err = "invalid Dual-SAM verify block size";
      return false;
    }
    h_verify_in[0] = static_cast<int32_t>(anchor_tok);
    for (int i = 0; i < k; ++i) h_verify_in[1 + i] = sam_draft[i];
    cudaMemcpyAsync(d_tokens.ptr, h_verify_in, static_cast<size_t>(B) * sizeof(int32_t),
                    cudaMemcpyHostToDevice, stream);
    if (!enqueue_target_verify_and_commit(B, sample_cfg, err, nullptr, false, update_dflash2)) {
      poisoned = true;
      return false;
    }

    cudaMemcpyAsync(h_spec_out, d_spec_out.ptr, static_cast<size_t>(1 + B) * sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      poisoned = true;
      err = std::string("cudaStreamSynchronize(dual_sam) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    int acc = h_spec_out[0];
    if (acc < 1 || acc > B) {
      poisoned = true;
      err = "invalid Dual-SAM accepted count: " + std::to_string(acc);
      return false;
    }
    accepted_out = acc;
    for (int i = 0; i < acc; ++i) out_tokens[i] = h_spec_out[1 + i];
    // Keep host ple_state.hist synchronized with the committed input tokens h_verify_in[0..acc-1]
    for (int i = 0; i < acc; ++i) {
      ple_state.hist[0] = ple_state.hist[1];
      ple_state.hist[1] = h_verify_in[i];
    }
    pos += acc;
    stats.dual_sam_steps += 1;
    stats.dual_sam_accepted_tokens += acc;
    return true;
  }

  bool prefill_internal(const std::vector<uint32_t>& tokens, uint32_t& next_token, std::string& err,
                        bool need_topm, bool allow_dflash2 = true) {
    if (!check_not_poisoned(err)) return false;
    if (tokens.empty()) {
      err = "empty prompt";
      return false;
    }
    auto t0 = Clock::now();
    stats.prefix_cache_hit_tokens = 0;
    stats.prefix_restored_from_disk = false;

    const int n = static_cast<int>(tokens.size());
    const bool use_df = allow_dflash2 && dflash2_ready;
    const bool allow_live_kv = opts.prefix_cache && (allocated_slots == 1);
    const bool allow_snap = (snap_store != nullptr) && (allow_dflash2 || !dflash2_ready);
    const uint64_t live_aux = live_kv_aux_digest();
    const bool fresh_prompt = pending_reset || (pos == 0);

    std::vector<int32_t> i32_tokens;
    auto ensure_i32_tokens = [&]() {
      if (!i32_tokens.empty()) return;
      i32_tokens.resize(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i)
        i32_tokens[static_cast<size_t>(i)] = static_cast<int32_t>(tokens[i]);
    };

    int matched_tokens = 0;
    if (fresh_prompt) {
      clear_router_quarantine();
      bool live_hit = false;
      if (allow_live_kv && n > 1) {
        ensure_i32_tokens();
        const KvPrefixMatch m =
            live_kv_tracker.match(i32_tokens.data(), static_cast<size_t>(n), /*align=*/1,
                                  /*require_drafter=*/use_df, live_aux);
        if (m.kind == KvPrefixMatch::Kind::LiveInPlace && pending_reset && m.resume_pos > 0 &&
            m.resume_pos < static_cast<size_t>(n) && static_cast<int>(m.resume_pos) == pos) {
          // Tier-1 zero-copy hit: live GPU QSA KV + GDN + PLE + DFlash2 match exact prefix!
          pending_reset = false;
          if (d_gen_seen.ptr) {
            cudaMemsetAsync(d_gen_seen.ptr, 0, d_gen_seen.bytes, stream);
          }
          matched_tokens = static_cast<int>(m.resume_pos);
          stats.prefix_cache_hit_tokens = matched_tokens;
          live_kv_tracker.prepare_write_from(m.resume_pos, live_aux);
          live_hit = true;
        } else if (m.kind == KvPrefixMatch::Kind::Checkpoint && m.resume_pos > 0 &&
                   m.resume_pos < static_cast<size_t>(n)) {
          const auto* ck = live_kv_tracker.find_slot(m.checkpoint_slot);
          std::string ck_err;
          if (ck != nullptr && restore_recurrent_checkpoint(*ck, ck_err)) {
            // Tier-1 zero-QSA-KV-copy hit: only small recurrent state restored, QSA KV untouched!
            pending_reset = false;
            if (d_gen_seen.ptr) {
              cudaMemsetAsync(d_gen_seen.ptr, 0, d_gen_seen.bytes, stream);
            }
            matched_tokens = static_cast<int>(m.resume_pos);
            stats.prefix_cache_hit_tokens = matched_tokens;
            live_kv_tracker.prepare_write_from(m.resume_pos, live_aux);
            live_hit = true;
          } else {
            pending_reset = false;
            live_kv_tracker.clear();
            reset_active_state();
            cudaStreamSynchronize(stream);
          }
        }
      }

      if (!live_hit) {
        flush_pending_reset();
        if (pos == 0 && d_gen_seen.ptr) {
          cudaMemsetAsync(d_gen_seen.ptr, 0, d_gen_seen.bytes, stream);
        }
        bool snap_hit = false;
        if (pos == 0 && allow_snap && n > 1) {
          ensure_i32_tokens();
          const int min_match = std::max(1, std::min(opts.snap_min_tokens, 256));
          PrefixSnapshotStore::RestoredView restored_view;
          if (snap_store->find_longest_match(active_compat_key(), i32_tokens.data(), n, min_match,
                                             restored_view, /*allow_exact_len=*/false)) {
            if (restored_view.matched_tokens > 0 && restored_view.matched_tokens < n) {
              std::string snap_err;
              if (restore_prefix_snapshot(restored_view, snap_err)) {
                matched_tokens = restored_view.matched_tokens;
                stats.prefix_cache_hit_tokens = matched_tokens;
                stats.prefix_restored_from_disk = restored_view.from_disk;
                snap_hit = true;
                if (allow_live_kv) {
                  live_kv_tracker.clear();
                  live_kv_tracker.set_live(i32_tokens.data(), static_cast<size_t>(matched_tokens),
                                           use_df, live_aux);
                  (void)capture_recurrent_checkpoint(static_cast<size_t>(matched_tokens), use_df,
                                                     live_aux);
                  live_kv_tracker.prepare_write_from(static_cast<size_t>(matched_tokens), live_aux);
                }
              } else {
                reset_active_state();
                cudaStreamSynchronize(stream);
              }
            }
          }
        }
        if (!snap_hit && allow_live_kv) {
          live_kv_tracker.prepare_write_from(0, live_aux);
        }
      }
    } else {
      // Explicit incremental prefill() call without reset(): keep pos, drop stale live tracker.
      if (allow_live_kv) live_kv_tracker.clear();
    }

    // Locate trailing `<|im_end|>` turn boundary (within last 48 tokens) for multi-turn reuse.
    int turn_boundary = -1;
    if (fresh_prompt && n > 1) {
      const int scan_lo = std::max(matched_tokens + 1, n - 48);
      for (int i = n - 1; i >= scan_lo; --i) {
        const uint32_t tk = tokens[static_cast<size_t>(i)];
        if (tk == 248046u ||
            (cfg.eos_token_id >= 0 && tk == static_cast<uint32_t>(cfg.eos_token_id))) {
          turn_boundary = i + 1;
          break;
        }
      }
    }

    // Tier-2 full host/NVMe snapshot target (when snap_store is enabled).
    int snap_target = -1;
    if (fresh_prompt && allow_snap && n >= opts.snap_min_tokens && n > matched_tokens + 256) {
      const int boundary = (turn_boundary > 0) ? turn_boundary : n;
      if (boundary >= opts.snap_min_tokens && boundary > matched_tokens + 256) {
        snap_target = boundary;
      }
    }

    // Tier-1 recurrent-only checkpoints (zero QSA KV copy, ~0.4 ms each on GB10):
    //   1) `turn_boundary` -> instant multi-turn chat hits
    //   2) `pre_tail = n - 1` -> instant exact-repeat Warm TTFT hits (even at 128K-1M ctx!)
    std::vector<int> live_ckpt_targets;
    if (fresh_prompt && allow_live_kv && n >= 16) {
      if (turn_boundary >= 16 && turn_boundary < n && turn_boundary > matched_tokens) {
        live_ckpt_targets.push_back(turn_boundary);
      }
      const int pre_tail =
          static_cast<int>(KvPrefixTracker<Qwen4RecurrentCkpt>::pre_tail_pos(static_cast<size_t>(n),
                                                                             /*align=*/1, 15));
      if (pre_tail > matched_tokens && pre_tail < n &&
          (live_ckpt_targets.empty() || live_ckpt_targets.back() != pre_tail)) {
        live_ckpt_targets.push_back(pre_tail);
      }
      std::sort(live_ckpt_targets.begin(), live_ckpt_targets.end());
      live_ckpt_targets.erase(std::unique(live_ckpt_targets.begin(), live_ckpt_targets.end()),
                              live_ckpt_targets.end());
    }
    size_t next_live_ckpt = 0;
    bool prefill_quarantined = false;

    const int chunk = opts.max_batch_rows;
    int off = matched_tokens;
    while (off < n) {
      int rows = std::min(chunk, n - off);
      if (snap_target > off && off + rows > snap_target) {
        rows = snap_target - off;
      }
      if (next_live_ckpt < live_ckpt_targets.size()) {
        const int tgt = live_ckpt_targets[next_live_ckpt];
        if (tgt > off && off + rows > tgt) {
          rows = tgt - off;
        }
      }
      bool last = (off + rows == n);
      if (!prefill_chunk(tokens.data() + off, rows, last, next_token, err, nullptr, nullptr,
                         last && need_topm, allow_dflash2)) {
        if (allow_live_kv) live_kv_tracker.clear();
        return false;
      }
      off += rows;
      if (next_live_ckpt < live_ckpt_targets.size() && off == live_ckpt_targets[next_live_ckpt]) {
        if (!prefill_quarantined && pos == off) {
          if (!capture_recurrent_checkpoint(static_cast<size_t>(off), use_df, live_aux) &&
              peek_router_quarantine()) {
            prefill_quarantined = true;
            live_kv_tracker.clear();
          }
        }
        ++next_live_ckpt;
      }
      if (snap_target > 0 && off == snap_target && pos == snap_target) {
        ensure_i32_tokens();
        std::vector<int32_t> snap_prefix(i32_tokens.begin(), i32_tokens.begin() + snap_target);
        if (!capture_and_enqueue_snapshot(snap_prefix)) {
          prefill_quarantined = true;
          if (allow_live_kv) live_kv_tracker.clear();
        }
      }
    }

    if (fresh_prompt && allow_live_kv && pos == n) {
      if (!prefill_quarantined && !peek_router_quarantine()) {
        ensure_i32_tokens();
        live_kv_tracker.set_live(i32_tokens.data(), static_cast<size_t>(n), use_df, live_aux);
        live_df_valid = use_df;
      } else {
        live_kv_tracker.clear();
        live_df_valid = false;
      }
    }

    stats.prefill_ms = elapsed_ms(t0);
    stats.prompt_tokens = n;
    return true;
  }

  bool prefill_multimodal_internal(const std::vector<uint32_t>& tokens,
                                   const std::vector<int32_t>& vis_slot_idx,
                                   const std::vector<uint16_t>& vis_embeds_bf16,
                                   const std::vector<int32_t>& mrope_pos_3d,
                                   int32_t post_prefill_rope_delta, uint32_t& next_token,
                                   std::string& err, bool need_topm) {
    if (!check_not_poisoned(err)) return false;
    flush_pending_reset();
    live_df_valid = false;
    dflash2_owner_slot = -1;
    dflash2_synced_pos = -1;
    live_kv_tracker.clear();
    clear_slot_prefix_pool();
    if (tokens.empty()) {
      err = "empty prompt";
      return false;
    }
    const int n = static_cast<int>(tokens.size());
    if (static_cast<int>(vis_slot_idx.size()) != n ||
        static_cast<int>(mrope_pos_3d.size()) != n * 3) {
      err = "multimodal metadata size mismatch";
      return false;
    }
    stats.prefix_cache_hit_tokens = 0;
    stats.prefix_restored_from_disk = false;
    if (pos == 0 && d_gen_seen.ptr) {
      cudaMemsetAsync(d_gen_seen.ptr, 0, d_gen_seen.bytes, stream);
    }

    const size_t vis_bytes = vis_embeds_bf16.size() * sizeof(uint16_t);
    if (vis_bytes > 0) {
      if (d_vis_embeds.bytes < vis_bytes) {
        if (!d_vis_embeds.alloc(vis_bytes, err)) return false;
      }
      cudaError_t ce = cudaMemcpyAsync(d_vis_embeds.ptr, vis_embeds_bf16.data(), vis_bytes,
                                       cudaMemcpyHostToDevice, stream);
      if (ce != cudaSuccess) {
        poisoned = true;
        err = std::string("cudaMemcpyAsync(vis_embeds) failed: ") + cudaGetErrorString(ce);
        return false;
      }
    }
    auto t0 = Clock::now();
    rope_delta = 0;
    sync_dev_state_from_host();
    const int chunk = opts.max_batch_rows;
    for (int off = 0; off < n; off += chunk) {
      int rows = std::min(chunk, n - off);
      bool last = (off + rows == n);
      if (!prefill_chunk(tokens.data() + off, rows, last, next_token, err,
                         vis_bytes > 0 ? (vis_slot_idx.data() + off) : nullptr,
                         mrope_pos_3d.data() + static_cast<size_t>(off) * 3, last && need_topm)) {
        return false;
      }
    }
    rope_delta = post_prefill_rope_delta;
    sync_dev_state_from_host();
    cudaError_t ce = cudaStreamSynchronize(stream);
    if (ce != cudaSuccess) {
      poisoned = true;
      err = std::string("cudaStreamSynchronize(prefill_mm) failed: ") + cudaGetErrorString(ce);
      return false;
    }
    stats.prefill_ms = elapsed_ms(t0);
    stats.prompt_tokens = n;
    return true;
  }

  bool run_decode_loop(const std::vector<uint32_t>& prompt_tokens, uint32_t first_tok,
                       int max_new_tokens, const SamplingParams* sampling,
                       const std::function<bool(uint32_t)>& on_token,
                       std::vector<uint32_t>& generated, std::string& err,
                       bool allow_live_track = true) {
    auto t0 = Clock::now();
    const bool sampled = (sampling != nullptr && sampling->temperature > 0.0f);
    qwen4::SamplingConfig scfg{};
    if (sampled) {
      scfg.temperature = sampling->temperature;
      scfg.top_p = sampling->top_p;
      scfg.top_k = sampling->top_k;
      scfg.presence_penalty = sampling->presence_penalty;
      scfg.seed = sampling->seed;
      scfg.step_idx = 1;  // step 0 was used to sample first_tok after prefill
    }

    const uint32_t eos = static_cast<uint32_t>(cfg.eos_token_id >= 0 ? cfg.eos_token_id : 248044);
    auto is_stop = [&](uint32_t t) { return t == eos || t == 248046u /* <|im_end|> */; };

    uint32_t tok = first_tok;
    generated.push_back(tok);
    bool keep_going = (!on_token || on_token(tok)) && !is_stop(tok) &&
                      static_cast<int>(generated.size()) < max_new_tokens;

    const int32_t prompt_len = static_cast<int32_t>(prompt_tokens.size());
    const bool track_live = allow_live_track && opts.prefix_cache && (allocated_slots == 1) &&
                            (rope_delta == 0) && (pos == prompt_len) &&
                            (live_kv_tracker.live_len() == prompt_tokens.size());
    std::vector<int32_t> live_committed_tokens;
    bool track_live_df = live_df_valid;
    if (track_live) {
      live_committed_tokens.reserve(prompt_tokens.size() + static_cast<size_t>(max_new_tokens) +
                                    static_cast<size_t>(std::max(max_verify_rows, 16)));
      for (uint32_t pt : prompt_tokens) live_committed_tokens.push_back(static_cast<int32_t>(pt));
    }
    std::vector<int32_t> history_tokens;
    std::vector<int32_t> sam_draft_buf;
    std::vector<int32_t> round_toks(static_cast<size_t>(std::max(max_verify_rows, 16)));
    const int max_sam_verify_k = std::max(0, max_verify_rows - 1);

    if (keep_going && opts.dual_sam && max_sam_verify_k >= 2) {
      history_tokens.reserve(prompt_tokens.size() + static_cast<size_t>(max_new_tokens));
      for (uint32_t pt : prompt_tokens) history_tokens.push_back(static_cast<int32_t>(pt));
      // Index prompt tokens [0..prompt_len) once per request; decode steps run strictly O(1).
      sam_drafter.index_prompt(0, history_tokens.data(), prompt_len);
      history_tokens.push_back(static_cast<int32_t>(tok));
      sam_draft_buf.resize(static_cast<size_t>(std::max(opts.dual_sam_max_k, 1)));
    }

    if (keep_going && dflash2_ready) {
      *h_tok_in = static_cast<int32_t>(tok);
      cudaMemcpyAsync(d_anchor.ptr, h_tok_in, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    }

    int cur_w = draft_block;
    double ewma_acc = static_cast<double>(cur_w) * 0.5;
    const bool can_adapt = opts.adaptive_w && draft_block > 4 &&
                           (sampled || spec_graph_exec_w4 != nullptr);
    int sam_cooldown = 0;

    auto record_committed = [&](uint32_t anchor_t, const int32_t* accepted_out, int acc) {
      if (!track_live || acc <= 0) return;
      live_committed_tokens.push_back(static_cast<int32_t>(anchor_t));
      for (int i = 0; i + 1 < acc; ++i) {
        live_committed_tokens.push_back(accepted_out[i]);
      }
    };

    auto emit_batch = [&](const int32_t* toks, int count) {
      for (int i = 0; i < count; ++i) {
        uint32_t t = static_cast<uint32_t>(toks[i]);
        tok = t;
        generated.push_back(t);
        if (!history_tokens.empty()) history_tokens.push_back(static_cast<int32_t>(t));
        if (on_token && !on_token(t)) {
          keep_going = false;
          break;
        }
        if (is_stop(t) || static_cast<int>(generated.size()) >= max_new_tokens) {
          keep_going = false;
          break;
        }
      }
    };

    while (keep_going) {
      const int rem_tokens = max_new_tokens - static_cast<int>(generated.size());
      const int ctx_avail_k = opts.max_ctx - pos - 1;

      // 1. Prompt-bounded Dual-SAM suffix bypass (exact greedy or Dirac q=1.0 0-TV sampled)
      if (sam_cooldown > 0) {
        --sam_cooldown;
      } else if (opts.dual_sam && !history_tokens.empty() &&
                 static_cast<int>(history_tokens.size()) >= 4) {
        const int sam_res_cap = std::min(max_sam_verify_k, ctx_avail_k);
        int req_k = std::min({sam_res_cap, opts.dual_sam_max_k, rem_tokens - 1});
        if (sampled && sampling->temperature > 0.3f) {
          req_k = std::min(req_k, 16);
        }
        if (req_k >= 2) {
          DualSamQueryResult sam_res{};
          const int32_t raw_k = sam_drafter.query_from_tail(
              0, history_tokens.data(), static_cast<int32_t>(history_tokens.size()),
              opts.dual_sam_min_match, 64, req_k, prompt_len, sam_draft_buf.data(), &sam_res);
          // Truncate draft strictly before any EOS / stop token to avoid state overshoot.
          int32_t k = 0;
          while (k < raw_k && !is_stop(static_cast<uint32_t>(sam_draft_buf[k]))) {
            ++k;
          }
          if (k >= 2) {
            int acc = 0;
            const uint32_t anchor_t = tok;
            if (!run_sam_verify_round(anchor_t, sam_draft_buf.data(), k, sampled ? &scfg : nullptr,
                                      acc, round_toks.data(), err)) {
              live_kv_tracker.invalidate_live_only();
              return false;
            }
            record_committed(anchor_t, round_toks.data(), acc);
            if (sampled) scfg.step_idx += 1;
            if (acc < 2) {
              sam_cooldown = 4;
            }
            emit_batch(round_toks.data(), acc);
            continue;
          }
        }
      }

      // 2. DFlash2 speculative round (CUDA Graph when greedy, eager 0-TV Dirac q=1.0 when sampled).
      // Cap block width to remaining tokens (drop to W=4 when 4 <= rem < cur_w, or serial W=1
      // for the final 1-3 tokens) so engine KV/GDN/PLE state does not overshoot unnecessarily.
      int step_w = 0;
      if (dflash2_ready) {
        if (rem_tokens >= cur_w) {
          step_w = cur_w;
        } else if (rem_tokens >= 4 && cur_w > 4) {
          step_w = 4;
        }
      }
      if (step_w >= 2 && pos + step_w <= opts.max_ctx) {
        int acc = 0;
        const uint32_t anchor_t = tok;
        if (sampled) {
          if (!run_dflash2_sampled_round(step_w, scfg, acc, round_toks.data(), err)) {
            live_kv_tracker.invalidate_live_only();
            return false;
          }
          scfg.step_idx += 1;
        } else {
          if (!run_spec_round_once(step_w, acc, round_toks.data(), err)) {
            live_kv_tracker.invalidate_live_only();
            return false;
          }
        }
        record_committed(anchor_t, round_toks.data(), acc);
        if (can_adapt && step_w == cur_w) {
          ewma_acc = 0.6 * static_cast<double>(acc) + 0.4 * ewma_acc;
          if (cur_w == draft_block && ewma_acc < 2.6) {
            cur_w = 4;
          } else if (cur_w == 4 && acc == 4) {
            cur_w = draft_block;
            ewma_acc = 4.0;
          }
        }
        emit_batch(round_toks.data(), acc);
        continue;
      }

      // 3. Serial W=1 decode (drafter disabled, final 1-3 tokens, or final tail near max_ctx)
      uint32_t next = 0;
      const uint32_t anchor_t = tok;
      if (sampled) {
        if (!decode_one_sampled(anchor_t, scfg, next, err)) {
          live_kv_tracker.invalidate_live_only();
          return false;
        }
        scfg.step_idx += 1;
      } else {
        if (!decode_one(anchor_t, next, err)) {
          live_kv_tracker.invalidate_live_only();
          return false;
        }
      }
      track_live_df = false;
      int32_t next_i32 = static_cast<int32_t>(next);
      record_committed(anchor_t, &next_i32, 1);
      emit_batch(&next_i32, 1);
    }

    if (track_live && pos == static_cast<int>(live_committed_tokens.size())) {
      if (!peek_router_quarantine()) {
        live_kv_tracker.set_live(live_committed_tokens.data(), live_committed_tokens.size(),
                                 track_live_df && dflash2_ready, live_kv_aux_digest());
        live_df_valid = track_live_df && dflash2_ready;
      } else {
        live_kv_tracker.clear();
        live_df_valid = false;
      }
    } else if (track_live) {
      live_kv_tracker.invalidate_live_only();
    }

    stats.decode_ms = elapsed_ms(t0);
    stats.generated_tokens = static_cast<int>(generated.size());
    return true;
  }

  // ============================================================================================
  // Track 3: Multi-slot continuous batching backend (IBatchedModelBackend)
  // ============================================================================================
  GdnState& slot_gdn(int slot_id, int layer) {
    return (slot_id == 0) ? gdn_states[layer] : slot_pool[slot_id].gdn_states[layer];
  }
  QsaState& slot_qsa(int slot_id, int layer) {
    return (slot_id == 0) ? qsa_states[layer] : slot_pool[slot_id].qsa_states[layer];
  }
  PleState& slot_ple(int slot_id) {
    return (slot_id == 0) ? ple_state : slot_pool[slot_id].ple_state;
  }
  DevAlloc& slot_gen_seen(int slot_id) {
    return (slot_id == 0) ? d_gen_seen : slot_pool[slot_id].d_gen_seen;
  }

  void release_slot(int slot_id) {
    if (slot_pool.empty() || slot_id < 0 || slot_id >= allocated_slots) return;
    const int L = static_cast<int>(cfg.num_hidden_layers);
    const int32_t eos = static_cast<int32_t>(cfg.eos_token_id >= 0 ? cfg.eos_token_id : 248044);
    auto check_memset = [&](const DevAlloc& buf) {
      if (!buf.ptr) return;
      if (cudaMemsetAsync(buf.ptr, 0, buf.bytes, stream) != cudaSuccess) {
        poisoned = true;
      }
    };
    for (int i = 0; i < L; ++i) {
      if (!layers[i].is_qsa) {
        auto& g = slot_gdn(slot_id, i);
        check_memset(g.conv_tail);
        check_memset(g.state);
      }
    }
    auto& ps = slot_ple(slot_id);
    check_memset(ps.conv_tail);
    auto& seen = slot_gen_seen(slot_id);
    check_memset(seen);

    auto& sl = slot_pool[slot_id];
    sl.pos = 0;
    sl.step_idx = 0;
    sl.ple_hist[0] = eos;
    sl.ple_hist[1] = eos;
    sl.spec_history.clear();
    sl.spec_prompt_len = 0;
    sl.spec_cur_w = draft_block;
    sl.spec_ewma_acc = static_cast<double>(draft_block) * 0.5;
    sl.spec_sam_cooldown = 0;
    if (slot_id < DualSamDrafter::kMaxSlots) {
      sam_drafter.clear(slot_id);
    }
    if (dflash2_owner_slot == slot_id || slot_id == 0) {
      dflash2_owner_slot = -1;
      dflash2_synced_pos = -1;
      clear_dflash2_rings();
    }
    if (slot_id == 0) {
      pending_reset = false;
      live_kv_tracker.clear();
      pos = 0;
      rope_delta = 0;
      ple_hist_dirty = false;
      ple_state.hist[0] = eos;
      ple_state.hist[1] = eos;
      sync_dev_state_from_host();
    }
  }

  void init_slot_spec_state(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                            uint32_t first_token) {
    auto& sl = slot_pool[slot_id];
    sl.spec_cur_w = draft_block;
    sl.spec_ewma_acc = static_cast<double>(draft_block) * 0.5;
    sl.spec_sam_cooldown = 0;
    sl.spec_history.clear();
    sl.spec_prompt_len = 0;
    if (opts.dual_sam && max_verify_rows >= 3 && slot_id >= 0 &&
        slot_id < DualSamDrafter::kMaxSlots) {
      const int32_t n = static_cast<int32_t>(prompt_tokens.size());
      sl.spec_prompt_len = n;
      sl.spec_history.reserve(prompt_tokens.size() + 64);
      for (uint32_t pt : prompt_tokens) {
        sl.spec_history.push_back(static_cast<int32_t>(pt));
      }
      sam_drafter.index_prompt(slot_id, sl.spec_history.data(), n);
      sl.spec_history.push_back(static_cast<int32_t>(first_token));
    }
  }

  struct SlotBindGuard {
    Impl* impl;
    int slot_id;
    int saved_pos = 0;
    int32_t saved_rope_delta = 0;
    bool saved_ple_hist_dirty = false;
    int32_t saved_ple_hist[2] = {0, 0};

    SlotBindGuard(Impl* self, int sid) : impl(self), slot_id(sid) {
      auto& sl = impl->slot_pool[slot_id];
      if (slot_id > 0) {
        saved_pos = impl->pos;
        saved_rope_delta = impl->rope_delta;
        saved_ple_hist_dirty = impl->ple_hist_dirty;
        saved_ple_hist[0] = impl->ple_state.hist[0];
        saved_ple_hist[1] = impl->ple_state.hist[1];
        swap_device_buffers();
      }
      impl->pos = sl.pos;
      impl->rope_delta = 0;
      impl->ple_hist_dirty = false;
      impl->ple_state.hist[0] = sl.ple_hist[0];
      impl->ple_state.hist[1] = sl.ple_hist[1];
      impl->sync_dev_state_from_host();
    }

    ~SlotBindGuard() {
      auto& sl = impl->slot_pool[slot_id];
      sl.pos = impl->pos;
      sl.ple_hist[0] = impl->ple_state.hist[0];
      sl.ple_hist[1] = impl->ple_state.hist[1];
      if (slot_id > 0) {
        swap_device_buffers();
        impl->pos = saved_pos;
        impl->rope_delta = saved_rope_delta;
        impl->ple_hist_dirty = saved_ple_hist_dirty;
        impl->ple_state.hist[0] = saved_ple_hist[0];
        impl->ple_state.hist[1] = saved_ple_hist[1];
        impl->sync_dev_state_from_host();
      }
    }

    void swap_device_buffers() {
      auto& sl = impl->slot_pool[slot_id];
      const int L = static_cast<int>(impl->layers.size());
      for (int i = 0; i < L; ++i) {
        if (impl->layers[i].is_qsa) {
          impl->qsa_states[i].k_cache.swap(sl.qsa_states[i].k_cache);
          impl->qsa_states[i].v_cache.swap(sl.qsa_states[i].v_cache);
          impl->qsa_states[i].k_cache_fp8.swap(sl.qsa_states[i].k_cache_fp8);
          impl->qsa_states[i].v_cache_fp8.swap(sl.qsa_states[i].v_cache_fp8);
          impl->qsa_states[i].k_scale.swap(sl.qsa_states[i].k_scale);
          impl->qsa_states[i].v_scale.swap(sl.qsa_states[i].v_scale);
          impl->qsa_states[i].idx_k_cache.swap(sl.qsa_states[i].idx_k_cache);
        } else {
          impl->gdn_states[i].conv_tail.swap(sl.gdn_states[i].conv_tail);
          impl->gdn_states[i].state.swap(sl.gdn_states[i].state);
        }
      }
      if (impl->ple_layer >= 0) {
        impl->ple_state.conv_tail.swap(sl.ple_state.conv_tail);
      }
      impl->d_gen_seen.swap(sl.d_gen_seen);
      impl->d_router_nonfinite.swap(sl.d_router_nonfinite);
    }

    SlotBindGuard(const SlotBindGuard&) = delete;
    SlotBindGuard& operator=(const SlotBindGuard&) = delete;
  };

  bool prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                    const SamplingParams& sampling, uint32_t& first_token, std::string& err) {
    if (!check_not_poisoned(err)) return false;
    if (slot_pool.empty() || slot_id < 0 || slot_id >= allocated_slots) {
      err = "invalid slot_id for prefill_slot";
      return false;
    }
    if (prompt_tokens.empty()) {
      err = "empty prompt";
      return false;
    }
    if (static_cast<int>(prompt_tokens.size()) > opts.max_ctx) {
      err = "prompt length exceeds max_ctx";
      return false;
    }

    release_slot(slot_id);
    slot_pool[slot_id].qsa_kv_tokens.clear();
    slot_pool[slot_id].qsa_kv_verified_len = 0;
    slot_pool[slot_id].qsa_kv_aux = 0;
    slot_pool[slot_id].prefill_poisoned = false;
    SlotBindGuard guard(this, slot_id);
    clear_router_quarantine();

    const bool sampled = (sampling.temperature > 0.0f);
    const bool allow_df = (slot_id == 0 && dflash2_ready);
    if (allow_df) {
      clear_dflash2_rings();
    }
    uint32_t greedy_tok = 0;
    if (!prefill_internal(prompt_tokens, greedy_tok, err, /*need_topm=*/sampled,
                          /*allow_dflash2=*/allow_df)) {
      if (dflash2_owner_slot == slot_id) {
        dflash2_owner_slot = -1;
        dflash2_synced_pos = -1;
      }
      return false;
    }
    if (allow_df) {
      dflash2_owner_slot = 0;
      dflash2_synced_pos = pos;
    }

    if (!sampled) {
      first_token = greedy_tok;
      slot_pool[slot_id].step_idx = 0;
      init_slot_spec_state(slot_id, prompt_tokens, first_token);
      return true;
    }

    qwen4::SamplingConfig scfg{};
    scfg.temperature = sampling.temperature;
    scfg.top_p = sampling.top_p;
    scfg.top_k = sampling.top_k;
    scfg.presence_penalty = sampling.presence_penalty;
    scfg.seed = sampling.seed;
    scfg.step_idx = 0;

    if (!sample_from_last_topm(static_cast<int32_t>(prompt_tokens.back()), scfg, first_token,
                               err)) {
      return false;
    }
    slot_pool[slot_id].step_idx = 1;
    init_slot_spec_state(slot_id, prompt_tokens, first_token);
    return true;
  }

  bool begin_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                          int& start_offset, std::string& err) {
    if (!check_not_poisoned(err)) return false;
    if (slot_pool.empty() || slot_id < 0 || slot_id >= allocated_slots) {
      err = "invalid slot_id for begin_prefill_slot";
      return false;
    }
    if (prompt_tokens.empty()) {
      err = "empty prompt";
      return false;
    }
    if (static_cast<int>(prompt_tokens.size()) > opts.max_ctx) {
      err = "prompt length exceeds max_ctx";
      return false;
    }

    release_slot(slot_id);
    slot_pool[slot_id].pool_ckpt_targets[0] = -1;
    slot_pool[slot_id].pool_ckpt_targets[1] = -1;
    slot_pool[slot_id].prefill_poisoned = false;

    static const bool disable_slot_pool = [] {
      const char* env = std::getenv("BLACKFOLD_NO_SLOT_PREFIX_POOL");
      return env && env[0] == '1';
    }();
    const int n = static_cast<int>(prompt_tokens.size());
    const bool allow_pool =
        opts.prefix_cache && !disable_slot_pool && allocated_slots > 1 && steering_vecs.empty();
    const bool allow_snap = (snap_store != nullptr) && steering_vecs.empty();
    const uint64_t batch_aux = live_kv_aux_digest(/*include_dflash2=*/false);

    std::vector<int32_t> i32_tokens;
    if ((allow_pool || allow_snap) && n > 1) {
      i32_tokens.resize(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) {
        i32_tokens[static_cast<size_t>(i)] = static_cast<int32_t>(prompt_tokens[i]);
      }
    }

    // Tier-1 Cross-Slot GPU Prefix Pool lookup BEFORE SlotBindGuard so every slot owns its
    // canonical QSA KV pointers (including slot 0!).
    int best_pool_idx = -1;
    int best_donor = -1;
    int best_pool_P = 0;
    if (allow_pool && n > 1 && !slot_prefix_pool.empty()) {
      for (int eidx = 0; eidx < static_cast<int>(slot_prefix_pool.size()); ++eidx) {
        const auto& e = slot_prefix_pool[static_cast<size_t>(eidx)];
        const int P = static_cast<int>(e.tokens.size());
        if (P <= best_pool_P || P >= n || e.aux_digest != batch_aux) continue;
        if (std::memcmp(e.tokens.data(), i32_tokens.data(),
                        static_cast<size_t>(P) * sizeof(int32_t)) != 0) {
          continue;
        }
        int donor = -1;
        // Prefer same-slot zero-copy QSA KV reuse first (only quarantine-verified prefixes!).
        if (slot_pool[slot_id].qsa_kv_aux == batch_aux &&
            slot_pool[slot_id].qsa_kv_verified_len >= P &&
            static_cast<int>(slot_pool[slot_id].qsa_kv_tokens.size()) >= P &&
            std::memcmp(slot_pool[slot_id].qsa_kv_tokens.data(), i32_tokens.data(),
                        static_cast<size_t>(P) * sizeof(int32_t)) == 0) {
          donor = slot_id;
        } else {
          for (int s = 0; s < allocated_slots; ++s) {
            if (s == slot_id) continue;
            const auto& cand = slot_pool[s];
            if (cand.qsa_kv_aux == batch_aux && cand.qsa_kv_verified_len >= P &&
                static_cast<int>(cand.qsa_kv_tokens.size()) >= P &&
                std::memcmp(cand.qsa_kv_tokens.data(), i32_tokens.data(),
                            static_cast<size_t>(P) * sizeof(int32_t)) == 0) {
              donor = s;
              break;
            }
          }
        }
        if (donor >= 0) {
          best_pool_idx = eidx;
          best_donor = donor;
          best_pool_P = P;
        }
      }
    }

    // Check if Tier-2 host/disk store has a significantly longer match than the GPU pool.
    PrefixSnapshotStore::RestoredView tier2_view;
    bool have_tier2 = false;
    if (allow_snap && n > 1) {
      const int min_match = (best_pool_P > 0)
                                ? (best_pool_P + 256)
                                : std::max(1, std::min(opts.snap_min_tokens, 256));
      if (min_match < n) {
        if (snap_store->find_longest_match(active_compat_key(/*include_dflash2=*/false),
                                           i32_tokens.data(), n, min_match, tier2_view,
                                           /*allow_exact_len=*/false)) {
          if (tier2_view.matched_tokens > best_pool_P && tier2_view.matched_tokens < n) {
            have_tier2 = true;
          }
        }
      }
    }

    bool gpu_pool_ready = false;
    if (!have_tier2 && best_pool_idx >= 0) {
      std::string d2d_err;
      if (copy_qsa_kv_slot_to_slot(best_donor, slot_id, best_pool_P, d2d_err)) {
        slot_pool[slot_id].qsa_kv_tokens.assign(i32_tokens.begin(),
                                                i32_tokens.begin() + best_pool_P);
        slot_pool[slot_id].qsa_kv_verified_len = best_pool_P;
        slot_pool[slot_id].qsa_kv_aux = batch_aux;
        gpu_pool_ready = true;
      } else {
        (void)cudaStreamSynchronize(stream);
        (void)cudaGetLastError();
        slot_pool[slot_id].qsa_kv_tokens.clear();
        slot_pool[slot_id].qsa_kv_verified_len = 0;
        slot_pool[slot_id].qsa_kv_aux = 0;
      }
    } else {
      slot_pool[slot_id].qsa_kv_tokens.clear();
      slot_pool[slot_id].qsa_kv_verified_len = 0;
      slot_pool[slot_id].qsa_kv_aux = 0;
    }

    SlotBindGuard guard(this, slot_id);
    clear_router_quarantine();

    stats.prefix_cache_hit_tokens = 0;
    stats.prefix_restored_from_disk = false;
    if (pos == 0 && d_gen_seen.ptr) {
      cudaMemsetAsync(d_gen_seen.ptr, 0, d_gen_seen.bytes, stream);
    }

    int matched_tokens = 0;
    if (gpu_pool_ready) {
      auto& pool_entry = slot_prefix_pool[static_cast<size_t>(best_pool_idx)];
      const bool can_restore_df =
          (slot_id == 0 && dflash2_ready && !pool_entry.payload.dflash2_ring.empty());
      std::string ck_err;
      if (restore_recurrent_payload(pool_entry.payload, best_pool_P,
                                    /*restore_dflash2=*/can_restore_df, ck_err)) {
        pool_entry.last_use = ++slot_prefix_lru_clock;
        matched_tokens = best_pool_P;
        stats.prefix_cache_hit_tokens = matched_tokens;
        if (can_restore_df) {
          dflash2_owner_slot = 0;
          dflash2_synced_pos = matched_tokens;
        }
      } else {
        slot_pool[slot_id].qsa_kv_tokens.clear();
        slot_pool[slot_id].qsa_kv_verified_len = 0;
        slot_pool[slot_id].qsa_kv_aux = 0;
        reset_active_state();
        cudaStreamSynchronize(stream);
      }
    }
    if (matched_tokens == 0 && have_tier2) {
      std::string snap_err;
      if (restore_prefix_snapshot(tier2_view, snap_err, /*include_dflash2=*/false)) {
        matched_tokens = tier2_view.matched_tokens;
        stats.prefix_cache_hit_tokens = matched_tokens;
        stats.prefix_restored_from_disk = tier2_view.from_disk;
        if (allow_pool) {
          slot_pool[slot_id].qsa_kv_tokens.assign(i32_tokens.begin(),
                                                  i32_tokens.begin() + matched_tokens);
          slot_pool[slot_id].qsa_kv_verified_len = matched_tokens;
          slot_pool[slot_id].qsa_kv_aux = batch_aux;
          (void)capture_slot_prefix_checkpoint(i32_tokens.data(), matched_tokens, batch_aux);
        }
      } else {
        slot_pool[slot_id].qsa_kv_tokens.clear();
        slot_pool[slot_id].qsa_kv_verified_len = 0;
        slot_pool[slot_id].qsa_kv_aux = 0;
        reset_active_state();
        cudaStreamSynchronize(stream);
      }
    }
    if (matched_tokens == 0 && slot_id == 0 && dflash2_ready) {
      clear_dflash2_rings();
      dflash2_owner_slot = 0;
      dflash2_synced_pos = 0;
    }

    // Plan up to 2 GPU pool recurrent checkpoints: first turn boundary (e.g. shared system prompt)
    // and last turn boundary (for multi-turn), or n-1 for raw shared prompts >= 64 tokens.
    if (allow_pool && n >= 64) {
      int first_b = -1;
      int last_b = -1;
      for (int i = matched_tokens; i < n - 1; ++i) {
        const uint32_t tk = prompt_tokens[static_cast<size_t>(i)];
        if (tk == 248046u ||
            (cfg.eos_token_id >= 0 && tk == static_cast<uint32_t>(cfg.eos_token_id))) {
          const int b = i + 1;
          if (b >= 64 && b > matched_tokens && b < n) {
            if (first_b < 0) first_b = b;
            last_b = b;
          }
        }
      }
      if (first_b > 0) {
        slot_pool[slot_id].pool_ckpt_targets[0] = first_b;
        if (last_b > first_b + 32) {
          slot_pool[slot_id].pool_ckpt_targets[1] = last_b;
        }
      } else if (n - 1 > matched_tokens + 32) {
        slot_pool[slot_id].pool_ckpt_targets[0] = n - 1;
      }
    }

    int snap_target = -1;
    if (allow_snap && n >= opts.snap_min_tokens && n > matched_tokens + 256) {
      int boundary = n;
      const int scan_lo = std::max(matched_tokens + 1, n - 48);
      for (int i = n - 1; i >= scan_lo; --i) {
        const uint32_t tk = prompt_tokens[static_cast<size_t>(i)];
        if (tk == 248046u ||
            (cfg.eos_token_id >= 0 && tk == static_cast<uint32_t>(cfg.eos_token_id))) {
          boundary = i + 1;
          break;
        }
      }
      if (boundary >= opts.snap_min_tokens && boundary > matched_tokens + 256) {
        snap_target = boundary;
      }
    }
    slot_pool[slot_id].snap_target = snap_target;
    slot_pool[slot_id].step_idx = 0;
    start_offset = matched_tokens;
    return true;
  }

  bool step_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                         const SamplingParams& sampling, int& offset, bool& done,
                         uint32_t& first_token, std::string& err) {
    done = false;
    first_token = 0;
    if (!check_not_poisoned(err)) return false;
    if (slot_pool.empty() || slot_id < 0 || slot_id >= allocated_slots) {
      err = "invalid slot_id for step_prefill_slot";
      return false;
    }
    const int n = static_cast<int>(prompt_tokens.size());
    if (offset < 0 || offset >= n) {
      err = "invalid chunked prefill offset";
      return false;
    }

    SlotBindGuard guard(this, slot_id);
    const float prev_steer = active_steering_scale;
    active_steering_scale = sampling.steering_scale;
    struct SteerReset {
      float& dst;
      float prev;
      ~SteerReset() { dst = prev; }
    } steer_guard{active_steering_scale, prev_steer};

    auto& sl = slot_pool[slot_id];
    if (sampling.steering_scale != 0.0f && !steering_vecs.empty()) {
      sl.prefill_poisoned = true;
      sl.qsa_kv_tokens.clear();
      sl.qsa_kv_verified_len = 0;
      sl.qsa_kv_aux = 0;
      sl.pool_ckpt_targets[0] = -1;
      sl.pool_ckpt_targets[1] = -1;
      sl.snap_target = -1;
    }

    const int snap_target = sl.snap_target;
    int rows = std::min(opts.max_batch_rows, n - offset);
    for (int k = 0; k < 2; ++k) {
      if (sl.pool_ckpt_targets[k] > offset && offset + rows > sl.pool_ckpt_targets[k]) {
        rows = sl.pool_ckpt_targets[k] - offset;
      }
    }
    if (snap_target > offset && offset + rows > snap_target) {
      rows = snap_target - offset;
    }
    const bool last = (offset + rows == n);
    const bool sampled = (sampling.temperature > 0.0f);
    const bool use_df =
        (slot_id == 0 && dflash2_ready && dflash2_owner_slot == 0 && dflash2_synced_pos == offset);
    uint32_t greedy_tok = 0;
    if (!prefill_chunk(prompt_tokens.data() + offset, rows, last, greedy_tok, err, nullptr, nullptr,
                       last && sampled, /*allow_dflash2=*/use_df)) {
      if (dflash2_owner_slot == slot_id) {
        dflash2_owner_slot = -1;
        dflash2_synced_pos = -1;
      }
      sl.prefill_poisoned = true;
      sl.qsa_kv_tokens.clear();
      sl.qsa_kv_verified_len = 0;
      sl.qsa_kv_aux = 0;
      return false;
    }
    const int prev_offset = offset;
    offset += rows;
    if (use_df) {
      dflash2_synced_pos = offset;
    }

    const uint64_t batch_aux = live_kv_aux_digest(/*include_dflash2=*/false);
    if (opts.prefix_cache && !sl.prefill_poisoned && steering_vecs.empty() &&
        static_cast<int>(sl.qsa_kv_tokens.size()) == prev_offset) {
      sl.qsa_kv_tokens.reserve(static_cast<size_t>(offset));
      for (int i = prev_offset; i < offset; ++i) {
        sl.qsa_kv_tokens.push_back(static_cast<int32_t>(prompt_tokens[static_cast<size_t>(i)]));
      }
      sl.qsa_kv_aux = batch_aux;
    }

    for (int k = 0; k < 2; ++k) {
      if (sl.pool_ckpt_targets[k] > 0 && offset == sl.pool_ckpt_targets[k]) {
        sl.pool_ckpt_targets[k] = -1;
        if (!sl.prefill_poisoned && static_cast<int>(sl.qsa_kv_tokens.size()) == offset &&
            pos == offset) {
          if (capture_slot_prefix_checkpoint(sl.qsa_kv_tokens.data(), offset, batch_aux,
                                             /*include_dflash2=*/use_df)) {
            if (offset > sl.qsa_kv_verified_len) sl.qsa_kv_verified_len = offset;
          } else if (peek_router_quarantine()) {
            sl.prefill_poisoned = true;
            sl.qsa_kv_tokens.clear();
            sl.qsa_kv_verified_len = 0;
            sl.qsa_kv_aux = 0;
          }
        }
      }
    }

    if (snap_target > 0 && offset == snap_target && pos == snap_target) {
      sl.snap_target = -1;
      if (!sl.prefill_poisoned) {
        std::vector<int32_t> snap_prefix(static_cast<size_t>(snap_target));
        for (int i = 0; i < snap_target; ++i) {
          snap_prefix[static_cast<size_t>(i)] = static_cast<int32_t>(prompt_tokens[i]);
        }
        if (capture_and_enqueue_snapshot(snap_prefix, /*include_dflash2=*/false)) {
          if (static_cast<int>(sl.qsa_kv_tokens.size()) >= snap_target &&
              snap_target > sl.qsa_kv_verified_len) {
            sl.qsa_kv_verified_len = snap_target;
          }
        } else {
          sl.prefill_poisoned = true;
          sl.qsa_kv_tokens.clear();
          sl.qsa_kv_verified_len = 0;
          sl.qsa_kv_aux = 0;
        }
      }
    }

    if (!last) {
      return true;
    }

    done = true;
    if (!sampled) {
      first_token = greedy_tok;
      slot_pool[slot_id].step_idx = 0;
      init_slot_spec_state(slot_id, prompt_tokens, first_token);
      return true;
    }
    qwen4::SamplingConfig scfg{};
    scfg.temperature = sampling.temperature;
    scfg.top_p = sampling.top_p;
    scfg.top_k = sampling.top_k;
    scfg.presence_penalty = sampling.presence_penalty;
    scfg.seed = sampling.seed;
    scfg.step_idx = 0;
    if (!sample_from_last_topm(static_cast<int32_t>(prompt_tokens.back()), scfg, first_token,
                               err)) {
      return false;
    }
    slot_pool[slot_id].step_idx = 1;
    init_slot_spec_state(slot_id, prompt_tokens, first_token);
    return true;
  }

  bool decode_batch(const std::vector<int>& slot_ids, const std::vector<uint32_t>& input_tokens,
                    const std::vector<SamplingParams>& samplings,
                    std::vector<uint32_t>& out_tokens, std::string& err) {
    if (!check_not_poisoned(err)) return false;
    if (slot_pool.empty()) {
      err = "batched decode not initialized (max_slots <= 1)";
      return false;
    }
    const int B = static_cast<int>(slot_ids.size());
    if (B == 0) {
      out_tokens.clear();
      return true;
    }
    if (B > allocated_slots || static_cast<int>(input_tokens.size()) != B ||
        static_cast<int>(samplings.size()) != B) {
      err = "decode_batch argument size mismatch or batch > max_slots";
      return false;
    }

    uint64_t seen_slots = 0;
    for (int r = 0; r < B; ++r) {
      const int sid = slot_ids[r];
      if (sid < 0 || sid >= allocated_slots) {
        err = "decode_batch invalid slot_id";
        return false;
      }
      const uint64_t bit = uint64_t{1} << static_cast<unsigned>(sid);
      if ((seen_slots & bit) != 0) {
        err = "decode_batch duplicate slot_id in same batch";
        return false;
      }
      seen_slots |= bit;
      if (slot_pool[sid].pos + 1 > opts.max_ctx) {
        err = "decode_batch max_ctx exceeded for slot " + std::to_string(sid);
        return false;
      }
    }

    const int D = static_cast<int>(cfg.hidden_size);
    const int S = static_cast<int>(cfg.hc_count);
    const int V = static_cast<int>(cfg.vocab_size);
    const int L = static_cast<int>(cfg.num_hidden_layers);
    const int NK = static_cast<int>(cfg.linear_num_key_heads);
    const int NV = static_cast<int>(cfg.linear_num_value_heads);
    const int C_gdn = 2 * NK * 128 + NV * 128;
    const int E = static_cast<int>(cfg.num_experts);
    const int MI = static_cast<int>(cfg.moe_intermediate_size);
    const int SI = static_cast<int>(cfg.shared_expert_intermediate_size);
    const float eps = static_cast<float>(cfg.rms_norm_eps);
    const int32_t eos = static_cast<int32_t>(cfg.eos_token_id >= 0 ? cfg.eos_token_id : 248044);

    auto check = [&](int rc, const char* what) -> bool {
      if (rc == 0) return true;
      poisoned = true;
      err = std::string(what) + " failed (cuda rc=" + std::to_string(rc) + ")";
      return false;
    };
    auto check_ce = [&](cudaError_t ce, const char* what) -> bool {
      if (ce == cudaSuccess) return true;
      poisoned = true;
      err = std::string(what) + " failed: " + cudaGetErrorString(ce);
      return false;
    };

    // Pack per-slot input tokens, PLE n-grams, QSA positions, and per-layer state pointer tables.
    bool any_sampled = false;
    bool any_steered = false;
    int active_max_pos = 0;
    for (int r = 0; r < B; ++r) {
      const int sid = slot_ids[r];
      const int32_t tok = static_cast<int32_t>(input_tokens[r]);
      h_bat_tok_in[r] = tok;
      const int32_t spos = static_cast<int32_t>(slot_pool[sid].pos);
      h_bat_qsa_pos[r] = spos;
      if (spos > active_max_pos) active_max_pos = spos;
      if (samplings[r].temperature > 0.0f) any_sampled = true;
      h_bat_steer_scale[r] = samplings[r].steering_scale;
      if (samplings[r].steering_scale != 0.0f) any_steered = true;
      if (ple_layer >= 0) {
        h_bat_ngrams[r * 3 + 0] = tok;
        bool cut = false;
        for (int j = 1; j < 3; ++j) {
          const int32_t old = slot_pool[sid].ple_hist[2 - j];
          h_bat_ngrams[r * 3 + j] = cut ? eos : old;
          cut = cut || (old == eos);
        }
        h_bat_ple_tail[r] = static_cast<uint16_t*>(slot_ple(sid).conv_tail.ptr);
      }
    }
    for (int i = 0; i < L; ++i) {
      if (layers[i].is_qsa) {
        const int qi = layer_qsa_idx[i];
        const size_t base = static_cast<size_t>(qi) * B;
        for (int r = 0; r < B; ++r) {
          auto& qs = slot_qsa(slot_ids[r], i);
          if (use_fp8_kv) {
            h_bat_qsa_k_fp8[base + r] = static_cast<uint8_t*>(qs.k_cache_fp8.ptr);
            h_bat_qsa_v_fp8[base + r] = static_cast<uint8_t*>(qs.v_cache_fp8.ptr);
            h_bat_qsa_ks[base + r] = static_cast<float*>(qs.k_scale.ptr);
            h_bat_qsa_vs[base + r] = static_cast<float*>(qs.v_scale.ptr);
          } else {
            h_bat_qsa_k[base + r] = static_cast<uint16_t*>(qs.k_cache.ptr);
            h_bat_qsa_v[base + r] = static_cast<uint16_t*>(qs.v_cache.ptr);
          }
          h_bat_qsa_ik[base + r] = static_cast<uint16_t*>(qs.idx_k_cache.ptr);
        }
      } else {
        const int gi = layer_gdn_idx[i];
        const size_t base = static_cast<size_t>(gi) * B;
        for (int r = 0; r < B; ++r) {
          auto& gs = slot_gdn(slot_ids[r], i);
          h_bat_gdn_state[base + r] = static_cast<float*>(gs.state.ptr);
          h_bat_gdn_conv[base + r] = static_cast<uint16_t*>(gs.conv_tail.ptr);
        }
      }
    }

    // Tiny async H2D copies (< 2 KB per array at B=8), race-free across all 40 layers.
    if (!check_ce(cudaMemcpyAsync(d_tokens.ptr, h_bat_tok_in,
                                  static_cast<size_t>(B) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream),
                  "bat_h2d_tokens"))
      return false;
    const bool bat_use_steering = any_steered && !steering_vecs.empty();
    if (bat_use_steering) {
      if (!check_ce(cudaMemcpyAsync(d_bat_steer_scale.ptr, h_bat_steer_scale,
                                    static_cast<size_t>(B) * sizeof(float),
                                    cudaMemcpyHostToDevice, stream),
                    "bat_h2d_steer_scale"))
        return false;
    }
    if (ple_layer >= 0) {
      if (!check_ce(cudaMemcpyAsync(d_ngram_toks.ptr, h_bat_ngrams,
                                    static_cast<size_t>(B) * 3 * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream),
                    "bat_h2d_ngrams") ||
          !check_ce(cudaMemcpyAsync(d_bat_ple_tail.ptr, h_bat_ple_tail,
                                    static_cast<size_t>(B) * sizeof(uint16_t*),
                                    cudaMemcpyHostToDevice, stream),
                    "bat_h2d_ple_tail"))
        return false;
    }
    if (num_qsa_layers > 0) {
      const size_t qsa_ptrs_bytes =
          static_cast<size_t>(num_qsa_layers) * B * sizeof(void*);
      if (!check_ce(cudaMemcpyAsync(d_bat_qsa_pos.ptr, h_bat_qsa_pos,
                                    static_cast<size_t>(B) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream),
                    "bat_h2d_qsa_pos") ||
          !check_ce(cudaMemcpyAsync(d_bat_qsa_ik.ptr, h_bat_qsa_ik, qsa_ptrs_bytes,
                                    cudaMemcpyHostToDevice, stream),
                    "bat_h2d_qsa_ik"))
        return false;
      if (use_fp8_kv) {
        if (!check_ce(cudaMemcpyAsync(d_bat_qsa_k_fp8.ptr, h_bat_qsa_k_fp8, qsa_ptrs_bytes,
                                      cudaMemcpyHostToDevice, stream),
                      "bat_h2d_qsa_k_fp8") ||
            !check_ce(cudaMemcpyAsync(d_bat_qsa_v_fp8.ptr, h_bat_qsa_v_fp8, qsa_ptrs_bytes,
                                      cudaMemcpyHostToDevice, stream),
                      "bat_h2d_qsa_v_fp8") ||
            !check_ce(cudaMemcpyAsync(d_bat_qsa_ks.ptr, h_bat_qsa_ks, qsa_ptrs_bytes,
                                      cudaMemcpyHostToDevice, stream),
                      "bat_h2d_qsa_ks") ||
            !check_ce(cudaMemcpyAsync(d_bat_qsa_vs.ptr, h_bat_qsa_vs, qsa_ptrs_bytes,
                                      cudaMemcpyHostToDevice, stream),
                      "bat_h2d_qsa_vs"))
          return false;
      } else {
        if (!check_ce(cudaMemcpyAsync(d_bat_qsa_k.ptr, h_bat_qsa_k, qsa_ptrs_bytes,
                                      cudaMemcpyHostToDevice, stream),
                      "bat_h2d_qsa_k") ||
            !check_ce(cudaMemcpyAsync(d_bat_qsa_v.ptr, h_bat_qsa_v, qsa_ptrs_bytes,
                                      cudaMemcpyHostToDevice, stream),
                      "bat_h2d_qsa_v"))
          return false;
      }
    }
    if (num_gdn_layers > 0) {
      const size_t gdn_st_bytes = static_cast<size_t>(num_gdn_layers) * B * sizeof(float*);
      const size_t gdn_cv_bytes = static_cast<size_t>(num_gdn_layers) * B * sizeof(uint16_t*);
      if (!check_ce(cudaMemcpyAsync(d_bat_gdn_state.ptr, h_bat_gdn_state, gdn_st_bytes,
                                    cudaMemcpyHostToDevice, stream),
                    "bat_h2d_gdn_state") ||
          !check_ce(cudaMemcpyAsync(d_bat_gdn_conv.ptr, h_bat_gdn_conv, gdn_cv_bytes,
                                    cudaMemcpyHostToDevice, stream),
                    "bat_h2d_gdn_conv"))
        return false;
    }

    // 1-3. Batched embedding + 40-layer forward + readout/lm_head body (CUDA-Graph capturable).
    const bool bat_mxf4 = (B >= 16) && use_mxf4_prefill && (cc_major >= 12);
    const bool bat_prequant =
        bat_mxf4 && ((D % 64) == 0) && d_x_q4.ptr && d_x_s4.ptr && d_x_tok_sc.ptr;
    auto enqueue_bat_body = [&](int qsa_max_pos, std::string& body_err) -> bool {
      auto check = [&](int rc, const char* what) -> bool {
        if (rc == 0) return true;
        body_err = std::string(what) + " failed (cuda rc=" + std::to_string(rc) + ")";
        return false;
      };
      if (!check(qwen4::launch_embed_lookup(static_cast<const int32_t*>(d_tokens.ptr), embed_w,
                                            static_cast<uint16_t*>(d_h.ptr), B, D, S, V, stream),
                 "bat_embed"))
        return false;

      for (int i = 0; i < L; ++i) {
        const LayerWeights& lw = layers[i];
        if (lw.ple.present) {
          const int taps =
              static_cast<int>(cfg.ple_conv_kernel_size > 0 ? cfg.ple_conv_kernel_size : 4);
          const int dil = static_cast<int>(cfg.ngram_size > 0 ? cfg.ngram_size : 3);
          if (!check(qwen4::launch_ple_step_batched(
                         static_cast<const int32_t*>(d_ngram_toks.ptr), lw.ple.table,
                         lw.ple.key_proj, lw.ple.value_proj, static_cast<const uint16_t*>(d_h.ptr),
                         lw.ple.norm_key, lw.ple.norm_query, lw.ple.norm_conv, lw.ple.conv_w,
                         static_cast<uint16_t* const*>(d_bat_ple_tail.ptr),
                         static_cast<uint16_t*>(d_h.ptr), d_ple_ws.ptr, eps, B, S, D, taps, dil,
                         stream),
                     "bat_ple_step"))
            return false;
        }

        if (!run_hc(lw.attn_hc, B, body_err, /*prefill_mxf4=*/bat_mxf4, /*is_prefill=*/false)) {
          return false;
        }

      if (lw.is_qsa) {
        const auto& q = lw.qsa;
        const int H = qsa_cfg.heads;
        const int KV = qsa_cfg.kv_heads;
        const int HD = qsa_cfg.head_dim;
        const int IH = qsa_cfg.index_heads;
        const int ID = qsa_cfg.index_head_dim;
        const int qi = layer_qsa_idx[i];
        const size_t off = static_cast<size_t>(qi) * B;
        if (bat_prequant) {
          if (!check(qwen4::launch_quant_bf16_to_nvfp4(
                         static_cast<const uint16_t*>(d_mixed.ptr),
                         static_cast<uint32_t*>(d_x_q4.ptr), static_cast<uint32_t*>(d_x_s4.ptr),
                         static_cast<float*>(d_x_tok_sc.ptr), B, D, stream),
                     "bat_qsa_prequant"))
            return false;
          if (!check(launch_linear_prequant(
                         q.q_proj, static_cast<const uint32_t*>(d_x_q4.ptr),
                         static_cast<const uint32_t*>(d_x_s4.ptr),
                         static_cast<const float*>(d_x_tok_sc.ptr),
                         static_cast<const uint16_t*>(d_mixed.ptr),
                         static_cast<uint16_t*>(d_qkv.ptr), B, 2 * H * HD, D, true),
                     "bat_qsa_q"))
            return false;
          if (!check(launch_linear_prequant(
                         q.k_proj, static_cast<const uint32_t*>(d_x_q4.ptr),
                         static_cast<const uint32_t*>(d_x_s4.ptr),
                         static_cast<const float*>(d_x_tok_sc.ptr),
                         static_cast<const uint16_t*>(d_mixed.ptr),
                         static_cast<uint16_t*>(d_k_new.ptr), B, KV * HD, D, true),
                     "bat_qsa_k"))
            return false;
          if (!check(launch_linear_prequant(
                         q.v_proj, static_cast<const uint32_t*>(d_x_q4.ptr),
                         static_cast<const uint32_t*>(d_x_s4.ptr),
                         static_cast<const float*>(d_x_tok_sc.ptr),
                         static_cast<const uint16_t*>(d_mixed.ptr),
                         static_cast<uint16_t*>(d_v_new.ptr), B, KV * HD, D, true),
                     "bat_qsa_v"))
            return false;
          if (!check(launch_linear_prequant(
                         q.index_qk, static_cast<const uint32_t*>(d_x_q4.ptr),
                         static_cast<const uint32_t*>(d_x_s4.ptr),
                         static_cast<const float*>(d_x_tok_sc.ptr),
                         static_cast<const uint16_t*>(d_mixed.ptr),
                         static_cast<uint16_t*>(d_idx_qk.ptr), B, (IH + 1) * ID, D, true),
                     "bat_qsa_idx"))
            return false;
        } else if (!bat_mxf4) {
          const qwen4::MultiGemvOutput qsa_outs[4] = {
              {&q.q_proj, static_cast<uint16_t*>(d_qkv.ptr), 2 * H * HD},
              {&q.k_proj, static_cast<uint16_t*>(d_k_new.ptr), KV * HD},
              {&q.v_proj, static_cast<uint16_t*>(d_v_new.ptr), KV * HD},
              {&q.index_qk, static_cast<uint16_t*>(d_idx_qk.ptr), (IH + 1) * ID},
          };
          if (!check(qwen4::launch_gemv_multi(static_cast<const uint16_t*>(d_mixed.ptr), qsa_outs,
                                              4, B, D, stream),
                     "bat_qsa_qkv_idx"))
            return false;
        } else {
          if (!check(launch_linear(q.q_proj, static_cast<const uint16_t*>(d_mixed.ptr),
                                   static_cast<uint16_t*>(d_qkv.ptr), B, 2 * H * HD, D, bat_mxf4),
                     "bat_qsa_q"))
            return false;
          if (!check(launch_linear(q.k_proj, static_cast<const uint16_t*>(d_mixed.ptr),
                                   static_cast<uint16_t*>(d_k_new.ptr), B, KV * HD, D, bat_mxf4),
                     "bat_qsa_k"))
            return false;
          if (!check(launch_linear(q.v_proj, static_cast<const uint16_t*>(d_mixed.ptr),
                                   static_cast<uint16_t*>(d_v_new.ptr), B, KV * HD, D, bat_mxf4),
                     "bat_qsa_v"))
            return false;
          if (!check(launch_linear(q.index_qk, static_cast<const uint16_t*>(d_mixed.ptr),
                                   static_cast<uint16_t*>(d_idx_qk.ptr), B, (IH + 1) * ID, D,
                                   bat_mxf4),
                     "bat_qsa_idx"))
            return false;
        }
        if (!check(maybe_add_lora(q.q_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                  static_cast<uint16_t*>(d_qkv.ptr), B),
                   "bat_qsa_q_lora") ||
            !check(maybe_add_lora(q.k_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                  static_cast<uint16_t*>(d_k_new.ptr), B),
                   "bat_qsa_k_lora") ||
            !check(maybe_add_lora(q.v_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                  static_cast<uint16_t*>(d_v_new.ptr), B),
                   "bat_qsa_v_lora"))
          return false;
        if (use_fp8_kv) {
          if (!check(qwen4::launch_qsa_decode_batched_fp8(
                         static_cast<const uint16_t*>(d_qkv.ptr),
                         static_cast<const uint16_t*>(d_k_new.ptr),
                         static_cast<const uint16_t*>(d_v_new.ptr),
                         static_cast<const uint16_t*>(d_idx_qk.ptr), q.q_norm, q.k_norm,
                         q.idx_q_norm, q.idx_k_norm,
                         static_cast<uint8_t* const*>(d_bat_qsa_k_fp8.ptr) + off,
                         static_cast<uint8_t* const*>(d_bat_qsa_v_fp8.ptr) + off,
                         static_cast<float* const*>(d_bat_qsa_ks.ptr) + off,
                         static_cast<float* const*>(d_bat_qsa_vs.ptr) + off,
                         static_cast<uint16_t* const*>(d_bat_qsa_ik.ptr) + off,
                         static_cast<uint16_t*>(d_z.ptr), d_qsa_ws.ptr,
                         static_cast<const int32_t*>(d_bat_qsa_pos.ptr), B, opts.max_ctx, qsa_cfg,
                         stream, qsa_max_pos),
                     "bat_qsa_decode_fp8"))
            return false;
        } else {
          if (!check(qwen4::launch_qsa_decode_batched(
                         static_cast<const uint16_t*>(d_qkv.ptr),
                         static_cast<const uint16_t*>(d_k_new.ptr),
                         static_cast<const uint16_t*>(d_v_new.ptr),
                         static_cast<const uint16_t*>(d_idx_qk.ptr), q.q_norm, q.k_norm,
                         q.idx_q_norm, q.idx_k_norm,
                         static_cast<uint16_t* const*>(d_bat_qsa_k.ptr) + off,
                         static_cast<uint16_t* const*>(d_bat_qsa_v.ptr) + off,
                         static_cast<uint16_t* const*>(d_bat_qsa_ik.ptr) + off,
                         static_cast<uint16_t*>(d_z.ptr), d_qsa_ws.ptr,
                         static_cast<const int32_t*>(d_bat_qsa_pos.ptr), B, opts.max_ctx, qsa_cfg,
                         stream, qsa_max_pos),
                     "bat_qsa_decode"))
            return false;
        }
        if (!check(launch_linear(q.o_proj, static_cast<const uint16_t*>(d_z.ptr),
                                 static_cast<uint16_t*>(d_branch.ptr), B, D, H * HD, bat_mxf4),
                   "bat_qsa_o") ||
            !check(maybe_add_lora(q.o_lora, static_cast<const uint16_t*>(d_z.ptr),
                                  static_cast<uint16_t*>(d_branch.ptr), B),
                   "bat_qsa_o_lora"))
          return false;
      } else {
        const auto& g = lw.gdn;
        const int gi = layer_gdn_idx[i];
        const size_t off = static_cast<size_t>(gi) * B;
        if (bat_prequant) {
          if (!check(qwen4::launch_quant_bf16_to_nvfp4(
                         static_cast<const uint16_t*>(d_mixed.ptr),
                         static_cast<uint32_t*>(d_x_q4.ptr), static_cast<uint32_t*>(d_x_s4.ptr),
                         static_cast<float*>(d_x_tok_sc.ptr), B, D, stream),
                     "bat_gdn_prequant"))
            return false;
          if (!check(launch_linear_prequant(
                         g.in_qkv, static_cast<const uint32_t*>(d_x_q4.ptr),
                         static_cast<const uint32_t*>(d_x_s4.ptr),
                         static_cast<const float*>(d_x_tok_sc.ptr),
                         static_cast<const uint16_t*>(d_mixed.ptr),
                         static_cast<uint16_t*>(d_qkv.ptr), B, C_gdn, D, true),
                     "bat_gdn_qkv"))
            return false;
          if (!check(launch_linear_prequant(
                         g.in_z, static_cast<const uint32_t*>(d_x_q4.ptr),
                         static_cast<const uint32_t*>(d_x_s4.ptr),
                         static_cast<const float*>(d_x_tok_sc.ptr),
                         static_cast<const uint16_t*>(d_mixed.ptr),
                         static_cast<uint16_t*>(d_z.ptr), B, NV * 128, D, true),
                     "bat_gdn_z"))
            return false;
          if (g.in_a.format != qwen4::WeightFormat::NVFP4 &&
              g.in_b.format != qwen4::WeightFormat::NVFP4) {
            const qwen4::MultiGemvOutput ab_outs[2] = {
                {&g.in_a, static_cast<uint16_t*>(d_a.ptr), NV},
                {&g.in_b, static_cast<uint16_t*>(d_b.ptr), NV},
            };
            if (!check(qwen4::launch_gemv_multi(static_cast<const uint16_t*>(d_mixed.ptr), ab_outs,
                                                2, B, D, stream),
                       "bat_gdn_ab"))
              return false;
          } else {
            if (!check(launch_linear_prequant(
                           g.in_a, static_cast<const uint32_t*>(d_x_q4.ptr),
                           static_cast<const uint32_t*>(d_x_s4.ptr),
                           static_cast<const float*>(d_x_tok_sc.ptr),
                           static_cast<const uint16_t*>(d_mixed.ptr),
                           static_cast<uint16_t*>(d_a.ptr), B, NV, D, true),
                       "bat_gdn_a"))
              return false;
            if (!check(launch_linear_prequant(
                           g.in_b, static_cast<const uint32_t*>(d_x_q4.ptr),
                           static_cast<const uint32_t*>(d_x_s4.ptr),
                           static_cast<const float*>(d_x_tok_sc.ptr),
                           static_cast<const uint16_t*>(d_mixed.ptr),
                           static_cast<uint16_t*>(d_b.ptr), B, NV, D, true),
                       "bat_gdn_b"))
              return false;
          }
        } else if (!bat_mxf4) {
          const qwen4::MultiGemvOutput gdn_outs[4] = {
              {&g.in_qkv, static_cast<uint16_t*>(d_qkv.ptr), C_gdn},
              {&g.in_z, static_cast<uint16_t*>(d_z.ptr), NV * 128},
              {&g.in_a, static_cast<uint16_t*>(d_a.ptr), NV},
              {&g.in_b, static_cast<uint16_t*>(d_b.ptr), NV},
          };
          if (!check(qwen4::launch_gemv_multi(static_cast<const uint16_t*>(d_mixed.ptr), gdn_outs,
                                              4, B, D, stream),
                     "bat_gdn_in_all"))
            return false;
        } else {
          if (!check(launch_linear(g.in_qkv, static_cast<const uint16_t*>(d_mixed.ptr),
                                   static_cast<uint16_t*>(d_qkv.ptr), B, C_gdn, D, bat_mxf4),
                     "bat_gdn_qkv"))
            return false;
          if (!check(launch_linear(g.in_z, static_cast<const uint16_t*>(d_mixed.ptr),
                                   static_cast<uint16_t*>(d_z.ptr), B, NV * 128, D, bat_mxf4),
                     "bat_gdn_z"))
            return false;
          if (!check(launch_linear(g.in_a, static_cast<const uint16_t*>(d_mixed.ptr),
                                   static_cast<uint16_t*>(d_a.ptr), B, NV, D, bat_mxf4),
                     "bat_gdn_a"))
            return false;
          if (!check(launch_linear(g.in_b, static_cast<const uint16_t*>(d_mixed.ptr),
                                   static_cast<uint16_t*>(d_b.ptr), B, NV, D, bat_mxf4),
                     "bat_gdn_b"))
            return false;
        }
        if (!check(maybe_add_lora(g.qkv_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                  static_cast<uint16_t*>(d_qkv.ptr), B),
                   "bat_gdn_qkv_lora") ||
            !check(maybe_add_lora(g.z_lora, static_cast<const uint16_t*>(d_mixed.ptr),
                                  static_cast<uint16_t*>(d_z.ptr), B),
                   "bat_gdn_z_lora"))
          return false;
        if (!check(qwen4::launch_gdn_step_batched(
                       static_cast<const uint16_t*>(d_qkv.ptr),
                       static_cast<const uint16_t*>(d_z.ptr),
                       static_cast<const uint16_t*>(d_b.ptr),
                       static_cast<const uint16_t*>(d_a.ptr),
                       static_cast<uint16_t* const*>(d_bat_gdn_conv.ptr) + off, g.conv_w, g.a_log,
                       g.dt_bias, g.norm_w, eps,
                       static_cast<float* const*>(d_bat_gdn_state.ptr) + off,
                       static_cast<uint16_t*>(d_z.ptr), B, NK, NV, /*gate_sigmoid=*/1, g.flags,
                       stream),
                   "bat_gdn_step"))
          return false;
        if (!check(launch_linear(g.out_proj, static_cast<const uint16_t*>(d_z.ptr),
                                 static_cast<uint16_t*>(d_branch.ptr), B, D, NV * 128, bat_mxf4),
                   "bat_gdn_out") ||
            !check(maybe_add_lora(g.out_lora, static_cast<const uint16_t*>(d_z.ptr),
                                  static_cast<uint16_t*>(d_branch.ptr), B),
                   "bat_gdn_out_lora"))
          return false;
      }

      if (!check(qwen4::launch_hc_writeback(
                     static_cast<const uint16_t*>(d_h.ptr),
                     static_cast<const uint16_t*>(d_branch.ptr),
                     static_cast<const uint16_t*>(d_hc_inj.ptr), static_cast<uint16_t*>(d_h.ptr), B,
                     D, S, /*round_mid=*/0, stream),
                 "bat_attn_wb"))
        return false;
      if (bat_use_steering && steering_vecs[static_cast<size_t>(i)] != nullptr) {
        if (!check(qwen4::launch_steering_add_batched_bf16(
                       static_cast<uint16_t*>(d_h.ptr), steering_vecs[static_cast<size_t>(i)],
                       static_cast<const float*>(d_bat_steer_scale.ptr), B, D, S, stream),
                   "bat_steering_add"))
          return false;
      }

      if (!run_hc(lw.mlp_hc, B, body_err, /*prefill_mxf4=*/bat_mxf4, /*is_prefill=*/false)) {
        return false;
      }

      if (bat_prequant) {
        if (!check(qwen4::launch_quant_bf16_to_nvfp4(
                       static_cast<const uint16_t*>(d_mixed.ptr),
                       static_cast<uint32_t*>(d_x_q4.ptr), static_cast<uint32_t*>(d_x_s4.ptr),
                       static_cast<float*>(d_x_tok_sc.ptr), B, D, stream),
                   "bat_moe_prequant"))
          return false;
        if (!check(launch_linear_prequant(
                       lw.router, static_cast<const uint32_t*>(d_x_q4.ptr),
                       static_cast<const uint32_t*>(d_x_s4.ptr),
                       static_cast<const float*>(d_x_tok_sc.ptr),
                       static_cast<const uint16_t*>(d_mixed.ptr),
                       static_cast<uint16_t*>(d_router_log.ptr), B, E, D, true),
                   "bat_moe_router"))
          return false;
      } else {
        if (!check(launch_linear(lw.router, static_cast<const uint16_t*>(d_mixed.ptr),
                                 static_cast<uint16_t*>(d_router_log.ptr), B, E, D, bat_mxf4),
                   "bat_moe_router"))
          return false;
      }
      if (!check(qwen4::launch_moe_route(static_cast<const uint16_t*>(d_router_log.ptr),
                                         static_cast<int32_t*>(d_picks.ptr),
                                         static_cast<uint16_t*>(d_weights.ptr), B, E, top_k,
                                         stream,
                                         static_cast<uint32_t*>(d_bat_router_nonfinite.ptr)),
                 "bat_moe_route"))
        return false;
      if (bat_prequant) {
        if (!check(qwen4::launch_moe_nvfp4_prefill_mxf4_prequant(
                       static_cast<const uint32_t*>(d_x_q4.ptr),
                       static_cast<const uint32_t*>(d_x_s4.ptr),
                       static_cast<const float*>(d_x_tok_sc.ptr),
                       static_cast<const uint16_t*>(d_mixed.ptr),
                       static_cast<const int32_t*>(d_picks.ptr),
                       static_cast<const uint16_t*>(d_weights.ptr), lw.experts, lw.shared_gate,
                       lw.shared_up, lw.shared_down, lw.shared_expert_gate,
                       static_cast<uint16_t*>(d_branch.ptr), d_prefill_ws.ptr, B, D, MI, SI, top_k,
                       stream),
                   "bat_moe_mxf4_prequant"))
          return false;
      } else if (bat_mxf4) {
        if (!check(qwen4::launch_moe_nvfp4_prefill_mxf4(
                       static_cast<const uint16_t*>(d_mixed.ptr),
                       static_cast<const int32_t*>(d_picks.ptr),
                       static_cast<const uint16_t*>(d_weights.ptr), lw.experts, lw.shared_gate,
                       lw.shared_up, lw.shared_down, lw.shared_expert_gate,
                       static_cast<uint16_t*>(d_branch.ptr), d_prefill_ws.ptr, B, D, MI, SI, top_k,
                       stream),
                   "bat_moe_mxf4"))
          return false;
      } else {
        if (!check(qwen4::launch_moe_nvfp4_forward(
                       static_cast<const uint16_t*>(d_mixed.ptr),
                       static_cast<const int32_t*>(d_picks.ptr),
                       static_cast<const uint16_t*>(d_weights.ptr), lw.experts, lw.shared_gate,
                       lw.shared_up, lw.shared_down, lw.shared_expert_gate,
                       static_cast<uint16_t*>(d_branch.ptr), d_prefill_ws.ptr, B, D, MI, SI, top_k,
                       stream),
                   "bat_moe_forward"))
          return false;
      }
      if (!check(qwen4::launch_hc_writeback(
                     static_cast<const uint16_t*>(d_h.ptr),
                     static_cast<const uint16_t*>(d_branch.ptr),
                     static_cast<const uint16_t*>(d_hc_inj.ptr), static_cast<uint16_t*>(d_h.ptr), B,
                     D, S, /*round_mid=*/0, stream),
                 "bat_mlp_wb"))
        return false;
    }

      // 3. Readout + lm_head (B rows)
      if (!run_hc(readout_hc, B, body_err, /*prefill_mxf4=*/bat_mxf4, /*is_prefill=*/false)) {
        return false;
      }
      if (!enqueue_lm_head_readout(B, /*need_topm=*/any_sampled, body_err)) {
        return false;
      }
      return true;
    };

    static const bool disable_bat_graph = [] {
      const char* env = std::getenv("BLACKFOLD_NO_BAT_GRAPH");
      return env && env[0] == '1';
    }();
    const bool use_bat_graph = opts.use_cuda_graph && !disable_bat_graph;

    if (!use_bat_graph) {
      if (!enqueue_bat_body(active_max_pos, err)) {
        poisoned = true;
        return false;
      }
    } else {
      // Bucket QSA score grid so graphs cover all positions safely without wasted score CTAs:
      //   0: dense (active_max_pos + 1 <= budget -> skips qsa_score_kernel completely)
      //   1: sparse <= 16384
      //   2: sparse up to max_ctx (active_max_pos = -1)
      int qsa_bucket = 0;
      int graph_qsa_max_pos = 0;
      if (qsa_cfg.budget > 0 && active_max_pos + 1 > qsa_cfg.budget) {
        if (opts.max_ctx <= 16384 || active_max_pos < 16384) {
          qsa_bucket = 1;
          graph_qsa_max_pos = std::min(opts.max_ctx - 1, 16383);
        } else {
          qsa_bucket = 2;
          graph_qsa_max_pos = -1;
        }
      }
      const int gkey =
          (B << 4) | (qsa_bucket << 2) | (any_sampled ? 2 : 0) | (bat_use_steering ? 1 : 0);

      auto it = bat_decode_graphs.find(gkey);
      if (it == bat_decode_graphs.end()) {
        if (bat_decode_graphs.size() >= kMaxBatDecodeGraphs) {
          auto victim = bat_decode_graphs.begin();
          for (auto vit = bat_decode_graphs.begin(); vit != bat_decode_graphs.end(); ++vit) {
            if (vit->second.last_use < victim->second.last_use) victim = vit;
          }
          if (victim->second.exec || victim->second.graph) {
            (void)cudaStreamSynchronize(stream);
            if (victim->second.exec) cudaGraphExecDestroy(victim->second.exec);
            if (victim->second.graph) cudaGraphDestroy(victim->second.graph);
          }
          bat_decode_graphs.erase(victim);
        }
        it = bat_decode_graphs.emplace(gkey, BatchedDecodeGraph{}).first;
      }
      BatchedDecodeGraph& entry = it->second;
      entry.last_use = ++bat_graph_lru_clock;

      if (entry.exec != nullptr) {
        if (!check_ce(cudaGraphLaunch(entry.exec, stream), "bat_graph_launch")) {
          return false;
        }
      } else if (entry.capture_failed || entry.hits < 3) {
        // Warm up eagerly for 3 hits so transient tail-drain batch sizes never pay
        // one-time cudaGraphInstantiate latency, while steady batch sizes capture immediately.
        if (!enqueue_bat_body(entry.capture_failed ? active_max_pos : graph_qsa_max_pos, err)) {
          poisoned = true;
          return false;
        }
        if (!entry.capture_failed) ++entry.hits;
      } else {
        // One-time capture on 2nd encounter after eager warmup; sync preceding H2D copies first.
        if (!check_ce(cudaStreamSynchronize(stream), "bat_graph_precap_sync")) return false;
        cudaError_t cap_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
        if (cap_err == cudaSuccess) {
          std::string cap_body_err;
          const bool cap_ok = enqueue_bat_body(graph_qsa_max_pos, cap_body_err);
          cudaGraph_t g = nullptr;
          cudaError_t end_err = cudaStreamEndCapture(stream, &g);
          if (cap_ok && end_err == cudaSuccess && g != nullptr) {
            cudaGraphExec_t ge = nullptr;
            cudaError_t inst_err = cudaGraphInstantiate(&ge, g, 0);
            if (inst_err == cudaSuccess && ge != nullptr) {
              entry.graph = g;
              entry.exec = ge;
            } else {
              if (g) cudaGraphDestroy(g);
              (void)cudaGetLastError();
              entry.capture_failed = true;
            }
          } else {
            if (g) cudaGraphDestroy(g);
            (void)cudaGetLastError();
            entry.capture_failed = true;
          }
        } else {
          (void)cudaGetLastError();
          entry.capture_failed = true;
        }

        if (entry.exec != nullptr) {
          if (!check_ce(cudaGraphLaunch(entry.exec, stream), "bat_graph_launch")) {
            return false;
          }
        } else {
          if (!enqueue_bat_body(active_max_pos, err)) {
            poisoned = true;
            return false;
          }
        }
      }
    }
    if (any_sampled) {
      for (int r = 0; r < B; ++r) {
        if (samplings[r].temperature <= 0.0f) continue;
        const int sid = slot_ids[r];
        qwen4::SamplingConfig scfg{};
        scfg.temperature = samplings[r].temperature;
        scfg.top_p = samplings[r].top_p;
        scfg.top_k = samplings[r].top_k;
        scfg.presence_penalty = samplings[r].presence_penalty;
        scfg.seed = samplings[r].seed;
        scfg.step_idx = slot_pool[sid].step_idx;

        int32_t* out_tok_dev = static_cast<int32_t*>(d_argmax_id.ptr) + r;
        auto* seen_dev = static_cast<uint8_t*>(slot_gen_seen(sid).ptr);
        if (!check(qwen4::launch_spec_verify_sampled(
                       static_cast<const int32_t*>(d_lm_top_ids.ptr) +
                           static_cast<size_t>(r) * kSampleTopM,
                       static_cast<const float*>(d_lm_top_logits.ptr) +
                           static_cast<size_t>(r) * kSampleTopM,
                       kSampleTopM, static_cast<const int32_t*>(d_tokens.ptr) + r,
                       /*draft_probs=*/nullptr, /*block_size=*/1, scfg,
                       static_cast<int32_t*>(d_spec_out.ptr), stream, out_tok_dev, seen_dev, V),
                   "bat_spec_verify_sampled"))
          return false;
        if (!check(launch_mark_seen_token_one(seen_dev, out_tok_dev, V, stream),
                   "bat_mark_seen_token_one"))
          return false;
      }
    }

    if (!check_ce(cudaMemcpyAsync(h_bat_tok_out, d_argmax_id.ptr,
                                  static_cast<size_t>(B) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, stream),
                  "bat_d2h_tokens"))
      return false;
    if (!check_ce(cudaStreamSynchronize(stream), "bat_sync")) return false;

    out_tokens.resize(static_cast<size_t>(B));
    for (int r = 0; r < B; ++r) {
      const int sid = slot_ids[r];
      out_tokens[r] = static_cast<uint32_t>(h_bat_tok_out[r]);
      auto& sl = slot_pool[sid];
      sl.pos += 1;
      sl.ple_hist[0] = sl.ple_hist[1];
      sl.ple_hist[1] = static_cast<int32_t>(input_tokens[r]);
      if (samplings[r].temperature > 0.0f) {
        sl.step_idx += 1;
      }
      if (sl.spec_sam_cooldown > 0) {
        --sl.spec_sam_cooldown;
      }
      if (!sl.spec_history.empty()) {
        sl.spec_history.push_back(static_cast<int32_t>(out_tokens[r]));
      }
      if (dflash2_owner_slot == sid) {
        // decode_batch does not update DFlash2 context KV rings; invalidate ownership so a
        // subsequent B==1 return will never run DFlash2 against stale rings.
        dflash2_owner_slot = -1;
        dflash2_synced_pos = -1;
      }
      if (sid == 0) {
        pos = sl.pos;
        ple_state.hist[0] = sl.ple_hist[0];
        ple_state.hist[1] = sl.ple_hist[1];
        ple_hist_dirty = false;
      }
    }
    return true;
  }

  bool decode_single_slot_spec(int slot_id, uint32_t input_token, const SamplingParams& sampling,
                               int max_steps, uint32_t eos_token_id, uint32_t im_end_token_id,
                               std::vector<uint32_t>& out_tokens, std::string& err) {
    out_tokens.clear();
    if (!check_not_poisoned(err)) return false;
    if (slot_pool.empty() || slot_id < 0 || slot_id >= allocated_slots) {
      err = "invalid slot_id for decode_single_slot_spec";
      return false;
    }
    if (max_steps < 2) {
      return true;  // clean fallback to decode_batch
    }
    auto& sl = slot_pool[slot_id];
    if (sl.pos + 2 > opts.max_ctx) {
      return true;  // near max_ctx: clean fallback to decode_batch
    }

    const bool df_synced = (slot_id == 0 && dflash2_ready && dflash2_owner_slot == 0 &&
                            dflash2_synced_pos == sl.pos);
    const int max_sam_verify_k = std::max(0, max_verify_rows - 1);
    const bool sam_candidate =
        (opts.dual_sam && max_sam_verify_k >= 2 && slot_id < DualSamDrafter::kMaxSlots &&
         !sl.spec_history.empty() && static_cast<int>(sl.spec_history.size()) >= 4 &&
         sl.spec_history.back() == static_cast<int32_t>(input_token));

    if (!df_synced && !sam_candidate) {
      return true;  // clean fallback to decode_batch
    }

    const bool sampled = (sampling.temperature > 0.0f);
    qwen4::SamplingConfig scfg{};
    if (sampled) {
      scfg.temperature = sampling.temperature;
      scfg.top_p = sampling.top_p;
      scfg.top_k = sampling.top_k;
      scfg.presence_penalty = sampling.presence_penalty;
      scfg.seed = sampling.seed;
      scfg.step_idx = sl.step_idx;
    }

    // 1. Prompt-bounded Dual-SAM suffix bypass (exact greedy or 0-TV Dirac q=1.0 sampled).
    // Note: do NOT decrement sl.spec_sam_cooldown here; only decrement when a real speculative
    // round or decode_batch step actually runs so an empty fallback never burns cooldown.
    if (sl.spec_sam_cooldown == 0 && sam_candidate) {
      const int ctx_avail_k = opts.max_ctx - sl.pos - 1;
      const int sam_res_cap = std::min(max_sam_verify_k, ctx_avail_k);
      int req_k = std::min<int>(
          {sam_res_cap, static_cast<int>(opts.dual_sam_max_k), static_cast<int>(max_steps - 1)});
      if (sampled && sampling.temperature > 0.3f) {
        req_k = std::min(req_k, 16);
      }
      if (req_k >= 2) {
        if (static_cast<int>(spec_sam_draft_buf.size()) < req_k) {
          spec_sam_draft_buf.resize(static_cast<size_t>(req_k));
        }
        DualSamQueryResult sam_res{};
        const int32_t raw_k = sam_drafter.query_from_tail(
            slot_id, sl.spec_history.data(), static_cast<int32_t>(sl.spec_history.size()),
            opts.dual_sam_min_match, 64, req_k, sl.spec_prompt_len, spec_sam_draft_buf.data(),
            &sam_res);
        int32_t k = 0;
        while (k < raw_k) {
          const uint32_t dt = static_cast<uint32_t>(spec_sam_draft_buf[k]);
          if (dt == eos_token_id || dt == im_end_token_id) break;
          ++k;
        }
        if (k >= 2) {
          const size_t need_rt = static_cast<size_t>(std::max(max_verify_rows, k + 1));
          if (spec_round_toks.size() < need_rt) spec_round_toks.resize(need_rt);

          SlotBindGuard guard(this, slot_id);
          const float prev_steer = active_steering_scale;
          active_steering_scale = sampling.steering_scale;
          struct SteerReset {
            float& dst;
            float prev;
            ~SteerReset() { dst = prev; }
          } steer_guard{active_steering_scale, prev_steer};

          int acc = 0;
          if (!run_sam_verify_round(input_token, spec_sam_draft_buf.data(), k,
                                    sampled ? &scfg : nullptr, acc, spec_round_toks.data(), err,
                                    /*update_dflash2=*/df_synced)) {
            if (dflash2_owner_slot == slot_id) {
              dflash2_owner_slot = -1;
              dflash2_synced_pos = -1;
            }
            return false;
          }
          // Sync authoritative device d_ple_hist2 back to host before SlotBindGuard destructs.
          if (!sync_ple_hist_from_dev(err)) {
            if (dflash2_owner_slot == slot_id) {
              dflash2_owner_slot = -1;
              dflash2_synced_pos = -1;
            }
            return false;
          }
          bool hit_stop_in_window = false;
          for (int i = 0; i < acc; ++i) {
            const uint32_t t = static_cast<uint32_t>(spec_round_toks[i]);
            if (t == eos_token_id || t == im_end_token_id) {
              hit_stop_in_window = true;
              break;
            }
          }
          if (df_synced) {
            if (hit_stop_in_window) {
              dflash2_owner_slot = -1;
              dflash2_synced_pos = -1;
            } else {
              dflash2_synced_pos = pos;
            }
          }
          if (sampled) {
            sl.step_idx += static_cast<uint64_t>(acc);
          }
          if (acc < 2) {
            sl.spec_sam_cooldown = 4;
          }
          out_tokens.reserve(static_cast<size_t>(acc));
          for (int i = 0; i < acc; ++i) {
            const uint32_t t = static_cast<uint32_t>(spec_round_toks[i]);
            out_tokens.push_back(t);
            sl.spec_history.push_back(static_cast<int32_t>(t));
          }
          return true;
        }
      }
    }

    // 2. DFlash2 speculative round (slot 0 only, when DFlash2 KV rings are 100% synced).
    if (!df_synced) {
      return true;  // clean fallback to decode_batch
    }

    if (sl.spec_cur_w <= 0) {
      sl.spec_cur_w = draft_block;
      sl.spec_ewma_acc = static_cast<double>(draft_block) * 0.5;
    }
    int step_w = 0;
    if (max_steps >= sl.spec_cur_w) {
      step_w = sl.spec_cur_w;
    } else if (max_steps >= 4 && sl.spec_cur_w > 4) {
      step_w = 4;
    }
    if (step_w < 2 || sl.pos + step_w > opts.max_ctx) {
      return true;  // final 1-3 tokens or near max_ctx: clean fallback to decode_batch
    }

    const size_t need_rt = static_cast<size_t>(std::max(max_verify_rows, step_w));
    if (spec_round_toks.size() < need_rt) spec_round_toks.resize(need_rt);

    SlotBindGuard guard(this, slot_id);
    const float prev_steer = active_steering_scale;
    active_steering_scale = sampling.steering_scale;
    struct SteerReset {
      float& dst;
      float prev;
      ~SteerReset() { dst = prev; }
    } steer_guard{active_steering_scale, prev_steer};

    // Always refresh d_anchor via 4-byte async H2D so prior prefill/sampling on another slot can
    // never leave a stale anchor token on device.
    *h_tok_in = static_cast<int32_t>(input_token);
    cudaError_t ce_anchor = cudaMemcpyAsync(d_anchor.ptr, h_tok_in, sizeof(int32_t),
                                            cudaMemcpyHostToDevice, stream);
    if (ce_anchor != cudaSuccess) {
      poisoned = true;
      dflash2_owner_slot = -1;
      dflash2_synced_pos = -1;
      err = std::string("cudaMemcpyAsync(d_anchor) failed: ") + cudaGetErrorString(ce_anchor);
      return false;
    }

    int acc = 0;
    if (sampled) {
      if (!run_dflash2_sampled_round(step_w, scfg, acc, spec_round_toks.data(), err)) {
        dflash2_owner_slot = -1;
        dflash2_synced_pos = -1;
        return false;
      }
      sl.step_idx += static_cast<uint64_t>(acc);
    } else {
      if (!run_spec_round_once(step_w, acc, spec_round_toks.data(), err)) {
        dflash2_owner_slot = -1;
        dflash2_synced_pos = -1;
        return false;
      }
    }

    // Read authoritative device d_ple_hist2 back into host ple_state.hist before SlotBindGuard
    // destructs and copies ple_state.hist -> sl.ple_hist, guaranteeing bit-exact PLE history on
    // any subsequent transition to decode_batch().
    if (ple_hist_dirty) {
      if (!sync_ple_hist_from_dev(err)) {
        dflash2_owner_slot = -1;
        dflash2_synced_pos = -1;
        return false;
      }
    }

    if (sl.spec_sam_cooldown > 0) {
      --sl.spec_sam_cooldown;
    }

    bool hit_stop_in_window = false;
    for (int i = 0; i < acc; ++i) {
      const uint32_t t = static_cast<uint32_t>(spec_round_toks[i]);
      if (t == eos_token_id || t == im_end_token_id) {
        hit_stop_in_window = true;
        break;
      }
    }
    if (hit_stop_in_window) {
      dflash2_owner_slot = -1;
      dflash2_synced_pos = -1;
    } else {
      dflash2_synced_pos = pos;
    }

    const bool can_adapt =
        opts.adaptive_w && draft_block > 4 && (sampled || spec_graph_exec_w4 != nullptr);
    if (can_adapt && step_w == sl.spec_cur_w) {
      sl.spec_ewma_acc = 0.6 * static_cast<double>(acc) + 0.4 * sl.spec_ewma_acc;
      if (sl.spec_cur_w == draft_block && sl.spec_ewma_acc < 2.6) {
        sl.spec_cur_w = 4;
      } else if (sl.spec_cur_w == 4 && acc == 4) {
        sl.spec_cur_w = draft_block;
        sl.spec_ewma_acc = 4.0;
      }
    }

    out_tokens.reserve(static_cast<size_t>(acc));
    for (int i = 0; i < acc; ++i) {
      const uint32_t t = static_cast<uint32_t>(spec_round_toks[i]);
      out_tokens.push_back(t);
      if (!sl.spec_history.empty()) {
        sl.spec_history.push_back(static_cast<int32_t>(t));
      }
    }
    return true;
  }

  void ensure_device() const noexcept {
    if (opts.device_id != 0) cudaSetDevice(opts.device_id);
  }

  class Qwen4BatchedBackend final : public IBatchedModelBackend {
   public:
    explicit Qwen4BatchedBackend(Impl* owner) : owner_(owner) {}
    int max_slots() const noexcept override { return owner_->allocated_slots; }
    int max_ctx() const noexcept override { return owner_->opts.max_ctx; }
    bool prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                      const SamplingParams& sampling, uint32_t& first_token,
                      std::string& err) override {
      owner_->ensure_device();
      return owner_->prefill_slot(slot_id, prompt_tokens, sampling, first_token, err);
    }
    bool supports_chunked_prefill() const noexcept override { return true; }
    bool begin_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                            int& start_offset, std::string& err) override {
      owner_->ensure_device();
      return owner_->begin_prefill_slot(slot_id, prompt_tokens, start_offset, err);
    }
    bool step_prefill_slot(int slot_id, const std::vector<uint32_t>& prompt_tokens,
                           const SamplingParams& sampling, int& offset, bool& done,
                           uint32_t& first_token, std::string& err) override {
      owner_->ensure_device();
      return owner_->step_prefill_slot(slot_id, prompt_tokens, sampling, offset, done, first_token,
                                       err);
    }
    bool decode_batch(const std::vector<int>& slot_ids,
                      const std::vector<uint32_t>& input_tokens,
                      const std::vector<SamplingParams>& samplings,
                      std::vector<uint32_t>& out_tokens, std::string& err) override {
      owner_->ensure_device();
      return owner_->decode_batch(slot_ids, input_tokens, samplings, out_tokens, err);
    }
    bool supports_single_slot_spec() const noexcept override {
      return owner_->dflash2_ready ||
             (owner_->opts.dual_sam && owner_->max_verify_rows >= 3);
    }
    bool decode_single_slot_spec(int slot_id, uint32_t input_token,
                                 const SamplingParams& sampling, int max_steps,
                                 uint32_t eos_token_id, uint32_t im_end_token_id,
                                 std::vector<uint32_t>& out_tokens, std::string& err) override {
      owner_->ensure_device();
      return owner_->decode_single_slot_spec(slot_id, input_token, sampling, max_steps,
                                             eos_token_id, im_end_token_id, out_tokens, err);
    }
    void release_slot(int slot_id) override {
      owner_->ensure_device();
      owner_->release_slot(slot_id);
    }
    bool recover(std::string& err) override {
      owner_->ensure_device();
      owner_->reset();
      if (owner_->poisoned) {
        err = "CUDA stream sync failed during backend recovery";
        return false;
      }
      return true;
    }

   private:
    Impl* owner_;
  };

  void init_batched_backend() {
    batched_backend_ptr = std::make_unique<Qwen4BatchedBackend>(this);
  }
};

Qwen4Engine::Qwen4Engine() : impl_(std::make_unique<Impl>()) {}
Qwen4Engine::~Qwen4Engine() = default;

bool Qwen4Engine::load(const std::string& model_dir, const Qwen4EngineOptions& opts,
                       std::string& err) {
  return impl_->load(model_dir, opts, err);
}

void Qwen4Engine::reset() {
  impl_->ensure_device();
  impl_->reset();
}

bool Qwen4Engine::prefill(const std::vector<uint32_t>& tokens, uint32_t& next_token,
                          std::string& err) {
  impl_->ensure_device();
  impl_->invalidate_slot0_donor();
  return impl_->prefill_internal(tokens, next_token, err, /*need_topm=*/false);
}

bool Qwen4Engine::decode_step(uint32_t token_id, uint32_t& next_token, std::string& err) {
  impl_->ensure_device();
  impl_->invalidate_slot0_donor();
  return impl_->decode_one(token_id, next_token, err);
}

bool Qwen4Engine::generate_greedy(const std::vector<uint32_t>& prompt_tokens, int max_new_tokens,
                                  const std::function<bool(uint32_t)>& on_token,
                                  std::vector<uint32_t>& generated, std::string& err) {
  impl_->ensure_device();
  impl_->invalidate_slot0_donor();
  impl_->clear_router_quarantine();
  generated.clear();
  if (max_new_tokens <= 0) return true;

  uint32_t tok = 0;
  if (!prefill(prompt_tokens, tok, err)) return false;
  return impl_->run_decode_loop(prompt_tokens, tok, max_new_tokens, /*sampling=*/nullptr, on_token,
                                generated, err);
}

bool Qwen4Engine::generate_sampled(const std::vector<uint32_t>& prompt_tokens, int max_new_tokens,
                                   const SamplingParams& sampling,
                                   const std::function<bool(uint32_t)>& on_token,
                                   std::vector<uint32_t>& generated, std::string& err) {
  impl_->ensure_device();
  impl_->invalidate_slot0_donor();
  impl_->clear_router_quarantine();
  const float prev_steer = impl_->active_steering_scale;
  impl_->active_steering_scale = sampling.steering_scale;
  struct SteerScope {
    float& dst;
    float prev;
    ~SteerScope() { dst = prev; }
  } steer_scope{impl_->active_steering_scale, prev_steer};

  if (sampling.temperature <= 0.0f) {
    return generate_greedy(prompt_tokens, max_new_tokens, on_token, generated, err);
  }
  generated.clear();
  if (max_new_tokens <= 0) return true;

  uint32_t greedy_tok = 0;
  if (!impl_->prefill_internal(prompt_tokens, greedy_tok, err, /*need_topm=*/true)) return false;

  qwen4::SamplingConfig scfg{};
  scfg.temperature = sampling.temperature;
  scfg.top_p = sampling.top_p;
  scfg.top_k = sampling.top_k;
  scfg.presence_penalty = sampling.presence_penalty;
  scfg.seed = sampling.seed;
  scfg.step_idx = 0;

  uint32_t tok = greedy_tok;
  if (!impl_->sample_from_last_topm(static_cast<int32_t>(prompt_tokens.back()), scfg, tok, err)) {
    return false;
  }
  return impl_->run_decode_loop(prompt_tokens, tok, max_new_tokens, &sampling, on_token, generated,
                                err);
}

bool Qwen4Engine::has_vision() const { return impl_->vision.is_loaded(); }

bool Qwen4Engine::encode_image(const uint8_t* data, size_t len, EncodedImage& out,
                               std::string& err) {
  if (!impl_->vision.is_loaded()) {
    err = "vision encoder not loaded";
    return false;
  }
  return impl_->vision.encode_image_bytes(data, len, out, err);
}

bool Qwen4Engine::prefill_multimodal(const std::vector<uint32_t>& tokens,
                                     const std::vector<int32_t>& vis_slot_idx,
                                     const std::vector<uint16_t>& vis_embeds_bf16,
                                     const std::vector<int32_t>& mrope_pos_3d,
                                     int32_t post_prefill_rope_delta, uint32_t& next_token,
                                     std::string& err) {
  return impl_->prefill_multimodal_internal(tokens, vis_slot_idx, vis_embeds_bf16, mrope_pos_3d,
                                            post_prefill_rope_delta, next_token, err,
                                            /*need_topm=*/false);
}

bool Qwen4Engine::generate_greedy_multimodal(const std::vector<uint32_t>& prompt_tokens,
                                             const std::vector<int32_t>& vis_slot_idx,
                                             const std::vector<uint16_t>& vis_embeds_bf16,
                                             const std::vector<int32_t>& mrope_pos_3d,
                                             int32_t post_prefill_rope_delta, int max_new_tokens,
                                             const std::function<bool(uint32_t)>& on_token,
                                             std::vector<uint32_t>& generated, std::string& err) {
  impl_->ensure_device();
  impl_->clear_router_quarantine();
  generated.clear();
  if (max_new_tokens <= 0) return true;

  uint32_t tok = 0;
  if (!prefill_multimodal(prompt_tokens, vis_slot_idx, vis_embeds_bf16, mrope_pos_3d,
                          post_prefill_rope_delta, tok, err)) {
    return false;
  }
  return impl_->run_decode_loop(prompt_tokens, tok, max_new_tokens, /*sampling=*/nullptr, on_token,
                                generated, err, /*allow_live_track=*/false);
}

bool Qwen4Engine::generate_sampled_multimodal(const std::vector<uint32_t>& prompt_tokens,
                                              const std::vector<int32_t>& vis_slot_idx,
                                              const std::vector<uint16_t>& vis_embeds_bf16,
                                              const std::vector<int32_t>& mrope_pos_3d,
                                              int32_t post_prefill_rope_delta, int max_new_tokens,
                                              const SamplingParams& sampling,
                                              const std::function<bool(uint32_t)>& on_token,
                                              std::vector<uint32_t>& generated, std::string& err) {
  impl_->ensure_device();
  impl_->clear_router_quarantine();
  const float prev_steer = impl_->active_steering_scale;
  impl_->active_steering_scale = sampling.steering_scale;
  struct SteerScope {
    float& dst;
    float prev;
    ~SteerScope() { dst = prev; }
  } steer_scope{impl_->active_steering_scale, prev_steer};

  if (sampling.temperature <= 0.0f) {
    return generate_greedy_multimodal(prompt_tokens, vis_slot_idx, vis_embeds_bf16, mrope_pos_3d,
                                      post_prefill_rope_delta, max_new_tokens, on_token, generated,
                                      err);
  }
  generated.clear();
  if (max_new_tokens <= 0) return true;

  uint32_t greedy_tok = 0;
  if (!impl_->prefill_multimodal_internal(prompt_tokens, vis_slot_idx, vis_embeds_bf16,
                                          mrope_pos_3d, post_prefill_rope_delta, greedy_tok, err,
                                          /*need_topm=*/true)) {
    return false;
  }

  qwen4::SamplingConfig scfg{};
  scfg.temperature = sampling.temperature;
  scfg.top_p = sampling.top_p;
  scfg.top_k = sampling.top_k;
  scfg.presence_penalty = sampling.presence_penalty;
  scfg.seed = sampling.seed;
  scfg.step_idx = 0;

  uint32_t tok = greedy_tok;
  if (!impl_->sample_from_last_topm(static_cast<int32_t>(prompt_tokens.back()), scfg, tok, err)) {
    return false;
  }
  return impl_->run_decode_loop(prompt_tokens, tok, max_new_tokens, &sampling, on_token, generated,
                                err, /*allow_live_track=*/false);
}

const Qwen4Stats& Qwen4Engine::stats() const { return impl_->stats; }
int Qwen4Engine::vocab_size() const { return static_cast<int>(impl_->cfg.vocab_size); }
int Qwen4Engine::eos_token_id() const {
  return static_cast<int>(impl_->cfg.eos_token_id >= 0 ? impl_->cfg.eos_token_id : 248044);
}
int Qwen4Engine::top_k() const { return impl_->top_k; }
int Qwen4Engine::max_slots() const { return impl_->allocated_slots; }
IBatchedModelBackend* Qwen4Engine::batched_backend() { return impl_->batched_backend_ptr.get(); }

}  // namespace bf
