// Portable host & GPU hardware probing and auto-tuning helpers.
//
// Keeps DGX Spark (GB10: 48 SMs, 24 MiB L2, 128 GB unified memory, 20-core Grace)
// at its proven L2-resident defaults while scaling up prefill chunking, GDN macro-waves,
// host-RAM Tier-2 prefix caching, and CPU worker threads on discrete Blackwell workstations
// (e.g., RTX PRO 6000: 188 SMs, 128 MiB L2, 96 GB GDDR7, 256-512+ GB host RAM, 32-128 threads).
// Zero CUDA headers required — 100% testable on non-CUDA hosts as well.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <thread>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace bf {

struct GpuProfile {
  int cc_major = 0;
  int cc_minor = 0;
  int sm_count = 0;
  int l2_bytes = 0;
  size_t vram_bytes = 0;
  bool integrated = false;  // true on unified-memory SoCs like GB10
};

inline size_t detect_host_ram_bytes() noexcept {
#if defined(__linux__)
  const long pages = ::sysconf(_SC_PHYS_PAGES);
  const long page_sz = ::sysconf(_SC_PAGESIZE);
  if (pages > 0 && page_sz > 0) {
    return static_cast<size_t>(pages) * static_cast<size_t>(page_sz);
  }
  return 0;
#elif defined(__APPLE__)
  uint64_t mem = 0;
  size_t len = sizeof(mem);
  if (::sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) {
    return static_cast<size_t>(mem);
  }
  return 0;
#else
  return 0;
#endif
}

inline int detect_cpu_threads() noexcept {
  const unsigned hw = std::thread::hardware_concurrency();
  return hw > 0 ? static_cast<int>(hw) : 4;
}

// Sizes GDN Tensor-Core prefill macro-wave chunk count to stay L2-resident while saturating SMs:
//   8 chunks  (512 tok/wave,  ~21 MiB ws) -> <= 47 MiB L2 (GB10 24 MiB L2)
//   16 chunks (1024 tok/wave, ~42 MiB ws) -> 48..79 MiB L2 (Ada/Hopper/RTX 5090)
//   32 chunks (2048 tok/wave, ~84 MiB ws) -> >= 80 MiB L2 (RTX PRO 6000 128 MiB L2: 1024 CTAs)
inline int auto_gdn_macro_chunks(int l2_bytes) noexcept {
  constexpr int kMiB = 1024 * 1024;
  if (l2_bytes >= 80 * kMiB) return 32;
  if (l2_bytes >= 48 * kMiB) return 16;
  return 8;
}

// Hardware-aware prefill chunk size (amortizes 256-expert MoE weight reloads on high-SM discrete GPUs).
// At 8192 rows with 256 experts (top_k=8), average occupancy jumps from ~64 to ~256 tokens/expert.
inline int auto_prefill_chunk(const GpuProfile& gpu, int max_ctx) noexcept {
  constexpr size_t kGiB = size_t{1} << 30;
  int chunk = 2048;
  if (!gpu.integrated && gpu.cc_major >= 12 && gpu.sm_count >= 100 && gpu.vram_bytes >= 64 * kGiB) {
    chunk = 8192;
  } else if (!gpu.integrated && gpu.sm_count >= 80 && gpu.vram_bytes >= 40 * kGiB) {
    chunk = 4096;
  } else if (!gpu.integrated && gpu.vram_bytes > 0 && gpu.vram_bytes <= 10 * kGiB) {
    chunk = 512;
  } else if (!gpu.integrated && gpu.vram_bytes > 0 && gpu.vram_bytes <= 24 * kGiB) {
    chunk = 1024;
  }
  if (max_ctx > 0 && chunk > max_ctx) {
    chunk = std::max(1, max_ctx);
  }
  return chunk;
}

// QSA prefill workspace soft caps (scales cleanly with large discrete VRAM without risking OOM on GB10).
inline size_t auto_qsa_ws_cap_bytes(const GpuProfile& gpu) noexcept {
  constexpr size_t kMiB = size_t{1} << 20;
  constexpr size_t kGiB = size_t{1} << 30;
  if (!gpu.integrated && gpu.vram_bytes >= 64 * kGiB) {
    return 256 * kMiB;
  }
  if (!gpu.integrated && gpu.vram_bytes > 0 && gpu.vram_bytes <= 10 * kGiB) {
    return 32 * kMiB;
  }
  return 128 * kMiB;
}

inline size_t auto_qsa_tc_ws_cap_bytes(const GpuProfile& gpu) noexcept {
  constexpr size_t kMiB = size_t{1} << 20;
  constexpr size_t kGiB = size_t{1} << 30;
  if (!gpu.integrated && gpu.vram_bytes >= 64 * kGiB) {
    return 512 * kMiB;
  }
  if (!gpu.integrated && gpu.vram_bytes > 0 && gpu.vram_bytes <= 10 * kGiB) {
    return 64 * kMiB;
  }
  return 256 * kMiB;
}

// Tier-2 Host-RAM prefix snapshot cache sizing.
// On discrete high-RAM workstations (e.g., RTX PRO 6000 + 256-512 GB RAM), uses up to 25% of host
// RAM (clamped to [4 GiB, 64 GiB], 256 LRU entries) so dozens of concurrent users/sessions retain
// hot multi-turn prefixes in RAM with fast pinned PCIe Gen5 restore.
// On unified-memory SoCs (GB10), stays conservative (2 GiB / 8 entries) to avoid competing with VRAM.
inline void auto_prefix_cache_budget(size_t host_ram_bytes, const GpuProfile& gpu,
                                     size_t& out_max_bytes, size_t& out_max_entries) noexcept {
  constexpr size_t kGiB = size_t{1} << 30;
  if (gpu.integrated) {
    out_max_bytes = 2 * kGiB;
    out_max_entries = 8;
    return;
  }
  if (host_ram_bytes >= 64 * kGiB) {
    out_max_bytes = std::clamp(host_ram_bytes / 4, 4 * kGiB, 64 * kGiB);
    out_max_entries = 256;
    return;
  }
  if (host_ram_bytes >= 16 * kGiB) {
    out_max_bytes = std::clamp(host_ram_bytes / 8, 2 * kGiB, 8 * kGiB);
    out_max_entries = 32;
    return;
  }
  out_max_bytes = 2 * kGiB;
  out_max_entries = 8;
}

// Maximum single prefix snapshot size allowed in host RAM.
inline size_t auto_max_single_snapshot_bytes(size_t max_mem_bytes, bool integrated) noexcept {
  constexpr size_t kGiB = size_t{1} << 30;
  if (integrated || max_mem_bytes <= 8 * kGiB) {
    return 4 * kGiB;
  }
  return std::clamp(max_mem_bytes / 2, 4 * kGiB, 16 * kGiB);
}

// CPU thread count for parallel safetensors staging, online quantization, and PCA factorization.
inline int auto_upload_threads(int cpu_threads, bool integrated) noexcept {
  if (cpu_threads <= 0) cpu_threads = 8;
  if (integrated) {
    // On GB10 (20-core Grace with 10 P-cores), keep 8 threads matching P-core budget.
    return std::clamp(cpu_threads / 2, 4, 10);
  }
  // On discrete EPYC/Xeon/Threadripper workstations, scale up to 32 threads.
  return std::clamp(cpu_threads / 2, 8, 32);
}

// Checkpoint slot count for in-place KV prefix trackers (DeepSeek-V4.1, GLM-5.3, Inkling-2).
// Each checkpoint stores only recurrent/conv/ring state (~30-120 MiB), not full KV arrays.
inline size_t auto_kv_checkpoint_slots(size_t host_ram_bytes) noexcept {
  constexpr size_t kGiB = size_t{1} << 30;
  if (host_ram_bytes >= 220 * kGiB) return 32;
  if (host_ram_bytes >= 96 * kGiB) return 16;
  return 8;
}

}  // namespace bf
