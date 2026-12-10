#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct CUstream_st;

namespace bf::dsv41 {

using Stream = CUstream_st*;

// Simple framed TCP link between TP Rank 0 (master/listener) and TP Rank 1 (follower/connector).
class Dsv41Link {
 public:
  Dsv41Link() = default;
  ~Dsv41Link();
  Dsv41Link(const Dsv41Link&) = delete;
  Dsv41Link& operator=(const Dsv41Link&) = delete;

  bool open(const std::string& master_host, uint16_t port, uint32_t rank, std::string& err);
  void close();
  bool is_open() const { return fd_ >= 0; }

  bool send_all(const void* data, size_t len, std::string& err);
  bool recv_all(void* data, size_t len, std::string& err);

  // Send/receive a length-prefixed frame (u32le len + bytes).
  bool send_msg(const void* data, size_t len, std::string& err);
  bool recv_msg(std::vector<uint8_t>& out, std::string& err);

 private:
  int fd_ = -1;
};

struct RdmaSettings {
  std::vector<std::string> devices;  // e.g. {"rocep1s0f1"} or {"rocep1s0f1", "roceP2p1s0f1"}
  int gid_index = -1;                // -1 = auto-detect RoCE v2 GID per HCA (prefers IPv4, else link-local v2)
  uint32_t slots = 4;
  size_t max_bytes = 4456448;  // 4.25 MiB (fits 16-row logits half, multiple of 64)
  uint32_t stage_blocks = 16;
  uint32_t collect_blocks = 48;
  uint32_t collect_grain = 4;
  bool pdl = true;
  bool own_early = true;
  bool unroll = true;
  bool fence = true;
};

// CUDA kernel launchers (implemented in kernels/cuda/dsv41_rdma.cu).
int launch_rdma_stage(const void* src, int n4, void* send_ring, uint64_t* sizes, uint64_t* doorbell,
                      const uint64_t* sent, uint64_t* seq, int slots, uint64_t max_bytes,
                      uint64_t* probe, const uint64_t* abort_word, uint32_t* staged, int fence_mode,
                      void* own_dst, int own_row4, int64_t own_stride4, int stage_blocks, bool pdl,
                      Stream stream);

int launch_rdma_collect(const void* own, void* dst, int n4, const void* recv_ring,
                        const uint64_t* flags, const uint64_t* seq, int rank, int world, int slots,
                        uint64_t max_bytes, uint64_t* probe, const uint64_t* abort_word,
                        int skip_own, int unroll, uint32_t collect_blocks, uint32_t collect_grain,
                        bool pdl, Stream stream);

// Pure libibverbs + CUDA coherent-memory single/dual-rail RoCEv2 AllGather ring for TP=2.
// CUDA-Graph capturable for single-slot payloads (<= max_bytes) and automatically chunks
// larger prefill payloads over the same RDMA ring (zero NCCL dependency!).
class Dsv41RdmaRing {
 public:
  Dsv41RdmaRing();
  ~Dsv41RdmaRing();
  Dsv41RdmaRing(const Dsv41RdmaRing&) = delete;
  Dsv41RdmaRing& operator=(const Dsv41RdmaRing&) = delete;

  bool init_and_connect(Dsv41Link& link, uint32_t rank, uint32_t world, const RdmaSettings& cfg,
                        std::string& err);
  void shutdown();
  void abort(const std::string& reason);
  bool failed() const;
  std::string failure_reason() const;

  // All-gather `count_f32` fp32 elements per rank from `src_dev` into `dst_dev` ([world, count_f32]).
  // `count_f32` must be a multiple of 4 (16-byte float4 units).
  // For count_f32 * 4 <= max_bytes, executes as a single CUDA-Graph-safe stage+collect pair!
  // For larger prefill payloads, automatically chunks across multiple RDMA ring ops (eager).
  bool all_gather_f32(uint64_t src_dev, uint64_t dst_dev, size_t count_f32, Stream stream,
                      std::string& err);

  uint32_t num_rails() const;
  size_t max_slot_bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bf::dsv41
