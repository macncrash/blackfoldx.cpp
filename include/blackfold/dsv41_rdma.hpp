#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct CUstream_st;

namespace bf::dsv41 {

using Stream = CUstream_st*;

// Async-signal-safe stop flag polled by Dsv41Link / Dsv41MeshLink recv loops on EINTR so
// TP follower ranks exit immediately on SIGTERM/SIGINT instead of hanging until SIGKILL.
void request_tp_stop() noexcept;
bool tp_stop_requested() noexcept;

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

// Star-topology TCP control plane for arbitrary world=2..8 (Rank 0 <-> Ranks 1..world-1).
class Dsv41MeshLink {
 public:
  Dsv41MeshLink() = default;
  ~Dsv41MeshLink();
  Dsv41MeshLink(const Dsv41MeshLink&) = delete;
  Dsv41MeshLink& operator=(const Dsv41MeshLink&) = delete;

  bool open(const std::string& master_host, uint16_t port, uint32_t rank, uint32_t world,
            std::string& err);
  void close();
  bool is_open() const { return open_; }
  uint32_t rank() const { return rank_; }
  uint32_t world() const { return world_; }

  // Rank 0 broadcasts `len` bytes to all followers; followers receive `len` bytes from Rank 0.
  bool broadcast(void* data, size_t len, std::string& err);
  // All-gather fixed-size `elem_bytes` per rank into `all_out` ([world * elem_bytes]).
  bool all_gather(const void* local_in, void* all_out, size_t elem_bytes, std::string& err);
  bool barrier(std::string& err);

 private:
  uint32_t rank_ = 0;
  uint32_t world_ = 1;
  bool open_ = false;
  int master_fd_ = -1;              // used by ranks 1..world-1
  std::vector<int> follower_fds_;   // indexed by peer rank [0..world-1], used by rank 0
};

struct RdmaSettings {
  std::vector<std::string> devices;  // e.g. {"rocep1s0f1"} or {"rocep1s0f1", "roceP2p1s0f1"}
  int gid_index = -1;                // -1 = auto-detect RoCE v2 GID per HCA (prefers IPv4, else link-local v2)
  uint32_t slots = 8;
  size_t max_bytes = 16777216;  // 16 MiB/slot x 8 slots: 2MB hugepage friendly, supports 8/16 MiB pipelined RS+AG stripes
  uint32_t qps_per_peer = 2;    // multi-QP striping per peer per rail (1..4)
  size_t qp_stripe_min_bytes = 65536;  // >= 64 KiB/rail stripes across QPs; small decode stays 1-QP
  uint32_t credit_window = 0;   // max in-flight send WQEs per rail before CQ drain (0 = auto 64)
  uint32_t overlap_blocks = 48; // SM block cap on comm_stream (full 48 SMs w/ nanosleep yields)
  uint32_t stage_blocks = 48;
  uint32_t collect_blocks = 48;
  uint32_t collect_grain = 4;
  bool pdl = true;
  bool own_early = true;
  bool unroll = true;
  bool fence = true;
};

constexpr uint64_t kRdmaScatterFlag = 1ull << 63;
constexpr uint64_t kRdmaSingleRailFlag = 1ull << 62;

namespace rdma_detail {

constexpr uint32_t kMaxQpsPerPeer = 4;
constexpr uint32_t kImmSeqBits = 28;
constexpr uint64_t kImmSeqMask = (1ull << kImmSeqBits) - 1ull;

inline uint32_t encode_imm_host(uint64_t q, uint32_t k_qps) noexcept {
  return ((k_qps & 0xFu) << kImmSeqBits) | static_cast<uint32_t>(q & kImmSeqMask);
}

inline std::pair<uint64_t, uint32_t> decode_imm_host(uint64_t ref_q, uint32_t raw) noexcept {
  const uint32_t k_qps = (raw >> kImmSeqBits) & 0xFu;
  const uint32_t imm28 = raw & static_cast<uint32_t>(kImmSeqMask);
  const uint64_t half = 1ull << (kImmSeqBits - 1);
  int64_t diff = static_cast<int64_t>((imm28 - (ref_q & kImmSeqMask)) & kImmSeqMask);
  if (diff >= static_cast<int64_t>(half)) diff -= static_cast<int64_t>(1ull << kImmSeqBits);
  return {static_cast<uint64_t>(static_cast<int64_t>(ref_q) + diff), k_qps};
}

inline std::pair<uint64_t, uint64_t> split_part_16(uint64_t n, uint32_t parts,
                                                   uint32_t idx) noexcept {
  if (parts <= 1) return {0ull, n};
  const uint64_t unit = (n / 16ull / parts) * 16ull;
  const uint64_t off = unit * idx;
  const uint64_t len = (idx == parts - 1) ? (n - off) : unit;
  return {off, len};
}

inline uint32_t select_active_qps(uint64_t rail_len, uint32_t max_qps,
                                  uint64_t min_stripe_bytes) noexcept {
  if (max_qps <= 1 || rail_len < min_stripe_bytes || rail_len < 32ull) return 1u;
  const uint32_t capped = max_qps > kMaxQpsPerPeer ? kMaxQpsPerPeer : max_qps;
  const uint64_t by_align = rail_len / 16ull;
  const uint32_t n = (by_align < capped) ? static_cast<uint32_t>(by_align) : capped;
  return n >= 1u ? n : 1u;
}

}  // namespace rdma_detail

// CUDA kernel launchers (implemented in kernels/cuda/dsv41_rdma.cu).
int launch_rdma_stage(const void* src, int n4, void* send_ring, uint64_t* sizes, uint64_t* doorbell,
                      const uint64_t* sent, uint64_t* seq, int rank, int world, int slots,
                      uint64_t max_bytes, uint64_t* probe, const uint64_t* abort_word,
                      uint32_t* staged, int fence_mode, void* own_dst, int own_row4,
                      int64_t own_stride4, int stage_blocks, bool pdl, Stream stream,
                      int wire_mode = 0);

int launch_rdma_collect(const void* own, void* dst, int n4, const void* recv_ring,
                        const uint64_t* flags, const uint64_t* seq, int rank, int world, int slots,
                        uint64_t max_bytes, uint64_t* probe, const uint64_t* abort_word,
                        int skip_own, int unroll, uint32_t collect_blocks, uint32_t collect_grain,
                        bool pdl, Stream stream, int64_t dst_stride4 = 0);

int launch_rdma_collect_sum(const void* own, void* dst, int n4, const void* recv_ring,
                            const uint64_t* flags, const uint64_t* seq, int rank, int world,
                            int slots, uint64_t max_bytes, uint64_t* probe,
                            const uint64_t* abort_word, int unroll, uint32_t collect_blocks,
                            uint32_t collect_grain, bool pdl, Stream stream,
                            int wire_mode = 0);

// 1-CTA fused stage+wait+gather for tiny decode AllGathers (Markov picks, sharded argmax <= 16 KiB).
int launch_rdma_gather_fused(const void* src, void* dst, int n4, void* send_ring,
                             const void* recv_ring, uint64_t* sizes, uint64_t* doorbell,
                             const uint64_t* sent, const uint64_t* flags, uint64_t* seq,
                             int rank, int world, int slots, uint64_t max_bytes,
                             const uint64_t* abort_word, bool pdl, Stream stream,
                             bool single_rail = false);

// 1-kernel fused vectorized FP8-1x32 decode AllReduce (stage+doorbell+wait+sum in 1 launch,
// <= 32 co-resident CTAs on GB10, keeps own src in registers when nb16 <= blocks*256!).
int launch_rdma_reduce_sum_fused_fp8(const void* src, void* dst, int n4, void* send_ring,
                                     const void* recv_ring, uint64_t* sizes, uint64_t* doorbell,
                                     const uint64_t* sent, const uint64_t* flags, uint64_t* seq,
                                     int rank, int world, int slots, uint64_t max_bytes,
                                     const uint64_t* abort_word, uint32_t* staged, bool pdl,
                                     Stream stream, bool single_rail = false);

// 2-phase Reduce-Scatter + All-Gather (BF16 wire, 2x less RDMA traffic on world >= 4):
int launch_rdma_rs_stage_bf16(const void* src, int shard_n4, void* send_ring, uint64_t* sizes,
                              uint64_t* doorbell, const uint64_t* sent, uint64_t* seq, int rank,
                              int world, int slots, uint64_t max_bytes, const uint64_t* abort_word,
                              uint32_t* staged, int fence_mode, int stage_blocks, bool pdl,
                              Stream stream, bool io_bf16 = false);

int launch_rdma_rs_collect_ag_stage_bf16(const void* src, void* dst, int shard_n4,
                                         const void* recv_ring, void* send_ring,
                                         const uint64_t* flags, uint64_t* sizes,
                                         uint64_t* doorbell, const uint64_t* sent, uint64_t* seq,
                                         int rank, int world, int slots, uint64_t max_bytes,
                                         const uint64_t* abort_word, uint32_t* staged,
                                         int fence_mode, uint32_t blocks, bool pdl, Stream stream,
                                         int rs_lag = 0, bool io_bf16 = false);

int launch_rdma_ag_collect_bf16(void* dst, int shard_n4, const void* recv_ring,
                                const uint64_t* flags, const uint64_t* seq, int rank, int world,
                                int slots, uint64_t max_bytes, const uint64_t* abort_word,
                                uint32_t collect_blocks, uint32_t collect_grain, bool pdl,
                                Stream stream, int ag_lag = 0, bool io_bf16 = false,
                                size_t peer_stride_n4 = 0);

// 2-phase Reduce-Scatter + All-Gather (FP8 E4M3 1x32 block-scaled wire, 1.94x less RDMA traffic
// than BF16 on world >= 4; requires (shard_n4 % 8) == 0):
int launch_rdma_rs_stage_fp8(const void* src, int shard_n4, void* send_ring, uint64_t* sizes,
                             uint64_t* doorbell, const uint64_t* sent, uint64_t* seq, int rank,
                             int world, int slots, uint64_t max_bytes, const uint64_t* abort_word,
                             uint32_t* staged, int fence_mode, int stage_blocks, bool pdl,
                             Stream stream, bool io_bf16 = false, size_t peer_stride_n4 = 0);

int launch_rdma_rs_collect_ag_stage_fp8(const void* src, void* dst, int shard_n4,
                                        const void* recv_ring, void* send_ring,
                                        const uint64_t* flags, uint64_t* sizes,
                                        uint64_t* doorbell, const uint64_t* sent, uint64_t* seq,
                                        int rank, int world, int slots, uint64_t max_bytes,
                                        const uint64_t* abort_word, uint32_t* staged,
                                        int fence_mode, uint32_t blocks, bool pdl, Stream stream,
                                        int rs_lag = 0, bool io_bf16 = false);

// Optional fused activation quantization outputs emitted directly in registers during SP=4
// AG collect (1x32 FP8 wire -> BF16 ch.x + Dual MXFP4 or cuBLASLt NVFP4 with zero extra DRAM read).
struct RdmaAgQuantOut {
  uint16_t* raw_q4_u16 = nullptr;  // [n, d/4] u16 (alias of u32 [n, d/8])
  uint8_t* raw_s8 = nullptr;       // [n, d/32] UE8M0
  uint16_t* h32_q4_u16 = nullptr;  // [n, d/4] u16 (alias of u32 [n, d/8])
  uint8_t* h32_s8 = nullptr;       // [n, d/32] UE8M0
  uint16_t* nv_q4_u16 = nullptr;   // [n, d/4] u16 (alias of u8 [n, d/2])
  uint8_t* nv_sf = nullptr;        // 128x4 swizzled VEC16_UE4M3 scales
  size_t valid_n4 = 0;             // n * (d / 4)
  size_t d4 = 0;                   // d / 4
  int kb_pad4 = 0;                 // (((d / 16) + 3) / 4) * 4
  size_t stripe_off4 = 0;          // populated per stripe by all_gather_bf16
  bool skip_bf16_dst = false;      // skip writing BF16 peer shards when QuantMode==1 + SP-route
};

int launch_rdma_ag_collect_fp8(void* dst, int shard_n4, const void* recv_ring,
                               const uint64_t* flags, const uint64_t* seq, int rank, int world,
                               int slots, uint64_t max_bytes, const uint64_t* abort_word,
                               uint32_t collect_blocks, uint32_t collect_grain, bool pdl,
                               Stream stream, int ag_lag = 0, bool io_bf16 = false,
                               size_t peer_stride_n4 = 0,
                               const RdmaAgQuantOut* quant_out = nullptr);

// Standalone Reduce-Scatter collect (FP8 wire) and All-Gather stage (FP8 or exact BF16 wire)
// for Sequence-Parallel (SP) prefill: RS -> SP-HC(n/world) -> AG with zero extra wire bytes.
int launch_rdma_rs_collect_fp8(const void* src, void* dst_shard, int shard_n4,
                               const void* recv_ring, const uint64_t* flags, const uint64_t* seq,
                               int rank, int world, int slots, uint64_t max_bytes,
                               const uint64_t* abort_word, uint32_t blocks, bool pdl, Stream stream,
                               int rs_lag = 0, bool io_bf16 = true, size_t peer_stride_n4 = 0);

int launch_rdma_ag_stage_fp8(const void* src_shard, void* own_dst, int shard_n4, void* send_ring,
                             uint64_t* sizes, uint64_t* doorbell, const uint64_t* sent,
                             uint64_t* seq, int rank, int world, int slots, uint64_t max_bytes,
                             const uint64_t* abort_word, uint32_t* staged, int fence_mode,
                             int stage_blocks, bool pdl, Stream stream, bool io_bf16 = true);

int launch_rdma_ag_stage_bf16(const void* src_shard, void* own_dst, int shard_n4, void* send_ring,
                              uint64_t* sizes, uint64_t* doorbell, const uint64_t* sent,
                              uint64_t* seq, int rank, int world, int slots, uint64_t max_bytes,
                              const uint64_t* abort_word, uint32_t* staged, int fence_mode,
                              int stage_blocks, bool pdl, Stream stream, bool io_bf16 = true);

// Standalone Reduce-Scatter with INT6 1x32 (0.8125 B/elem, ~36 dB SNR) or NVFP4 1x16
// (0.5625 B/elem) wire compression for Sequence-Parallel prefill.
int launch_rdma_rs_stage_int6(const void* src, int shard_n4, void* send_ring, uint64_t* sizes,
                              uint64_t* doorbell, const uint64_t* sent, uint64_t* seq, int rank,
                              int world, int slots, uint64_t max_bytes, const uint64_t* abort_word,
                              uint32_t* staged, int fence_mode, int stage_blocks, bool pdl,
                              Stream stream, size_t peer_stride_n4 = 0);

int launch_rdma_rs_collect_int6(const void* src, void* dst_shard, int shard_n4,
                                const void* recv_ring, const uint64_t* flags, const uint64_t* seq,
                                int rank, int world, int slots, uint64_t max_bytes,
                                const uint64_t* abort_word, uint32_t blocks, bool pdl,
                                Stream stream, int rs_lag = 0, size_t peer_stride_n4 = 0);

int launch_rdma_rs_stage_nvfp4(const void* src, int shard_n4, void* send_ring, uint64_t* sizes,
                               uint64_t* doorbell, const uint64_t* sent, uint64_t* seq, int rank,
                               int world, int slots, uint64_t max_bytes, const uint64_t* abort_word,
                               uint32_t* staged, int fence_mode, int stage_blocks, bool pdl,
                               Stream stream, size_t peer_stride_n4 = 0);

int launch_rdma_rs_collect_nvfp4(const void* src, void* dst_shard, int shard_n4,
                                 const void* recv_ring, const uint64_t* flags, const uint64_t* seq,
                                 int rank, int world, int slots, uint64_t max_bytes,
                                 const uint64_t* abort_word, uint32_t blocks, bool pdl,
                                 Stream stream, int rs_lag = 0, size_t peer_stride_n4 = 0);

// Standalone All-Gather with 1x16 NVFP4 (E2M1 + UE4M3) wire compression (0.5625 B/elem = 45.5%
// less AG wire traffic than 1x32 FP8) + direct NVFP4 or Dual-MXFP4 fused collect.
int launch_rdma_ag_stage_nvfp4(const void* src_shard, void* own_dst, int shard_n4, void* send_ring,
                               uint64_t* sizes, uint64_t* doorbell, const uint64_t* sent,
                               uint64_t* seq, int rank, int world, int slots, uint64_t max_bytes,
                               const uint64_t* abort_word, uint32_t* staged, int fence_mode,
                               int stage_blocks, bool pdl, Stream stream);

int launch_rdma_ag_collect_nvfp4(void* dst, int shard_n4, const void* recv_ring,
                                 const uint64_t* flags, const uint64_t* seq, int rank, int world,
                                 int slots, uint64_t max_bytes, const uint64_t* abort_word,
                                 uint32_t collect_blocks, uint32_t collect_grain, bool pdl,
                                 Stream stream, int ag_lag = 0, size_t peer_stride_n4 = 0,
                                 const RdmaAgQuantOut* quant_out = nullptr);

// Pure libibverbs + CUDA coherent-memory single/dual-rail RoCEv2 AllGather/AllReduce ring.
// CUDA-Graph capturable for single-slot payloads (<= max_bytes) and automatically pipelines
// larger prefill payloads over the same RDMA ring with zero host sync (zero NCCL dependency!).
class Dsv41RdmaRing {
 public:
  Dsv41RdmaRing();
  ~Dsv41RdmaRing();
  Dsv41RdmaRing(const Dsv41RdmaRing&) = delete;
  Dsv41RdmaRing& operator=(const Dsv41RdmaRing&) = delete;

  bool init_and_connect(Dsv41Link& link, uint32_t rank, uint32_t world, const RdmaSettings& cfg,
                        std::string& err);
  bool init_and_connect_mesh(Dsv41MeshLink& link, uint32_t rank, uint32_t world,
                             const RdmaSettings& cfg, std::string& err);
  void shutdown();
  void abort(const std::string& reason);
  bool failed() const;
  std::string failure_reason() const;

  // All-gather `count_f32` fp32 elements per rank from `src_dev` into `dst_dev` ([world, count_f32]).
  // `count_f32` must be a multiple of 4 (16-byte float4 units).
  // For count_f32 * 4 <= max_bytes, executes as a single CUDA-Graph-safe stage+collect pair!
  // For larger prefill payloads, automatically pipelines across RDMA ring slots (zero host sync).
  bool all_gather_f32(uint64_t src_dev, uint64_t dst_dev, size_t count_f32, Stream stream,
                      std::string& err);

  // All-reduce SUM of `count_f32` fp32 elements across all ranks into `dst_dev` ([count_f32]).
  // Eliminates [world, N] expansion and reduces DRAM traffic by 4x on TP=4.
  // When `allow_bf16_wire` is true and count_f32 >= 32768 (prefill), transmits BF16 on the wire
  // (2x network bandwidth) and accumulates in FP32 (toggleable via BLACKFOLD_DSV41_RDMA_BF16=0).
  // When `overlap_mode` is true (running on comm_stream concurrently with compute), caps GPU
  // launch blocks to cfg.overlap_blocks so compute SMs are never starved.
  bool all_reduce_sum_f32(uint64_t src_dev, uint64_t dst_dev, size_t count_f32, Stream stream,
                          std::string& err, bool allow_bf16_wire = false,
                          bool overlap_mode = false);

  // All-reduce SUM of `count_elems` BF16 elements across all ranks into BF16 `dst_bf16`,
  // accumulating in FP32 over the 2-phase RS+AG ring (halving local DRAM traffic on prefill).
  // Requires world >= 4 and count_elems divisible by world * 8 (world * 32 for 1x32 FP8 wire).
  bool all_reduce_sum_bf16(uint64_t src_bf16, uint64_t dst_bf16, size_t count_elems, Stream stream,
                           std::string& err, bool overlap_mode = false);

  // Reduce-scatter SUM of `world * shard_elems` BF16 elements from `src_bf16` -> rank's own
  // `shard_elems` BF16 slice in `dst_shard_bf16` (requires shard_elems % 32 == 0).
  // rs_wire_mode: 0 = FP8 1x32, 1 = INT6 1x32 (0.8125 B/elem, ~36 dB), 2 = NVFP4 1x16 (0.5625 B/elem).
  bool reduce_scatter_sum_bf16(uint64_t src_bf16, uint64_t dst_shard_bf16, size_t shard_elems,
                               Stream stream, std::string& err, bool overlap_mode = false,
                               int rs_wire_mode = 0, size_t peer_stride_elems = 0);

  // All-gather `shard_elems` BF16 elements per rank from `src_shard_bf16` -> `dst_bf16`
  // ([world, shard_elems]). Zero-copy on own shard when src_shard_bf16 == dst_bf16 + rank*shard*2.
  // Uses 1x32 FP8 wire when fp8_wire=true (shard_elems % 32 == 0) or exact BF16 wire (shard_elems % 8 == 0).
  bool all_gather_bf16(uint64_t src_shard_bf16, uint64_t dst_bf16, size_t shard_elems,
                       Stream stream, std::string& err, bool overlap_mode = false,
                       bool fp8_wire = true, const RdmaAgQuantOut* quant_out = nullptr,
                       bool nvfp4_wire = false, size_t peer_stride_elems = 0);

  uint32_t num_rails() const;
  uint32_t qps_per_peer() const;
  size_t max_slot_bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bf::dsv41
