// Hardware smoke test & RoCEv2 AllGather microbenchmark for Blackfold DeepSeek-V4.1 subsystems:
//   - Dsv41Link TCP handshake
//   - Dsv41RdmaRing single/dual-rail RoCEv2 AllGather latency & bit-exactness (20KB, 120KB, 1.5MB)
//   - Optional --load-check: verifies config.json + AOT (198 cubins) + EXL3 (4 cubins) + Engram + RankCache
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "blackfold/dsv41_aot.hpp"
#include "blackfold/dsv41_config.hpp"
#include "blackfold/dsv41_engram.hpp"
#include "blackfold/dsv41_exl3.hpp"
#include "blackfold/dsv41_rank_cache.hpp"
#include "blackfold/dsv41_rdma.hpp"

int main(int argc, char** argv) {
  uint32_t rank = 0;
  std::string master = "127.0.0.1";
  uint16_t port = 29650;
  std::string devs_csv = "rocep1s0f1";
  int gid_index = -1;
  int iters = 500;
  uint32_t qps_per_peer = 2;
  uint32_t credit_window = 0;
  bool do_load = false;
  std::string model_dir, cache_dir, kit_dir, engram_dir, token_map;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--rank" && i + 1 < argc) rank = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--master" && i + 1 < argc) master = argv[++i];
    else if (a == "--port" && i + 1 < argc) port = static_cast<uint16_t>(std::atoi(argv[++i]));
    else if (a == "--rdma" && i + 1 < argc) devs_csv = argv[++i];
    else if (a == "--gid" && i + 1 < argc) gid_index = std::atoi(argv[++i]);
    else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (a == "--qps" && i + 1 < argc) qps_per_peer = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--credits" && i + 1 < argc) credit_window = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--load-check") do_load = true;
    else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--cache" && i + 1 < argc) cache_dir = argv[++i];
    else if (a == "--kit" && i + 1 < argc) kit_dir = argv[++i];
    else if (a == "--engram" && i + 1 < argc) engram_dir = argv[++i];
    else if (a == "--token-map" && i + 1 < argc) token_map = argv[++i];
  }

  std::string err;
  if (do_load) {
    bf::dsv41::Dsv41Config cfg;
    if (!bf::dsv41::load_dsv41_config(model_dir, cfg, err)) {
      std::cerr << "FAIL config: " << err << "\n";
      return 1;
    }
    bf::dsv41::Dsv41AotSet aot;
    if (!aot.load(kit_dir + "/aot", err)) {
      std::cerr << "FAIL aot: " << err << "\n";
      return 1;
    }
    bf::dsv41::Dsv41Exl3Kernels exl3;
    if (!exl3.load(kit_dir, err)) {
      std::cerr << "FAIL exl3: " << err << "\n";
      return 1;
    }
    bf::dsv41::Dsv41Split sp{rank, 2};
    bf::dsv41::Dsv41Engram eng;
    if (!eng.init(cfg, sp, kit_dir, engram_dir, token_map, err)) {
      std::cerr << "FAIL engram: " << err << "\n";
      return 1;
    }
    std::vector<int32_t> seq = {0, 100, 200, 300, 400, 500};
    std::vector<uint16_t> erows;
    if (!eng.fetch_rows(1, seq.data(), seq.size(), 0, seq.size(), erows, err)) {
      std::cerr << "FAIL engram fetch: " << err << "\n";
      return 1;
    }
    std::cout << "LOAD_SUBSYSTEMS_OK aot_variants=" << aot.num_variants()
              << " engram_bf16_elems=" << erows.size() << "\n";
    if (!cache_dir.empty()) {
      bf::dsv41::Dsv41Weights w;
      if (!bf::dsv41::load_dsv41_weights(cache_dir, cfg, sp, true, w, err)) {
        std::cerr << "FAIL weights: " << err << "\n";
        return 1;
      }
      std::cout << "LOAD_WEIGHTS_OK bytes=" << w.total_bytes
                << " layers=" << w.layers.size()
                << " dspark=" << w.dspark.blocks.size() << "\n";
    }
    return 0;
  }

  bf::dsv41::RdmaSettings s;
  s.gid_index = gid_index;
  s.qps_per_peer = qps_per_peer;
  s.credit_window = credit_window;
  size_t pos = 0;
  while (pos < devs_csv.size()) {
    size_t c = devs_csv.find(',', pos);
    if (c == std::string::npos) {
      s.devices.push_back(devs_csv.substr(pos));
      break;
    }
    s.devices.push_back(devs_csv.substr(pos, c - pos));
    pos = c + 1;
  }

  bf::dsv41::Dsv41Link link;
  if (!link.open(master, port, rank, err)) {
    std::cerr << "FAIL link: " << err << "\n";
    return 1;
  }
  bf::dsv41::Dsv41RdmaRing ring;
  if (!ring.init_and_connect(link, rank, 2, s, err)) {
    std::cerr << "FAIL rdma: " << err << "\n";
    return 1;
  }

  cudaStream_t stream = nullptr;
  cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

  const size_t sizes_f32[5] = {5120, 6 * 5120, 6 * 64640, 1024 * 1024, 4 * 1024 * 1024};
  const char* labels[5] = {"20KB_1row_hidden", "120KB_6row_hidden", "1.55MB_6row_logits",
                           "4MB_prefill_band", "16MB_prefill_slot"};

  for (int si = 0; si < 5; ++si) {
    const size_t cnt = sizes_f32[si];
    const int cur_iters = (cnt >= 1024 * 1024) ? std::max(20, iters / 5) : iters;
    float *d_src = nullptr, *d_dst = nullptr;
    cudaMalloc(&d_src, cnt * sizeof(float));
    cudaMalloc(&d_dst, 2 * cnt * sizeof(float));
    std::vector<float> h_src(cnt);
    for (size_t i = 0; i < cnt; ++i) {
      h_src[i] = static_cast<float>(rank + 1) * 100.0f + static_cast<float>(i & 255);
    }
    cudaMemcpy(d_src, h_src.data(), cnt * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_dst, 0, 2 * cnt * sizeof(float));

    // Warmup + correctness verify
    for (int w = 0; w < 10; ++w) {
      if (!ring.all_gather_f32(reinterpret_cast<uint64_t>(d_src), reinterpret_cast<uint64_t>(d_dst),
                               cnt, stream, err)) {
        std::cerr << "FAIL gather: " << err << "\n";
        return 1;
      }
    }
    cudaStreamSynchronize(stream);

    std::vector<float> h_dst(2 * cnt);
    cudaMemcpy(h_dst.data(), d_dst, 2 * cnt * sizeof(float), cudaMemcpyDeviceToHost);
    for (int r = 0; r < 2; ++r) {
      for (size_t i = 0; i < cnt; ++i) {
        float want = static_cast<float>(r + 1) * 100.0f + static_cast<float>(i & 255);
        if (h_dst[r * cnt + i] != want) {
          std::cerr << "FAIL mismatch label=" << labels[si] << " r=" << r << " i=" << i
                    << " got=" << h_dst[r * cnt + i] << " want=" << want << "\n";
          return 1;
        }
      }
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < cur_iters; ++it) {
      if (!ring.all_gather_f32(reinterpret_cast<uint64_t>(d_src), reinterpret_cast<uint64_t>(d_dst),
                               cnt, stream, err)) {
        std::cerr << "FAIL bench gather: " << err << "\n";
        return 1;
      }
    }
    cudaStreamSynchronize(stream);
    double us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
        cur_iters;
    if (rank == 0) {
      std::printf("RDMA_BENCH %-18s rails=%u qps=%u avg=%.2f us (%.2f GB/s)\n", labels[si],
                  ring.num_rails(), ring.qps_per_peer(), us,
                  (static_cast<double>(cnt * 4) / (us * 1e3)));
    }
    cudaFree(d_src);
    cudaFree(d_dst);
  }

  // Dual-stream compute + RDMA overlap verification & timing (high-priority comm_stream vs serial)
  {
    const size_t n_bands = 4;
    const size_t band_elems = 1024 * 1024;  // 4 MiB/band -> 16 MiB total (4096 rows x 256)
    const size_t total_elems = n_bands * band_elems;
    float *d_src = nullptr, *d_dst = nullptr, *d_work_a = nullptr, *d_work_b = nullptr;
    cudaMalloc(&d_src, total_elems * sizeof(float));
    cudaMalloc(&d_dst, total_elems * sizeof(float));
    cudaMalloc(&d_work_a, band_elems * sizeof(float));
    cudaMalloc(&d_work_b, band_elems * sizeof(float));
    std::vector<float> h_src(total_elems);
    for (size_t i = 0; i < total_elems; ++i) {
      h_src[i] = static_cast<float>(rank + 1) * 1.5f + static_cast<float>(i & 63);
    }
    cudaMemcpy(d_src, h_src.data(), total_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_dst, 0, total_elems * sizeof(float));
    cudaMemset(d_work_a, 1, band_elems * sizeof(float));

    int prio_lo = 0, prio_hi = 0;
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    cudaStream_t comm_stream = nullptr;
    cudaStreamCreateWithPriority(&comm_stream, cudaStreamNonBlocking, prio_hi);
    cudaEvent_t comp_ev[n_bands]{}, rdma_ev[n_bands]{};
    for (size_t b = 0; b < n_bands; ++b) {
      cudaEventCreateWithFlags(&comp_ev[b], cudaEventDisableTiming);
      cudaEventCreateWithFlags(&rdma_ev[b], cudaEventDisableTiming);
    }

    auto run_serial = [&]() -> bool {
      for (size_t b = 0; b < n_bands; ++b) {
        // Simulate GPU band compute via device-to-device memory sweeps on `stream`
        for (int k = 0; k < 6; ++k) {
          cudaMemcpyAsync(d_work_b, d_work_a, band_elems * sizeof(float),
                          cudaMemcpyDeviceToDevice, stream);
        }
      }
      for (size_t b = 0; b < n_bands; ++b) {
        const uint64_t off = static_cast<uint64_t>(b * band_elems * sizeof(float));
        if (!ring.all_reduce_sum_f32(reinterpret_cast<uint64_t>(d_src) + off,
                                     reinterpret_cast<uint64_t>(d_dst) + off, band_elems,
                                     stream, err, /*allow_bf16_wire=*/true,
                                     /*overlap_mode=*/false)) {
          return false;
        }
      }
      return true;
    };

    auto run_overlapped = [&]() -> bool {
      for (size_t b = 0; b < n_bands; ++b) {
        for (int k = 0; k < 6; ++k) {
          cudaMemcpyAsync(d_work_b, d_work_a, band_elems * sizeof(float),
                          cudaMemcpyDeviceToDevice, stream);
        }
        cudaEventRecord(comp_ev[b], stream);
        cudaStreamWaitEvent(comm_stream, comp_ev[b], 0);
        const uint64_t off = static_cast<uint64_t>(b * band_elems * sizeof(float));
        if (!ring.all_reduce_sum_f32(reinterpret_cast<uint64_t>(d_src) + off,
                                     reinterpret_cast<uint64_t>(d_dst) + off, band_elems,
                                     comm_stream, err, /*allow_bf16_wire=*/true,
                                     /*overlap_mode=*/true)) {
          return false;
        }
        cudaEventRecord(rdma_ev[b], comm_stream);
      }
      cudaStreamWaitEvent(stream, rdma_ev[n_bands - 1], 0);
      return true;
    };

    // Correctness check of overlapped all_reduce_sum_f32 (BF16 wire)
    if (!run_overlapped()) {
      std::cerr << "FAIL overlapped all_reduce: " << err << "\n";
      return 1;
    }
    cudaStreamSynchronize(stream);
    std::vector<float> h_dst(total_elems);
    cudaMemcpy(h_dst.data(), d_dst, total_elems * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < total_elems; ++i) {
      // rank 0: 1.5 + (i&63), rank 1: 3.0 + (i&63) -> sum = 4.5 + 2*(i&63)
      const float want = 4.5f + 2.0f * static_cast<float>(i & 63);
      if (std::fabs(h_dst[i] - want) > 0.5f) {
        std::cerr << "FAIL overlap mismatch i=" << i << " got=" << h_dst[i]
                  << " want=" << want << "\n";
        return 1;
      }
    }

    const int ov_iters = 40;
    for (int w = 0; w < 5; ++w) {
      if (!run_serial() || !run_overlapped()) return 1;
    }
    cudaStreamSynchronize(stream);
    auto ts0 = std::chrono::steady_clock::now();
    for (int it = 0; it < ov_iters; ++it) {
      if (!run_serial()) return 1;
    }
    cudaStreamSynchronize(stream);
    double serial_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count() /
        ov_iters;

    auto to0 = std::chrono::steady_clock::now();
    for (int it = 0; it < ov_iters; ++it) {
      if (!run_overlapped()) return 1;
    }
    cudaStreamSynchronize(stream);
    double ov_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - to0).count() /
        ov_iters;

    if (rank == 0) {
      std::printf("RDMA_OVERLAP_BENCH 4x4MB rails=%u qps=%u serial=%.1f us overlap=%.1f us "
                  "(speedup=%.2fx, saved=%.1f us)\n",
                  ring.num_rails(), ring.qps_per_peer(), serial_us, ov_us,
                  serial_us / std::max(ov_us, 1.0), serial_us - ov_us);
    }

    for (size_t b = 0; b < n_bands; ++b) {
      cudaEventDestroy(rdma_ev[b]);
      cudaEventDestroy(comp_ev[b]);
    }
    cudaStreamDestroy(comm_stream);
    cudaFree(d_work_b);
    cudaFree(d_work_a);
    cudaFree(d_dst);
    cudaFree(d_src);
  }

  cudaStreamDestroy(stream);
  ring.shutdown();
  if (rank == 0) std::printf("RDMA_SMOKE_PASS\n");
  return 0;
}
