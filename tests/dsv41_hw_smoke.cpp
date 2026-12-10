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

  const size_t sizes_f32[3] = {5120, 6 * 5120, 6 * 64640};
  const char* labels[3] = {"20KB_1row_hidden", "120KB_6row_hidden", "1.55MB_6row_logits"};

  for (int si = 0; si < 3; ++si) {
    const size_t cnt = sizes_f32[si];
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
    for (int it = 0; it < iters; ++it) {
      if (!ring.all_gather_f32(reinterpret_cast<uint64_t>(d_src), reinterpret_cast<uint64_t>(d_dst),
                               cnt, stream, err)) {
        std::cerr << "FAIL bench gather: " << err << "\n";
        return 1;
      }
    }
    cudaStreamSynchronize(stream);
    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    if (rank == 0) {
      std::printf("RDMA_BENCH %-18s rails=%u avg=%.2f us (%.1f GB/s)\n", labels[si],
                  ring.num_rails(), us, (static_cast<double>(cnt * 4) / (us * 1e3)));
    }
    cudaFree(d_src);
    cudaFree(d_dst);
  }

  cudaStreamDestroy(stream);
  ring.shutdown();
  if (rank == 0) std::printf("RDMA_SMOKE_PASS\n");
  return 0;
}
