// Blackwell-only SM120a / SM121a device probe (M0 build gate).
// M1 adds Qwen4-35B-A3B NVFP4 experts, W8A16 ring GEMV, GDN, HC, PLE, QSA, and DFlash2.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

namespace bf {

__global__ void blackwell_noop_kernel(uint32_t* out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#error "Blackfold requires NVIDIA Ampere or newer (sm_80+ / sm_86 / sm_89 / sm_120a / sm_121a)"
#endif
  if (threadIdx.x == 0 && blockIdx.x == 0) {
#ifdef __CUDA_ARCH__
    *out = __CUDA_ARCH__;
#else
    *out = 0;
#endif
  }
}

int probe_blackwell_device() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return -1;
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, 0);
  int sm = prop.major * 100 + prop.minor * 10;
  std::printf("Blackfold CUDA device 0: %s (SM%d, %.1f GiB)\n",
              prop.name, sm, static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
  return sm;
}

}  // namespace bf
