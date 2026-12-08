#pragma once

#include <cstdio>

#if defined(__linux__) && (defined(__aarch64__) || defined(__arm64__))
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace bf {

// Pin calling thread to NVIDIA GB10's 10 Cortex-X925 3.9 GHz P-cores (CPUs 5-9, 15-19)
// to eliminate Cortex-A725 2.8 GHz E-core dispatch jitter (verified on dgx9 via lscpu).
inline bool pin_to_gb10_pcores(bool verbose = false) noexcept {
#if defined(__linux__) && (defined(__aarch64__) || defined(__arm64__))
  long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
  if (ncpu != 20) return false;  // Only apply GB10 10E+10P mask on 20-core Grace GB10.
  cpu_set_t set;
  CPU_ZERO(&set);
  for (int c = 5; c <= 9; ++c) CPU_SET(c, &set);
  for (int c = 15; c <= 19; ++c) CPU_SET(c, &set);
  if (::pthread_setaffinity_np(::pthread_self(), sizeof(set), &set) == 0) {
    if (verbose) {
      std::fprintf(stderr, "blackfold: pinned thread to GB10 X925 P-cores (5-9,15-19)\n");
    }
    return true;
  }
#else
  (void)verbose;
#endif
  return false;
}

}  // namespace bf
