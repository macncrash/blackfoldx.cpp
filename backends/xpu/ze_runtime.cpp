// Level Zero (dlopen) runtime for the Blackfold XPU backend -- see include/blackfold/xpu_runtime.hpp.
//
// The structs below are the Level Zero 1.x C ABI exactly as used by TensorFold's
// zig/src/xpu/ze.zig (hardware-verified on Battlemage); no oneAPI headers are needed.
#include "blackfold/xpu_runtime.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#if defined(__linux__) || defined(BLACKFOLD_XPU_FORCE_DLOPEN)
#define BF_XPU_HAVE_ZE 1
#include <dlfcn.h>
#include <unistd.h>
#else
#define BF_XPU_HAVE_ZE 0
#endif

namespace fs = std::filesystem;

namespace bf::xpu {

// =================================================================================================
// Host-side helpers that need no Level Zero (compilers, cache, kernel discovery).
// =================================================================================================
namespace {

std::string shell_quote(const std::string& s) {
  std::string out = "'";
  for (char c : s) {
    if (c == '\'') out += "'\\''";
    else out += c;
  }
  out += "'";
  return out;
}

#if BF_XPU_HAVE_ZE || defined(__APPLE__) || defined(__unix__)
bool run_command(const std::string& cmd, std::string& output) {
  output.clear();
  FILE* p = popen((cmd + " 2>&1").c_str(), "r");
  if (!p) return false;
  char buf[4096];
  while (size_t n = std::fread(buf, 1, sizeof buf, p)) output.append(buf, n);
  const int rc = pclose(p);
  return rc == 0;
}
#else
bool run_command(const std::string&, std::string& output) {
  output = "process execution unsupported on this platform";
  return false;
}
#endif

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  f.seekg(0, std::ios::end);
  const std::streamoff n = f.tellg();
  if (n < 0) return false;
  f.seekg(0);
  out.resize(static_cast<size_t>(n));
  if (n > 0) f.read(reinterpret_cast<char*>(out.data()), n);
  return static_cast<bool>(f);
}

bool write_file(const std::string& path, const std::vector<uint8_t>& data) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) return false;
  f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  return static_cast<bool>(f);
}

uint64_t fnv1a(uint64_t h, const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

std::string cache_key(const std::string& cl_path, const std::string& opts, const std::string& tag,
                      std::string& err) {
  std::vector<uint8_t> src;
  if (!read_file(cl_path, src)) {
    err = "cannot read OpenCL source: " + cl_path;
    return {};
  }
  uint64_t h = 1469598103934665603ull;
  h = fnv1a(h, src.data(), src.size());
  h = fnv1a(h, opts.data(), opts.size());
  h = fnv1a(h, tag.data(), tag.size());
  char buf[32];
  std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
  return buf;
}

std::string stem_of(const std::string& path) { return fs::path(path).stem().string(); }

// First file in `dir` whose name starts with `stem` and ends with `ext`.
std::string find_artifact(const std::string& dir, const std::string& stem, const std::string& ext) {
  std::error_code ec;
  for (const auto& e : fs::directory_iterator(dir, ec)) {
    const std::string n = e.path().filename().string();
    if (n.rfind(stem, 0) == 0 && n.size() > ext.size() && n.compare(n.size() - ext.size(), ext.size(), ext) == 0)
      return e.path().string();
  }
  return {};
}

}  // namespace

std::string ocloc_device_for_pci(uint32_t pci_device_id) {
  // Battlemage (Arc B-series / Arc Pro B-series): 0xE20B B580, 0xE20C B570, 0xE210..0xE212 Pro B50/B60/B65 ...
  if ((pci_device_id & 0xFF00u) == 0xE200u) return "bmg";
  return {};
}

bool compile_opencl_to_bmg_native(const std::string& cl_source_path, const std::string& build_opts,
                                  std::vector<uint8_t>& out_bin, std::string& err,
                                  const std::string& ocloc_device) {
  std::error_code ec;
  fs::create_directories(kCacheDir, ec);
  const std::string key = cache_key(cl_source_path, build_opts, "native:" + ocloc_device, err);
  if (key.empty()) return false;
  const std::string cached = std::string(kCacheDir) + "/" + key + ".bin";
  if (read_file(cached, out_bin) && !out_bin.empty()) return true;

  const std::string build_dir = std::string(kCacheDir) + "/" + key + ".build";
  fs::create_directories(build_dir, ec);
  const std::string stem = stem_of(cl_source_path) + "_" + key;
  std::vector<std::string> devices;
  if (!ocloc_device.empty()) devices.push_back(ocloc_device);
  for (const char* d : {"bmg", "bmg-g21", "xe2-hpg"})
    if (std::find(devices.begin(), devices.end(), d) == devices.end()) devices.emplace_back(d);

  std::string log_all;
  for (const std::string& dev : devices) {
    std::string cmd = "ocloc compile -file " + shell_quote(cl_source_path) + " -device " + dev + " -options " +
                      shell_quote(build_opts) + " -out_dir " + shell_quote(build_dir) + " -output " +
                      shell_quote(stem);
    std::string log;
    const bool ok = run_command(cmd, log);
    const std::string bin = find_artifact(build_dir, stem, ".bin");
    if (ok && !bin.empty() && read_file(bin, out_bin) && !out_bin.empty()) {
      write_file(cached, out_bin);
      return true;
    }
    log_all += "[ocloc -device " + dev + "] " + log + "\n";
  }
  err = "ocloc native compile failed (is ocloc installed and on PATH?):\n" + log_all;
  return false;
}

bool compile_opencl_to_spirv(const std::string& cl_source_path, const std::string& build_opts,
                             std::vector<uint8_t>& out_spv, std::string& err) {
  std::error_code ec;
  fs::create_directories(kCacheDir, ec);
  const std::string key = cache_key(cl_source_path, build_opts, "spirv", err);
  if (key.empty()) return false;
  const std::string cached = std::string(kCacheDir) + "/" + key + ".spv";
  if (read_file(cached, out_spv) && !out_spv.empty()) return true;

  const std::string build_dir = std::string(kCacheDir) + "/" + key + ".spvbuild";
  fs::create_directories(build_dir, ec);
  const std::string stem = stem_of(cl_source_path) + "_" + key;
  std::string log;
  // 1) ocloc -spv_only
  std::string cmd = "ocloc compile -file " + shell_quote(cl_source_path) + " -spv_only -options " +
                    shell_quote(build_opts) + " -out_dir " + shell_quote(build_dir) + " -output " + shell_quote(stem);
  std::string l1;
  if (run_command(cmd, l1)) {
    const std::string spv = find_artifact(build_dir, stem, ".spv");
    if (!spv.empty() && read_file(spv, out_spv) && !out_spv.empty()) {
      write_file(cached, out_spv);
      return true;
    }
  }
  log += "[ocloc -spv_only] " + l1 + "\n";
  // 2) clang (OpenCL C -> LLVM bitcode) + llvm-spirv
  const std::string bc = build_dir + "/" + stem + ".bc", spv = build_dir + "/" + stem + ".clang.spv";
  std::string l2;
  cmd = "clang -x cl " + build_opts + " -target spir64-unknown-unknown -O2 -emit-llvm -c -Xclang -finclude-default-header " +
        shell_quote(cl_source_path) + " -o " + shell_quote(bc) + " && llvm-spirv " + shell_quote(bc) + " -o " +
        shell_quote(spv);
  if (run_command(cmd, l2) && read_file(spv, out_spv) && !out_spv.empty()) {
    write_file(cached, out_spv);
    return true;
  }
  log += "[clang + llvm-spirv] " + l2 + "\n";
  err = "SPIR-V compile failed (need ocloc, or clang + llvm-spirv):\n" + log;
  return false;
}

std::string locate_kernel_source(const std::string& file_name) {
  std::vector<fs::path> dirs;
  if (const char* env = std::getenv("BLACKFOLD_XPU_KERNELS")) dirs.emplace_back(env);
#ifdef BLACKFOLD_XPU_KERNEL_DIR
  dirs.emplace_back(BLACKFOLD_XPU_KERNEL_DIR);
#endif
  dirs.emplace_back("backends/xpu/kernels");
  dirs.emplace_back("../backends/xpu/kernels");
  std::error_code ec;
  fs::path exe = fs::read_symlink("/proc/self/exe", ec);
  if (!ec) {
    for (fs::path p = exe.parent_path(); !p.empty() && p != p.parent_path(); p = p.parent_path())
      dirs.push_back(p / "backends/xpu/kernels");
  }
  for (const auto& d : dirs) {
    const fs::path f = d / file_name;
    if (fs::exists(f, ec)) return f.string();
  }
  return {};
}

// =================================================================================================
// Level Zero ABI (exactly the ze.zig layouts) and the dlopen'd API table.
// =================================================================================================
#if BF_XPU_HAVE_ZE
namespace {

using H = void*;

struct ZeDeviceProperties {
  uint32_t stype = 0x00020006;  // ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2 (timerResolution in Hz)
  void* pNext = nullptr;
  uint32_t type = 0, vendorId = 0, deviceId = 0, flags = 0, subdeviceId = 0, coreClockRate = 0;
  uint64_t maxMemAllocSize = 0;
  uint32_t maxHardwareContexts = 0, maxCommandQueuePriority = 0, numThreadsPerEU = 0, physicalEUSimdWidth = 0,
           numEUsPerSubslice = 0, numSubslicesPerSlice = 0, numSlices = 0;
  uint64_t timerResolution = 0;
  uint32_t timestampValidBits = 0, kernelTimestampValidBits = 0;
  uint8_t uuid[16] = {};
  char name[256] = {};
};
struct ZeComputeProperties {
  uint32_t stype = 0x4;  // ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES
  void* pNext = nullptr;
  uint32_t maxTotalGroupSize = 0, maxGroupSizeX = 0, maxGroupSizeY = 0, maxGroupSizeZ = 0, maxGroupCountX = 0,
           maxGroupCountY = 0, maxGroupCountZ = 0, maxSharedLocalMemory = 0, numSubGroupSizes = 0;
  uint32_t subGroupSizes[8] = {};
};
struct ZeMemoryProperties {
  uint32_t stype = 0x7;  // ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES (ze.zig tags it 0x5; retried below)
  void* pNext = nullptr;
  uint32_t flags = 0, maxClockRate = 0, maxBusWidth = 0;
  uint64_t totalSize = 0;
  char name[256] = {};
};
struct ZeContextDesc {
  uint32_t stype = 0xd;
  const void* pNext = nullptr;
  uint32_t flags = 0;
};
struct ZeQueueDesc {
  uint32_t stype = 0xe;
  const void* pNext = nullptr;
  uint32_t ordinal = 0, index = 0, flags = 0, mode = 0, priority = 0;
};
constexpr uint32_t kQueueInOrder = 1u << 1;
struct ZeCommandListDesc {
  uint32_t stype = 0xf;  // ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC
  const void* pNext = nullptr;
  uint32_t commandQueueGroupOrdinal = 0;
  uint32_t flags = 0;
};
constexpr uint32_t kCmdListInOrder = 1u << 3;  // ZE_COMMAND_LIST_FLAG_IN_ORDER (ZE_BIT(3))
struct ZeDeviceAllocDesc {
  uint32_t stype = 0x15;
  const void* pNext = nullptr;
  uint32_t flags = 0, ordinal = 0;
};
struct ZeHostAllocDesc {
  uint32_t stype = 0x16;
  const void* pNext = nullptr;
  uint32_t flags = 0;
};
struct ZeModuleDesc {
  uint32_t stype = 0x1b;
  const void* pNext = nullptr;
  uint32_t format = 1;  // ZE_MODULE_FORMAT_NATIVE (0 = IL_SPIRV)
  size_t inputSize = 0;
  const uint8_t* pInputModule = nullptr;
  const char* pBuildFlags = nullptr;
  const void* pConstants = nullptr;
};
struct ZeKernelDesc {
  uint32_t stype = 0x1d;
  const void* pNext = nullptr;
  uint32_t flags = 0;
  const char* pKernelName = nullptr;
};
struct ZeKernelProperties {
  uint32_t stype = 0x1e;
  void* pNext = nullptr;
  uint32_t numKernelArgs = 0;
  uint32_t requiredGroupSize[3] = {};
  uint32_t requiredNumSubGroups = 0, requiredSubgroupSize = 0, maxSubgroupSize = 0, maxNumSubgroups = 0,
           localMemSize = 0, privateMemSize = 0, spillMemSize = 0;
  uint8_t uuid[32] = {};
};
struct ZeGroupCount {
  uint32_t x = 1, y = 1, z = 1;
};
struct ZeEventPoolDesc {
  uint32_t stype = 0x10;
  const void* pNext = nullptr;
  uint32_t flags = 0, count = 0;
};
constexpr uint32_t kPoolHostVisible = 1u << 0;
struct ZeEventDesc {
  uint32_t stype = 0x11;
  const void* pNext = nullptr;
  uint32_t index = 0, signal = 1u << 2, wait = 1u << 2;
};

constexpr uint64_t kForever = ~0ull;

struct Api {
  uint32_t (*zeInit)(uint32_t) = nullptr;
  uint32_t (*zeDriverGet)(uint32_t*, H*) = nullptr;
  uint32_t (*zeDeviceGet)(H, uint32_t*, H*) = nullptr;
  uint32_t (*zeDeviceGetProperties)(H, ZeDeviceProperties*) = nullptr;
  uint32_t (*zeDeviceGetComputeProperties)(H, ZeComputeProperties*) = nullptr;
  uint32_t (*zeDeviceGetMemoryProperties)(H, uint32_t*, ZeMemoryProperties*) = nullptr;
  uint32_t (*zeContextCreate)(H, const ZeContextDesc*, H*) = nullptr;
  uint32_t (*zeContextDestroy)(H) = nullptr;
  uint32_t (*zeCommandQueueCreate)(H, H, const ZeQueueDesc*, H*) = nullptr;
  uint32_t (*zeCommandQueueDestroy)(H) = nullptr;
  uint32_t (*zeCommandQueueExecuteCommandLists)(H, uint32_t, H*, H) = nullptr;
  uint32_t (*zeCommandQueueSynchronize)(H, uint64_t) = nullptr;
  uint32_t (*zeCommandListCreate)(H, H, const ZeCommandListDesc*, H*) = nullptr;
  uint32_t (*zeCommandListCreateImmediate)(H, H, const ZeQueueDesc*, H*) = nullptr;
  uint32_t (*zeCommandListDestroy)(H) = nullptr;
  uint32_t (*zeCommandListClose)(H) = nullptr;
  uint32_t (*zeCommandListReset)(H) = nullptr;
  uint32_t (*zeCommandListHostSynchronize)(H, uint64_t) = nullptr;
  uint32_t (*zeCommandListAppendLaunchKernel)(H, H, const ZeGroupCount*, H, uint32_t, H*) = nullptr;
  uint32_t (*zeCommandListAppendMemoryCopy)(H, void*, const void*, size_t, H, uint32_t, H*) = nullptr;
  uint32_t (*zeCommandListAppendMemoryFill)(H, void*, const void*, size_t, size_t, H, uint32_t, H*) = nullptr;
  uint32_t (*zeCommandListAppendBarrier)(H, H, uint32_t, H*) = nullptr;
  uint32_t (*zeMemAllocDevice)(H, const ZeDeviceAllocDesc*, size_t, size_t, H, void**) = nullptr;
  uint32_t (*zeMemAllocHost)(H, const ZeHostAllocDesc*, size_t, size_t, void**) = nullptr;
  uint32_t (*zeMemFree)(H, void*) = nullptr;
  uint32_t (*zeModuleCreate)(H, H, const ZeModuleDesc*, H*, H*) = nullptr;
  uint32_t (*zeModuleDestroy)(H) = nullptr;
  uint32_t (*zeKernelCreate)(H, const ZeKernelDesc*, H*) = nullptr;
  uint32_t (*zeKernelDestroy)(H) = nullptr;
  uint32_t (*zeKernelSetGroupSize)(H, uint32_t, uint32_t, uint32_t) = nullptr;
  uint32_t (*zeKernelSetArgumentValue)(H, uint32_t, size_t, const void*) = nullptr;
  uint32_t (*zeKernelSetIndirectAccess)(H, uint32_t) = nullptr;
  uint32_t (*zeKernelGetProperties)(H, ZeKernelProperties*) = nullptr;
  uint32_t (*zeEventPoolCreate)(H, const ZeEventPoolDesc*, uint32_t, H*, H*) = nullptr;
  uint32_t (*zeEventPoolDestroy)(H) = nullptr;
  uint32_t (*zeEventCreate)(H, const ZeEventDesc*, H*) = nullptr;
  uint32_t (*zeEventDestroy)(H) = nullptr;
  uint32_t (*zeEventHostSynchronize)(H, uint64_t) = nullptr;
  uint32_t (*zeEventHostReset)(H) = nullptr;
};

std::string hex(uint32_t v) {
  char b[16];
  std::snprintf(b, sizeof b, "0x%x", v);
  return b;
}

}  // namespace

struct Ctx {
  void* lib = nullptr;
  Api api;
  H driver = nullptr, device = nullptr, context = nullptr, list = nullptr, queue = nullptr;
  H active_list = nullptr;
  bool capture_needs_barrier = false;
  H pool = nullptr;
  H events[2] = {nullptr, nullptr};
  bool event_pending[2] = {false, false};
  void* staging[2] = {nullptr, nullptr};
  static constexpr size_t kStageBytes = 32u << 20;
  ZeDeviceProperties props;

  ~Ctx() {
    if (list) api.zeCommandListHostSynchronize(list, kForever);
    if (queue) api.zeCommandQueueSynchronize(queue, kForever);
    for (void*& s : staging)
      if (s) api.zeMemFree(context, s);
    for (H e : events)
      if (e) api.zeEventDestroy(e);
    if (pool) api.zeEventPoolDestroy(pool);
    if (queue) api.zeCommandQueueDestroy(queue);
    if (list) api.zeCommandListDestroy(list);
    if (context) api.zeContextDestroy(context);
    // The loader stays mapped for the life of the process (other handles may outlive this Ctx).
  }
};

namespace {

bool ze_ok(uint32_t r, const char* what, std::string& err) {
  if (r == 0) return true;
  err = std::string(what) + " failed: Level Zero result " + hex(r);
  return false;
}

bool load_api(Ctx& c, std::string& err) {
  c.lib = dlopen("libze_loader.so.1", RTLD_LAZY);
  if (!c.lib) c.lib = dlopen("libze_loader.so", RTLD_LAZY);
  if (!c.lib) {
    err = "libze_loader.so.1 not found (install the Intel Level Zero loader / compute runtime)";
    return false;
  }
  bool ok = true;
  std::string missing;
  auto get = [&](auto& fn, const char* name) {
    fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(c.lib, name));
    if (!fn) {
      ok = false;
      missing += std::string(" ") + name;
    }
  };
#define BF_LOAD(n) get(c.api.n, #n)
  BF_LOAD(zeInit);
  BF_LOAD(zeDriverGet);
  BF_LOAD(zeDeviceGet);
  BF_LOAD(zeDeviceGetProperties);
  BF_LOAD(zeDeviceGetComputeProperties);
  BF_LOAD(zeDeviceGetMemoryProperties);
  BF_LOAD(zeContextCreate);
  BF_LOAD(zeContextDestroy);
  BF_LOAD(zeCommandQueueCreate);
  BF_LOAD(zeCommandQueueDestroy);
  BF_LOAD(zeCommandQueueExecuteCommandLists);
  BF_LOAD(zeCommandQueueSynchronize);
  BF_LOAD(zeCommandListCreate);
  BF_LOAD(zeCommandListCreateImmediate);
  BF_LOAD(zeCommandListDestroy);
  BF_LOAD(zeCommandListClose);
  BF_LOAD(zeCommandListReset);
  BF_LOAD(zeCommandListHostSynchronize);
  BF_LOAD(zeCommandListAppendLaunchKernel);
  BF_LOAD(zeCommandListAppendMemoryCopy);
  BF_LOAD(zeCommandListAppendMemoryFill);
  BF_LOAD(zeCommandListAppendBarrier);
  BF_LOAD(zeMemAllocDevice);
  BF_LOAD(zeMemAllocHost);
  BF_LOAD(zeMemFree);
  BF_LOAD(zeModuleCreate);
  BF_LOAD(zeModuleDestroy);
  BF_LOAD(zeKernelCreate);
  BF_LOAD(zeKernelDestroy);
  BF_LOAD(zeKernelSetGroupSize);
  BF_LOAD(zeKernelSetArgumentValue);
  BF_LOAD(zeKernelSetIndirectAccess);
  BF_LOAD(zeKernelGetProperties);
  BF_LOAD(zeEventPoolCreate);
  BF_LOAD(zeEventPoolDestroy);
  BF_LOAD(zeEventCreate);
  BF_LOAD(zeEventDestroy);
  BF_LOAD(zeEventHostSynchronize);
  BF_LOAD(zeEventHostReset);
#undef BF_LOAD
  if (!ok) err = "missing Level Zero symbols:" + missing;
  return ok;
}

}  // namespace
#else
struct Ctx {};
#endif  // BF_XPU_HAVE_ZE

// =================================================================================================
// Device
// =================================================================================================
Device::Device() = default;
Device::~Device() = default;

#if BF_XPU_HAVE_ZE

bool Device::open(std::string& err) {
  auto c = std::make_shared<Ctx>();
  if (!load_api(*c, err)) return false;
  Api& a = c->api;
  if (!ze_ok(a.zeInit(1 /*ZE_INIT_FLAG_GPU_ONLY*/), "zeInit", err)) return false;
  uint32_t nd = 0;
  if (!ze_ok(a.zeDriverGet(&nd, nullptr), "zeDriverGet", err)) return false;
  std::vector<H> drivers(nd, nullptr);
  if (nd && !ze_ok(a.zeDriverGet(&nd, drivers.data()), "zeDriverGet", err)) return false;
  const char* want = std::getenv("BLACKFOLD_XPU_DEVICE");
  int want_idx = want ? std::atoi(want) : 0;
  int seen = 0;
  for (uint32_t d = 0; d < nd; ++d) {
    if (!drivers[d]) continue;
    uint32_t nv = 0;
    if (!ze_ok(a.zeDeviceGet(drivers[d], &nv, nullptr), "zeDeviceGet", err)) return false;
    std::vector<H> devs(nv, nullptr);
    if (nv && !ze_ok(a.zeDeviceGet(drivers[d], &nv, devs.data()), "zeDeviceGet", err)) return false;
    for (H dev : devs) {
      if (!dev) continue;
      ZeDeviceProperties p;
      if (!ze_ok(a.zeDeviceGetProperties(dev, &p), "zeDeviceGetProperties", err)) return false;
      if (p.vendorId != 0x8086 || p.type != 1 /*ZE_DEVICE_TYPE_GPU*/) continue;
      if (seen++ != want_idx) continue;
      c->driver = drivers[d];
      c->device = dev;
      c->props = p;
      goto found;
    }
  }
  err = "no Intel GPU found through Level Zero";
  return false;
found:
  {
    ZeContextDesc cd;
    if (!ze_ok(a.zeContextCreate(c->driver, &cd, &c->context), "zeContextCreate", err)) return false;
    ZeQueueDesc qd;
    qd.ordinal = 0;
    qd.flags = kQueueInOrder;
    qd.mode = 2;  // asynchronous
    if (!ze_ok(a.zeCommandListCreateImmediate(c->context, c->device, &qd, &c->list), "zeCommandListCreateImmediate", err))
      return false;
    c->active_list = c->list;
    // Regular command queue for executing captured (reusable) command lists.
    if (a.zeCommandQueueCreate(c->context, c->device, &qd, &c->queue) != 0) {
      qd.flags = 0;
      if (!ze_ok(a.zeCommandQueueCreate(c->context, c->device, &qd, &c->queue), "zeCommandQueueCreate", err))
        return false;
    }

    ZeEventPoolDesc pd;
    pd.flags = kPoolHostVisible;
    pd.count = 2;
    H dev = c->device;
    if (!ze_ok(a.zeEventPoolCreate(c->context, &pd, 1, &dev, &c->pool), "zeEventPoolCreate", err)) return false;
    for (uint32_t i = 0; i < 2; ++i) {
      ZeEventDesc ed;
      ed.index = i;
      ed.signal = 1u << 0;  // host scope: the staging copy is waited on from the CPU
      ed.wait = 1u << 0;
      if (!ze_ok(a.zeEventCreate(c->pool, &ed, &c->events[i]), "zeEventCreate", err)) return false;
    }

    info_ = DeviceInfo{};
    info_.name = c->props.name;
    info_.vendor_id = c->props.vendorId;
    info_.device_id = c->props.deviceId;
    info_.core_clock_mhz = c->props.coreClockRate;
    info_.slices = c->props.numSlices;
    info_.subslices_per_slice = c->props.numSubslicesPerSlice;
    info_.eus_per_subslice = c->props.numEUsPerSubslice;
    info_.threads_per_eu = c->props.numThreadsPerEU;
    info_.simd_width = c->props.physicalEUSimdWidth;
    info_.max_alloc_bytes = c->props.maxMemAllocSize;
    info_.timer_hz = c->props.timerResolution;

    ZeComputeProperties cp;
    if (a.zeDeviceGetComputeProperties(c->device, &cp) == 0 && cp.maxTotalGroupSize) {
      info_.max_workgroup_size = cp.maxTotalGroupSize;
      info_.max_shared_local_mem = cp.maxSharedLocalMemory;
    } else {
      info_.max_workgroup_size = 1024;
    }

    // NEO answers a count query with 0; ask with room for 8 modules (ze.zig coreMemory).
    for (uint32_t stype : {0x7u, 0x5u}) {
      std::array<ZeMemoryProperties, 8> mp;
      for (auto& m : mp) m.stype = stype;
      uint32_t n = static_cast<uint32_t>(mp.size());
      if (a.zeDeviceGetMemoryProperties(c->device, &n, mp.data()) != 0) continue;
      uint64_t total = 0;
      for (uint32_t i = 0; i < std::min<uint32_t>(n, mp.size()); ++i) {
        total += mp[i].totalSize;
        if (mp[i].maxClockRate) info_.mem_clock_mhz = mp[i].maxClockRate;
        if (mp[i].maxBusWidth) info_.mem_bus_width = mp[i].maxBusWidth;
      }
      if (total) {
        info_.vram_bytes = total;
        break;
      }
    }
  }
  ctx_ = std::move(c);
  return true;
}

Buffer Device::alloc_device(size_t bytes, std::string& err) {
  Buffer b;
  if (!ctx_) {
    err = "device not open";
    return b;
  }
  if (bytes == 0) bytes = 16;
  ZeDeviceAllocDesc d;
  void* p = nullptr;
  if (!ze_ok(ctx_->api.zeMemAllocDevice(ctx_->context, &d, bytes, 4096, ctx_->device, &p), "zeMemAllocDevice", err) || !p) {
    err += " (" + std::to_string(bytes >> 20) + " MiB; max single allocation " +
           std::to_string(info_.max_alloc_bytes >> 20) + " MiB)";
    return b;
  }
  b.ctx_ = ctx_;
  b.ptr_ = p;
  b.bytes_ = bytes;
  b.kind_ = MemKind::Device;
  return b;
}

Buffer Device::alloc_host(size_t bytes, std::string& err) {
  Buffer b;
  if (!ctx_) {
    err = "device not open";
    return b;
  }
  if (bytes == 0) bytes = 16;
  ZeHostAllocDesc d;
  void* p = nullptr;
  if (!ze_ok(ctx_->api.zeMemAllocHost(ctx_->context, &d, bytes, 4096, &p), "zeMemAllocHost", err) || !p) {
    err += " (" + std::to_string(bytes >> 20) + " MiB)";
    return b;
  }
  b.ctx_ = ctx_;
  b.ptr_ = p;
  b.bytes_ = bytes;
  b.kind_ = MemKind::Host;
  return b;
}

Buffer::~Buffer() { reset(); }
void Buffer::reset() {
  if (ctx_ && ptr_) ctx_->api.zeMemFree(ctx_->context, ptr_);
  ctx_.reset();
  ptr_ = nullptr;
  bytes_ = 0;
  kind_ = MemKind::None;
}

bool Device::copy(void* dst, const void* src, size_t bytes, std::string& err) {
  if (!ctx_) return err = "device not open", false;
  if (bytes == 0) return true;
  if (!ze_ok(ctx_->api.zeCommandListAppendMemoryCopy(ctx_->active_list, dst, src, bytes, nullptr, 0, nullptr),
             "zeCommandListAppendMemoryCopy", err))
    return false;
  if (ctx_->capture_needs_barrier)
    return ze_ok(ctx_->api.zeCommandListAppendBarrier(ctx_->active_list, nullptr, 0, nullptr),
                 "zeCommandListAppendBarrier", err);
  return true;
}

bool Device::fill(void* dst, uint8_t value, size_t bytes, std::string& err) {
  if (!ctx_) return err = "device not open", false;
  if (bytes == 0) return true;
  if (!ze_ok(ctx_->api.zeCommandListAppendMemoryFill(ctx_->active_list, dst, &value, 1, bytes, nullptr, 0, nullptr),
             "zeCommandListAppendMemoryFill", err))
    return false;
  if (ctx_->capture_needs_barrier)
    return ze_ok(ctx_->api.zeCommandListAppendBarrier(ctx_->active_list, nullptr, 0, nullptr),
                 "zeCommandListAppendBarrier", err);
  return true;
}

bool Device::barrier(std::string& err) {
  if (!ctx_) return err = "device not open", false;
  return ze_ok(ctx_->api.zeCommandListAppendBarrier(ctx_->active_list, nullptr, 0, nullptr),
               "zeCommandListAppendBarrier", err);
}

bool Device::synchronize(std::string& err) {
  if (!ctx_) return err = "device not open", false;
  return ze_ok(ctx_->api.zeCommandListHostSynchronize(ctx_->list, kForever), "zeCommandListHostSynchronize", err);
}

CommandList::~CommandList() { reset(); }
void CommandList::reset() {
  if (ctx_ && handle_) ctx_->api.zeCommandListDestroy(handle_);
  ctx_.reset();
  handle_ = nullptr;
  closed_ = false;
  in_order_ = false;
}

bool Device::create_command_list(CommandList& out, std::string& err) {
  if (!ctx_) return err = "device not open", false;
  out.reset();
  ZeCommandListDesc d;
  d.commandQueueGroupOrdinal = 0;
  d.flags = kCmdListInOrder;
  H cl = nullptr;
  bool in_order = true;
  if (ctx_->api.zeCommandListCreate(ctx_->context, ctx_->device, &d, &cl) != 0) {
    d.flags = 0;
    in_order = false;
    if (!ze_ok(ctx_->api.zeCommandListCreate(ctx_->context, ctx_->device, &d, &cl), "zeCommandListCreate", err))
      return false;
  }
  out.ctx_ = ctx_;
  out.handle_ = cl;
  out.closed_ = false;
  out.in_order_ = in_order;
  return true;
}

bool Device::begin_capture(CommandList& cl, std::string& err) {
  if (!ctx_) return err = "device not open", false;
  if (!cl.valid()) return err = "command list not created", false;
  if (ctx_->active_list != ctx_->list) return err = "capture already in progress", false;
  if (cl.closed_) {
    if (!ze_ok(ctx_->api.zeCommandListReset(cl.handle_), "zeCommandListReset", err)) return false;
    cl.closed_ = false;
  }
  ctx_->active_list = cl.handle_;
  ctx_->capture_needs_barrier = !cl.in_order_;
  return true;
}

bool Device::end_capture(CommandList& cl, std::string& err) {
  if (!ctx_) return err = "device not open", false;
  if (ctx_->active_list != cl.handle_) return err = "command list is not currently capturing", false;
  ctx_->active_list = ctx_->list;
  ctx_->capture_needs_barrier = false;
  if (!ze_ok(ctx_->api.zeCommandListClose(cl.handle_), "zeCommandListClose", err)) return false;
  cl.closed_ = true;
  return true;
}

bool Device::execute(CommandList& cl, std::string& err) {
  if (!ctx_) return err = "device not open", false;
  if (!cl.valid() || !cl.closed_) return err = "command list not closed", false;
  H h = cl.handle_;
  if (!ze_ok(ctx_->api.zeCommandQueueExecuteCommandLists(ctx_->queue, 1, &h, nullptr),
             "zeCommandQueueExecuteCommandLists", err))
    return false;
  return ze_ok(ctx_->api.zeCommandQueueSynchronize(ctx_->queue, kForever), "zeCommandQueueSynchronize", err);
}

bool Device::upload(void* dst, const void* src, size_t bytes, std::string& err) {
  if (!ctx_) return err = "device not open", false;
  Ctx& c = *ctx_;
  for (void*& s : c.staging) {
    if (s) continue;
    ZeHostAllocDesc d;
    if (!ze_ok(c.api.zeMemAllocHost(c.context, &d, Ctx::kStageBytes, 4096, &s), "zeMemAllocHost(staging)", err)) return false;
  }
  const auto* in = static_cast<const uint8_t*>(src);
  auto* out = static_cast<uint8_t*>(dst);
  size_t done = 0;
  int slot = 0;
  while (done < bytes) {
    const size_t n = std::min(Ctx::kStageBytes, bytes - done);
    if (c.event_pending[slot]) {  // wait for the copy that last used this staging buffer
      if (!ze_ok(c.api.zeEventHostSynchronize(c.events[slot], kForever), "zeEventHostSynchronize", err)) return false;
      c.api.zeEventHostReset(c.events[slot]);
      c.event_pending[slot] = false;
    }
    std::memcpy(c.staging[slot], in + done, n);
    if (!ze_ok(c.api.zeCommandListAppendMemoryCopy(c.list, out + done, c.staging[slot], n, c.events[slot], 0, nullptr),
               "zeCommandListAppendMemoryCopy(upload)", err))
      return false;
    c.event_pending[slot] = true;
    done += n;
    slot ^= 1;
  }
  for (int s = 0; s < 2; ++s) {
    if (!c.event_pending[s]) continue;
    if (!ze_ok(c.api.zeEventHostSynchronize(c.events[s], kForever), "zeEventHostSynchronize", err)) return false;
    c.api.zeEventHostReset(c.events[s]);
    c.event_pending[s] = false;
  }
  return true;
}

static bool create_module(const std::shared_ptr<Ctx>& ctx, uint32_t format, const uint8_t* data, size_t size,
                          const std::string& build_opts, Module& m, void*& handle, std::string& err) {
  ZeModuleDesc md;
  md.format = format;
  md.inputSize = size;
  md.pInputModule = data;
  md.pBuildFlags = build_opts.empty() ? nullptr : build_opts.c_str();
  H log = nullptr;
  H mod = nullptr;
  (void)m;
  const uint32_t r = ctx->api.zeModuleCreate(ctx->context, ctx->device, &md, &mod, &log);
  if (r != 0) {
    err = "zeModuleCreate failed: Level Zero result " + hex(r);
    return false;
  }
  handle = mod;
  return true;
}

bool Device::load_native(const std::vector<uint8_t>& bin, Module& out, std::string& err) {
  if (!ctx_) return err = "device not open", false;
  void* h = nullptr;
  if (!create_module(ctx_, 1, bin.data(), bin.size(), "", out, h, err)) return false;
  out.ctx_ = ctx_;
  out.handle_ = h;
  out.native_ = true;
  return true;
}

bool Device::load_spirv(const std::vector<uint8_t>& spv, const std::string& build_opts, Module& out, std::string& err) {
  if (!ctx_) return err = "device not open", false;
  void* h = nullptr;
  if (!create_module(ctx_, 0, spv.data(), spv.size(), build_opts, out, h, err)) return false;
  out.ctx_ = ctx_;
  out.handle_ = h;
  out.native_ = false;
  return true;
}

void Module::reset() {
  if (ctx_ && handle_) ctx_->api.zeModuleDestroy(handle_);
  ctx_.reset();
  handle_ = nullptr;
}
Module::~Module() { reset(); }

bool Module::kernel(const std::string& name, Kernel& out, std::string& err) const {
  if (!ctx_ || !handle_) return err = "module not loaded", false;
  ZeKernelDesc kd;
  kd.pKernelName = name.c_str();
  H k = nullptr;
  if (!ze_ok(ctx_->api.zeKernelCreate(handle_, &kd, &k), ("zeKernelCreate(" + name + ")").c_str(), err)) return false;
  // Kernels dereference USM pointers stored inside buffers (expert / PLE shard tables): host + device.
  ctx_->api.zeKernelSetIndirectAccess(k, 0x1 | 0x2);
  ZeKernelProperties kp;
  uint32_t spill = 0;
  if (ctx_->api.zeKernelGetProperties(k, &kp) == 0) spill = kp.spillMemSize;
  out.reset();
  out.ctx_ = ctx_;
  out.handle_ = k;
  out.name_ = name;
  out.spill_ = spill;
  return true;
}

void Kernel::reset() {
  if (ctx_ && handle_) ctx_->api.zeKernelDestroy(handle_);
  ctx_.reset();
  handle_ = nullptr;
}
Kernel::~Kernel() { reset(); }

bool Kernel::bind_begin(Dim3 local, std::string& err) {
  if (!ctx_ || !handle_) return err = "kernel not created", false;
  return ze_ok(ctx_->api.zeKernelSetGroupSize(handle_, local.x, local.y, local.z), "zeKernelSetGroupSize", err);
}

bool Kernel::bind_arg(uint32_t index, const void* value, size_t size, std::string& err) {
  if (!ze_ok(ctx_->api.zeKernelSetArgumentValue(handle_, index, size, value), "zeKernelSetArgumentValue", err)) {
    err += " (kernel " + name_ + ", arg " + std::to_string(index) + ")";
    return false;
  }
  return true;
}

bool Kernel::submit(Dim3 groups, std::string& err) {
  ZeGroupCount gc{groups.x, groups.y, groups.z};
  if (!ze_ok(ctx_->api.zeCommandListAppendLaunchKernel(ctx_->active_list, handle_, &gc, nullptr, 0, nullptr),
             "zeCommandListAppendLaunchKernel", err)) {
    err += " (kernel " + name_ + ")";
    return false;
  }
  if (ctx_->capture_needs_barrier) {
    if (!ze_ok(ctx_->api.zeCommandListAppendBarrier(ctx_->active_list, nullptr, 0, nullptr),
               "zeCommandListAppendBarrier", err))
      return false;
  }
  return true;
}

#else  // !BF_XPU_HAVE_ZE -- stubs so every translation unit still links on non-Linux hosts

static const char* kNoZe = "Intel XPU (Level Zero) backend requires Linux with libze_loader";
bool Device::open(std::string& err) { return err = kNoZe, false; }
Buffer Device::alloc_device(size_t, std::string& err) { err = kNoZe; return {}; }
Buffer Device::alloc_host(size_t, std::string& err) { err = kNoZe; return {}; }
Buffer::~Buffer() = default;
void Buffer::reset() {}
bool Device::copy(void*, const void*, size_t, std::string& err) { return err = kNoZe, false; }
bool Device::fill(void*, uint8_t, size_t, std::string& err) { return err = kNoZe, false; }
bool Device::barrier(std::string& err) { return err = kNoZe, false; }
bool Device::synchronize(std::string& err) { return err = kNoZe, false; }
CommandList::~CommandList() = default;
void CommandList::reset() {}
bool Device::create_command_list(CommandList&, std::string& err) { return err = kNoZe, false; }
bool Device::begin_capture(CommandList&, std::string& err) { return err = kNoZe, false; }
bool Device::end_capture(CommandList&, std::string& err) { return err = kNoZe, false; }
bool Device::execute(CommandList&, std::string& err) { return err = kNoZe, false; }
bool Device::upload(void*, const void*, size_t, std::string& err) { return err = kNoZe, false; }
bool Device::load_native(const std::vector<uint8_t>&, Module&, std::string& err) { return err = kNoZe, false; }
bool Device::load_spirv(const std::vector<uint8_t>&, const std::string&, Module&, std::string& err) { return err = kNoZe, false; }
void Module::reset() {}
Module::~Module() = default;
bool Module::kernel(const std::string&, Kernel&, std::string& err) const { return err = kNoZe, false; }
void Kernel::reset() {}
Kernel::~Kernel() = default;
bool Kernel::bind_begin(Dim3, std::string& err) { return err = kNoZe, false; }
bool Kernel::bind_arg(uint32_t, const void*, size_t, std::string& err) { return err = kNoZe, false; }
bool Kernel::submit(Dim3, std::string& err) { return err = kNoZe, false; }

#endif  // BF_XPU_HAVE_ZE

// Move operations (identical on both paths).
Buffer::Buffer(Buffer&& o) noexcept
    : ctx_(std::move(o.ctx_)), ptr_(o.ptr_), bytes_(o.bytes_), kind_(o.kind_) {
  o.ptr_ = nullptr;
  o.bytes_ = 0;
  o.kind_ = MemKind::None;
}
Buffer& Buffer::operator=(Buffer&& o) noexcept {
  if (this != &o) {
    reset();
    ctx_ = std::move(o.ctx_);
    ptr_ = o.ptr_;
    bytes_ = o.bytes_;
    kind_ = o.kind_;
    o.ptr_ = nullptr;
    o.bytes_ = 0;
    o.kind_ = MemKind::None;
  }
  return *this;
}
Kernel::Kernel(Kernel&& o) noexcept
    : ctx_(std::move(o.ctx_)), handle_(o.handle_), name_(std::move(o.name_)), spill_(o.spill_) {
  o.handle_ = nullptr;
}
Kernel& Kernel::operator=(Kernel&& o) noexcept {
  if (this != &o) {
    reset();
    ctx_ = std::move(o.ctx_);
    handle_ = o.handle_;
    name_ = std::move(o.name_);
    spill_ = o.spill_;
    o.handle_ = nullptr;
  }
  return *this;
}
Module::Module(Module&& o) noexcept : ctx_(std::move(o.ctx_)), handle_(o.handle_), native_(o.native_) {
  o.handle_ = nullptr;
}
Module& Module::operator=(Module&& o) noexcept {
  if (this != &o) {
    reset();
    ctx_ = std::move(o.ctx_);
    handle_ = o.handle_;
    native_ = o.native_;
    o.handle_ = nullptr;
  }
  return *this;
}
CommandList::CommandList(CommandList&& o) noexcept
    : ctx_(std::move(o.ctx_)), handle_(o.handle_), closed_(o.closed_), in_order_(o.in_order_) {
  o.handle_ = nullptr;
  o.closed_ = false;
  o.in_order_ = false;
}
CommandList& CommandList::operator=(CommandList&& o) noexcept {
  if (this != &o) {
    reset();
    ctx_ = std::move(o.ctx_);
    handle_ = o.handle_;
    closed_ = o.closed_;
    in_order_ = o.in_order_;
    o.handle_ = nullptr;
    o.closed_ = false;
    o.in_order_ = false;
  }
  return *this;
}

bool Device::load_module(const std::string& cl_path, const std::string& build_opts, Module& out, std::string& err) {
  if (!ctx_) return err = "device not open", false;
  std::vector<uint8_t> bin;
  std::string native_err;
  const std::string dev = ocloc_device_for_pci(info_.device_id);
  if (compile_opencl_to_bmg_native(cl_path, build_opts, bin, native_err, dev)) {
    std::string e;
    if (load_native(bin, out, e)) return true;
    native_err = "native binary rejected by the driver: " + e;
  }
  std::vector<uint8_t> spv;
  std::string spv_err;
  if (compile_opencl_to_spirv(cl_path, build_opts, spv, spv_err)) {
    std::string e;
    if (load_spirv(spv, build_opts, out, e)) {
      std::fprintf(stderr, "[xpu] warning: native compile unavailable (%.120s...); using driver JIT from SPIR-V\n",
                   native_err.c_str());
      return true;
    }
    spv_err = "driver rejected SPIR-V: " + e;
  }
  err = "could not build " + cl_path + "\n--- native ---\n" + native_err + "\n--- spir-v ---\n" + spv_err;
  return false;
}

}  // namespace bf::xpu
