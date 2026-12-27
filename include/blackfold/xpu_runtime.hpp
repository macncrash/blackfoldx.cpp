// Dynamic Level Zero runtime for the opt-in Intel Arc Pro (Battlemage Xe2 / `bmg`) XPU backend.
//
// Level Zero is opened with dlopen("libze_loader.so.1") and only the C ABI structs this backend
// needs are declared in ze_runtime.cpp, so no oneAPI / Level Zero headers are required to build.
// On hosts without Linux (or without the loader) Device::open() fails cleanly with a message.
//
// Ownership: Device owns a shared context; Buffer / Module / Kernel keep that context alive, so
// destruction order never matters.  Everything is submitted on ONE in-order immediate command
// list (zeCommandListCreateImmediate): launches, copies and fills execute in submission order and
// synchronize() is the only host wait.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace bf::xpu {

struct Ctx;  // opaque: Level Zero API table, context, device, immediate list (ze_runtime.cpp)

// Build options used for every Qwen4 kernel.  FP_CONTRACT is also disabled inside the .cl file.
inline constexpr const char* kDefaultBuildOpts = "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt";
inline constexpr const char* kCacheDir = "/tmp/blackfold-xpu-cache";

// Work-group geometry shared by qwen4_bmg.cl, the engine and the probe.  Every kernel that carries
// reqd_work_group_size in the .cl file MUST be launched with exactly this local size.
namespace geom {
inline constexpr int kSubGroup = 16;       // intel_reqd_sub_group_size(16)
inline constexpr int kGemvWg = 128;        // 8 sub-groups -> 8 output columns per group
inline constexpr int kGemvCols = 8;
inline constexpr int kGemvMaxRows = 8;     // activation rows sharing one weight read
inline constexpr int kQuantWg = 128;       // 8 sub-groups -> 8 rows per group
inline constexpr int kElemWg = 256;        // 1-D elementwise kernels
inline constexpr int kNormWg = 256;        // q4_hc_norm_streams
inline constexpr int kGdnWg = 512;         // q4_gdn_step: one group per value head
inline constexpr int kQsaWg = 256;         // q4_qsa_prep / q4_qsa_select / q4_qsa_step
inline constexpr int kQsaScoreWg = 128;    // q4_qsa_score: 8 sub-groups = 8 indexer blocks
inline constexpr int kPleGatherWg = 128;
inline constexpr int kPleGateWg = 256;
inline constexpr int kRouteWg = 16;        // one sub-group per row
inline constexpr int kMoeWg = 128;         // 8 sub-groups -> 8 columns per group
inline constexpr int kArgmaxWg = 512;
inline constexpr int kBwWg = 256;
}  // namespace geom

struct DeviceInfo {
  std::string name;
  uint32_t vendor_id = 0;
  uint32_t device_id = 0;           // PCI device ID
  uint32_t core_clock_mhz = 0;
  uint32_t slices = 0;
  uint32_t subslices_per_slice = 0; // Xe-cores per slice
  uint32_t eus_per_subslice = 0;
  uint32_t threads_per_eu = 0;
  uint32_t simd_width = 0;
  uint32_t max_workgroup_size = 0;
  uint32_t max_shared_local_mem = 0;
  uint64_t max_alloc_bytes = 0;     // largest single zeMemAllocDevice
  uint64_t vram_bytes = 0;          // total device memory (zeDeviceGetMemoryProperties)
  uint32_t mem_clock_mhz = 0;
  uint32_t mem_bus_width = 0;
  uint64_t timer_hz = 0;
  uint32_t xe_cores() const { return slices * subslices_per_slice; }
};

struct Dim3 {
  uint32_t x = 1, y = 1, z = 1;
};

enum class MemKind : uint8_t { None, Device, Host };

// RAII USM allocation (zeMemAllocDevice / zeMemAllocHost); move-only.
class Buffer {
 public:
  Buffer() = default;
  ~Buffer();
  Buffer(Buffer&&) noexcept;
  Buffer& operator=(Buffer&&) noexcept;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  void* ptr() const { return ptr_; }
  template <typename T>
  T* as() const {
    return static_cast<T*>(ptr_);
  }
  size_t bytes() const { return bytes_; }
  MemKind kind() const { return kind_; }
  explicit operator bool() const { return ptr_ != nullptr; }
  void reset();

 private:
  friend class Device;
  std::shared_ptr<Ctx> ctx_;
  void* ptr_ = nullptr;
  size_t bytes_ = 0;
  MemKind kind_ = MemKind::None;
};

// One kernel of a loaded module.  Arguments are bound at launch time (value semantics: pass
// void* for USM pointers, int32_t / int64_t / uint64_t / float for scalars -- sizes must match the
// OpenCL signature exactly).
class Kernel {
 public:
  Kernel() = default;
  ~Kernel();
  Kernel(Kernel&&) noexcept;
  Kernel& operator=(Kernel&&) noexcept;
  Kernel(const Kernel&) = delete;
  Kernel& operator=(const Kernel&) = delete;

  bool valid() const { return handle_ != nullptr; }
  const std::string& name() const { return name_; }
  uint32_t spill_bytes() const { return spill_; }

  // Appends one launch of `groups` work-groups of `local` items to the immediate list.
  template <typename... Args>
  bool launch(Dim3 groups, Dim3 local, std::string& err, const Args&... args) {
    uint32_t i = 0;
    if (!bind_begin(local, err)) return false;
    const bool ok = (bind_arg(i++, &args, sizeof(Args), err) && ...);
    return ok && submit(groups, err);
  }
  bool launch(Dim3 groups, Dim3 local, std::string& err) {
    return bind_begin(local, err) && submit(groups, err);
  }

 private:
  friend class Device;
  friend class Module;
  void reset();
  bool bind_begin(Dim3 local, std::string& err);
  bool bind_arg(uint32_t index, const void* value, size_t size, std::string& err);
  bool submit(Dim3 groups, std::string& err);
  std::shared_ptr<Ctx> ctx_;
  void* handle_ = nullptr;
  std::string name_;
  uint32_t spill_ = 0;
};

class Module {
 public:
  Module() = default;
  ~Module();
  Module(Module&&) noexcept;
  Module& operator=(Module&&) noexcept;
  Module(const Module&) = delete;
  Module& operator=(const Module&) = delete;

  bool valid() const { return handle_ != nullptr; }
  bool native() const { return native_; }  // false: JIT-compiled from SPIR-V by the driver
  bool kernel(const std::string& name, Kernel& out, std::string& err) const;

 private:
  friend class Device;
  void reset();
  std::shared_ptr<Ctx> ctx_;
  void* handle_ = nullptr;
  bool native_ = true;
};

// Reusable regular Level Zero command list (graph equivalent).  Record once with
// Device::begin_capture / end_capture, then replay with Device::execute.
class CommandList {
 public:
  CommandList() = default;
  ~CommandList();
  CommandList(CommandList&&) noexcept;
  CommandList& operator=(CommandList&&) noexcept;
  CommandList(const CommandList&) = delete;
  CommandList& operator=(const CommandList&) = delete;

  bool valid() const { return handle_ != nullptr; }
  bool closed() const { return closed_; }
  bool in_order() const { return in_order_; }
  void reset();

 private:
  friend class Device;
  std::shared_ptr<Ctx> ctx_;
  void* handle_ = nullptr;
  bool closed_ = false;
  bool in_order_ = false;
};

class Device {
 public:
  Device();
  ~Device();
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  // Opens the first Intel GPU (or index BLACKFOLD_XPU_DEVICE) through Level Zero.
  bool open(std::string& err);
  bool is_open() const { return ctx_ != nullptr; }
  const DeviceInfo& info() const { return info_; }

  Buffer alloc_device(size_t bytes, std::string& err);
  Buffer alloc_host(size_t bytes, std::string& err);

  // Asynchronous (submission order) ops on the active list (immediate list, or captured CommandList).
  bool copy(void* dst, const void* src, size_t bytes, std::string& err);
  bool fill(void* dst, uint8_t value, size_t bytes, std::string& err);
  bool barrier(std::string& err);
  bool synchronize(std::string& err);

  // Regular command list capture & replay (Level Zero graph equivalent).
  bool create_command_list(CommandList& out, std::string& err);
  bool begin_capture(CommandList& cl, std::string& err);
  bool end_capture(CommandList& cl, std::string& err);
  bool execute(CommandList& cl, std::string& err);  // executes on regular queue and waits for completion

  // Host (pageable or mmap) -> USM through two pinned 32 MB staging buffers; returns once the data
  // is resident in `dst`.
  bool upload(void* dst, const void* src, size_t bytes, std::string& err);

  // Loads a kernel file: native binary from /tmp/blackfold-xpu-cache (or `ocloc compile -device
  // bmg`), falling back to SPIR-V (ocloc/clang + llvm-spirv) JIT when native compilation fails.
  bool load_module(const std::string& cl_path, const std::string& build_opts, Module& out, std::string& err);
  bool load_native(const std::vector<uint8_t>& bin, Module& out, std::string& err);
  bool load_spirv(const std::vector<uint8_t>& spv, const std::string& build_opts, Module& out, std::string& err);

 private:
  std::shared_ptr<Ctx> ctx_;
  DeviceInfo info_;
};

// `ocloc compile -file <cl> -device bmg -options "<opts>"`; result cached under kCacheDir keyed on
// (source bytes, options, device).  `ocloc_device` empty: derive from the PCI ID is not possible
// here, so "bmg", "bmg-g21" and "xe2-hpg" are tried in that order.
bool compile_opencl_to_bmg_native(const std::string& cl_source_path, const std::string& build_opts,
                                  std::vector<uint8_t>& out_bin, std::string& err,
                                  const std::string& ocloc_device = "");
// SPIR-V route (ocloc -spv_only, else clang -target spir64 + llvm-spirv), cached the same way.
bool compile_opencl_to_spirv(const std::string& cl_source_path, const std::string& build_opts,
                             std::vector<uint8_t>& out_spv, std::string& err);

// ocloc device acronym for a PCI device ID ("bmg" for Battlemage 0xE2xx, "" otherwise).
std::string ocloc_device_for_pci(uint32_t pci_device_id);

// Finds a kernel source: $BLACKFOLD_XPU_KERNELS/<file>, BLACKFOLD_XPU_KERNEL_DIR (compile-time),
// ./backends/xpu/kernels, then relative to the executable.  Empty string when not found.
std::string locate_kernel_source(const std::string& file_name);

}  // namespace bf::xpu
