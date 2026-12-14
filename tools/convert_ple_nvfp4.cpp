// Zero-dependency native C++20 FP8 -> NVFP4 PLE embedding converter for Qwen4-35B-A3B.
// Matches blackfold.cpp kernels/cuda/qwen4_layers.cu:ple_gather_kernel and
// kernels/cuda/qwen4_ops.cuh (e4m3_to_f, fp4_to_f, e2m1_mag_code).
//
// Build (FreeBSD, Linux, or macOS):
//   clang++ -std=c++20 -O3 -Wall -Wextra -pthread convert_ple_nvfp4.cpp -o blackfold-convert-ple
//
// Usage:
//   blackfold-convert-ple --src /path/to/Qwen4-35B-A3B-NVFP4 \
//                         --dst /path/to/Qwen4-35B-A3B-BLACKFOLDX [--threads 32] [--force]

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr const char* kPlePrefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
constexpr size_t kMaxWriteChunk = 256ull * 1024ull * 1024ull;  // < INT_MAX (FreeBSD iosize_max_clamp safe)

float g_e4m3_lut[256];
float g_pos_e4m3[127];  // codes 0x00..0x7E in strictly increasing order (0.0 .. 448.0)

void init_luts() {
  for (uint32_t code = 0; code < 256; ++code) {
    uint32_t e = (code >> 3) & 15u;
    uint32_t m = code & 7u;
    float v = 0.0f;
    if (e == 15u && m == 7u) {
      v = 0.0f;  // NaN -> 0 for safe max/quant
    } else if (e == 0u) {
      v = static_cast<float>(m) * (1.0f / 512.0f);  // m * 2^-9
    } else {
      uint32_t bits = ((e + 120u) << 23) | (m << 20);
      std::memcpy(&v, &bits, sizeof(float));
    }
    g_e4m3_lut[code] = (code & 128u) ? -v : v;
  }
  for (uint32_t c = 0; c < 127; ++c) {
    g_pos_e4m3[c] = g_e4m3_lut[c];
  }
}

inline float fp4_to_f(uint32_t code) {
  static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  float v = kMag[code & 7u];
  return (code & 8u) ? -v : v;
}

// ModelOpt / blackfold.cpp qwen4_ops.cuh:e2m1_mag_code (round-to-nearest-even).
inline uint32_t e2m1_mag_code(float y) {
  uint32_t c = 0u;
  c += y > 0.25f ? 1u : 0u;
  c += y >= 0.75f ? 1u : 0u;
  c += y > 1.25f ? 1u : 0u;
  c += y >= 1.75f ? 1u : 0u;
  c += y > 2.5f ? 1u : 0u;
  c += y >= 3.5f ? 1u : 0u;
  c += y > 5.0f ? 1u : 0u;
  return c;
}

// Exact round-to-nearest-even positive FP32 -> OCP E4M3fn code in [0..126] (saturates at 448.0).
inline uint8_t encode_pos_e4m3_rne(float x) {
  if (!(x > 0.0f)) return 0;
  if (x >= 448.0f) return 126;
  int lo = 0, hi = 126;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (g_pos_e4m3[mid] <= x) lo = mid;
    else hi = mid;
  }
  float d_lo = x - g_pos_e4m3[lo];
  float d_hi = g_pos_e4m3[hi] - x;
  if (d_lo < d_hi) return static_cast<uint8_t>(lo);
  if (d_hi < d_lo) return static_cast<uint8_t>(hi);
  return static_cast<uint8_t>((lo & 1) == 0 ? lo : hi);
}

inline float bf16_to_f32(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

struct TensorMeta {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t off_begin = 0;
  uint64_t off_end = 0;
};

struct MappedFile {
  int fd = -1;
  void* ptr = nullptr;
  size_t len = 0;
  uint64_t hdr_len = 0;
  std::string hdr_json;
  std::vector<TensorMeta> tensors;

  MappedFile() = default;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& o) noexcept
      : fd(o.fd),
        ptr(o.ptr),
        len(o.len),
        hdr_len(o.hdr_len),
        hdr_json(std::move(o.hdr_json)),
        tensors(std::move(o.tensors)) {
    o.fd = -1;
    o.ptr = nullptr;
    o.len = 0;
    o.hdr_len = 0;
  }
  MappedFile& operator=(MappedFile&&) = delete;

  bool open(const std::string& path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 8) {
      ::close(fd);
      fd = -1;
      return false;
    }
    len = static_cast<size_t>(st.st_size);
    ptr = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
      ptr = nullptr;
      ::close(fd);
      fd = -1;
      return false;
    }
    std::memcpy(&hdr_len, ptr, 8);
    if (hdr_len > len - 8) return false;
    hdr_json.assign(reinterpret_cast<const char*>(ptr) + 8, hdr_len);
    return parse_header();
  }

  const uint8_t* data_base() const { return reinterpret_cast<const uint8_t*>(ptr) + 8 + hdr_len; }
  size_t data_len() const { return len - 8 - static_cast<size_t>(hdr_len); }

  ~MappedFile() {
    if (ptr) ::munmap(ptr, len);
    if (fd >= 0) ::close(fd);
  }

 private:
  static void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
  }

  static bool parse_string(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\' && i + 1 < s.size()) {
        ++i;
        out.push_back(s[i++]);
      } else {
        out.push_back(s[i++]);
      }
    }
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    return true;
  }

  static bool parse_u64(const std::string& s, size_t& i, uint64_t& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
    uint64_t v = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
      v = v * 10 + static_cast<uint64_t>(s[i++] - '0');
    }
    out = v;
    return true;
  }

  static void skip_value(const std::string& s, size_t& i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') {
      std::string dummy;
      parse_string(s, i, dummy);
    } else if (s[i] == '{' || s[i] == '[') {
      char open_c = s[i], close_c = (open_c == '{') ? '}' : ']';
      int depth = 0;
      bool in_str = false;
      while (i < s.size()) {
        char c = s[i++];
        if (in_str) {
          if (c == '\\' && i < s.size()) ++i;
          else if (c == '"') in_str = false;
        } else {
          if (c == '"') in_str = true;
          else if (c == open_c) ++depth;
          else if (c == close_c && --depth == 0) break;
        }
      }
    } else {
      while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    }
  }

  bool parse_header() {
    size_t i = 0;
    const uint64_t dlen = data_len();
    skip_ws(hdr_json, i);
    if (i >= hdr_json.size() || hdr_json[i++] != '{') return false;
    while (i < hdr_json.size()) {
      skip_ws(hdr_json, i);
      if (i < hdr_json.size() && hdr_json[i] == '}') break;
      std::string key;
      if (!parse_string(hdr_json, i, key)) return false;
      skip_ws(hdr_json, i);
      if (i >= hdr_json.size() || hdr_json[i++] != ':') return false;
      skip_ws(hdr_json, i);
      if (key == "__metadata__") {
        skip_value(hdr_json, i);
      } else {
        if (i >= hdr_json.size() || hdr_json[i++] != '{') return false;
        TensorMeta tm;
        tm.name = key;
        while (i < hdr_json.size()) {
          skip_ws(hdr_json, i);
          if (i < hdr_json.size() && hdr_json[i] == '}') {
            ++i;
            break;
          }
          std::string fkey;
          if (!parse_string(hdr_json, i, fkey)) return false;
          skip_ws(hdr_json, i);
          if (i >= hdr_json.size() || hdr_json[i++] != ':') return false;
          if (fkey == "dtype") {
            if (!parse_string(hdr_json, i, tm.dtype)) return false;
          } else if (fkey == "shape") {
            skip_ws(hdr_json, i);
            if (i >= hdr_json.size() || hdr_json[i++] != '[') return false;
            while (i < hdr_json.size()) {
              skip_ws(hdr_json, i);
              if (hdr_json[i] == ']') {
                ++i;
                break;
              }
              uint64_t dim = 0;
              if (!parse_u64(hdr_json, i, dim)) return false;
              tm.shape.push_back(static_cast<int64_t>(dim));
              skip_ws(hdr_json, i);
              if (i < hdr_json.size() && hdr_json[i] == ',') ++i;
            }
          } else if (fkey == "data_offsets") {
            skip_ws(hdr_json, i);
            if (i >= hdr_json.size() || hdr_json[i++] != '[') return false;
            if (!parse_u64(hdr_json, i, tm.off_begin)) return false;
            skip_ws(hdr_json, i);
            if (i >= hdr_json.size() || hdr_json[i++] != ',') return false;
            if (!parse_u64(hdr_json, i, tm.off_end)) return false;
            skip_ws(hdr_json, i);
            if (i >= hdr_json.size() || hdr_json[i++] != ']') return false;
          } else {
            skip_value(hdr_json, i);
          }
          skip_ws(hdr_json, i);
          if (i < hdr_json.size() && hdr_json[i] == ',') ++i;
        }
        if (tm.off_begin > tm.off_end || tm.off_end > dlen) return false;
        tensors.push_back(std::move(tm));
      }
      skip_ws(hdr_json, i);
      if (i < hdr_json.size() && hdr_json[i] == ',') ++i;
    }
    return true;
  }
};

bool write_all(int fd, const void* buf, size_t len) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(buf);
  while (len > 0) {
    size_t chunk = std::min(len, kMaxWriteChunk);
    ssize_t n = ::write(fd, p, chunk);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    p += n;
    len -= static_cast<size_t>(n);
  }
  return true;
}

bool write_string_atomic(const std::string& path, const std::string& data) {
  std::string tmp = path + ".tmp";
  int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  bool ok = write_all(fd, data.data(), data.size()) && (::fsync(fd) == 0);
  if (::close(fd) != 0) ok = false;
  if (!ok) {
    ::unlink(tmp.c_str());
    return false;
  }
  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    return false;
  }
  return true;
}

bool read_file_string(const std::string& path, std::string& out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  out.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  return !in.bad();
}

bool copy_file_bytes(const std::string& src, const std::string& dst) {
  int in_fd = ::open(src.c_str(), O_RDONLY);
  if (in_fd < 0) return false;
  int out_fd = ::open(dst.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (out_fd < 0) {
    ::close(in_fd);
    return false;
  }
  std::vector<uint8_t> buf(4 * 1024 * 1024);
  bool ok = true;
  while (true) {
    ssize_t n = ::read(in_fd, buf.data(), buf.size());
    if (n < 0) {
      if (errno == EINTR) continue;
      ok = false;
      break;
    }
    if (n == 0) break;
    if (!write_all(out_fd, buf.data(), static_cast<size_t>(n))) {
      ok = false;
      break;
    }
  }
  if (::close(out_fd) != 0) ok = false;
  ::close(in_fd);
  return ok;
}

bool copy_dir_recursive(const std::string& src, const std::string& dst) {
  if (::mkdir(dst.c_str(), 0755) != 0 && errno != EEXIST) return false;
  DIR* d = ::opendir(src.c_str());
  if (!d) return false;
  bool ok = true;
  while (auto* ent = ::readdir(d)) {
    std::string name = ent->d_name;
    if (name == "." || name == "..") continue;
    std::string sp = src + "/" + name;
    std::string dp = dst + "/" + name;
    struct stat st {};
    // Use stat() (follow symlinks) so Hugging Face snapshot symlink trees copy cleanly.
    if (::stat(sp.c_str(), &st) != 0) {
      ok = false;
      break;
    }
    if (S_ISDIR(st.st_mode)) {
      if (!copy_dir_recursive(sp, dp)) {
        ok = false;
        break;
      }
    } else if (S_ISREG(st.st_mode)) {
      ::unlink(dp.c_str());
      if (::linkat(AT_FDCWD, sp.c_str(), AT_FDCWD, dp.c_str(), AT_SYMLINK_FOLLOW) != 0) {
        if (!copy_file_bytes(sp, dp)) {
          ok = false;
          break;
        }
      }
    }
  }
  ::closedir(d);
  return ok;
}

// Quantize a contiguous [rows, 128] FP8 E4M3fn tensor to NVFP4:
//   out_w: [rows, 64] U8 (low nibble even, high nibble odd)
//   out_s: [rows, 8]  F8_E4M3 (1 scale per 16 elements)
void quantize_shard_rows(const uint8_t* src, int64_t row_begin, int64_t row_end,
                         float fp8_scale, float scale_2, uint8_t* out_w, uint8_t* out_s) {
  const float six_s2 = 6.0f * scale_2;
  for (int64_t r = row_begin; r < row_end; ++r) {
    const uint8_t* sr = src + r * 128;
    uint8_t* wr = out_w + r * 64;
    uint8_t* sc = out_s + r * 8;
    for (int g = 0; g < 8; ++g) {
      float vals[16];
      float amax = 0.0f;
      const uint8_t* sg = sr + g * 16;
      for (int d = 0; d < 16; ++d) {
        float v = g_e4m3_lut[sg[d]] * fp8_scale;
        vals[d] = v;
        float av = std::fabs(v);
        if (av > amax) amax = av;
      }
      uint8_t sf_code = encode_pos_e4m3_rne(amax / six_s2);
      sc[g] = sf_code;
      float denom = g_e4m3_lut[sf_code] * scale_2;
      uint8_t* wg = wr + g * 8;
      for (int p = 0; p < 8; ++p) {
        float v0 = denom > 0.0f ? (vals[2 * p] / denom) : 0.0f;
        float v1 = denom > 0.0f ? (vals[2 * p + 1] / denom) : 0.0f;
        uint32_t c0 = e2m1_mag_code(std::fabs(v0));
        if (v0 < 0.0f && c0 != 0u) c0 |= 8u;
        uint32_t c1 = e2m1_mag_code(std::fabs(v1));
        if (v1 < 0.0f && c1 != 0u) c1 |= 8u;
        wg[p] = static_cast<uint8_t>((c0 & 0xFu) | ((c1 & 0xFu) << 4));
      }
    }
  }
}

struct OutTensor {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> owned_bytes;
  const uint8_t* raw_ptr = nullptr;
  size_t raw_len = 0;

  const uint8_t* data() const { return raw_ptr ? raw_ptr : owned_bytes.data(); }
  size_t size() const { return raw_ptr ? raw_len : owned_bytes.size(); }
};

bool write_safetensors_atomic(const std::string& path, const std::vector<OutTensor>& tensors) {
  std::ostringstream hdr;
  hdr << "{\"__metadata__\":{\"format\":\"pt\"}";
  uint64_t offset = 0;
  for (const auto& t : tensors) {
    uint64_t next = offset + t.size();
    hdr << ",\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
    for (size_t i = 0; i < t.shape.size(); ++i) {
      if (i) hdr << ",";
      hdr << t.shape[i];
    }
    hdr << "],\"data_offsets\":[" << offset << "," << next << "]}";
    offset = next;
  }
  hdr << "}";
  std::string hdr_str = hdr.str();
  while ((hdr_str.size() & 7u) != 0) hdr_str.push_back(' ');
  uint64_t hdr_len = hdr_str.size();

  std::string tmp = path + ".tmp";
  int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  bool ok = write_all(fd, &hdr_len, 8) && write_all(fd, hdr_str.data(), hdr_str.size());
  for (const auto& t : tensors) {
    if (!ok) break;
    ok = write_all(fd, t.data(), t.size());
  }
  if (ok && ::fsync(fd) != 0) ok = false;
  if (::close(fd) != 0) ok = false;
  if (!ok) {
    ::unlink(tmp.c_str());
    return false;
  }
  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    return false;
  }
  return true;
}

bool dir_is_nonempty(const std::string& path) {
  DIR* d = ::opendir(path.c_str());
  if (!d) return false;
  bool nonempty = false;
  while (auto* ent = ::readdir(d)) {
    std::string n = ent->d_name;
    if (n != "." && n != "..") {
      nonempty = true;
      break;
    }
  }
  ::closedir(d);
  return nonempty;
}

// Discover which shard files contain PLE tensors from model.safetensors.index.json.
bool discover_ple_shards(const std::string& index_text, std::vector<std::string>& out_files) {
  std::set<std::string> found;
  const std::string needle = std::string("\"") + kPlePrefix + ".";
  size_t pos = 0;
  while ((pos = index_text.find(needle, pos)) != std::string::npos) {
    size_t colon = index_text.find(':', pos + needle.size());
    if (colon == std::string::npos) break;
    size_t q1 = index_text.find('"', colon + 1);
    if (q1 == std::string::npos) break;
    size_t q2 = index_text.find('"', q1 + 1);
    if (q2 == std::string::npos) break;
    found.insert(index_text.substr(q1 + 1, q2 - q1 - 1));
    pos = q2 + 1;
  }
  out_files.assign(found.begin(), found.end());
  return !out_files.empty();
}

}  // namespace

int main(int argc, char** argv) {
  init_luts();
  std::string src_dir, dst_dir;
  int nthreads = 32;
  bool force = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--src" && i + 1 < argc) src_dir = argv[++i];
    else if (a == "--dst" && i + 1 < argc) dst_dir = argv[++i];
    else if (a == "--threads" && i + 1 < argc) nthreads = std::max(1, std::atoi(argv[++i]));
    else if (a == "--force") force = true;
    else {
      std::cerr << "Unknown or incomplete argument: " << a << "\n";
      return 2;
    }
  }
  if (src_dir.empty() || dst_dir.empty()) {
    std::cerr << "usage: " << argv[0] << " --src SRC_DIR --dst DST_DIR [--threads 32] [--force]\n";
    return 2;
  }

  // Guard: --src must exist and must NEVER alias --dst
  struct stat st_src {}, st_dst {};
  if (::stat(src_dir.c_str(), &st_src) != 0 || !S_ISDIR(st_src.st_mode)) {
    std::cerr << "ERROR: --src directory does not exist: " << src_dir << "\n";
    return 1;
  }
  if (::stat(dst_dir.c_str(), &st_dst) == 0) {
    if (st_src.st_dev == st_dst.st_dev && st_src.st_ino == st_dst.st_ino) {
      std::cerr << "ERROR: --src and --dst refer to the same directory (refusing destructive conversion).\n";
      return 1;
    }
    if (dir_is_nonempty(dst_dir) && !force) {
      std::cerr << "ERROR: --dst is non-empty (pass --force to overwrite): " << dst_dir << "\n";
      return 1;
    }
  } else {
    if (::mkdir(dst_dir.c_str(), 0755) != 0) {
      std::cerr << "ERROR: mkdir failed for " << dst_dir << ": " << std::strerror(errno) << "\n";
      return 1;
    }
  }

  auto t_start = std::chrono::steady_clock::now();

  // Read index and discover PLE shard files dynamically
  std::string index_text;
  if (!read_file_string(src_dir + "/model.safetensors.index.json", index_text) || index_text.empty()) {
    std::cerr << "ERROR: cannot read " << src_dir << "/model.safetensors.index.json\n";
    return 1;
  }
  std::vector<std::string> ple_files;
  if (!discover_ple_shards(index_text, ple_files)) {
    std::cerr << "ERROR: no PLE tensors found under " << kPlePrefix << " in index\n";
    return 1;
  }

  // 1. Open all PLE shards and extract FP8 weight_scale
  std::vector<MappedFile> mfs;
  mfs.reserve(ple_files.size());
  float fp8_scale = 0.0f;
  bool found_scale = false;
  const std::string scale_name = std::string(kPlePrefix) + ".weight_scale";
  const std::string shard_prefix = std::string(kPlePrefix) + ".shard_";

  for (const auto& fname : ple_files) {
    MappedFile mf;
    std::string p = src_dir + "/" + fname;
    if (!mf.open(p)) {
      std::cerr << "ERROR: failed to open or validate safetensors file " << p << "\n";
      return 1;
    }
    for (const auto& t : mf.tensors) {
      if (t.name == scale_name) {
        size_t nbytes = static_cast<size_t>(t.off_end - t.off_begin);
        const uint8_t* d = mf.data_base() + t.off_begin;
        if (t.dtype == "BF16" && nbytes == 2) {
          uint16_t b = 0;
          std::memcpy(&b, d, 2);
          fp8_scale = bf16_to_f32(b);
        } else if (t.dtype == "F32" && nbytes == 4) {
          std::memcpy(&fp8_scale, d, 4);
        } else {
          std::cerr << "ERROR: unsupported weight_scale dtype/size: " << t.dtype << " (" << nbytes << " B)\n";
          return 1;
        }
        found_scale = true;
      }
    }
    mfs.push_back(std::move(mf));
  }
  if (!found_scale || !std::isfinite(fp8_scale) || !(fp8_scale > 0.0f)) {
    std::cerr << "ERROR: missing or invalid FP8 PLE weight_scale (" << fp8_scale << ")\n";
    return 1;
  }
  std::cout << "FP8 PLE weight_scale = " << std::setprecision(9) << fp8_scale << "\n" << std::flush;

  // 2. Pass 1: exact global absmax across all PLE shard_*.weight tensors in parallel
  struct ShardJob {
    size_t file_idx;
    size_t tensor_idx;
  };
  std::vector<ShardJob> jobs;
  for (size_t fi = 0; fi < mfs.size(); ++fi) {
    for (size_t ti = 0; ti < mfs[fi].tensors.size(); ++ti) {
      const auto& t = mfs[fi].tensors[ti];
      if (t.name.starts_with(shard_prefix) && t.name.ends_with(".weight")) {
        if (t.dtype != "F8_E4M3" || t.shape.size() != 2 || t.shape[1] != 128) {
          std::cerr << "ERROR: unexpected PLE tensor " << t.name << " dtype=" << t.dtype << "\n";
          return 1;
        }
        uint64_t expected = static_cast<uint64_t>(t.shape[0]) * 128ull;
        if (t.off_end - t.off_begin != expected) {
          std::cerr << "ERROR: truncated PLE tensor " << t.name << "\n";
          return 1;
        }
        jobs.push_back({fi, ti});
      }
    }
  }
  if (jobs.empty()) {
    std::cerr << "ERROR: no FP8 PLE shard_*.weight tensors found\n";
    return 1;
  }
  std::cout << "Found " << jobs.size() << " FP8 PLE shards across " << ple_files.size()
            << " files. Scanning global absmax on " << nthreads << " threads...\n" << std::flush;

  std::atomic<size_t> cursor{0};
  std::vector<uint8_t> thread_max_code(static_cast<size_t>(nthreads), 0);
  {
    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t) {
      pool.emplace_back([&, t]() {
        uint8_t best_mag = 0;
        while (true) {
          size_t idx = cursor.fetch_add(1);
          if (idx >= jobs.size()) break;
          const auto& j = jobs[idx];
          const auto& tm = mfs[j.file_idx].tensors[j.tensor_idx];
          const uint8_t* ptr = mfs[j.file_idx].data_base() + tm.off_begin;
          size_t n = static_cast<size_t>(tm.off_end - tm.off_begin);
          for (size_t k = 0; k < n; ++k) {
            uint8_t mag = ptr[k] & 0x7Fu;
            if (mag != 0x7Fu && mag > best_mag) best_mag = mag;
          }
        }
        thread_max_code[static_cast<size_t>(t)] = best_mag;
      });
    }
    for (auto& th : pool) th.join();
  }
  uint8_t max_code = 0;
  for (uint8_t c : thread_max_code) max_code = std::max(max_code, c);
  float global_max = g_e4m3_lut[max_code] * fp8_scale;
  float scale_2 = std::max(global_max / (6.0f * 448.0f), 1e-12f);
  std::cout << "Global PLE absmax = " << global_max << " (max E4M3 code=0x" << std::hex
            << static_cast<int>(max_code) << std::dec << "), NVFP4 weight_scale_2 = "
            << std::scientific << std::setprecision(8) << scale_2 << std::fixed << "\n"
            << std::flush;

  // 3. Round-trip self-test across first, middle, and last shards (up to 4096 rows each)
  {
    std::vector<size_t> sample_idxs = {0};
    if (jobs.size() > 2) sample_idxs.push_back(jobs.size() / 2);
    if (jobs.size() > 1) sample_idxs.push_back(jobs.size() - 1);
    double dot = 0.0, norm_ref = 0.0, norm_rec = 0.0, diff2 = 0.0, max_err = 0.0;
    int64_t total_rows = 0;
    for (size_t sidx : sample_idxs) {
      const auto& j = jobs[sidx];
      const auto& tm = mfs[j.file_idx].tensors[j.tensor_idx];
      const uint8_t* src = mfs[j.file_idx].data_base() + tm.off_begin;
      int64_t test_rows = std::min<int64_t>(2048, tm.shape[0]);
      std::vector<uint8_t> pk(static_cast<size_t>(test_rows) * 64);
      std::vector<uint8_t> sf(static_cast<size_t>(test_rows) * 8);
      quantize_shard_rows(src, 0, test_rows, fp8_scale, scale_2, pk.data(), sf.data());
      for (int64_t r = 0; r < test_rows; ++r) {
        for (int d = 0; d < 128; ++d) {
          double ref = static_cast<double>(g_e4m3_lut[src[r * 128 + d]] * fp8_scale);
          uint32_t code = (static_cast<uint32_t>(pk[r * 64 + (d >> 1)]) >> ((d & 1) * 4)) & 15u;
          double rec = static_cast<double>(fp4_to_f(code) * g_e4m3_lut[sf[r * 8 + (d >> 4)]] * scale_2);
          dot += ref * rec;
          norm_ref += ref * ref;
          norm_rec += rec * rec;
          double err = rec - ref;
          diff2 += err * err;
          if (std::fabs(err) > max_err) max_err = std::fabs(err);
        }
      }
      total_rows += test_rows;
    }
    double denom_n = std::sqrt(norm_ref) * std::sqrt(norm_rec);
    double cos_sim = denom_n > 0.0 ? (dot / denom_n) : 0.0;
    double rel_l2 = norm_ref > 0.0 ? std::sqrt(diff2 / norm_ref) : 0.0;
    std::cout << "ROUND-TRIP CHECK (" << total_rows << " rows across " << sample_idxs.size()
              << " shards): cosine_sim=" << std::setprecision(6) << cos_sim
              << ", rel_l2_err=" << rel_l2 << ", max_abs_err=" << max_err << "\n"
              << std::flush;
    if (!(cos_sim > 0.99)) {
      std::cerr << "ERROR: round-trip cosine_sim too low (" << cos_sim << ")!\n";
      return 1;
    }
  }

  // 4. Remove stale commit marker on --force, then hardlink/copy all non-PLE files
  ::unlink((dst_dir + "/config.json").c_str());
  DIR* d = ::opendir(src_dir.c_str());
  if (!d) {
    std::cerr << "ERROR: cannot open " << src_dir << "\n";
    return 1;
  }
  while (auto* ent = ::readdir(d)) {
    std::string name = ent->d_name;
    if (name == "." || name == ".." || name == ".cache") continue;
    if (std::find(ple_files.begin(), ple_files.end(), name) != ple_files.end()) continue;
    if (name == "model.safetensors.index.json" || name == "config.json" || name == "hf_quant_config.json") {
      continue;
    }
    std::string sp = src_dir + "/" + name;
    std::string dp = dst_dir + "/" + name;
    struct stat st {};
    if (::stat(sp.c_str(), &st) != 0) {
      std::cerr << "ERROR: stat failed on " << sp << "\n";
      ::closedir(d);
      return 1;
    }
    if (S_ISDIR(st.st_mode)) {
      if (!copy_dir_recursive(sp, dp)) {
        std::cerr << "ERROR: failed copying directory " << sp << "\n";
        ::closedir(d);
        return 1;
      }
    } else if (S_ISREG(st.st_mode)) {
      ::unlink(dp.c_str());
      if (::linkat(AT_FDCWD, sp.c_str(), AT_FDCWD, dp.c_str(), AT_SYMLINK_FOLLOW) != 0) {
        if (!copy_file_bytes(sp, dp)) {
          std::cerr << "ERROR: failed copying file " << sp << "\n";
          ::closedir(d);
          return 1;
        }
      }
    }
  }
  ::closedir(d);

  // 5. Pass 2: convert PLE shards per file (passing any non-PLE tensors through verbatim!)
  std::map<std::string, std::string> new_ple_map;
  int64_t size_delta = 0;
  for (size_t fi = 0; fi < ple_files.size(); ++fi) {
    auto tf0 = std::chrono::steady_clock::now();
    std::vector<OutTensor> out_tensors;
    if (fi == 0) {
      OutTensor s2;
      s2.name = std::string(kPlePrefix) + ".weight_scale_2";
      s2.dtype = "F32";
      s2.shape = {1};
      s2.owned_bytes.resize(4);
      std::memcpy(s2.owned_bytes.data(), &scale_2, 4);
      new_ple_map[s2.name] = ple_files[fi];
      size_delta += 4;
      out_tensors.push_back(std::move(s2));
    }

    std::vector<const TensorMeta*> fweights;
    for (const auto& t : mfs[fi].tensors) {
      if (t.name == scale_name) {
        size_delta -= static_cast<int64_t>(t.off_end - t.off_begin);
      } else if (t.name.starts_with(shard_prefix) && t.name.ends_with(".weight")) {
        fweights.push_back(&t);
      } else {
        // Preserve any non-PLE tensor verbatim (and retain index mapping if under kPlePrefix)
        OutTensor keep;
        keep.name = t.name;
        keep.dtype = t.dtype;
        keep.shape = t.shape;
        keep.raw_ptr = mfs[fi].data_base() + t.off_begin;
        keep.raw_len = static_cast<size_t>(t.off_end - t.off_begin);
        if (t.name.starts_with(std::string(kPlePrefix) + ".")) {
          new_ple_map[t.name] = ple_files[fi];
        }
        out_tensors.push_back(std::move(keep));
      }
    }
    std::sort(fweights.begin(), fweights.end(),
              [](const TensorMeta* a, const TensorMeta* b) { return a->name < b->name; });

    size_t base_idx = out_tensors.size();
    out_tensors.resize(base_idx + fweights.size() * 2);
    for (size_t wi = 0; wi < fweights.size(); ++wi) {
      const TensorMeta* tm = fweights[wi];
      int64_t rows = tm->shape[0];
      std::string prefix = tm->name.substr(0, tm->name.size() - 7);
      auto& tw = out_tensors[base_idx + wi * 2];
      tw.name = prefix + ".weight";
      tw.dtype = "U8";
      tw.shape = {rows, 64};
      tw.owned_bytes.resize(static_cast<size_t>(rows) * 64);

      auto& ts = out_tensors[base_idx + wi * 2 + 1];
      ts.name = prefix + ".weight_scale";
      ts.dtype = "F8_E4M3";
      ts.shape = {rows, 8};
      ts.owned_bytes.resize(static_cast<size_t>(rows) * 8);

      size_delta += static_cast<int64_t>(tw.size() + ts.size()) - static_cast<int64_t>(tm->off_end - tm->off_begin);
      new_ple_map[tw.name] = ple_files[fi];
      new_ple_map[ts.name] = ple_files[fi];
    }

    std::atomic<size_t> next_w{0};
    std::vector<std::thread> pool;
    int workers = std::min<int>(nthreads, static_cast<int>(fweights.size()));
    for (int w = 0; w < workers; ++w) {
      pool.emplace_back([&]() {
        while (true) {
          size_t wi = next_w.fetch_add(1);
          if (wi >= fweights.size()) break;
          const TensorMeta* tm = fweights[wi];
          const uint8_t* src = mfs[fi].data_base() + tm->off_begin;
          auto& tw = out_tensors[base_idx + wi * 2];
          auto& ts = out_tensors[base_idx + wi * 2 + 1];
          quantize_shard_rows(src, 0, tm->shape[0], fp8_scale, scale_2,
                              tw.owned_bytes.data(), ts.owned_bytes.data());
        }
      });
    }
    for (auto& th : pool) th.join();

    std::string out_path = dst_dir + "/" + ple_files[fi];
    if (!write_safetensors_atomic(out_path, out_tensors)) {
      std::cerr << "ERROR: failed writing " << out_path << "\n";
      return 1;
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
    std::cout << "  [ok] " << ple_files[fi] << " (" << fweights.size() << " shards, "
              << std::setprecision(2) << sec << "s)\n" << std::flush;
  }

  // 6. Update model.safetensors.index.json atomically (handles pretty-printed JSON, validates edits)
  {
    std::istringstream iss(index_text);
    std::vector<std::string> kept_lines;
    std::string line;
    std::string ple_match = std::string("\"") + kPlePrefix + ".";
    size_t removed = 0;
    while (std::getline(iss, line)) {
      if (line.find(ple_match) != std::string::npos) {
        ++removed;
        continue;
      }
      // Update metadata.total_size if present
      size_t ts_pos = line.find("\"total_size\"");
      if (ts_pos != std::string::npos) {
        size_t colon = line.find(':', ts_pos);
        if (colon != std::string::npos) {
          size_t num_start = line.find_first_of("0123456789", colon);
          if (num_start != std::string::npos) {
            size_t num_end = line.find_first_not_of("0123456789", num_start);
            int64_t old_sz = std::stoll(line.substr(num_start, num_end - num_start));
            int64_t new_sz = std::max<int64_t>(0, old_sz + size_delta);
            line.replace(num_start, num_end - num_start, std::to_string(new_sz));
          }
        }
      }
      kept_lines.push_back(line);
    }
    if (removed == 0 || kept_lines.size() < 3) {
      std::cerr << "ERROR: index.json rewrite failed (minified or unexpected format; removed=" << removed << ")\n";
      return 1;
    }
    // Locate closing brace of "weight_map" object
    size_t wmap_line = kept_lines.size();
    for (size_t i = 0; i < kept_lines.size(); ++i) {
      if (kept_lines[i].find("\"weight_map\"") != std::string::npos) {
        wmap_line = i;
        break;
      }
    }
    size_t insert_pos = kept_lines.size();
    if (wmap_line < kept_lines.size()) {
      int depth = 0;
      for (size_t i = wmap_line; i < kept_lines.size(); ++i) {
        for (char c : kept_lines[i]) {
          if (c == '{') ++depth;
          else if (c == '}') {
            if (--depth == 0) {
              insert_pos = i;
              break;
            }
          }
        }
        if (insert_pos < kept_lines.size()) break;
      }
    }
    if (insert_pos == 0 || insert_pos >= kept_lines.size()) {
      std::cerr << "ERROR: could not find closing brace of weight_map in index.json\n";
      return 1;
    }
    size_t prev = insert_pos - 1;
    while (prev > 0 && kept_lines[prev].find_first_not_of(" \t\r\n") == std::string::npos) --prev;
    std::string& pl = kept_lines[prev];
    while (!pl.empty() && (pl.back() == '\r' || pl.back() == ' ')) pl.pop_back();
    if (!pl.empty() && pl.back() != ',' && pl.back() != '{') pl.push_back(',');

    std::ostringstream out;
    for (size_t i = 0; i < kept_lines.size(); ++i) {
      if (i == insert_pos) {
        size_t cnt = 0;
        for (const auto& [k, v] : new_ple_map) {
          out << "    \"" << k << "\": \"" << v << "\"";
          if (++cnt < new_ple_map.size()) out << ",";
          out << "\n";
        }
      }
      out << kept_lines[i] << "\n";
    }
    if (!write_string_atomic(dst_dir + "/model.safetensors.index.json", out.str())) {
      std::cerr << "ERROR: failed writing updated model.safetensors.index.json\n";
      return 1;
    }
  }

  // 7. Copy hf_quant_config.json verbatim if present (atomic)
  {
    std::string hqc;
    if (read_file_string(src_dir + "/hf_quant_config.json", hqc)) {
      if (!write_string_atomic(dst_dir + "/hf_quant_config.json", hqc)) {
        std::cerr << "ERROR: failed writing hf_quant_config.json\n";
        return 1;
      }
    }
  }

  // 8. Update config.json LAST (atomic commit marker: sets "ple_embedding_dtype": "nvfp4")
  {
    std::string cfg;
    if (!read_file_string(src_dir + "/config.json", cfg) || cfg.empty()) {
      std::cerr << "ERROR: cannot read " << src_dir << "/config.json\n";
      return 1;
    }
    const std::string key = "\"ple_embedding_dtype\"";
    size_t kpos = cfg.find(key);
    if (kpos != std::string::npos) {
      size_t colon = cfg.find(':', kpos + key.size());
      if (colon == std::string::npos) {
        std::cerr << "ERROR: malformed ple_embedding_dtype in config.json\n";
        return 1;
      }
      size_t p = colon + 1;
      while (p < cfg.size() && (cfg[p] == ' ' || cfg[p] == '\t' || cfg[p] == '\r' || cfg[p] == '\n')) ++p;
      if (p >= cfg.size() || cfg[p] != '"') {
        std::cerr << "ERROR: non-string ple_embedding_dtype in config.json\n";
        return 1;
      }
      size_t q2 = cfg.find('"', p + 1);
      if (q2 == std::string::npos) {
        std::cerr << "ERROR: unterminated ple_embedding_dtype string in config.json\n";
        return 1;
      }
      cfg.replace(p + 1, q2 - p - 1, "nvfp4");
    } else {
      const std::string anchor = "\"split_ngram_parts\"";
      size_t apos = cfg.find(anchor);
      if (apos == std::string::npos) {
        std::cerr << "ERROR: neither ple_embedding_dtype nor split_ngram_parts found in config.json\n";
        return 1;
      }
      // Insert BEFORE the anchor key (valid even if anchor is the last key or minified)
      size_t ls = cfg.rfind('\n', apos);
      ls = (ls == std::string::npos) ? 0 : ls + 1;
      std::string indent = cfg.substr(ls, apos - ls);
      if (indent.find_first_not_of(" \t") != std::string::npos) indent.clear();
      cfg.insert(apos, "\"ple_embedding_dtype\": \"nvfp4\"," + (indent.empty() ? std::string() : "\n" + indent));
    }
    if (!write_string_atomic(dst_dir + "/config.json", cfg)) {
      std::cerr << "ERROR: failed writing updated config.json\n";
      return 1;
    }
  }

  double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  std::cout << "DONE! Converted " << jobs.size() << " PLE shards to NVFP4 in "
            << std::setprecision(2) << total_sec << "s -> " << dst_dir << "\n";
  return 0;
}
