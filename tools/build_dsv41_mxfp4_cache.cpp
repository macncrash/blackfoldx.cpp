// build_dsv41_mxfp4_cache.cpp
// Builds lossless native MXFP4 + FP8 (32x32 UE8M0) + BF16 TP=W rank cache
// (`rank{R}of{W}-mxfp4.bin`, magic "TFDSMX01") directly from DeepSeek-V4.1-Flash
// safetensors shards. Zero requantization: weights & UE8M0 scales are copied bit-exact.

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "blackfold/dsv41_config.hpp"

namespace {

using bf::dsv41::Dsv41Config;
using bf::dsv41::Dsv41Split;

// ---------------- Float conversion helpers ----------------

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline uint16_t f32_to_fp16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127;
  uint32_t mant = u & 0x007FFFFFu;
  if (exp == 128) {
    // Inf or NaN
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  if (exp > 15) {
    return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp finite overflow to max fp16
  }
  if (exp < -14) {
    if (exp < -24) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    int shift = -14 - exp;
    uint32_t sub = mant >> (shift + 13);
    uint32_t rem = mant & ((1u << (shift + 13)) - 1u);
    uint32_t half = 1u << (shift + 12);
    if (rem > half || (rem == half && (sub & 1u))) ++sub;
    return static_cast<uint16_t>(sign | sub);
  }
  uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
  uint32_t h_mant = mant >> 13;
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
    ++h_mant;
    if (h_mant == 0x400u) {
      h_mant = 0;
      h_exp += 0x400u;
      if (h_exp >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
  }
  return static_cast<uint16_t>(sign | h_exp | h_mant);
}

// ---------------- Low-level IO ----------------

bool pread_all(int fd, void* dst, size_t len, uint64_t off) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < len) {
    ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    done += static_cast<size_t>(n);
  }
  return true;
}

bool write_all(int fd, const void* src, size_t len) {
  const auto* p = static_cast<const uint8_t*>(src);
  size_t done = 0;
  while (done < len) {
    ssize_t n = ::write(fd, p + done, len - done);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    done += static_cast<size_t>(n);
  }
  return true;
}

// ---------------- Minimal JSON parser for safetensors & index.json ----------------

struct TensorMeta {
  int shard_idx = -1;
  std::string dtype;
  std::vector<size_t> shape;
  uint64_t file_off = 0;
  uint64_t bytes = 0;
};

struct JsonCursor {
  std::string_view s;
  size_t i = 0;

  void ws() {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  }
  bool consume(char c) {
    ws();
    if (i < s.size() && s[i] == c) {
      ++i;
      return true;
    }
    return false;
  }
  bool parse_str(std::string& out) {
    ws();
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
      char c = s[i++];
      if (c == '"') return true;
      if (c == '\\' && i < s.size()) {
        char e = s[i++];
        if (e == 'n') out.push_back('\n');
        else if (e == 't') out.push_back('\t');
        else if (e == 'r') out.push_back('\r');
        else out.push_back(e);
      } else {
        out.push_back(c);
      }
    }
    return false;
  }
  bool parse_u64(uint64_t& v) {
    ws();
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
    uint64_t acc = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
      acc = acc * 10 + static_cast<uint64_t>(s[i++] - '0');
    }
    v = acc;
    return true;
  }
  bool skip_val() {
    ws();
    if (i >= s.size()) return false;
    char c = s[i];
    if (c == '"') {
      std::string tmp;
      return parse_str(tmp);
    }
    if (c == '{') {
      ++i;
      if (consume('}')) return true;
      while (true) {
        std::string k;
        if (!parse_str(k) || !consume(':') || !skip_val()) return false;
        if (consume(',')) continue;
        return consume('}');
      }
    }
    if (c == '[') {
      ++i;
      if (consume(']')) return true;
      while (true) {
        if (!skip_val()) return false;
        if (consume(',')) continue;
        return consume(']');
      }
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           s[i] != ' ' && s[i] != '\n' && s[i] != '\r' && s[i] != '\t') {
      ++i;
    }
    return true;
  }
};

struct SafetensorsRepo {
  std::vector<std::string> shard_paths;
  std::vector<int> shard_fds;
  std::vector<uint64_t> shard_sizes;
  std::unordered_map<std::string, TensorMeta> tensors;
  mutable int cached_shard = -1;
  mutable std::vector<uint8_t> cached_buf;

  ~SafetensorsRepo() {
    for (int fd : shard_fds) {
      if (fd >= 0) ::close(fd);
    }
  }

  bool open(const std::string& model_dir, std::string& err) {
    std::string idx_path = model_dir + "/model.safetensors.index.json";
    std::ifstream f(idx_path);
    if (!f) {
      err = "cannot open " + idx_path;
      return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string content = ss.str();

    // Parse unique shard filenames from weight_map
    std::unordered_map<std::string, int> shard_map;
    JsonCursor cur{content, 0};
    if (!cur.consume('{')) {
      err = "bad index.json";
      return false;
    }
    while (!cur.consume('}')) {
      std::string top_k;
      if (!cur.parse_str(top_k) || !cur.consume(':')) {
        err = "bad top-level key in index.json";
        return false;
      }
      if (top_k == "weight_map") {
        if (!cur.consume('{')) {
          err = "bad weight_map in index.json";
          return false;
        }
        while (!cur.consume('}')) {
          std::string tname, sfile;
          if (!cur.parse_str(tname) || !cur.consume(':') || !cur.parse_str(sfile)) {
            err = "bad weight_map entry";
            return false;
          }
          if (shard_map.find(sfile) == shard_map.end()) {
            int sid = static_cast<int>(shard_paths.size());
            shard_map.emplace(sfile, sid);
            shard_paths.push_back(model_dir + "/" + sfile);
          }
          cur.consume(',');
        }
      } else {
        if (!cur.skip_val()) return false;
      }
      cur.consume(',');
    }

    shard_fds.assign(shard_paths.size(), -1);
    shard_sizes.assign(shard_paths.size(), 0);
    tensors.reserve(100000);
    for (size_t s = 0; s < shard_paths.size(); ++s) {
      int fd = ::open(shard_paths[s].c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) {
        err = "cannot open shard " + shard_paths[s];
        return false;
      }
      shard_fds[s] = fd;
      struct stat st{};
      if (::fstat(fd, &st) == 0) shard_sizes[s] = static_cast<uint64_t>(st.st_size);
      uint64_t hdr_len = 0;
      if (!pread_all(fd, &hdr_len, 8, 0) || hdr_len > (256ull << 20)) {
        err = "bad safetensors header len in " + shard_paths[s];
        return false;
      }
      std::string hdr(hdr_len, '\0');
      if (!pread_all(fd, hdr.data(), hdr_len, 8)) {
        err = "failed reading header of " + shard_paths[s];
        return false;
      }
      const uint64_t data_base = 8 + hdr_len;
      JsonCursor hc{hdr, 0};
      if (!hc.consume('{')) {
        err = "bad shard JSON in " + shard_paths[s];
        return false;
      }
      while (!hc.consume('}')) {
        std::string tname;
        if (!hc.parse_str(tname) || !hc.consume(':')) {
          err = "bad tensor key in " + shard_paths[s];
          return false;
        }
        if (tname == "__metadata__") {
          if (!hc.skip_val()) return false;
        } else {
          if (!hc.consume('{')) return false;
          TensorMeta tm;
          tm.shard_idx = static_cast<int>(s);
          uint64_t off0 = 0, off1 = 0;
          while (!hc.consume('}')) {
            std::string fk;
            if (!hc.parse_str(fk) || !hc.consume(':')) return false;
            if (fk == "dtype") {
              if (!hc.parse_str(tm.dtype)) return false;
            } else if (fk == "shape") {
              if (!hc.consume('[')) return false;
              if (!hc.consume(']')) {
                while (true) {
                  uint64_t d = 0;
                  if (!hc.parse_u64(d)) return false;
                  tm.shape.push_back(static_cast<size_t>(d));
                  if (hc.consume(',')) continue;
                  if (!hc.consume(']')) return false;
                  break;
                }
              }
            } else if (fk == "data_offsets") {
              if (!hc.consume('[') || !hc.parse_u64(off0) || !hc.consume(',') ||
                  !hc.parse_u64(off1) || !hc.consume(']'))
                return false;
            } else {
              if (!hc.skip_val()) return false;
            }
            hc.consume(',');
          }
          tm.file_off = data_base + off0;
          tm.bytes = off1 - off0;
          tensors.emplace(std::move(tname), std::move(tm));
        }
        hc.consume(',');
      }
    }
    return true;
  }

  const TensorMeta* find(const std::string& name, std::string& err) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) {
      err = "missing tensor in safetensors: " + name;
      return nullptr;
    }
    return &it->second;
  }

  const uint8_t* ensure_cached(int shard_idx, std::string& err) const {
    if (shard_sizes[shard_idx] == 0 || shard_sizes[shard_idx] > (16ull << 30)) return nullptr;
    if (cached_shard == shard_idx) return cached_buf.data();
    const uint64_t sz = shard_sizes[shard_idx];
    cached_buf.resize(sz);
    constexpr size_t kChunk = 16ull << 20;
    uint64_t off = 0;
    while (off < sz) {
      const size_t n = static_cast<size_t>(std::min<uint64_t>(kChunk, sz - off));
      if (!pread_all(shard_fds[shard_idx], cached_buf.data() + off, n, off)) {
        err = "sequential shard read failed on " + shard_paths[shard_idx];
        cached_shard = -1;
        return nullptr;
      }
      off += n;
    }
    cached_shard = shard_idx;
    return cached_buf.data();
  }

  bool read_bytes_from_shard(int shard_idx, uint64_t off, void* dst, size_t len,
                             std::string& err) const {
    const uint8_t* base = ensure_cached(shard_idx, err);
    if (!err.empty()) return false;
    if (base) {
      std::memcpy(dst, base + off, len);
      return true;
    }
    if (!pread_all(shard_fds[shard_idx], dst, len, off)) {
      err = "short pread on " + shard_paths[shard_idx];
      return false;
    }
    return true;
  }

  bool read_full(const std::string& name, std::vector<uint8_t>& out, TensorMeta& meta_out,
                 std::string& err) const {
    const TensorMeta* tm = find(name, err);
    if (!tm) return false;
    meta_out = *tm;
    out.resize(tm->bytes);
    return read_bytes_from_shard(tm->shard_idx, tm->file_off, out.data(), tm->bytes, err);
  }

  // Read contiguous row slice [r0, r1) from 2D tensor [R, C] with elem_bytes per element.
  bool read_row_slice(const std::string& name, size_t r0, size_t r1, size_t elem_bytes,
                      std::vector<uint8_t>& out, TensorMeta& meta_out, std::string& err) const {
    const TensorMeta* tm = find(name, err);
    if (!tm) return false;
    if (tm->shape.size() != 2 || r1 > tm->shape[0] || r0 >= r1) {
      err = "bad row slice for " + name;
      return false;
    }
    meta_out = *tm;
    const size_t row_bytes = tm->shape[1] * elem_bytes;
    const size_t total = (r1 - r0) * row_bytes;
    out.resize(total);
    return read_bytes_from_shard(tm->shard_idx, tm->file_off + r0 * row_bytes, out.data(), total,
                                 err);
  }

  // Read column slice [c0, c1) from 2D tensor [R, C] (in units of elem_bytes).
  bool read_col_slice(const std::string& name, size_t c0, size_t c1, size_t elem_bytes,
                      std::vector<uint8_t>& out, std::vector<uint8_t>& scratch,
                      TensorMeta& meta_out, std::string& err) const {
    const TensorMeta* tm = find(name, err);
    if (!tm) return false;
    if (tm->shape.size() != 2 || c1 > tm->shape[1] || c0 >= c1) {
      err = "bad col slice for " + name;
      return false;
    }
    meta_out = *tm;
    const size_t R = tm->shape[0];
    const size_t src_row = tm->shape[1] * elem_bytes;
    const size_t dst_row = (c1 - c0) * elem_bytes;
    const size_t col_off = c0 * elem_bytes;
    const uint8_t* base = ensure_cached(tm->shard_idx, err);
    if (!err.empty()) return false;
    const uint8_t* src_ptr = nullptr;
    if (base) {
      src_ptr = base + tm->file_off;
    } else {
      scratch.resize(tm->bytes);
      if (!pread_all(shard_fds[tm->shard_idx], scratch.data(), tm->bytes, tm->file_off)) {
        err = "short read on " + name;
        return false;
      }
      src_ptr = scratch.data();
    }
    out.resize(R * dst_row);
    for (size_t r = 0; r < R; ++r) {
      std::memcpy(out.data() + r * dst_row, src_ptr + r * src_row + col_off, dst_row);
    }
    return true;
  }
};

// ---------------- Buffered TFDSMX01 Cache Writer ----------------

struct OutEntry {
  std::string key;
  std::string dtype;
  std::vector<size_t> shape;
  uint64_t offset = 0;
  uint64_t bytes = 0;
};

struct CacheWriter {
  int fd = -1;
  uint64_t cursor = 0;
  std::vector<uint8_t> buf;
  std::vector<OutEntry> entries;

  explicit CacheWriter() { buf.reserve(32ull << 20); }

  bool open(const std::string& path, std::string& err) {
    fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
      err = "cannot create output cache " + path;
      return false;
    }
    cursor = 0;
    buf.clear();
    entries.clear();
    return true;
  }

  bool flush(std::string& err) {
    if (buf.empty()) return true;
    if (!write_all(fd, buf.data(), buf.size())) {
      err = "write failed on cache file";
      return false;
    }
    buf.clear();
    return true;
  }

  bool append_bytes(const void* data, size_t len, std::string& err) {
    if (len >= (16ull << 20)) {
      if (!flush(err)) return false;
      if (!write_all(fd, data, len)) {
        err = "write failed on large blob";
        return false;
      }
      cursor += len;
      return true;
    }
    if (buf.size() + len > (32ull << 20)) {
      if (!flush(err)) return false;
    }
    const size_t at = buf.size();
    buf.resize(at + len);
    std::memcpy(buf.data() + at, data, len);
    cursor += len;
    return true;
  }

  bool align64(std::string& err) {
    const size_t pad = static_cast<size_t>((64ull - (cursor & 63ull)) & 63ull);
    if (pad == 0) return true;
    static const uint8_t zeros[64]{};
    return append_bytes(zeros, pad, err);
  }

  bool write_tensor(const std::string& key, const std::string& dtype,
                    const std::vector<size_t>& shape, const void* data, size_t len,
                    std::string& err) {
    if (!align64(err)) return false;
    OutEntry e;
    e.key = key;
    e.dtype = dtype;
    e.shape = shape;
    e.offset = cursor;
    e.bytes = len;
    if (!append_bytes(data, len, err)) return false;
    entries.push_back(std::move(e));
    return true;
  }

  // Stream a large entry directly by writing chunks; returns index to finalize bytes
  bool begin_stream_tensor(const std::string& key, const std::string& dtype,
                           const std::vector<size_t>& shape, uint64_t expected_bytes,
                           std::string& err) {
    if (!align64(err)) return false;
    OutEntry e;
    e.key = key;
    e.dtype = dtype;
    e.shape = shape;
    e.offset = cursor;
    e.bytes = expected_bytes;
    entries.push_back(std::move(e));
    return true;
  }

  bool finish(std::string& err) {
    if (!align64(err)) return false;
    const uint64_t idx_off = cursor;
    std::string json;
    json.reserve(entries.size() * 96);
    json.push_back('[');
    for (size_t i = 0; i < entries.size(); ++i) {
      if (i > 0) json.push_back(',');
      const auto& e = entries[i];
      json += "[\"" + e.key + "\",\"" + e.dtype + "\",[";
      for (size_t j = 0; j < e.shape.size(); ++j) {
        if (j > 0) json.push_back(',');
        json += std::to_string(e.shape[j]);
      }
      json += "]," + std::to_string(e.offset) + "," + std::to_string(e.bytes) + "]";
    }
    json.push_back(']');
    if (!append_bytes(json.data(), json.size(), err)) return false;
    uint8_t tail[16];
    std::memcpy(tail, &idx_off, 8);
    std::memcpy(tail + 8, "TFDSMX01", 8);
    if (!append_bytes(tail, 16, err)) return false;
    if (!flush(err)) return false;
    ::close(fd);
    fd = -1;
    return true;
  }

  ~CacheWriter() {
    if (fd >= 0) ::close(fd);
  }
};

// ---------------- Builder helpers ----------------

bool copy_raw(const SafetensorsRepo& repo, CacheWriter& w, const std::string& src_name,
              const std::string& dst_key, std::vector<uint8_t>& buf, std::string& err) {
  TensorMeta tm;
  if (!repo.read_full(src_name, buf, tm, err)) return false;
  return w.write_tensor(dst_key, tm.dtype, tm.shape, buf.data(), buf.size(), err);
}

bool copy_bf16_as_f32(const SafetensorsRepo& repo, CacheWriter& w, const std::string& src_name,
                      const std::string& dst_key, std::vector<uint8_t>& buf, std::string& err) {
  TensorMeta tm;
  if (!repo.read_full(src_name, buf, tm, err)) return false;
  if (tm.dtype == "F32") {
    return w.write_tensor(dst_key, "F32", tm.shape, buf.data(), buf.size(), err);
  }
  if (tm.dtype != "BF16") {
    err = "expected BF16/F32 for " + src_name + ", got " + tm.dtype;
    return false;
  }
  const size_t n = buf.size() / 2;
  std::vector<float> f32(n);
  const auto* src = reinterpret_cast<const uint16_t*>(buf.data());
  for (size_t i = 0; i < n; ++i) f32[i] = bf16_to_f32(src[i]);
  return w.write_tensor(dst_key, "F32", tm.shape, f32.data(), f32.size() * 4, err);
}

bool copy_bf16_as_f16(const SafetensorsRepo& repo, CacheWriter& w, const std::string& src_name,
                      const std::string& dst_key, std::vector<uint8_t>& buf, std::string& err) {
  TensorMeta tm;
  if (!repo.read_full(src_name, buf, tm, err)) return false;
  if (tm.dtype == "F16") {
    return w.write_tensor(dst_key, "F16", tm.shape, buf.data(), buf.size(), err);
  }
  if (tm.dtype != "BF16") {
    err = "expected BF16/F16 for " + src_name + ", got " + tm.dtype;
    return false;
  }
  const size_t n = buf.size() / 2;
  std::vector<uint16_t> f16(n);
  const auto* src = reinterpret_cast<const uint16_t*>(buf.data());
  for (size_t i = 0; i < n; ++i) f16[i] = f32_to_fp16(bf16_to_f32(src[i]));
  return w.write_tensor(dst_key, "F16", tm.shape, f16.data(), f16.size() * 2, err);
}

bool copy_fp8_full(const SafetensorsRepo& repo, CacheWriter& w, const std::string& prefix,
                   std::vector<uint8_t>& buf, std::string& err) {
  return copy_raw(repo, w, prefix + ".weight", prefix + ".weight", buf, err) &&
         copy_raw(repo, w, prefix + ".scale", prefix + ".scale", buf, err);
}

bool copy_fp8_row_slice(const SafetensorsRepo& repo, CacheWriter& w, const std::string& src_prefix,
                        const std::string& dst_prefix, size_t r0, size_t r1,
                        std::vector<uint8_t>& buf, std::string& err) {
  if ((r0 % 32) != 0 || (r1 % 32) != 0) {
    err = "FP8 row slice not multiple of 32 for " + src_prefix;
    return false;
  }
  TensorMeta wm, sm;
  if (!repo.read_row_slice(src_prefix + ".weight", r0, r1, 1, buf, wm, err)) return false;
  if (!w.write_tensor(dst_prefix + ".weight", wm.dtype, {r1 - r0, wm.shape[1]}, buf.data(),
                      buf.size(), err))
    return false;
  if (!repo.read_row_slice(src_prefix + ".scale", r0 / 32, r1 / 32, 1, buf, sm, err)) return false;
  return w.write_tensor(dst_prefix + ".scale", sm.dtype, {(r1 - r0) / 32, sm.shape[1]}, buf.data(),
                        buf.size(), err);
}

bool copy_fp8_col_slice(const SafetensorsRepo& repo, CacheWriter& w, const std::string& src_prefix,
                        const std::string& dst_prefix, size_t c0, size_t c1,
                        std::vector<uint8_t>& buf, std::vector<uint8_t>& scratch,
                        std::string& err) {
  if ((c0 % 32) != 0 || (c1 % 32) != 0) {
    err = "FP8 col slice not multiple of 32 for " + src_prefix;
    return false;
  }
  TensorMeta wm, sm;
  if (!repo.read_col_slice(src_prefix + ".weight", c0, c1, 1, buf, scratch, wm, err)) return false;
  if (!w.write_tensor(dst_prefix + ".weight", wm.dtype, {wm.shape[0], c1 - c0}, buf.data(),
                      buf.size(), err))
    return false;
  if (!repo.read_col_slice(src_prefix + ".scale", c0 / 32, c1 / 32, 1, buf, scratch, sm, err))
    return false;
  return w.write_tensor(dst_prefix + ".scale", sm.dtype, {sm.shape[0], (c1 - c0) / 32}, buf.data(),
                        buf.size(), err);
}

bool pack_block(const SafetensorsRepo& repo, CacheWriter& w, const Dsv41Config& c,
                const Dsv41Split& s, const std::string& p, int layer_idx, int n_experts,
                std::vector<uint8_t>& buf, std::vector<uint8_t>& scratch, std::string& err) {
  const char* hc_parts[3] = {"fn", "scale", "base"};
  for (int k = 0; k < 3; ++k) {
    if (!copy_raw(repo, w, p + ".hc_attn_" + hc_parts[k], p + ".hc_attn_" + hc_parts[k], buf, err))
      return false;
    if (!copy_raw(repo, w, p + ".hc_ffn_" + hc_parts[k], p + ".hc_ffn_" + hc_parts[k], buf, err))
      return false;
  }
  if (!copy_raw(repo, w, p + ".attn_norm.weight", p + ".attn_norm.weight", buf, err) ||
      !copy_raw(repo, w, p + ".ffn_norm.weight", p + ".ffn_norm.weight", buf, err) ||
      !copy_raw(repo, w, p + ".attn.q_norm.weight", p + ".attn.q_norm.weight", buf, err) ||
      !copy_raw(repo, w, p + ".attn.kv_norm.weight", p + ".attn.kv_norm.weight", buf, err))
    return false;

  // attn_sink sliced to this rank's heads
  {
    TensorMeta tm;
    if (!repo.read_full(p + ".attn.attn_sink", buf, tm, err)) return false;
    auto hs = s.head_span(c);
    if (!w.write_tensor(p + ".attn.attn_sink", "F32", {static_cast<size_t>(hs.second)},
                        buf.data() + static_cast<size_t>(hs.first) * 4,
                        static_cast<size_t>(hs.second) * 4, err))
      return false;
  }

  // Attention FP8 linears
  if (!copy_fp8_full(repo, w, p + ".attn.wq_a", buf, err)) return false;
  auto wqb = s.wq_b_cols(c);
  if (!copy_fp8_row_slice(repo, w, p + ".attn.wq_b", p + ".attn.wq_b", wqb.first, wqb.second, buf,
                          err))
    return false;
  if (!copy_fp8_full(repo, w, p + ".attn.wkv", buf, err)) return false;

  auto ga = s.wo_a_groups(c);
  for (int g = 0; g < ga.second; ++g) {
    const size_t og = static_cast<size_t>(ga.first + g);
    const size_t r0 = og * static_cast<size_t>(c.o_lora);
    const size_t r1 = r0 + static_cast<size_t>(c.o_lora);
    if (!copy_fp8_row_slice(repo, w, p + ".attn.wo_a",
                            p + ".attn.wo_a.slice." + std::to_string(og), r0, r1, buf, err))
      return false;
  }
  auto wob_r = s.wo_b_rows(c);
  if (!copy_fp8_col_slice(repo, w, p + ".attn.wo_b", p + ".attn.wo_b", wob_r.first, wob_r.second,
                          buf, scratch, err))
    return false;

  // Compressor (BF16)
  if (c.has_kv_source(layer_idx)) {
    if (!copy_raw(repo, w, p + ".attn.compressor.wkv.weight", p + ".attn.compressor.wkv.weight",
                  buf, err) ||
        !copy_raw(repo, w, p + ".attn.compressor.norm.weight", p + ".attn.compressor.norm.weight",
                  buf, err))
      return false;
    if (c.ratios[layer_idx] > 1) {
      if (!copy_raw(repo, w, p + ".attn.compressor.wgate.weight",
                    p + ".attn.compressor.wgate.weight", buf, err))
        return false;
    }
  }

  // Indexer
  if (c.has_index_source(layer_idx)) {
    if (!copy_fp8_full(repo, w, p + ".attn.indexer.wq_b", buf, err)) return false;
    if (!copy_bf16_as_f32(repo, w, p + ".attn.indexer.weights_proj.weight",
                          p + ".attn.indexer.weights_proj.weight", buf, err))
      return false;
    if (c.has_kv_source(layer_idx)) {
      if (!copy_raw(repo, w, p + ".attn.indexer.wk.weight", p + ".attn.indexer.wk.weight", buf,
                    err) ||
          !copy_raw(repo, w, p + ".attn.indexer.k_norm.weight", p + ".attn.indexer.k_norm.weight",
                    buf, err))
        return false;
    }
  }

  // Router gate (FP16 weight + F32 bias)
  if (!copy_bf16_as_f16(repo, w, p + ".ffn.gate.weight", p + ".ffn.gate.weight", buf, err) ||
      !copy_raw(repo, w, p + ".ffn.gate.bias", p + ".ffn.gate.bias", buf, err))
    return false;

  // Shared expert (FP8 32x32, sliced along inter)
  auto half = s.expert_half(c);
  const size_t inter = static_cast<size_t>(half.second - half.first);
  const size_t d = static_cast<size_t>(c.hidden);
  if (!copy_fp8_row_slice(repo, w, p + ".ffn.shared_experts.w1", p + ".ffn.shared_experts.w1",
                          half.first, half.second, buf, err) ||
      !copy_fp8_row_slice(repo, w, p + ".ffn.shared_experts.w3", p + ".ffn.shared_experts.w3",
                          half.first, half.second, buf, err) ||
      !copy_fp8_col_slice(repo, w, p + ".ffn.shared_experts.w2", p + ".ffn.shared_experts.w2",
                          half.first, half.second, buf, scratch, err))
    return false;

  // Routed experts (MXFP4 I8 + F8_E8M0 1x32), packed into 6 contiguous [E, ...] blobs!
  const size_t E = static_cast<size_t>(n_experts);
  const size_t d_half = d / 2;
  const size_t d_grp = d / 32;
  const size_t i_half = inter / 2;
  const size_t i_grp = inter / 32;

  // w1.weight [E, inter, d/2]
  if (!w.begin_stream_tensor(p + ".ffn.experts.w1.weight", "I8", {E, inter, d_half},
                             E * inter * d_half, err))
    return false;
  for (size_t e = 0; e < E; ++e) {
    TensorMeta tm;
    if (!repo.read_row_slice(p + ".ffn.experts." + std::to_string(e) + ".w1.weight", half.first,
                             half.second, 1, buf, tm, err))
      return false;
    if (!w.append_bytes(buf.data(), buf.size(), err)) return false;
  }
  // w1.scale [E, inter, d/32]
  if (!w.begin_stream_tensor(p + ".ffn.experts.w1.scale", "F8_E8M0", {E, inter, d_grp},
                             E * inter * d_grp, err))
    return false;
  for (size_t e = 0; e < E; ++e) {
    TensorMeta tm;
    if (!repo.read_row_slice(p + ".ffn.experts." + std::to_string(e) + ".w1.scale", half.first,
                             half.second, 1, buf, tm, err))
      return false;
    if (!w.append_bytes(buf.data(), buf.size(), err)) return false;
  }

  // w3.weight [E, inter, d/2]
  if (!w.begin_stream_tensor(p + ".ffn.experts.w3.weight", "I8", {E, inter, d_half},
                             E * inter * d_half, err))
    return false;
  for (size_t e = 0; e < E; ++e) {
    TensorMeta tm;
    if (!repo.read_row_slice(p + ".ffn.experts." + std::to_string(e) + ".w3.weight", half.first,
                             half.second, 1, buf, tm, err))
      return false;
    if (!w.append_bytes(buf.data(), buf.size(), err)) return false;
  }
  // w3.scale [E, inter, d/32]
  if (!w.begin_stream_tensor(p + ".ffn.experts.w3.scale", "F8_E8M0", {E, inter, d_grp},
                             E * inter * d_grp, err))
    return false;
  for (size_t e = 0; e < E; ++e) {
    TensorMeta tm;
    if (!repo.read_row_slice(p + ".ffn.experts." + std::to_string(e) + ".w3.scale", half.first,
                             half.second, 1, buf, tm, err))
      return false;
    if (!w.append_bytes(buf.data(), buf.size(), err)) return false;
  }

  // w2.weight [E, d, inter/2] (col byte slice [half.first/2 .. half.second/2))
  if (!w.begin_stream_tensor(p + ".ffn.experts.w2.weight", "I8", {E, d, i_half}, E * d * i_half,
                             err))
    return false;
  for (size_t e = 0; e < E; ++e) {
    TensorMeta tm;
    if (!repo.read_col_slice(p + ".ffn.experts." + std::to_string(e) + ".w2.weight",
                             static_cast<size_t>(half.first) / 2,
                             static_cast<size_t>(half.second) / 2, 1, buf, scratch, tm, err))
      return false;
    if (!w.append_bytes(buf.data(), buf.size(), err)) return false;
  }
  // w2.scale [E, d, inter/32]
  if (!w.begin_stream_tensor(p + ".ffn.experts.w2.scale", "F8_E8M0", {E, d, i_grp}, E * d * i_grp,
                             err))
    return false;
  for (size_t e = 0; e < E; ++e) {
    TensorMeta tm;
    if (!repo.read_col_slice(p + ".ffn.experts." + std::to_string(e) + ".w2.scale",
                             static_cast<size_t>(half.first) / 32,
                             static_cast<size_t>(half.second) / 32, 1, buf, scratch, tm, err))
      return false;
    if (!w.append_bytes(buf.data(), buf.size(), err)) return false;
  }

  // Engram (if layer has engram)
  if (c.has_engram(layer_idx)) {
    auto er = s.engram_row_range(c);
    if (!copy_fp8_col_slice(repo, w, p + ".engram.wkv", p + ".engram.wkv", er.first, er.second,
                            buf, scratch, err))
      return false;
    TensorMeta qm, km;
    std::vector<uint8_t> qb, kb;
    if (!repo.read_full(p + ".engram.q_weight", qb, qm, err) ||
        !repo.read_full(p + ".engram.k_weight", kb, km, err))
      return false;
    if (qb.size() != kb.size()) {
      err = "engram q/k size mismatch";
      return false;
    }
    const size_t n_el = qb.size() / 2;
    std::vector<float> qk(n_el);
    const auto* qp = reinterpret_cast<const uint16_t*>(qb.data());
    const auto* kp = reinterpret_cast<const uint16_t*>(kb.data());
    for (size_t i = 0; i < n_el; ++i) qk[i] = bf16_to_f32(qp[i]) * bf16_to_f32(kp[i]);
    if (!w.write_tensor(p + ".engram.qk", "F32", qm.shape, qk.data(), qk.size() * 4, err))
      return false;
  }

  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  std::string out_dir;
  uint32_t rank = 0;
  uint32_t world = 4;
  bool with_dspark = true;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model-dir") model_dir = need();
    else if (a == "--out-dir") out_dir = need();
    else if (a == "--rank") rank = static_cast<uint32_t>(std::stoul(need()));
    else if (a == "--world") world = static_cast<uint32_t>(std::stoul(need()));
    else if (a == "--no-dspark") with_dspark = false;
    else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      return 2;
    }
  }
  if (model_dir.empty() || out_dir.empty() || rank >= world) {
    std::fprintf(stderr,
                 "Usage: %s --model-dir DIR --out-dir DIR --rank R --world W [--no-dspark]\n",
                 argv[0]);
    return 2;
  }

  auto t0 = std::chrono::steady_clock::now();
  Dsv41Config cfg;
  std::string err;
  if (!bf::dsv41::load_dsv41_config(model_dir, cfg, err)) {
    std::fprintf(stderr, "load_dsv41_config failed: %s\n", err.c_str());
    return 1;
  }
  Dsv41Split split{rank, world};

  SafetensorsRepo repo;
  if (!repo.open(model_dir, err)) {
    std::fprintf(stderr, "SafetensorsRepo::open failed: %s\n", err.c_str());
    return 1;
  }
  std::fprintf(stderr, "build_dsv41_mxfp4_cache: indexed %zu shards (%zu tensors) for rank %u/%u\n",
               repo.shard_paths.size(), repo.tensors.size(), rank, world);

  const std::string final_path =
      out_dir + "/rank" + std::to_string(rank) + "of" + std::to_string(world) + "-mxfp4.bin";
  const std::string tmp_path = final_path + ".tmp";

  CacheWriter writer;
  if (!writer.open(tmp_path, err)) {
    std::fprintf(stderr, "CacheWriter::open failed: %s\n", err.c_str());
    return 1;
  }

  std::vector<uint8_t> buf, scratch;
  buf.reserve(64ull << 20);
  scratch.reserve(64ull << 20);

  // Globals
  if (!copy_raw(repo, writer, "embed.weight", "embed.weight", buf, err) ||
      !copy_raw(repo, writer, "norm.weight", "norm.weight", buf, err)) {
    std::fprintf(stderr, "failed globals: %s\n", err.c_str());
    return 1;
  }
  {
    auto hc = split.head_cols(cfg);
    TensorMeta hm;
    if (!repo.read_row_slice("head.weight", hc.first, hc.second, 2, buf, hm, err)) {
      std::fprintf(stderr, "failed head.weight: %s\n", err.c_str());
      return 1;
    }
    if (!writer.write_tensor("head.weight", hm.dtype,
                             {static_cast<size_t>(hc.second - hc.first), hm.shape[1]}, buf.data(),
                             buf.size(), err)) {
      std::fprintf(stderr, "failed write head.weight: %s\n", err.c_str());
      return 1;
    }
  }

  // Main 40 layers
  for (int i = 0; i < cfg.layers; ++i) {
    if (!pack_block(repo, writer, cfg, split, "layers." + std::to_string(i), i, cfg.experts, buf,
                    scratch, err)) {
      std::fprintf(stderr, "failed layer %d: %s\n", i, err.c_str());
      return 1;
    }
    if ((i + 1) % 8 == 0 || i + 1 == cfg.layers) {
      const double sec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "  rank %u/%u: packed layer %2d/%d | %.2f GiB | %.1f s\n", rank, world,
                   i + 1, cfg.layers, double(writer.cursor) / (1024.0 * 1024.0 * 1024.0), sec);
    }
  }

  // DSpark MTP layers
  if (with_dspark && cfg.dspark_block > 0 && cfg.draft_layers > 0) {
    for (int j = 0; j < cfg.draft_layers; ++j) {
      if (!pack_block(repo, writer, cfg, split, "mtp." + std::to_string(j), cfg.layers + j,
                      cfg.draft_experts, buf, scratch, err)) {
        std::fprintf(stderr, "failed mtp.%d: %s\n", j, err.c_str());
        return 1;
      }
    }
    const std::string last = "mtp." + std::to_string(cfg.draft_layers - 1);
    if (!copy_fp8_full(repo, writer, "mtp.0.main_proj", buf, err) ||
        !copy_raw(repo, writer, "mtp.0.main_norm.weight", "mtp.0.main_norm.weight", buf, err) ||
        !copy_raw(repo, writer, last + ".norm.weight", last + ".norm.weight", buf, err) ||
        !copy_raw(repo, writer, last + ".markov_head.embed.weight",
                  last + ".markov_head.embed.weight", buf, err) ||
        !copy_bf16_as_f16(repo, writer, last + ".markov_head.head.weight",
                          last + ".markov_head.head.weight", buf, err) ||
        !copy_bf16_as_f16(repo, writer, last + ".confidence_head.proj.weight",
                          last + ".confidence_head.proj.weight", buf, err)) {
      std::fprintf(stderr, "failed dspark extras: %s\n", err.c_str());
      return 1;
    }
  }

  if (!writer.finish(err)) {
    std::fprintf(stderr, "CacheWriter::finish failed: %s\n", err.c_str());
    return 1;
  }
  if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
    std::fprintf(stderr, "rename(%s -> %s) failed\n", tmp_path.c_str(), final_path.c_str());
    return 1;
  }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "build_dsv41_mxfp4_cache: DONE %s (%.2f GiB, %zu tensors) in %.1f s\n",
               final_path.c_str(), double(writer.cursor) / (1024.0 * 1024.0 * 1024.0),
               writer.entries.size(), sec);
  return 0;
}
