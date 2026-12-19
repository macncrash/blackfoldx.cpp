#include "blackfold/dsv41_rank_cache.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifdef BLACKFOLD_HAS_CUDA
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace bf::dsv41 {

Dsv41Weights::~Dsv41Weights() { free_all(); }

void Dsv41Weights::free_all() {
#ifdef BLACKFOLD_HAS_CUDA
  for (void* p : device_allocs) {
    if (p) cudaFree(p);
  }
#endif
  device_allocs.clear();
  layers.clear();
  dspark.blocks.clear();
  total_bytes = 0;
}

#ifdef BLACKFOLD_HAS_CUDA
namespace {

struct CacheEntry {
  std::string dtype;
  std::vector<size_t> shape;
  uint64_t offset = 0;
  uint64_t bytes = 0;
};

uint64_t read_u64_le(const uint8_t* p) {
  uint64_t v = 0;
  std::memcpy(&v, p, 8);
  return v;
}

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

bool find_rank_cache_file(const std::string& cache_dir, uint32_t rank, uint32_t world,
                          std::string& path_out, std::string& err) {
  const std::string prefix = "rank" + std::to_string(rank) + "of" + std::to_string(world) + "-";
  DIR* d = ::opendir(cache_dir.c_str());
  if (!d) {
    err = "cannot open cache_dir: " + cache_dir;
    return false;
  }
  std::string found;
  while (dirent* e = ::readdir(d)) {
    std::string name(e->d_name);
    if (name.rfind(prefix, 0) == 0 && name.size() > 4 &&
        name.compare(name.size() - 4, 4, ".bin") == 0) {
      if (!found.empty()) {
        ::closedir(d);
        err = "multiple rank cache files matching " + prefix + "*.bin in " + cache_dir;
        return false;
      }
      found = cache_dir + "/" + name;
    }
  }
  ::closedir(d);
  if (found.empty()) {
    err = "no rank cache file matching " + prefix + "*.bin in " + cache_dir;
    return false;
  }
  path_out = found;
  return true;
}

// Parse JSON index array: [[key, dtype, [shape...], offset, bytes], ...]
bool parse_rank_index(std::string_view json, uint64_t data_end,
                      std::unordered_map<std::string, CacheEntry>& index, std::string& err) {
  size_t i = 0;
  auto skip_ws = [&]() {
    while (i < json.size() && (json[i] == ' ' || json[i] == '\n' || json[i] == '\r' || json[i] == '\t'))
      ++i;
  };
  auto consume = [&](char ch) -> bool {
    skip_ws();
    if (i < json.size() && json[i] == ch) {
      ++i;
      return true;
    }
    return false;
  };
  auto parse_str = [&](std::string& s) -> bool {
    skip_ws();
    if (i >= json.size() || json[i] != '"') return false;
    ++i;
    s.clear();
    while (i < json.size()) {
      char c = json[i++];
      if (c == '"') return true;
      if (c == '\\' && i < json.size()) s.push_back(json[i++]);
      else s.push_back(c);
    }
    return false;
  };
  auto parse_u64 = [&](uint64_t& v) -> bool {
    skip_ws();
    if (i >= json.size() || !std::isdigit(static_cast<unsigned char>(json[i]))) return false;
    uint64_t acc = 0;
    while (i < json.size() && std::isdigit(static_cast<unsigned char>(json[i]))) {
      acc = acc * 10 + static_cast<uint64_t>(json[i++] - '0');
    }
    v = acc;
    return true;
  };

  if (!consume('[')) {
    err = "rank cache index is not a JSON array";
    return false;
  }
  if (consume(']')) return true;
  while (true) {
    if (!consume('[')) {
      err = "malformed rank cache row";
      return false;
    }
    std::string key;
    CacheEntry e;
    if (!parse_str(key) || !consume(',') || !parse_str(e.dtype) || !consume(',') || !consume('[')) {
      err = "malformed rank cache row header";
      return false;
    }
    if (!consume(']')) {
      while (true) {
        uint64_t dim = 0;
        if (!parse_u64(dim)) {
          err = "bad shape dim in rank cache";
          return false;
        }
        e.shape.push_back(static_cast<size_t>(dim));
        if (consume(',')) continue;
        if (!consume(']')) {
          err = "unterminated shape in rank cache";
          return false;
        }
        break;
      }
    }
    if (!consume(',') || !parse_u64(e.offset) || !consume(',') || !parse_u64(e.bytes) ||
        !consume(']')) {
      err = "bad offset/bytes in rank cache row";
      return false;
    }
    if (e.offset + e.bytes > data_end) {
      err = "rank cache entry out of bounds: " + key;
      return false;
    }
    index.emplace(std::move(key), std::move(e));
    if (consume(',')) continue;
    if (!consume(']')) {
      err = "unterminated rank cache index";
      return false;
    }
    return true;
  }
}

void strips_transform(const uint8_t* src, uint8_t* dst, size_t kt, size_t nt, size_t tile_bytes) {
  const size_t blk_bytes = 8 * tile_bytes;
  for (size_t j = 0; j < nt / 8; ++j) {
    for (size_t i = 0; i < kt; ++i) {
      const size_t from = (i * nt + j * 8) * tile_bytes;
      const size_t to = (j * kt + i) * blk_bytes;
      std::memcpy(dst + to, src + from, blk_bytes);
    }
  }
}

std::string plain_key(const std::string& tensor, const char* torch_dtype) {
  return tensor + "|" + (torch_dtype ? torch_dtype : "None");
}

std::string part_key(const std::string& prefix, const std::pair<int, int>* cols,
                     const std::pair<int, int>* rows, const char* part) {
  std::string s = prefix + "|";
  if (cols) {
    s += "(" + std::to_string(cols->first) + ", " + std::to_string(cols->second) + ")";
  } else {
    s += "None";
  }
  s += "|";
  if (rows) {
    s += "(" + std::to_string(rows->first) + ", " + std::to_string(rows->second) + ")";
  } else {
    s += "None";
  }
  s += "|";
  s += part;
  return s;
}

struct RankLoader {
  int fd = -1;
  int fd_direct = -1;
  const std::unordered_map<std::string, CacheEntry>& index;
  Dsv41Weights& out;
  cudaStream_t stream = nullptr;

  std::vector<uint8_t> host_buf;
  std::vector<uint8_t> aux_buf;

  // Aligned span buffer for whole-layer O_DIRECT expert reads
  uint8_t* span_raw = nullptr;
  size_t span_cap = 0;
  const uint8_t* span_view = nullptr;
  uint64_t span_lo = 0;
  size_t span_len = 0;

  ~RankLoader() {
    if (span_raw) std::free(span_raw);
    if (fd_direct >= 0) ::close(fd_direct);
    if (stream) cudaStreamDestroy(stream);
  }

  const CacheEntry* find(const std::string& key, std::string& err) {
    auto it = index.find(key);
    if (it == index.end()) {
      err = "missing rank cache entry: " + key;
      return nullptr;
    }
    return &it->second;
  }

  bool read_span(uint64_t lo, uint64_t hi) {
    span_view = nullptr;
    span_len = 0;
    if (hi <= lo || hi - lo > (4ull << 30)) return false;
    constexpr uint64_t kAlign = 4096;
    const uint64_t base = lo & ~(kAlign - 1);
    const uint64_t end = (hi + kAlign - 1) & ~(kAlign - 1);
    const size_t need = static_cast<size_t>(end - base);
    if (need > span_cap) {
      if (span_raw) std::free(span_raw);
      span_raw = nullptr;
      span_cap = 0;
      void* p = nullptr;
      if (::posix_memalign(&p, kAlign, need) != 0 || !p) return false;
      span_raw = static_cast<uint8_t*>(p);
      span_cap = need;
    }
    const int use_fd = (fd_direct >= 0) ? fd_direct : fd;
    constexpr size_t kPiece = 64ull << 20;
    size_t done = 0;
    while (done < need) {
      const size_t n = std::min(kPiece, need - done);
      if (!pread_all(use_fd, span_raw + done, n, base + done)) {
        if (use_fd == fd_direct) {
          // Fallback to buffered fd
          if (!pread_all(fd, span_raw + done, n, base + done)) return false;
        } else {
          return false;
        }
      }
      done += n;
    }
    span_view = span_raw + (lo - base);
    span_lo = lo;
    span_len = static_cast<size_t>(hi - lo);
    return true;
  }

  void end_span() {
    span_view = nullptr;
    span_len = 0;
  }

  bool read_entry(const std::string& key, const uint8_t*& ptr_out, size_t& len_out,
                  const CacheEntry*& ent_out, std::string& err) {
    const CacheEntry* e = find(key, err);
    if (!e) return false;
    ent_out = e;
    len_out = static_cast<size_t>(e->bytes);
    if (span_view && e->offset >= span_lo && e->offset + e->bytes <= span_lo + span_len) {
      ptr_out = span_view + (e->offset - span_lo);
      return true;
    }
    host_buf.resize(len_out);
    if (!pread_all(fd, host_buf.data(), len_out, e->offset)) {
      err = "short read on rank cache entry: " + key;
      return false;
    }
    ptr_out = host_buf.data();
    return true;
  }

  bool alloc_upload(const void* data, size_t bytes, uint64_t& dev_out, std::string& err) {
    void* p = nullptr;
    cudaError_t ce = cudaMalloc(&p, std::max<size_t>(bytes, 16));
    if (ce != cudaSuccess) {
      err = std::string("cudaMalloc(") + std::to_string(bytes) + ") failed: " +
            cudaGetErrorString(ce);
      return false;
    }
    if (bytes > 0) {
      ce = cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice);
      if (ce != cudaSuccess) {
        cudaFree(p);
        err = std::string("cudaMemcpy H2D failed: ") + cudaGetErrorString(ce);
        return false;
      }
    }
    out.device_allocs.push_back(p);
    out.total_bytes += bytes;
    dev_out = reinterpret_cast<uint64_t>(p);
    return true;
  }

  bool load_plain(const std::string& tensor, const char* dtype, uint64_t& dev_out,
                  std::string& err) {
    const uint8_t* ptr = nullptr;
    size_t len = 0;
    const CacheEntry* e = nullptr;
    if (!read_entry(plain_key(tensor, dtype), ptr, len, e, err)) return false;
    return alloc_upload(ptr, len, dev_out, err);
  }

  bool load_linear(const std::string& prefix, const std::pair<int, int>* cols,
                   const std::pair<int, int>* rows, Dsv41Linear& lin, std::string& err) {
    const uint8_t* ptr = nullptr;
    size_t len = 0;
    const CacheEntry* e = nullptr;
    if (!read_entry(part_key(prefix, cols, rows, "tr"), ptr, len, e, err)) return false;
    if (e->shape.size() != 3) {
      err = "unexpected trellis rank for " + prefix;
      return false;
    }
    const size_t kt = e->shape[0];
    const size_t nt = e->shape[1];
    const size_t w16 = e->shape[2];
    if ((w16 % 8) != 0 || (nt % 8) != 0) {
      err = "unexpected trellis dims for " + prefix;
      return false;
    }
    aux_buf.resize(len);
    strips_transform(ptr, aux_buf.data(), kt, nt, w16 * 2);
    if (!alloc_upload(aux_buf.data(), len, lin.words, err)) return false;

    if (!read_entry(part_key(prefix, cols, rows, "suh"), ptr, len, e, err)) return false;
    if (!alloc_upload(ptr, len, lin.suh, err)) return false;

    if (!read_entry(part_key(prefix, cols, rows, "svh"), ptr, len, e, err)) return false;
    if (!alloc_upload(ptr, len, lin.svh, err)) return false;

    lin.k = static_cast<uint32_t>(kt * 16);
    lin.n = static_cast<uint32_t>(nt * 16);
    lin.k2 = static_cast<uint32_t>(w16 / 8);
    lin.plan_n = 0;
    return true;
  }

  bool load_experts(const std::string& p, int n_routed, const std::pair<int, int>& half, int d,
                    Dsv41Experts& ex, std::string& err) {
    const int e_count = n_routed + 1;
    const int width = half.second - half.first;
    std::vector<std::array<std::string, 3>> prefixes(e_count);
    for (int e = 0; e < e_count; ++e) {
      std::string ep = (e < n_routed) ? (p + ".ffn.experts." + std::to_string(e))
                                      : (p + ".ffn.shared_experts");
      prefixes[e][0] = ep + ".w1";
      prefixes[e][1] = ep + ".w3";
      prefixes[e][2] = ep + ".w2";
    }
    auto get_cols = [&](int j) -> const std::pair<int, int>* { return (j < 2) ? &half : nullptr; };
    auto get_rows = [&](int j) -> const std::pair<int, int>* { return (j == 2) ? &half : nullptr; };

    // Compute whole-layer byte span for sequential O_DIRECT read
    uint64_t lo = std::numeric_limits<uint64_t>::max();
    uint64_t hi = 0;
    std::vector<size_t> sizes(3 * e_count, 0);
    size_t total_trellis = 0;
    const char* parts[3] = {"tr", "suh", "svh"};
    for (int e = 0; e < e_count; ++e) {
      for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < 3; ++k) {
          const CacheEntry* ce = find(part_key(prefixes[e][j], get_cols(j), get_rows(j), parts[k]), err);
          if (!ce) return false;
          lo = std::min(lo, ce->offset);
          hi = std::max(hi, ce->offset + ce->bytes);
          if (k == 0) {
            sizes[j * e_count + e] = static_cast<size_t>(ce->bytes);
            total_trellis += static_cast<size_t>(ce->bytes);
          }
        }
      }
    }
    read_span(lo, hi);

    void* dev_trellis = nullptr;
    cudaError_t cue = cudaMalloc(&dev_trellis, total_trellis);
    if (cue != cudaSuccess) {
      end_span();
      err = std::string("cudaMalloc(trellis ") + std::to_string(total_trellis) + ") failed: " +
            cudaGetErrorString(cue);
      return false;
    }
    out.device_allocs.push_back(dev_trellis);
    out.total_bytes += total_trellis;
    const uint64_t trellis_base = reinterpret_cast<uint64_t>(dev_trellis);

    std::vector<uint64_t> ptrs(3 * e_count);
    std::vector<int32_t> k2s(3 * e_count);
    // Pack into one host buffer so we do ONE single fast H2D memcpy per layer!
    aux_buf.resize(total_trellis);
    size_t at = 0;
    for (int j = 0; j < 3; ++j) {
      for (int e = 0; e < e_count; ++e) {
        const uint8_t* ptr = nullptr;
        size_t len = 0;
        const CacheEntry* ent = nullptr;
        if (!read_entry(part_key(prefixes[e][j], get_cols(j), get_rows(j), "tr"), ptr, len, ent,
                        err)) {
          end_span();
          return false;
        }
        std::memcpy(aux_buf.data() + at, ptr, len);
        ptrs[j * e_count + e] = trellis_base + at;
        k2s[j * e_count + e] = static_cast<int32_t>(ent->shape[2] / 8);
        at += len;
      }
    }
    cue = cudaMemcpy(dev_trellis, aux_buf.data(), total_trellis, cudaMemcpyHostToDevice);
    if (cue != cudaSuccess) {
      end_span();
      err = std::string("cudaMemcpy(trellis) failed: ") + cudaGetErrorString(cue);
      return false;
    }

    ex.trellis = trellis_base;
    ex.shared_gate[0] = ptrs[n_routed];
    ex.shared_gate[1] = sizes[n_routed];
    ex.shared_up[0] = ptrs[e_count + n_routed];
    ex.shared_up[1] = sizes[e_count + n_routed];
    ex.shared_down[0] = ptrs[2 * e_count + n_routed];
    ex.shared_down[1] = sizes[2 * e_count + n_routed];
    ex.count = static_cast<uint32_t>(e_count);
    ex.dims = static_cast<uint32_t>(d);
    ex.width = static_cast<uint32_t>(width);
    ex.down_k = static_cast<uint32_t>(width);
    ex.down_n = static_cast<uint32_t>(d);

    uint64_t* ptr_dsts[3] = {&ex.gate_ptr, &ex.up_ptr, &ex.down_ptr};
    uint64_t* k2_dsts[3] = {&ex.gate_k2, &ex.up_k2, &ex.down_k2};
    for (int j = 0; j < 3; ++j) {
      if (!alloc_upload(ptrs.data() + j * e_count, e_count * sizeof(uint64_t), *ptr_dsts[j], err) ||
          !alloc_upload(k2s.data() + j * e_count, e_count * sizeof(int32_t), *k2_dsts[j], err)) {
        end_span();
        return false;
      }
    }
    ex.k2_gu[0] = 999;
    ex.k2_gu[1] = 0;
    ex.k2_d[0] = 999;
    ex.k2_d[1] = 0;
    for (int idx = 0; idx < 2 * e_count; ++idx) {
      uint32_t v = static_cast<uint32_t>(k2s[idx]);
      ex.k2_gu[0] = std::min(ex.k2_gu[0], v);
      ex.k2_gu[1] = std::max(ex.k2_gu[1], v);
    }
    for (int idx = 2 * e_count; idx < 3 * e_count; ++idx) {
      uint32_t v = static_cast<uint32_t>(k2s[idx]);
      ex.k2_d[0] = std::min(ex.k2_d[0], v);
      ex.k2_d[1] = std::max(ex.k2_d[1], v);
    }

    struct StackSpec {
      uint64_t* dst;
      int proj;
      const char* part;
      size_t elems;
    };
    StackSpec specs[6] = {
        {&ex.suh_g, 0, "suh", static_cast<size_t>(d)},
        {&ex.suh_u, 1, "suh", static_cast<size_t>(d)},
        {&ex.svh_g, 0, "svh", static_cast<size_t>(width)},
        {&ex.svh_u, 1, "svh", static_cast<size_t>(width)},
        {&ex.suh_d, 2, "suh", static_cast<size_t>(width)},
        {&ex.svh_d, 2, "svh", static_cast<size_t>(d)},
    };
    for (const auto& sp : specs) {
      aux_buf.resize(static_cast<size_t>(e_count) * sp.elems * 2);
      for (int e = 0; e < e_count; ++e) {
        const uint8_t* ptr = nullptr;
        size_t len = 0;
        const CacheEntry* ent = nullptr;
        if (!read_entry(part_key(prefixes[e][sp.proj], get_cols(sp.proj), get_rows(sp.proj), sp.part),
                        ptr, len, ent, err)) {
          end_span();
          return false;
        }
        if (len != sp.elems * 2) {
          end_span();
          err = "unexpected scale row len for " + prefixes[e][sp.proj];
          return false;
        }
        std::memcpy(aux_buf.data() + e * sp.elems * 2, ptr, len);
      }
      if (!alloc_upload(aux_buf.data(), aux_buf.size(), *sp.dst, err)) {
        end_span();
        return false;
      }
    }
    end_span();
    return true;
  }

  bool load_block(const Dsv41Config& c, const Dsv41Split& s, const std::string& p, int layer_idx,
                  int n_experts, Dsv41LayerWeights& lay, std::string& err) {
    lay.idx = static_cast<uint32_t>(layer_idx);
    lay.ratio = c.ratios[layer_idx];
    const char* hc_parts[3] = {"fn", "scale", "base"};
    for (int k = 0; k < 3; ++k) {
      if (!load_plain(p + ".hc_attn_" + hc_parts[k], "torch.float32", lay.hc_attn[k], err))
        return false;
      if (!load_plain(p + ".hc_ffn_" + hc_parts[k], "torch.float32", lay.hc_ffn[k], err))
        return false;
    }
    if (!load_plain(p + ".attn_norm.weight", nullptr, lay.attn_norm, err)) return false;
    if (!load_plain(p + ".ffn_norm.weight", nullptr, lay.ffn_norm, err)) return false;
    if (!load_linear(p + ".attn.wq_a", nullptr, nullptr, lay.wq_a, err)) return false;
    if (!load_plain(p + ".attn.q_norm.weight", nullptr, lay.q_norm, err)) return false;
    auto wqb = s.wq_b_cols(c);
    if (!load_linear(p + ".attn.wq_b", &wqb, nullptr, lay.wq_b, err)) return false;
    if (!load_linear(p + ".attn.wkv", nullptr, nullptr, lay.wkv, err)) return false;
    if (!load_plain(p + ".attn.kv_norm.weight", nullptr, lay.kv_norm, err)) return false;

    // attn_sink sliced to this rank's heads
    {
      const uint8_t* ptr = nullptr;
      size_t len = 0;
      const CacheEntry* e = nullptr;
      if (!read_entry(plain_key(p + ".attn.attn_sink", "torch.float32"), ptr, len, e, err))
        return false;
      auto hs = s.head_span(c);
      if (!alloc_upload(ptr + hs.first * 4, hs.second * 4, lay.sink, err)) return false;
    }

    auto ga = s.wo_a_groups(c);
    lay.groups = static_cast<uint32_t>(ga.second);
    for (int g = 0; g < ga.second; ++g) {
      if (!load_linear(p + ".attn.wo_a.slice." + std::to_string(ga.first + g), nullptr, nullptr,
                       lay.wo_a[g], err))
        return false;
    }
    auto wob_r = s.wo_b_rows(c);
    if (!load_linear(p + ".attn.wo_b", nullptr, &wob_r, lay.wo_b, err)) return false;

    if (c.has_kv_source(layer_idx)) {
      if (!load_linear(p + ".attn.compressor.wkv", nullptr, nullptr, lay.comp_wkv, err))
        return false;
      if (!load_plain(p + ".attn.compressor.norm.weight", nullptr, lay.comp_norm, err))
        return false;
      if (c.ratios[layer_idx] > 1) {
        if (!load_linear(p + ".attn.compressor.wgate", nullptr, nullptr, lay.comp_wgate, err))
          return false;
      }
    }

    if (c.has_index_source(layer_idx)) {
      if (!load_linear(p + ".attn.indexer.wq_b", nullptr, nullptr, lay.idx_wq_b, err)) return false;
      const uint8_t* ptr = nullptr;
      size_t len = 0;
      const CacheEntry* e = nullptr;
      if (!read_entry(plain_key(p + ".attn.indexer.weights_proj.weight", "torch.float32"), ptr, len,
                      e, err))
        return false;
      if (!alloc_upload(ptr, len, lay.idx_proj, err)) return false;
      // Convert f32 -> f16 for idx_proj_h
      const size_t n_f32 = len / 4;
      std::vector<uint16_t> h16(n_f32);
      for (size_t k = 0; k < n_f32; ++k) {
        float fv = 0.0f;
        std::memcpy(&fv, ptr + k * 4, 4);
        __half hv = __float2half(fv);
        std::memcpy(&h16[k], &hv, 2);
      }
      if (!alloc_upload(h16.data(), h16.size() * 2, lay.idx_proj_h, err)) return false;
      if (c.has_kv_source(layer_idx)) {
        if (!load_linear(p + ".attn.indexer.wk", nullptr, nullptr, lay.idx_wk, err)) return false;
        if (!load_plain(p + ".attn.indexer.k_norm.weight", nullptr, lay.idx_k_norm, err))
          return false;
      }
    }

    if (!load_plain(p + ".ffn.gate.weight", "torch.float16", lay.gate_w, err)) return false;
    if (!load_plain(p + ".ffn.gate.bias", "torch.float32", lay.gate_b, err)) return false;

    auto half = s.expert_half(c);
    if (!load_experts(p, n_experts, half, c.hidden, lay.experts, err)) return false;

    if (c.has_engram(layer_idx)) {
      auto er = s.engram_row_range(c);
      if (!load_linear(p + ".engram.wkv", nullptr, &er, lay.engram_wkv, err)) return false;
      const uint8_t* qptr = nullptr;
      const uint8_t* kptr = nullptr;
      size_t qlen = 0, klen = 0;
      const CacheEntry* e = nullptr;
      if (!read_entry(plain_key(p + ".engram.q_weight", "torch.float32"), qptr, qlen, e, err))
        return false;
      std::vector<float> qf(qlen / 4);
      std::memcpy(qf.data(), qptr, qlen);
      if (!read_entry(plain_key(p + ".engram.k_weight", "torch.float32"), kptr, klen, e, err))
        return false;
      if (qlen != klen) {
        err = "engram q/k weight size mismatch";
        return false;
      }
      for (size_t j = 0; j < qf.size(); ++j) {
        float kv = 0.0f;
        std::memcpy(&kv, kptr + j * 4, 4);
        qf[j] *= kv;
      }
      if (!alloc_upload(qf.data(), qlen, lay.engram_qk, err)) return false;
    }
    return true;
  }
  bool load_native_plain(const std::string& key, uint64_t& dev_out, std::string& err) {
    const uint8_t* ptr = nullptr;
    size_t len = 0;
    const CacheEntry* e = nullptr;
    if (!read_entry(key, ptr, len, e, err)) return false;
    return alloc_upload(ptr, len, dev_out, err);
  }

  bool load_native_linear(const std::string& prefix, uint8_t fmt, Dsv41Linear& lin,
                          std::string& err) {
    const uint8_t* ptr = nullptr;
    size_t len = 0;
    const CacheEntry* e = nullptr;
    if (!read_entry(prefix + ".weight", ptr, len, e, err)) return false;
    if (e->shape.size() != 2) {
      err = "unexpected native linear rank for " + prefix;
      return false;
    }
    if (!alloc_upload(ptr, len, lin.words, err)) return false;
    lin.n = static_cast<uint32_t>(e->shape[0]);
    lin.k = static_cast<uint32_t>(e->shape[1]);
    lin.fmt = fmt;
    lin.scales = 0;
    lin.suh = 0;
    lin.svh = 0;
    lin.k2 = 0;
    lin.plan_n = 0;
    if (fmt == 1) {
      if (!read_entry(prefix + ".scale", ptr, len, e, err)) return false;
      if (!alloc_upload(ptr, len, lin.scales, err)) return false;
    }
    return true;
  }

  bool load_native_experts(const std::string& p, int n_routed, int inter, int d, Dsv41Experts& ex,
                           std::string& err) {
    ex.is_native = true;
    ex.count = static_cast<uint32_t>(n_routed + 1);
    ex.dims = static_cast<uint32_t>(d);
    ex.width = static_cast<uint32_t>(inter);
    ex.down_k = static_cast<uint32_t>(inter);
    ex.down_n = static_cast<uint32_t>(d);

    const std::string ep = p + ".ffn.experts";
    const std::string keys[6] = {
        ep + ".w1.weight", ep + ".w1.scale", ep + ".w3.weight",
        ep + ".w3.scale",  ep + ".w2.weight", ep + ".w2.scale",
    };
    uint64_t* dsts[6] = {
        &ex.mxfp4_w1, &ex.mxfp4_s1, &ex.mxfp4_w3,
        &ex.mxfp4_s3, &ex.mxfp4_w2, &ex.mxfp4_s2,
    };
    uint64_t lo = std::numeric_limits<uint64_t>::max();
    uint64_t hi = 0;
    for (int k = 0; k < 6; ++k) {
      const CacheEntry* ce = find(keys[k], err);
      if (!ce) return false;
      lo = std::min(lo, ce->offset);
      hi = std::max(hi, ce->offset + ce->bytes);
    }
    read_span(lo, hi);
    for (int k = 0; k < 6; ++k) {
      const uint8_t* ptr = nullptr;
      size_t len = 0;
      const CacheEntry* ent = nullptr;
      if (!read_entry(keys[k], ptr, len, ent, err) || !alloc_upload(ptr, len, *dsts[k], err)) {
        end_span();
        return false;
      }
    }
    end_span();

    const std::string sp = p + ".ffn.shared_experts";
    if (!load_native_linear(sp + ".w1", 1, ex.sh_w1, err) ||
        !load_native_linear(sp + ".w3", 1, ex.sh_w3, err) ||
        !load_native_linear(sp + ".w2", 1, ex.sh_w2, err))
      return false;
    ex.shared_gate[0] = ex.sh_w1.words;
    ex.shared_gate[1] = static_cast<uint64_t>(ex.sh_w1.n) * ex.sh_w1.k;
    ex.shared_up[0] = ex.sh_w3.words;
    ex.shared_up[1] = static_cast<uint64_t>(ex.sh_w3.n) * ex.sh_w3.k;
    ex.shared_down[0] = ex.sh_w2.words;
    ex.shared_down[1] = static_cast<uint64_t>(ex.sh_w2.n) * ex.sh_w2.k;
    return true;
  }

  bool load_native_block(const Dsv41Config& c, const Dsv41Split& s, const std::string& p,
                         int layer_idx, int n_experts, Dsv41LayerWeights& lay, std::string& err) {
    lay.idx = static_cast<uint32_t>(layer_idx);
    lay.ratio = c.ratios[layer_idx];
    const char* hc_parts[3] = {"fn", "scale", "base"};
    for (int k = 0; k < 3; ++k) {
      if (!load_native_plain(p + ".hc_attn_" + hc_parts[k], lay.hc_attn[k], err)) return false;
      if (!load_native_plain(p + ".hc_ffn_" + hc_parts[k], lay.hc_ffn[k], err)) return false;
    }
    if (!load_native_plain(p + ".attn_norm.weight", lay.attn_norm, err) ||
        !load_native_plain(p + ".ffn_norm.weight", lay.ffn_norm, err) ||
        !load_native_plain(p + ".attn.q_norm.weight", lay.q_norm, err) ||
        !load_native_plain(p + ".attn.kv_norm.weight", lay.kv_norm, err) ||
        !load_native_plain(p + ".attn.attn_sink", lay.sink, err))
      return false;

    if (!load_native_linear(p + ".attn.wq_a", 1, lay.wq_a, err) ||
        !load_native_linear(p + ".attn.wq_b", 1, lay.wq_b, err) ||
        !load_native_linear(p + ".attn.wkv", 1, lay.wkv, err))
      return false;

    auto ga = s.wo_a_groups(c);
    lay.groups = static_cast<uint32_t>(ga.second);
    for (int g = 0; g < ga.second; ++g) {
      if (!load_native_linear(p + ".attn.wo_a.slice." + std::to_string(ga.first + g), 1,
                              lay.wo_a[g], err))
        return false;
    }
    if (!load_native_linear(p + ".attn.wo_b", 1, lay.wo_b, err)) return false;

    if (c.has_kv_source(layer_idx)) {
      if (!load_native_linear(p + ".attn.compressor.wkv", 2, lay.comp_wkv, err) ||
          !load_native_plain(p + ".attn.compressor.norm.weight", lay.comp_norm, err))
        return false;
      if (c.ratios[layer_idx] > 1) {
        if (!load_native_linear(p + ".attn.compressor.wgate", 2, lay.comp_wgate, err)) return false;
      }
    }

    if (c.has_index_source(layer_idx)) {
      if (!load_native_linear(p + ".attn.indexer.wq_b", 1, lay.idx_wq_b, err)) return false;
      const uint8_t* ptr = nullptr;
      size_t len = 0;
      const CacheEntry* e = nullptr;
      if (!read_entry(p + ".attn.indexer.weights_proj.weight", ptr, len, e, err)) return false;
      if (!alloc_upload(ptr, len, lay.idx_proj, err)) return false;
      const size_t n_f32 = len / 4;
      std::vector<uint16_t> h16(n_f32);
      for (size_t k = 0; k < n_f32; ++k) {
        float fv = 0.0f;
        std::memcpy(&fv, ptr + k * 4, 4);
        __half hv = __float2half(fv);
        std::memcpy(&h16[k], &hv, 2);
      }
      if (!alloc_upload(h16.data(), h16.size() * 2, lay.idx_proj_h, err)) return false;
      if (c.has_kv_source(layer_idx)) {
        if (!load_native_linear(p + ".attn.indexer.wk", 2, lay.idx_wk, err) ||
            !load_native_plain(p + ".attn.indexer.k_norm.weight", lay.idx_k_norm, err))
          return false;
      }
    }

    if (!load_native_plain(p + ".ffn.gate.weight", lay.gate_w, err) ||
        !load_native_plain(p + ".ffn.gate.bias", lay.gate_b, err))
      return false;

    if (!load_native_experts(p, n_experts, s.inter(c), c.hidden, lay.experts, err)) return false;

    if (c.has_engram(layer_idx)) {
      if (!load_native_linear(p + ".engram.wkv", 1, lay.engram_wkv, err) ||
          !load_native_plain(p + ".engram.qk", lay.engram_qk, err))
        return false;
    }
    return true;
  }
};

}  // namespace

bool load_dsv41_weights(const std::string& cache_dir, const Dsv41Config& cfg,
                        const Dsv41Split& split, bool load_dspark, Dsv41Weights& out,
                        std::string& err) {
  auto t0 = std::chrono::steady_clock::now();
  out.free_all();
  out.is_native = false;

  std::string path;
  if (!find_rank_cache_file(cache_dir, split.rank, split.world, path, err)) return false;

  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    err = "cannot open rank cache " + path;
    return false;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size < 16) {
    ::close(fd);
    err = "invalid rank cache file size: " + path;
    return false;
  }
  const uint64_t flen = static_cast<uint64_t>(st.st_size);
  uint8_t tail[16];
  if (!pread_all(fd, tail, 16, flen - 16)) {
    ::close(fd);
    err = "failed reading rank cache footer in " + path;
    return false;
  }
  const bool is_exl3 = (std::memcmp(tail + 8, "TFDSRK01", 8) == 0);
  const bool is_native = (std::memcmp(tail + 8, "TFDSMX01", 8) == 0);
  if (!is_exl3 && !is_native) {
    ::close(fd);
    err = "bad rank cache magic in " + path;
    return false;
  }
  out.is_native = is_native;
  const uint64_t idx_off = read_u64_le(tail);
  if (idx_off > flen - 16) {
    ::close(fd);
    err = "bad rank cache index offset";
    return false;
  }
  const size_t idx_len = static_cast<size_t>((flen - 16) - idx_off);
  std::string json(idx_len, '\0');
  if (!pread_all(fd, json.data(), idx_len, idx_off)) {
    ::close(fd);
    err = "failed reading rank cache index";
    return false;
  }

  std::unordered_map<std::string, CacheEntry> index;
  index.reserve(is_native ? 4096 : 65536);
  if (!parse_rank_index(json, idx_off, index, err)) {
    ::close(fd);
    return false;
  }

  RankLoader loader{fd, -1, index, out, nullptr};
#ifdef O_DIRECT
  loader.fd_direct = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
#endif

  if (is_native) {
    if (!loader.load_native_plain("embed.weight", out.embed, err) ||
        !loader.load_native_plain("norm.weight", out.norm, err)) {
      ::close(fd);
      return false;
    }
    auto hc = split.head_cols(cfg);
    out.vocab_lo = hc.first;
    out.vocab_hi = hc.second;
    if (!loader.load_native_linear("head", 2, out.head, err)) {
      ::close(fd);
      return false;
    }
    out.layers.resize(cfg.layers);
    for (int i = 0; i < cfg.layers; ++i) {
      if (!loader.load_native_block(cfg, split, "layers." + std::to_string(i), i, cfg.experts,
                                    out.layers[i], err)) {
        ::close(fd);
        return false;
      }
    }
    if (load_dspark && cfg.dspark_block > 0 && cfg.draft_layers > 0 &&
        index.count("mtp.0.main_proj.weight")) {
      out.dspark.blocks.resize(cfg.draft_layers);
      for (int j = 0; j < cfg.draft_layers; ++j) {
        if (!loader.load_native_block(cfg, split, "mtp." + std::to_string(j), cfg.layers + j,
                                      cfg.draft_experts, out.dspark.blocks[j], err)) {
          ::close(fd);
          return false;
        }
      }
      const std::string last = "mtp." + std::to_string(cfg.draft_layers - 1);
      if (!loader.load_native_linear("mtp.0.main_proj", 1, out.dspark.main_proj, err) ||
          !loader.load_native_plain("mtp.0.main_norm.weight", out.dspark.main_norm, err) ||
          !loader.load_native_plain(last + ".norm.weight", out.dspark.norm, err) ||
          !loader.load_native_plain(last + ".markov_head.embed.weight", out.dspark.markov_embed,
                                    err) ||
          !loader.load_native_plain(last + ".markov_head.head.weight", out.dspark.markov_head,
                                    err) ||
          !loader.load_native_plain(last + ".confidence_head.proj.weight", out.dspark.conf, err)) {
        ::close(fd);
        return false;
      }
    }
    ::close(fd);
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "blackfold-dsv41: rank %u/%u loaded NATIVE MXFP4+FP8 %.2f GiB in %.2f s (%s)\n",
                 split.rank, split.world,
                 static_cast<double>(out.total_bytes) / (1024.0 * 1024.0 * 1024.0), sec,
                 path.c_str());
    return true;
  }

  if (!loader.load_plain("embed.weight", nullptr, out.embed, err) ||
      !loader.load_plain("norm.weight", nullptr, out.norm, err)) {
    ::close(fd);
    return false;
  }
  auto hc = split.head_cols(cfg);
  out.vocab_lo = hc.first;
  out.vocab_hi = hc.second;
  if (!loader.load_linear("head", &hc, nullptr, out.head, err)) {
    ::close(fd);
    return false;
  }

  out.layers.resize(cfg.layers);
  for (int i = 0; i < cfg.layers; ++i) {
    if (!loader.load_block(cfg, split, "layers." + std::to_string(i), i, cfg.experts, out.layers[i],
                           err)) {
      ::close(fd);
      return false;
    }
  }

  if (load_dspark && cfg.dspark_block > 0 && cfg.draft_layers > 0) {
    out.dspark.blocks.resize(cfg.draft_layers);
    for (int j = 0; j < cfg.draft_layers; ++j) {
      if (!loader.load_block(cfg, split, "mtp." + std::to_string(j), cfg.layers + j,
                             cfg.draft_experts, out.dspark.blocks[j], err)) {
        ::close(fd);
        return false;
      }
    }
    const std::string last = "mtp." + std::to_string(cfg.draft_layers - 1);
    if (!loader.load_linear("mtp.0.main_proj", nullptr, nullptr, out.dspark.main_proj, err) ||
        !loader.load_plain("mtp.0.main_norm.weight", nullptr, out.dspark.main_norm, err) ||
        !loader.load_plain(last + ".norm.weight", nullptr, out.dspark.norm, err) ||
        !loader.load_plain(last + ".markov_head.embed.weight", nullptr, out.dspark.markov_embed,
                           err) ||
        !loader.load_plain(last + ".markov_head.head.weight", nullptr, out.dspark.markov_head,
                           err) ||
        !loader.load_plain(last + ".confidence_head.proj.weight", nullptr, out.dspark.conf, err)) {
      ::close(fd);
      return false;
    }
  }

  ::close(fd);
  const double sec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::fprintf(stderr, "blackfold-dsv41: rank %u loaded %.2f GiB in %.2f s (%s)\n", split.rank,
               static_cast<double>(out.total_bytes) / (1024.0 * 1024.0 * 1024.0), sec,
               path.c_str());
  return true;
}

#else

bool load_dsv41_weights(const std::string&, const Dsv41Config&, const Dsv41Split&, bool,
                        Dsv41Weights&, std::string& err) {
  err = "load_dsv41_weights requires CUDA build";
  return false;
}

#endif

}  // namespace bf::dsv41
