#include "blackfold/quant_planner.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>

#include "blackfold/safetensors.hpp"

namespace bf::quant {

namespace {

std::string to_lower_ascii(const std::string& s) {
  std::string out = s;
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

int parse_layer_index(const std::string& name) {
  const char* markers[] = {"layers.", "h.", "blocks.", "block."};
  for (const char* m : markers) {
    const size_t pos = name.find(m);
    if (pos == std::string::npos) continue;
    size_t i = pos + std::strlen(m);
    if (i >= name.size() || !std::isdigit(static_cast<unsigned char>(name[i]))) continue;
    int val = 0;
    while (i < name.size() && std::isdigit(static_cast<unsigned char>(name[i]))) {
      val = val * 10 + (name[i] - '0');
      ++i;
    }
    return val;
  }
  return -1;
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      default:
        if (c < 0x20 || c >= 0x7f) {
          char b[8];
          std::snprintf(b, sizeof(b), "\\u%04x", c);
          out += b;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

}  // namespace

const char* tensor_role_name(TensorRole r) {
  switch (r) {
    case TensorRole::NormOrBias:
      return "norm_bias";
    case TensorRole::EmbedOrHead:
      return "embed_head";
    case TensorRole::RouterOrGate:
      return "router_gate";
    case TensorRole::AttentionProj:
      return "attention";
    case TensorRole::SharedExpert:
      return "shared_expert";
    case TensorRole::MtpDrafter:
      return "mtp_drafter";
    case TensorRole::DenseMlp:
      return "dense_mlp";
    case TensorRole::RoutedExpert:
      return "routed_expert";
  }
  return "dense_mlp";
}

TensorPlanSpec classify_tensor_spec(const std::string& name, uint64_t numel, int ndim,
                                    int total_layers, double boundary_boost) {
  TensorPlanSpec spec;
  spec.name = name;
  spec.numel = numel;
  spec.layer_index = parse_layer_index(name);
  spec.total_layers = total_layers;

  const std::string low = to_lower_ascii(name);

  // Norms, biases, scales, 1D tensors -> always keep unquantized (16 bpw).
  if (ndim <= 1 || low.find("norm") != std::string::npos || low.find(".bias") != std::string::npos ||
      low.find("e_score_correction") != std::string::npos ||
      low.find("scale") != std::string::npos || low.find("a_log") != std::string::npos ||
      low.find("dt_bias") != std::string::npos || low.find("conv") != std::string::npos) {
    spec.role = TensorRole::NormOrBias;
    spec.sensitivity = 100.0;
    spec.min_bpw = 16.0;
    spec.max_bpw = 16.0;
    spec.quantizable = false;
    return spec;
  }

  // Embeddings & LM Head.
  if (low.find("embed") != std::string::npos || low.find("lm_head") != std::string::npos ||
      low.find("unembed") != std::string::npos) {
    spec.role = TensorRole::EmbedOrHead;
    spec.sensitivity = 8.0;
    spec.min_bpw = 6.0;
    spec.max_bpw = 8.0;
    spec.quantizable = true;
    return spec;
  }

  // MoE routers / gates (tiny, catastrophic if quantized aggressively -> keep 8 bpw or BF16).
  if ((low.find("router") != std::string::npos || low.find("mlp.gate.") != std::string::npos ||
       low.find(".gate.weight") != std::string::npos ||
       low.find("shared_expert_gate") != std::string::npos) &&
      low.find("gate_proj") == std::string::npos && low.find("gate_up") == std::string::npos) {
    spec.role = TensorRole::RouterOrGate;
    spec.sensitivity = 20.0;
    spec.min_bpw = 8.0;
    spec.max_bpw = 16.0;
    spec.quantizable = (numel >= 65536ull);
    if (!spec.quantizable) {
      spec.min_bpw = 16.0;
      spec.max_bpw = 16.0;
    }
    return spec;
  }

  // Speculative MTP / DFlash / DSpark heads.
  if (low.find("mtp") != std::string::npos || low.find("dflash") != std::string::npos ||
      low.find("draft") != std::string::npos) {
    spec.role = TensorRole::MtpDrafter;
    spec.sensitivity = 4.0;
    spec.min_bpw = 4.0;
    spec.max_bpw = 8.0;
    spec.quantizable = true;
    return spec;
  }

  // Shared experts (always active on every token).
  if (low.find("shared_expert") != std::string::npos) {
    spec.role = TensorRole::SharedExpert;
    spec.sensitivity = 3.5;
    spec.min_bpw = 3.5;
    spec.max_bpw = 6.0;
    spec.quantizable = true;
  } else if (low.find("experts") != std::string::npos || low.find("w13_") != std::string::npos ||
             low.find("w2_") != std::string::npos) {
    // Sparse routed MoE experts (bulk of parameters -> widest continuous trellis range).
    spec.role = TensorRole::RoutedExpert;
    spec.sensitivity = 1.0;
    spec.min_bpw = 2.0;
    spec.max_bpw = 6.0;
    spec.quantizable = true;
  } else if (low.find("attn") != std::string::npos || low.find("q_proj") != std::string::npos ||
             low.find("k_proj") != std::string::npos || low.find("v_proj") != std::string::npos ||
             low.find("o_proj") != std::string::npos || low.find("kv_a") != std::string::npos ||
             low.find("kv_b") != std::string::npos || low.find("q_a") != std::string::npos ||
             low.find("q_b") != std::string::npos || low.find("kda") != std::string::npos ||
             low.find("gdn") != std::string::npos) {
    spec.role = TensorRole::AttentionProj;
    spec.sensitivity = 3.2;
    spec.min_bpw = 3.5;
    spec.max_bpw = 8.0;
    spec.quantizable = true;
  } else {
    spec.role = TensorRole::DenseMlp;
    spec.sensitivity = 1.8;
    spec.min_bpw = 2.5;
    spec.max_bpw = 6.0;
    spec.quantizable = true;
  }

  // Boundary layers (first 2 and last 2) carry disproportionately high KL sensitivity.
  if (spec.layer_index >= 0 && total_layers >= 6) {
    if (spec.layer_index < 2 || spec.layer_index >= total_layers - 2) {
      spec.sensitivity *= std::max(1.0, boundary_boost);
      spec.min_bpw = std::min(spec.max_bpw, spec.min_bpw + 0.5);
    }
  }
  return spec;
}

QuantPlanSummary plan_mixed_precision_budget(const std::vector<TensorPlanSpec>& specs,
                                             const QuantPlanOptions& opts) {
  QuantPlanSummary out;
  const double usable_gib = std::max(0.1, opts.target_gib - std::max(0.0, opts.kv_headroom_gib));
  const double target_bits = usable_gib * (1024.0 * 1024.0 * 1024.0) * 8.0;
  out.target_bytes = static_cast<uint64_t>(usable_gib * (1024.0 * 1024.0 * 1024.0));

  out.tensors.resize(specs.size());
  double min_total_bits = 0.0;
  double max_total_bits = 0.0;
  uint64_t total_params = 0;

  std::vector<double> eff_min(specs.size(), 16.0);
  std::vector<double> eff_max(specs.size(), 16.0);

  for (size_t i = 0; i < specs.size(); ++i) {
    const auto& s = specs[i];
    total_params += s.numel;
    double lo = s.min_bpw;
    double hi = s.max_bpw;
    if (s.quantizable && s.role == TensorRole::RoutedExpert) {
      lo = std::max(lo, opts.min_expert_bpw);
      hi = std::min(hi, opts.max_expert_bpw);
      if (hi < lo) hi = lo;
    }
    if (!s.quantizable) {
      lo = 16.0;
      hi = 16.0;
    }
    eff_min[i] = lo;
    eff_max[i] = hi;
    min_total_bits += static_cast<double>(s.numel) * lo;
    max_total_bits += static_cast<double>(s.numel) * hi;
  }

  out.total_params = total_params;

  // Solve water-filling Lagrangian for distortion model D_i(b) = s_i * N_i * 2^{-2 * b}:
  //   dD_i / db_i = -2 ln(2) * s_i * N_i * 2^{-2 * b_i} = -lambda * N_i
  //   => b_i(lambda) = clamp(0.5 * log2(2 ln(2) * s_i / lambda), eff_min[i], eff_max[i])
  auto eval_bits = [&](double log2_lam, std::vector<double>* alloc_out) -> double {
    double bits_sum = 0.0;
    for (size_t i = 0; i < specs.size(); ++i) {
      double b = eff_min[i];
      if (specs[i].quantizable && eff_max[i] > eff_min[i]) {
        const double sens = std::max(specs[i].sensitivity, 1e-6);
        const double raw = 0.5 * (std::log2(2.0 * std::log(2.0) * sens) - log2_lam);
        b = std::clamp(raw, eff_min[i], eff_max[i]);
      }
      if (alloc_out) (*alloc_out)[i] = b;
      bits_sum += static_cast<double>(specs[i].numel) * b;
    }
    return bits_sum;
  };

  std::vector<double> bpw(specs.size(), 16.0);
  if (target_bits <= min_total_bits) {
    bpw = eff_min;
    out.fits_budget = false;
    out.notes = "target_gib below minimum safe bit-floor; clamped to min_bpw per role";
  } else if (target_bits >= max_total_bits) {
    bpw = eff_max;
    out.fits_budget = true;
    out.notes = "target_gib exceeds max_bpw ceiling; allocated maximum precision";
  } else {
    double lo_l = -40.0;
    double hi_l = 40.0;
    for (int iter = 0; iter < 80; ++iter) {
      const double mid = 0.5 * (lo_l + hi_l);
      const double used = eval_bits(mid, nullptr);
      if (used > target_bits) {
        lo_l = mid;  // higher lambda -> fewer bits
      } else {
        hi_l = mid;
      }
    }
    eval_bits(hi_l, &bpw);
    out.fits_budget = true;
    out.notes = "exact sensitivity-optimal Lagrangian allocation";
  }

  // Optional integer snapping for fixed-bpw trellis kernels ({2, 3, 4, 5, 6, 8}) while respecting budget.
  std::vector<int> snapped(specs.size(), 16);
  for (size_t i = 0; i < specs.size(); ++i) {
    if (!specs[i].quantizable) {
      snapped[i] = 16;
    } else if (opts.snap_integer_bits) {
      const int lo_i = std::max(2, static_cast<int>(std::ceil(eff_min[i])));
      const int hi_i = std::max(lo_i, std::min(8, static_cast<int>(std::floor(eff_max[i]))));
      int bi = static_cast<int>(std::floor(bpw[i] + 1e-6));
      bi = std::clamp(bi, lo_i, hi_i);
      snapped[i] = bi;
    } else {
      snapped[i] = std::clamp(static_cast<int>(std::lround(bpw[i])), 2, 8);
    }
  }

  if (opts.snap_integer_bits && out.fits_budget) {
    // Greedily upgrade tensors with highest distortion reduction per added bit until budget is full.
    double cur_bits = 0.0;
    for (size_t i = 0; i < specs.size(); ++i) {
      cur_bits += static_cast<double>(specs[i].numel) * static_cast<double>(snapped[i]);
    }
    while (true) {
      int best_idx = -1;
      double best_gain = 0.0;
      for (size_t i = 0; i < specs.size(); ++i) {
        if (!specs[i].quantizable || specs[i].numel == 0) continue;
        const int max_i = static_cast<int>(std::floor(eff_max[i]));
        if (snapped[i] >= max_i) continue;
        const double add_bits = static_cast<double>(specs[i].numel);
        if (cur_bits + add_bits > target_bits) continue;
        // Delta distortion per bit = s_i * (2^{-2b} - 2^{-2(b+1)}) = 0.75 * s_i * 2^{-2b}
        const double gain = 0.75 * specs[i].sensitivity * std::exp2(-2.0 * snapped[i]);
        if (gain > best_gain) {
          best_gain = gain;
          best_idx = static_cast<int>(i);
        }
      }
      if (best_idx < 0) break;
      snapped[static_cast<size_t>(best_idx)] += 1;
      cur_bits += static_cast<double>(specs[static_cast<size_t>(best_idx)].numel);
    }
  }

  uint64_t total_bytes = 0;
  double total_dist = 0.0;
  double total_sens_mass = 0.0;
  for (size_t i = 0; i < specs.size(); ++i) {
    auto& a = out.tensors[i];
    a.name = specs[i].name;
    a.role = specs[i].role;
    a.numel = specs[i].numel;
    a.layer_index = specs[i].layer_index;
    a.sensitivity = specs[i].sensitivity;
    a.allocated_bpw = opts.snap_integer_bits ? static_cast<double>(snapped[i]) : bpw[i];
    a.snapped_bits = snapped[i];
    a.estimated_bytes = static_cast<uint64_t>(std::ceil(static_cast<double>(a.numel) * a.allocated_bpw / 8.0));
    total_bytes += a.estimated_bytes;
    if (specs[i].quantizable) {
      total_dist += specs[i].sensitivity * static_cast<double>(a.numel) * std::exp2(-2.0 * a.allocated_bpw);
      total_sens_mass += specs[i].sensitivity * static_cast<double>(a.numel);
    }
  }

  out.total_bytes = total_bytes;
  if (opts.snap_integer_bits) {
    out.fits_budget = (total_bytes <= out.target_bytes + (64ull << 20));
    if (!out.fits_budget) {
      out.notes = "integer-snapped floor exceeded target_gib; relax --min-expert-bpw or raise --target-gib";
    }
  }
  out.avg_bpw = (total_params > 0) ? (static_cast<double>(total_bytes) * 8.0 / static_cast<double>(total_params)) : 0.0;
  out.predicted_rel_distortion = (total_sens_mass > 0.0) ? (total_dist / total_sens_mass) : 0.0;
  return out;
}

bool plan_model_directory(const std::string& model_dir, const QuantPlanOptions& opts,
                          QuantPlanSummary& out, std::string& err) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_directory(model_dir, ec)) {
    err = "model directory does not exist: " + model_dir;
    return false;
  }

  bf::SafetensorsStore st;
  if (!st.open(model_dir, err)) {
    return false;
  }

  const auto all = st.all_tensors();
  // First pass: detect total layer count.
  int max_layer = -1;
  for (const TensorView* tv : all) {
    max_layer = std::max(max_layer, parse_layer_index(tv->name));
  }
  const int total_layers = (max_layer >= 0) ? (max_layer + 1) : 0;

  std::vector<TensorPlanSpec> specs;
  specs.reserve(all.size());
  for (const TensorView* tv : all) {
    uint64_t numel = 1;
    for (int64_t d : tv->shape) {
      if (d <= 0) {
        numel = 0;
        break;
      }
      numel *= static_cast<uint64_t>(d);
    }
    specs.push_back(classify_tensor_spec(tv->name, numel, static_cast<int>(tv->shape.size()),
                                         total_layers, opts.boundary_layer_boost));
  }
  std::sort(specs.begin(), specs.end(),
            [](const TensorPlanSpec& a, const TensorPlanSpec& b) { return a.name < b.name; });

  out = plan_mixed_precision_budget(specs, opts);
  return true;
}

std::string format_plan_text(const QuantPlanSummary& plan, const std::string& label) {
  struct RoleAgg {
    size_t count = 0;
    uint64_t params = 0;
    uint64_t bytes = 0;
    double min_b = 99.0;
    double max_b = 0.0;
  };
  std::map<TensorRole, RoleAgg> by_role;
  for (const auto& t : plan.tensors) {
    auto& r = by_role[t.role];
    ++r.count;
    r.params += t.numel;
    r.bytes += t.estimated_bytes;
    r.min_b = std::min(r.min_b, t.allocated_bpw);
    r.max_b = std::max(r.max_b, t.allocated_bpw);
  }

  std::ostringstream oss;
  const double total_gib = static_cast<double>(plan.total_bytes) / (1024.0 * 1024.0 * 1024.0);
  const double target_gib = static_cast<double>(plan.target_bytes) / (1024.0 * 1024.0 * 1024.0);
  const double params_b = static_cast<double>(plan.total_params) / 1e9;

  oss << "blackfold-quant mixed-precision plan (" << label << ")\n";
  oss << "  Parameters:    " << std::fixed << std::setprecision(2) << params_b << " B ("
      << plan.tensors.size() << " tensors)\n";
  oss << "  Weight Budget: " << total_gib << " GiB / " << target_gib << " GiB target ("
      << (plan.fits_budget ? "FITS" : "OVER_FLOOR") << ")\n";
  oss << "  Effective BPW: " << std::setprecision(3) << plan.avg_bpw
      << " bpw  |  rel_distortion=" << std::scientific << std::setprecision(3)
      << plan.predicted_rel_distortion << "\n";
  oss << "  Notes:         " << plan.notes << "\n\n";
  oss << "  Role            Tensors     Params(B)    Size(GiB)   Avg BPW    Range\n";
  oss << "  ------------------------------------------------------------------------\n";
  for (const auto& kv : by_role) {
    const auto& r = kv.second;
    const double r_avg = (r.params > 0) ? (static_cast<double>(r.bytes) * 8.0 / static_cast<double>(r.params)) : 0.0;
    char line[160];
    std::snprintf(line, sizeof(line), "  %-15s %7zu %12.3f %12.3f %9.2f   %.2f..%.2f\n",
                  tensor_role_name(kv.first), r.count, static_cast<double>(r.params) / 1e9,
                  static_cast<double>(r.bytes) / (1024.0 * 1024.0 * 1024.0), r_avg, r.min_b, r.max_b);
    oss << line;
  }
  return oss.str();
}

std::string format_plan_json(const QuantPlanSummary& plan, const std::string& label) {
  std::ostringstream oss;
  oss << "{\n";
  oss << "  \"label\": \"" << json_escape(label) << "\",\n";
  oss << "  \"total_params\": " << plan.total_params << ",\n";
  oss << "  \"total_bytes\": " << plan.total_bytes << ",\n";
  oss << "  \"target_bytes\": " << plan.target_bytes << ",\n";
  oss << "  \"avg_bpw\": " << std::fixed << std::setprecision(4) << plan.avg_bpw << ",\n";
  oss << "  \"predicted_rel_distortion\": " << std::scientific << std::setprecision(6)
      << plan.predicted_rel_distortion << ",\n";
  oss << "  \"fits_budget\": " << (plan.fits_budget ? "true" : "false") << ",\n";
  oss << "  \"notes\": \"" << json_escape(plan.notes) << "\",\n";
  oss << "  \"tensors\": [\n";
  for (size_t i = 0; i < plan.tensors.size(); ++i) {
    const auto& t = plan.tensors[i];
    oss << "    {\"name\": \"" << json_escape(t.name) << "\", \"role\": \""
        << tensor_role_name(t.role) << "\", \"numel\": " << t.numel
        << ", \"layer\": " << t.layer_index << ", \"bpw\": " << std::fixed << std::setprecision(3)
        << t.allocated_bpw << ", \"snapped_bits\": " << t.snapped_bits
        << ", \"bytes\": " << t.estimated_bytes << "}"
        << (i + 1 < plan.tensors.size() ? "," : "") << "\n";
  }
  oss << "  ]\n}\n";
  return oss.str();
}

}  // namespace bf::quant
