#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include "blackfold/quant_planner.hpp"

namespace {

void print_usage() {
  std::cerr << "usage:\n"
               "  blackfold-quant plan --model DIR --target-gib 110 [--kv-headroom-gib 8] "
               "[--min-expert-bpw 2.0] [--snap-int] [--json] [--out RECIPE.json]\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 2;
  }
  const std::string cmd = argv[1];
  if (cmd == "-h" || cmd == "--help") {
    print_usage();
    return 0;
  }
  if (cmd != "plan") {
    std::cerr << "blackfold-quant: unknown subcommand '" << cmd << "' (expected 'plan')\n";
    return 2;
  }

  std::string model_dir;
  std::string out_path;
  bool json = false;
  bf::quant::QuantPlanOptions opts;

  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) {
      model_dir = argv[++i];
    } else if (a == "--target-gib" && i + 1 < argc) {
      opts.target_gib = std::strtod(argv[++i], nullptr);
    } else if (a == "--kv-headroom-gib" && i + 1 < argc) {
      opts.kv_headroom_gib = std::strtod(argv[++i], nullptr);
    } else if (a == "--min-expert-bpw" && i + 1 < argc) {
      opts.min_expert_bpw = std::strtod(argv[++i], nullptr);
    } else if (a == "--max-expert-bpw" && i + 1 < argc) {
      opts.max_expert_bpw = std::strtod(argv[++i], nullptr);
    } else if (a == "--snap-int") {
      opts.snap_integer_bits = true;
    } else if (a == "--json") {
      json = true;
    } else if (a == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    } else if (a == "-h" || a == "--help") {
      print_usage();
      return 0;
    } else {
      std::cerr << "blackfold-quant: unknown argument '" << a << "'\n";
      return 2;
    }
  }

  if (model_dir.empty()) {
    std::cerr << "blackfold-quant: --model DIR is required\n";
    return 2;
  }

  bf::quant::QuantPlanSummary plan;
  std::string err;
  if (!bf::quant::plan_model_directory(model_dir, opts, plan, err)) {
    std::cerr << "blackfold-quant: " << err << "\n";
    return 1;
  }

  if (!out_path.empty()) {
    std::ofstream ofs(out_path);
    if (!ofs) {
      std::cerr << "blackfold-quant: failed to write " << out_path << "\n";
      return 1;
    }
    ofs << bf::quant::format_plan_json(plan, model_dir);
  }

  if (json) {
    std::cout << bf::quant::format_plan_json(plan, model_dir);
  } else {
    std::cout << bf::quant::format_plan_text(plan, model_dir);
  }
  return plan.fits_budget ? 0 : 1;
}
