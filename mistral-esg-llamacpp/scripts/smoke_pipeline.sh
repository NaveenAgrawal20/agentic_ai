#!/usr/bin/env bash
# End-to-end smoke pipeline on CPU with Qwen2.5-0.5B-Instruct:
# data -> LoRA SFT -> merge -> GGUF F16/Q8_0/Q4_K_M (+ base F16) -> benchmarks -> report.
# Usage: scripts/smoke_pipeline.sh [--ci]
#   --ci: 3 training steps and a tiny benchmark (no judge) so it fits a GitHub runner.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CI_MODE=0
[[ "${1:-}" == "--ci" ]] && CI_MODE=1
export HF_HOME="${HF_HOME:-$PWD/models/hf}"
RUN=(uv run --frozen --extra cpu python -m)
QWEN_REV=7ae557604adf67be50417f59c2c2f167def9a775

[[ -x third_party/llama.cpp/build/bin/llama-server ]] || scripts/build_llamacpp.sh

"${RUN[@]}" esg_llm.data
if [[ $CI_MODE == 1 ]]; then
  "${RUN[@]}" esg_llm.train --smoke --max-steps 3
  BENCH=configs/bench_ci.yaml
else
  "${RUN[@]}" esg_llm.train --smoke
  BENCH=configs/bench_smoke.yaml
fi
"${RUN[@]}" esg_llm.merge --smoke
"${RUN[@]}" esg_llm.convert --hf-dir outputs/qwen05b-esg-lora-smoke/merged --name ft
"${RUN[@]}" esg_llm.convert --hf-repo Qwen/Qwen2.5-0.5B-Instruct --revision "$QWEN_REV" --name base --quants
"${RUN[@]}" esg_llm.bench.run --config "$BENCH"
RESULTS_DIR="$(uv run --frozen --extra cpu python -c "import yaml; print(yaml.safe_load(open('$BENCH')).get('results_dir', 'results'))")"
"${RUN[@]}" esg_llm.bench.report --results "$RESULTS_DIR"
echo "smoke pipeline OK"
