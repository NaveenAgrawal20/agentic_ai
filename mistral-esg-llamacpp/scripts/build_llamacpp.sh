#!/usr/bin/env bash
# Build llama.cpp at a pinned commit so conversion/quantization/benchmarks are reproducible.
# Usage: scripts/build_llamacpp.sh [--cuda]
# Env: LLAMACPP_DIR (default third_party/llama.cpp), JOBS (default nproc)
set -euo pipefail

LLAMACPP_TAG="b13119"
LLAMACPP_COMMIT="d2640767401fd480bd939b18209b460b57a648a4"
LLAMACPP_REPO="https://github.com/ggml-org/llama.cpp"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${LLAMACPP_DIR:-$ROOT/third_party/llama.cpp}"
JOBS="${JOBS:-$(nproc)}"
CUDA=OFF
[[ "${1:-}" == "--cuda" ]] && CUDA=ON

if [[ ! -d "$DIR/.git" ]]; then
  mkdir -p "$DIR"
  git -C "$DIR" init -q
  git -C "$DIR" remote add origin "$LLAMACPP_REPO"
fi
git -C "$DIR" fetch -q --depth 1 origin "$LLAMACPP_COMMIT"
git -C "$DIR" checkout -q --force "$LLAMACPP_COMMIT"
actual="$(git -C "$DIR" rev-parse HEAD)"
[[ "$actual" == "$LLAMACPP_COMMIT" ]] || { echo "commit mismatch: $actual" >&2; exit 1; }

cmake -S "$DIR" -B "$DIR/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA="$CUDA" -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON
cmake --build "$DIR/build" -j "$JOBS" --target llama-quantize llama-bench llama-perplexity llama-server llama-cli

echo "llama.cpp $LLAMACPP_TAG ($LLAMACPP_COMMIT) built in $DIR/build/bin (CUDA=$CUDA)"
