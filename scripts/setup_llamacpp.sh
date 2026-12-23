#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${ROOT}/third_party/llama.cpp"
COMMIT="${LLAMA_CPP_COMMIT:-}"

if [[ ! -d "${LLAMA_DIR}/.git" ]]; then
  mkdir -p "${ROOT}/third_party"
  git clone https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
fi

if [[ -n "${COMMIT}" ]]; then
  git -C "${LLAMA_DIR}" fetch --depth 1 origin "${COMMIT}"
  git -C "${LLAMA_DIR}" checkout "${COMMIT}"
fi

cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON \
  -DLLAMA_CURL=OFF \
  -DCMAKE_C_COMPILER="${CC:-gcc}" \
  -DCMAKE_CXX_COMPILER="${CXX:-g++}"
cmake --build "${LLAMA_DIR}/build" -j"$(nproc)" --target llama-perplexity llama-bench llama-quantize

echo "llama.cpp binaries:"
ls -l "${LLAMA_DIR}/build/bin/llama-perplexity" "${LLAMA_DIR}/build/bin/llama-bench" "${LLAMA_DIR}/build/bin/llama-quantize"
git -C "${LLAMA_DIR}" rev-parse HEAD
