#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${ROOT}/models/Qwen2.5-0.5B-Instruct"
GGUF_DIR="${ROOT}/models/gguf"
LLAMA_DIR="${ROOT}/third_party/llama.cpp"
PYTHON="${ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="python3"
fi

mkdir -p "${GGUF_DIR}"
F16="${GGUF_DIR}/qwen2.5-0.5b-instruct-f16.gguf"
Q8="${GGUF_DIR}/qwen2.5-0.5b-instruct-q8_0.gguf"
Q4="${GGUF_DIR}/qwen2.5-0.5b-instruct-q4_k_m.gguf"

"${PYTHON}" "${LLAMA_DIR}/convert_hf_to_gguf.py" "${MODEL_DIR}" --outfile "${F16}" --outtype f16
"${LLAMA_DIR}/build/bin/llama-quantize" "${F16}" "${Q8}" Q8_0
"${LLAMA_DIR}/build/bin/llama-quantize" "${F16}" "${Q4}" Q4_K_M

ls -lh "${F16}" "${Q8}" "${Q4}"
