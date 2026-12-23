#!/usr/bin/env bash
# Run GPU-only methods (bitsandbytes, GPTQ, AWQ) on a CUDA machine.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
PYTHON="${ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="python3"
fi

if ! "${PYTHON}" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "CUDA is not available. GPU methods were not measured."
  echo "On a CUDA host: pip install -e '.[gpu]' && bash scripts/run_gpu_methods.sh"
  exit 1
fi

"${PYTHON}" scripts/download_assets.py
"${PYTHON}" -m llm_quant_bench run --config configs/gpu.yaml --no-readme
echo "GPU results written to results/gpu_qwen25_05b/"
