PYTHON ?= python3
VENV ?= .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python

.PHONY: venv install test lint download setup-llama convert-gguf bench-cpu bench-gpu report clean

venv:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install -U pip setuptools wheel

install: venv
	$(PIP) install torch --index-url https://download.pytorch.org/whl/cpu
	$(PIP) install -e ".[dev]"

test:
	$(PY) -m pytest -q

download:
	$(PY) scripts/download_assets.py

setup-llama:
	bash scripts/setup_llamacpp.sh

convert-gguf:
	bash scripts/convert_gguf.sh

bench-cpu:
	$(PY) -m llm_quant_bench run --config configs/cpu_qwen25_05b.yaml

bench-gpu:
	bash scripts/run_gpu_methods.sh

report:
	$(PY) -m llm_quant_bench report --results results/cpu_qwen25_05b

clean:
	rm -rf $(VENV) .pytest_cache src/*.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
