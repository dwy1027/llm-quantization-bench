# llm-quantization-bench

Weight-only quantization changes the quality, size, and CPU throughput of a small decoder-only language model. This repository measures that trade-off on `Qwen/Qwen2.5-0.5B-Instruct` with a config-driven runner, a from-scratch RTN quantizer, and real CPU numbers from this environment.

The comparison covers:

- Floating-point baselines: FP32, FP16, and BF16 in Hugging Face Transformers
- A local round-to-nearest (RTN) group-wise INT8 and INT4 fake quantizer
- llama.cpp GGUF F16, Q8_0, and Q4_K_M on CPU
- GPU-only methods (bitsandbytes INT8/NF4, GPTQ, AWQ), with scripts ready and marked **not measured** on this CPU-only host

## Motivation

Serving a language model is often limited by memory bandwidth and RAM, not peak FLOPs. Weight-only quantization stores Linear weights in INT8 or INT4 and dequantizes them for the matmul. The practical questions are:

1. How much does WikiText-2 perplexity move relative to the floating-point baseline?
2. Does a small HellaSwag subset stay in the same accuracy band?
3. What happens to prefill/decode tokens/s, peak RSS, and bytes on disk?

GPTQ and AWQ improve on plain RTN by using calibration data. llama.cpp implements integer kernels that actually run on CPU. This repo keeps those pieces separate so quality numbers from fake-quantized PyTorch weights are not confused with kernel speedups from GGUF.

## Architecture

```mermaid
flowchart LR
  YAML[YAML config] --> Runner[runner]
  Runner --> HF[HF FP32 / FP16 / BF16]
  Runner --> RTN[RTN INT8 / INT4]
  Runner --> GGUF[llama.cpp GGUF]
  Runner --> GPU[bitsandbytes / GPTQ / AWQ]
  HF --> Metrics[PPL, HellaSwag, tok/s, RSS, size]
  RTN --> Metrics
  GGUF --> Metrics
  GPU --> Skip[not measured without CUDA]
  Metrics --> Out[JSON / CSV / plots / README table]
```

The runner loads `configs/*.yaml`, executes each method, and writes `results/<run_name>/`. GPU backends raise a skip record when `torch.cuda.is_available()` is false.

## Repository layout

```
configs/                 YAML experiment definitions
scripts/                 download, llama.cpp build, GGUF convert, CPU/GPU entry points
src/llm_quant_bench/     quantizer, evaluators, runner, report/plot code
tests/                   RTN math, packing, config, and report tests
results/cpu_qwen25_05b/  measured CPU run (JSON, CSV, logs, plots)
.github/workflows/ci.yml unit tests on Ubuntu
```

Model weights, WikiText-2, HellaSwag, and the llama.cpp checkout are downloaded or built locally. They are not committed.

## RTN quantizer

`src/llm_quant_bench/rtn.py` implements symmetric and asymmetric group-wise RTN.

For a group of weights \(w\) and bit-width \(b\), symmetric quantization uses

\[
q_{\max}=2^{b-1}-1,\quad
s=\frac{\max |w|}{q_{\max}},\quad
q=\mathrm{clip}(\mathrm{round}(w/s),-q_{\max},q_{\max}),\quad
\hat w = q\cdot s.
\]

Asymmetric quantization maps \([\min w, \max w]\) onto \(\{0,\ldots,2^b-1\}\) with a zero-point. Groups run along the input dimension of each `nn.Linear` weight (default group size 128). INT4 values are packed two per byte. Evaluation writes \(\hat w\) back into the floating-point tensor (fake quantization) so a standard GEMM can score quality. Embeddings and the tied `lm_head` stay in the evaluation dtype.

## Setup

CPU PyTorch is enough for the measured path.

```bash
make install
make test
```

Manual equivalent:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q
```

Download the model and evaluation sets, build llama.cpp, and convert GGUF files:

```bash
python scripts/download_assets.py
bash scripts/setup_llamacpp.sh
bash scripts/convert_gguf.sh
```

`scripts/setup_llamacpp.sh` clones `https://github.com/ggml-org/llama.cpp` into `third_party/llama.cpp` and builds `llama-perplexity`, `llama-bench`, and `llama-quantize`. The measured run used commit `122db2b140d0c1e6d151844e1f643ecc513ea252`.

## Run

CPU benchmark (the path measured in this repository):

```bash
python -m llm_quant_bench run --config configs/cpu_qwen25_05b.yaml
```

That command is also recorded in `results/cpu_qwen25_05b/COMMAND.txt`. Rebuild tables and plots from saved JSON with:

```bash
python -m llm_quant_bench report --results results/cpu_qwen25_05b
```

GPU methods on a CUDA machine:

```bash
pip install -e ".[gpu]"
bash scripts/run_gpu_methods.sh
```

On this host the GPU script exits immediately because CUDA is unavailable.

## Evaluation protocol used for the measured run

The CPU host had 4 vCPUs, no GPU, PyTorch `2.16.0+cpu`, and Python 3.12.3. The full WikiText-2 test split and the full HellaSwag validation set were downloaded, then **reduced** so the run would finish on CPU:

| Item | Setting |
| --- | --- |
| Model | `Qwen/Qwen2.5-0.5B-Instruct` |
| WikiText-2 | first 2048 tokens of `wiki.test.raw`, sequence length 512 |
| HF perplexity | non-overlapping 512-token windows; 2044 next-token predictions |
| llama.cpp perplexity | `llama-perplexity -c 512 --chunks 4` |
| HellaSwag | 64 validation examples |
| HF HellaSwag | first 64 rows, length-normalized accuracy |
| llama.cpp HellaSwag | `llama-perplexity --hellaswag --hellaswag-tasks 64` (randomized subset, seed 1) |
| Throughput | prefill 64 tokens, decode 16 tokens, 1 warmup, 3 timed repeats |
| RTN | symmetric, group size 128, Linear layers only |

Hugging Face perplexity and llama.cpp perplexity use different tokenizers and scoring windows. Compare methods **within** a backend. The same applies to HellaSwag: the HF loader scores the first 64 rows, while llama.cpp draws 64 randomized tasks.

RTN size is an estimate: packed INT8/INT4 Linear tensors plus unquantized tensors still stored in the FP32 evaluation dtype. Live RTN inference still uses dequantized floating-point weights, so RTN throughput is not an INT kernel measurement. llama.cpp size is the GGUF file size, and llama.cpp throughput comes from `llama-bench`.

## Results

Measured on 2026-12-23 with:

```bash
python -m llm_quant_bench run --config configs/cpu_qwen25_05b.yaml --no-readme
```

Raw files: `results/cpu_qwen25_05b/summary.json`, `summary.csv`, `run.log`, and `logs/`. GPU rows were skipped because CUDA was not available.

<!-- RESULTS_TABLE_START -->
| Method | Status | WikiText-2 PPL | HellaSwag acc_norm | Prefill tok/s | Decode tok/s | Peak RSS (MiB) | Size (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hf_fp32 | measured | 18.909 | 0.4219 | 375.0 | 22.779 | 3079.0 | 942.3 |
| hf_fp16 | measured | 18.903 | 0.4219 | 338.8 | 19.905 | 2685.6 | 942.3 |
| hf_bf16 | measured | 18.756 | 0.4219 | 866.4 | 29.595 | 2970.9 | 942.3 |
| rtn_int8_g128 | measured | 18.871 | 0.4219 | 354.1 | 20.769 | 4047.9 | 871.5 |
| rtn_int4_g128 | measured | 26.335 | 0.4062 | 400.2 | 24.129 | 4022.3 | 700.9 |
| llamacpp_f16 | measured | 13.301 | 0.5000 | 325.3 | 33.898 | 3432.4 | 948.1 |
| llamacpp_q8_0 | measured | 13.313 | 0.5000 | 1066.7 | 96.247 | 2603.8 | 506.5 |
| llamacpp_q4_k_m | measured | 13.530 | 0.4844 | 265.1 | 52.891 | 2147.4 | 379.4 |
| bnb_int8 | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
| bnb_nf4 | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
| gptq_int4 | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
| awq_int4 | not measured | not measured | not measured | not measured | not measured | not measured | not measured |
<!-- RESULTS_TABLE_END -->

Plots (backends kept separate because the perplexity protocols differ):

- Hugging Face / RTN: `results/cpu_qwen25_05b/plots/hf_wikitext_ppl.png`, `hf_hellaswag_acc_norm.png`, `hf_prefill_tokens_per_s.png`, `hf_decode_tokens_per_s.png`
- llama.cpp: `results/cpu_qwen25_05b/plots/llamacpp_wikitext_ppl.png`, `llamacpp_prefill_tokens_per_s.png`, `llamacpp_decode_tokens_per_s.png`

On this reduced CPU subset:

- RTN INT8 stayed close to the FP32 WikiText-2 perplexity (18.871 vs 18.909).
- RTN INT4 raised perplexity to 26.335 and lowered HellaSwag acc_norm from 0.4219 to 0.4062.
- llama.cpp Q8_0 stayed close to GGUF F16 perplexity (13.313 vs 13.301) and was the fastest measured decode path (96.2 tok/s).
- llama.cpp Q4_K_M was the smallest measured artifact (379.4 MiB) with perplexity 13.530.

These HellaSwag scores use 64 examples, so a one-example change moves accuracy by about 1.6 points.

## Limitations

- The measured host is CPU-only. bitsandbytes, GPTQ, and AWQ are implemented and marked not measured.
- WikiText-2 and HellaSwag use reduced subsets, not the full official splits.
- RTN evaluation is fake quantization. It measures quality and estimated packed size, not INT8/INT4 GEMM speed.
- HF and llama.cpp perplexity numbers are not interchangeable.
- Peak RSS for Hugging Face methods is the Python process; for llama.cpp it is the child `llama-perplexity` / `llama-bench` process.
- Q4_K_M prefill on this 4-thread CPU was slower than Q8_0 in the measured `llama-bench` run. Kernel choice and tensor shapes dominate that result; it is reported as measured, not as a general ranking.
- SmoothQuant is cited as related W8A8 work. This benchmark focuses on weight-only methods.

## Tech Stack

- Python 3.12, PyTorch (CPU), Hugging Face Transformers
- NumPy, pandas, Matplotlib, PyYAML, psutil
- llama.cpp (`llama-perplexity`, `llama-bench`, `llama-quantize`, `convert_hf_to_gguf.py`)
- pytest, Make, GitHub Actions

## References

1. Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323). ICLR 2023.
2. Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978). MLSys 2024.
3. Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339). NeurIPS 2022.
4. Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han. [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438). ICML 2023.
5. Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314). NeurIPS 2023.
6. Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). ICLR 2017. Introduces the WikiText corpus.
7. Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. [HellaSwag: Can a Machine Really Finish Your Sentence?](https://aclanthology.org/P19-1472/). ACL 2019.
8. Qwen Team. [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). 2024. Model card: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
9. Georgi Gerganov and llama.cpp contributors. [llama.cpp](https://github.com/ggml-org/llama.cpp).
10. Leo Gao et al. [A framework for few-shot language model evaluation](https://github.com/EleutherAI/lm-evaluation-harness). Zenodo, 2023. [doi:10.5281/zenodo.10256836](https://doi.org/10.5281/zenodo.10256836).
11. bitsandbytes: [https://github.com/bitsandbytes-foundation/bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes).

## License

MIT. See [LICENSE](LICENSE). Copyright (c) 2026 Wenyu Dong.
