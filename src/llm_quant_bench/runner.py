"""Config-driven benchmark runner."""

from __future__ import annotations

import gc
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from llm_quant_bench.config import BenchConfig, MethodConfig, load_config
from llm_quant_bench.gpu import cuda_available, evaluate_awq, evaluate_bitsandbytes, evaluate_gptq
from llm_quant_bench.hf_eval import evaluate_hf_method
from llm_quant_bench.llamacpp_eval import evaluate_llamacpp_method
from llm_quant_bench.memory import PeakMemoryMonitor, bytes_to_mib, path_size_bytes
from llm_quant_bench.plots import write_plots
from llm_quant_bench.report import update_readme_table, write_results


def _llama_commit(llama_cpp_dir: Path) -> str | None:
    head = llama_cpp_dir / ".git"
    if not head.exists():
        return None
    try:
        import subprocess

        return subprocess.check_output(
            ["git", "-C", str(llama_cpp_dir), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return None


def _hf_weight_bytes(model_dir: Path) -> int:
    total = 0
    for pattern in ("*.safetensors", "*.bin", "*.gguf"):
        for path in model_dir.glob(pattern):
            total += path.stat().st_size
    if total == 0:
        total = path_size_bytes(model_dir)
    return total


def _base_record(method: MethodConfig) -> dict[str, Any]:
    return {
        "method": method.name,
        "backend": method.backend,
        "status": "measured",
        "reason": None,
    }


def _not_measured(method: MethodConfig, reason: str) -> dict[str, Any]:
    rec = _base_record(method)
    rec["status"] = "not measured"
    rec["reason"] = reason
    return rec


def run_method(cfg: BenchConfig, method: MethodConfig) -> dict[str, Any]:
    if method.requires_gpu and not cuda_available():
        return _not_measured(method, "CUDA GPU is not available on this host")

    record = _base_record(method)
    t0 = time.perf_counter()

    if method.backend in {"huggingface", "rtn"}:
        with PeakMemoryMonitor() as mem:
            metrics = evaluate_hf_method(
                model_dir=str(cfg.model_dir),
                dtype_name=method.dtype or "float32",
                device=cfg.device,
                wikitext_path=str(cfg.wikitext_path),
                max_tokens=cfg.wikitext_max_tokens,
                seq_len=cfg.wikitext_seq_len,
                hellaswag_path=str(cfg.hellaswag_path),
                hellaswag_limit=cfg.hellaswag_limit,
                prefill_tokens=cfg.prefill_tokens,
                decode_tokens=cfg.decode_tokens,
                warmup=cfg.throughput_warmup,
                repeats=cfg.throughput_repeats,
                rtn_bits=method.bits if method.backend == "rtn" else None,
                group_size=method.group_size,
                symmetric=method.symmetric,
            )
        record.update(metrics)
        record["peak_rss_bytes"] = mem.peak_rss_bytes
        if method.backend == "rtn" and metrics.get("estimated_packed_bytes"):
            # Fake-quant eval keeps live weights in the evaluation dtype.
            # Disk size is the packed integer estimate, not a rewritten checkpoint.
            record["model_size_bytes"] = int(metrics["estimated_packed_bytes"])
            record["hf_checkpoint_bytes"] = _hf_weight_bytes(cfg.model_dir)
            record["size_note"] = (
                "estimated packed Linear bytes plus unquantized tensors in the evaluation dtype"
            )
        else:
            record["model_size_bytes"] = _hf_weight_bytes(cfg.model_dir)
            record["size_note"] = "sum of downloaded Hugging Face weight files"
        record["dtype"] = method.dtype or "float32"

    elif method.backend == "llamacpp":
        if not method.gguf:
            raise ValueError(f"method {method.name} is missing gguf filename")
        gguf_path = cfg.gguf_dir / method.gguf
        chunks = max(1, cfg.wikitext_max_tokens // cfg.wikitext_seq_len)
        llama_hs = cfg.hellaswag_path.with_name("hellaswag_val_llama.txt")
        metrics = evaluate_llamacpp_method(
            llama_cpp_dir=str(cfg.llama_cpp_dir),
            gguf_path=str(gguf_path),
            wikitext_path=str(cfg.wikitext_path),
            hellaswag_llama_path=str(llama_hs),
            output_dir=str(cfg.output_dir),
            method_name=method.name,
            seq_len=cfg.wikitext_seq_len,
            chunks=chunks,
            hellaswag_limit=cfg.hellaswag_limit,
            prefill_tokens=cfg.prefill_tokens,
            decode_tokens=cfg.decode_tokens,
            repeats=cfg.throughput_repeats,
        )
        record.update(metrics)

    elif method.backend == "bitsandbytes":
        metrics = evaluate_bitsandbytes(
            str(cfg.model_dir),
            bits=int(method.bits or 8),
            wikitext_path=str(cfg.wikitext_path),
            max_tokens=cfg.wikitext_max_tokens,
            seq_len=cfg.wikitext_seq_len,
            hellaswag_path=str(cfg.hellaswag_path),
            hellaswag_limit=cfg.hellaswag_limit,
            prefill_tokens=cfg.prefill_tokens,
            decode_tokens=cfg.decode_tokens,
            warmup=cfg.throughput_warmup,
            repeats=cfg.throughput_repeats,
            bnb_4bit_quant_type=method.extra.get("bnb_4bit_quant_type", "nf4"),
        )
        record.update(metrics)
        record["model_size_bytes"] = _hf_weight_bytes(cfg.model_dir)

    elif method.backend == "gptq":
        metrics = evaluate_gptq(
            str(cfg.model_dir),
            bits=method.bits or 4,
            wikitext_path=str(cfg.wikitext_path),
            max_tokens=cfg.wikitext_max_tokens,
            seq_len=cfg.wikitext_seq_len,
            hellaswag_path=str(cfg.hellaswag_path),
            hellaswag_limit=cfg.hellaswag_limit,
            prefill_tokens=cfg.prefill_tokens,
            decode_tokens=cfg.decode_tokens,
            warmup=cfg.throughput_warmup,
            repeats=cfg.throughput_repeats,
        )
        record.update(metrics)

    elif method.backend == "awq":
        metrics = evaluate_awq(
            str(cfg.model_dir),
            wikitext_path=str(cfg.wikitext_path),
            max_tokens=cfg.wikitext_max_tokens,
            seq_len=cfg.wikitext_seq_len,
            hellaswag_path=str(cfg.hellaswag_path),
            hellaswag_limit=cfg.hellaswag_limit,
            prefill_tokens=cfg.prefill_tokens,
            decode_tokens=cfg.decode_tokens,
            warmup=cfg.throughput_warmup,
            repeats=cfg.throughput_repeats,
        )
        record.update(metrics)

    else:
        raise ValueError(f"unknown backend: {method.backend}")

    record["elapsed_seconds"] = time.perf_counter() - t0
    if record.get("peak_rss_bytes") is not None:
        record["peak_rss_mib"] = bytes_to_mib(record["peak_rss_bytes"])
    gc.collect()
    return record


def run_benchmark(config_path: str | Path, update_readme: bool = True) -> list[dict[str, Any]]:
    cfg = load_config(config_path)
    torch.manual_seed(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.output_dir / "logs").mkdir(parents=True, exist_ok=True)

    meta = {
        "run_name": cfg.run_name,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda_available": cuda_available(),
        "llama_cpp_commit": _llama_commit(cfg.llama_cpp_dir),
        "device": cfg.device,
        "config": cfg.raw,
    }
    (cfg.output_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    results: list[dict[str, Any]] = []
    for method in cfg.methods:
        print(f"=== {method.name} ({method.backend}) ===", flush=True)
        try:
            record = run_method(cfg, method)
        except Exception as exc:  # noqa: BLE001 - record the failure and continue
            record = _not_measured(method, f"run failed: {exc}")
            print(f"FAILED {method.name}: {exc}", flush=True)
        results.append(record)
        (cfg.output_dir / f"{method.name}.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8"
        )
        print(json.dumps({k: record.get(k) for k in ("method", "status", "wikitext_ppl", "hellaswag_acc_norm", "reason")}, indent=2), flush=True)

    paths = write_results(results, cfg.output_dir)
    write_plots(paths["csv"], cfg.output_dir / "plots")
    if update_readme and Path("README.md").exists():
        update_readme_table("README.md", paths["markdown"].read_text(encoding="utf-8"))
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (cfg.output_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return results
