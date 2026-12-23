"""llama.cpp GGUF evaluation via llama-perplexity and llama-bench."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from llm_quant_bench.memory import PeakMemoryMonitor, path_size_bytes


PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)")
HS_RE = re.compile(r"^(\d+)\t([0-9.]+)%", re.MULTILINE)


def llama_bin(llama_cpp_dir: str | Path, name: str) -> Path:
    root = Path(llama_cpp_dir)
    candidates = [
        root / "build" / "bin" / name,
        root / "bin" / name,
        root / name,
    ]
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError(
        f"{name} not found under {root}. Run scripts/setup_llamacpp.sh first."
    )


def _run(cmd: list[str], log_path: Path) -> tuple[str, int]:
    """Run a command and return (combined output, peak child RSS bytes)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    monitor = PeakMemoryMonitor(pid=proc.pid, include_children=True)
    monitor.start()
    stdout, stderr = proc.communicate()
    peak = monitor.stop()
    output = (stdout or "") + "\n" + (stderr or "")
    log_path.write_text(output, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{output[-2000:]}")
    return output, peak


def parse_perplexity(output: str) -> dict[str, float]:
    match = PPL_RE.search(output)
    if not match:
        raise ValueError("could not parse llama-perplexity PPL from output")
    return {
        "wikitext_ppl": float(match.group(1)),
        "wikitext_ppl_stderr": float(match.group(2)),
    }


def parse_hellaswag(output: str) -> dict[str, float | int]:
    matches = HS_RE.findall(output)
    if not matches:
        raise ValueError("could not parse llama-perplexity HellaSwag score")
    last_n, last_acc = matches[-1]
    return {
        "hellaswag_n": int(last_n),
        "hellaswag_acc_norm": float(last_acc) / 100.0,
    }


def parse_bench_json(payload: str) -> dict[str, float]:
    data = json.loads(payload)
    prefill = None
    decode = None
    for row in data:
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        ts = float(row.get("avg_ts", 0.0))
        if n_prompt > 0 and n_gen == 0:
            prefill = ts
        elif n_gen > 0 and n_prompt == 0:
            decode = ts
    if prefill is None or decode is None:
        raise ValueError(f"unexpected llama-bench JSON: {payload[:500]}")
    return {
        "prefill_tokens_per_s": prefill,
        "decode_tokens_per_s": decode,
    }


def evaluate_llamacpp_method(
    llama_cpp_dir: str,
    gguf_path: str,
    wikitext_path: str,
    hellaswag_llama_path: str,
    output_dir: str,
    method_name: str,
    seq_len: int,
    chunks: int,
    hellaswag_limit: int,
    prefill_tokens: int,
    decode_tokens: int,
    repeats: int,
    threads: int | None = None,
) -> dict[str, Any]:
    gguf = Path(gguf_path)
    if not gguf.is_file():
        raise FileNotFoundError(f"GGUF file not found: {gguf}")

    out = Path(output_dir)
    ppl_bin = llama_bin(llama_cpp_dir, "llama-perplexity")
    bench_bin = llama_bin(llama_cpp_dir, "llama-bench")
    thread_args = ["-t", str(threads)] if threads else []

    metrics: dict[str, Any] = {
        "model_size_bytes": path_size_bytes(gguf),
        "gguf_path": str(gguf),
    }

    ppl_cmd = [
        str(ppl_bin),
        "-m",
        str(gguf),
        "-f",
        wikitext_path,
        "-c",
        str(seq_len),
        "--chunks",
        str(chunks),
        *thread_args,
    ]
    ppl_out, ppl_rss = _run(ppl_cmd, out / "logs" / f"{method_name}_ppl.log")
    metrics.update(parse_perplexity(ppl_out))
    metrics["peak_rss_bytes_ppl"] = ppl_rss

    hs_cmd = [
        str(ppl_bin),
        "-m",
        str(gguf),
        "-f",
        hellaswag_llama_path,
        "--hellaswag",
        "--hellaswag-tasks",
        str(hellaswag_limit),
        *thread_args,
    ]
    hs_out, hs_rss = _run(hs_cmd, out / "logs" / f"{method_name}_hellaswag.log")
    metrics.update(parse_hellaswag(hs_out))
    metrics["peak_rss_bytes_hellaswag"] = hs_rss

    bench_cmd = [
        str(bench_bin),
        "-m",
        str(gguf),
        "-p",
        str(prefill_tokens),
        "-n",
        str(decode_tokens),
        "-r",
        str(repeats),
        "-o",
        "json",
        *thread_args,
    ]
    bench_log_path = out / "logs" / f"{method_name}_bench.log"
    bench_proc = subprocess.Popen(bench_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    bench_monitor = PeakMemoryMonitor(pid=bench_proc.pid, include_children=True)
    bench_monitor.start()
    bench_stdout, bench_stderr = bench_proc.communicate()
    bench_rss = bench_monitor.stop()
    bench_log = (bench_stdout or "") + "\n" + (bench_stderr or "")
    bench_log_path.write_text(bench_log, encoding="utf-8")
    if bench_proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed: {bench_log[-2000:]}")
    metrics.update(parse_bench_json(bench_stdout or "[]"))
    metrics["peak_rss_bytes_bench"] = bench_rss
    metrics["peak_rss_bytes"] = max(
        metrics["peak_rss_bytes_ppl"],
        metrics["peak_rss_bytes_hellaswag"],
        metrics["peak_rss_bytes_bench"],
    )
    metrics["prefill_tokens"] = prefill_tokens
    metrics["decode_tokens"] = decode_tokens
    metrics["wikitext_seq_len"] = seq_len
    metrics["wikitext_chunks"] = chunks
    return metrics
