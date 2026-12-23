"""Hugging Face / PyTorch evaluation helpers."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_quant_bench.data import load_hellaswag, load_wikitext
from llm_quant_bench.rtn import apply_rtn_to_model


DTYPE_MAP = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def resolve_dtype(name: str | None) -> torch.dtype:
    if name is None:
        return torch.float32
    key = name.lower()
    if key not in DTYPE_MAP:
        raise ValueError(f"unsupported dtype: {name}")
    return DTYPE_MAP[key]


def load_hf_model(model_dir: str, dtype: torch.dtype, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def maybe_apply_rtn(model, bits: int | None, group_size: int, symmetric: bool) -> dict[str, Any]:
    if bits is None:
        return {}
    return apply_rtn_to_model(model, bits=bits, group_size=group_size, symmetric=symmetric)


@torch.inference_mode()
def wikitext_perplexity(
    model,
    tokenizer,
    text: str,
    max_tokens: int,
    seq_len: int,
    device: str,
) -> dict[str, float | int]:
    # Tokenize a prefix first so the full WikiText-2 test split is not encoded.
    prefix = text[: max(max_tokens * 12, 4096)]
    encodings = tokenizer(prefix, return_tensors="pt", add_special_tokens=False)
    input_ids = encodings.input_ids[:, :max_tokens].to(device)
    n_tokens = int(input_ids.size(1))
    if n_tokens < 2:
        raise ValueError("not enough tokens for perplexity")

    nll_sum = 0.0
    counted = 0
    for start in range(0, n_tokens - 1, seq_len):
        end = min(start + seq_len, n_tokens)
        chunk = input_ids[:, start:end]
        if chunk.size(1) < 2:
            break
        outputs = model(chunk)
        logits = outputs.logits[:, :-1, :].contiguous()
        labels = chunk[:, 1:].contiguous()
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            reduction="sum",
        )
        nll_sum += float(loss.item())
        counted += int(labels.numel())

    mean_nll = nll_sum / counted
    ppl = float(torch.exp(torch.tensor(mean_nll)).item())
    return {
        "wikitext_tokens": counted,
        "wikitext_nll": mean_nll,
        "wikitext_ppl": ppl,
        "wikitext_seq_len": seq_len,
    }


def _ending_nll(model, tokenizer, context: str, ending: str, device: str) -> tuple[float, int]:
    ctx_ids = tokenizer(context, return_tensors="pt", add_special_tokens=True).input_ids
    full_ids = tokenizer(context + ending, return_tensors="pt", add_special_tokens=True).input_ids
    if full_ids.size(1) <= ctx_ids.size(1):
        # Fall back to scoring the last token if the ending produced no extra tokens.
        ctx_len = max(full_ids.size(1) - 1, 1)
    else:
        ctx_len = ctx_ids.size(1)
    input_ids = full_ids.to(device)
    outputs = model(input_ids)
    logits = outputs.logits[:, ctx_len - 1 : -1, :]
    labels = input_ids[:, ctx_len:]
    n_tok = int(labels.numel())
    if n_tok == 0:
        return 0.0, 1
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        reduction="sum",
    )
    return float(loss.item()), n_tok


@torch.inference_mode()
def hellaswag_accuracy(
    model,
    tokenizer,
    path: str,
    limit: int,
    device: str,
) -> dict[str, float | int]:
    rows = load_hellaswag(path, limit=limit)
    correct = 0
    correct_norm = 0
    for row in rows:
        nlls = []
        norms = []
        for ending in row["endings"]:
            nll, n_tok = _ending_nll(model, tokenizer, row["ctx"], " " + ending.lstrip(), device)
            nlls.append(nll)
            norms.append(nll / max(n_tok, 1))
        pred = int(min(range(len(nlls)), key=lambda i: nlls[i]))
        pred_norm = int(min(range(len(norms)), key=lambda i: norms[i]))
        if pred == row["label"]:
            correct += 1
        if pred_norm == row["label"]:
            correct_norm += 1
    n = len(rows)
    return {
        "hellaswag_n": n,
        "hellaswag_acc": correct / n,
        "hellaswag_acc_norm": correct_norm / n,
    }


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.inference_mode()
def measure_throughput(
    model,
    tokenizer,
    device: str,
    prefill_tokens: int,
    decode_tokens: int,
    warmup: int,
    repeats: int,
) -> dict[str, float]:
    vocab = int(getattr(model.config, "vocab_size", tokenizer.vocab_size))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(0)
    prompt = torch.randint(low=0, high=max(vocab - 1, 1), size=(1, prefill_tokens), generator=gen)
    prompt = prompt.to(device)

    def prefill_once() -> None:
        model(prompt, use_cache=True)

    def decode_after_prefill() -> float:
        out = model(prompt, use_cache=True)
        past = out.past_key_values
        next_id = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(decode_tokens):
            out = model(next_id, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_id = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        _sync(device)
        return time.perf_counter() - t0

    for _ in range(warmup):
        prefill_once()
        decode_after_prefill()
        _sync(device)

    prefill_times = []
    decode_times = []
    for _ in range(repeats):
        _sync(device)
        t0 = time.perf_counter()
        prefill_once()
        _sync(device)
        prefill_times.append(time.perf_counter() - t0)
        decode_times.append(decode_after_prefill())

    prefill_s = sum(prefill_times) / len(prefill_times)
    decode_s = sum(decode_times) / len(decode_times)
    return {
        "prefill_tokens": prefill_tokens,
        "decode_tokens": decode_tokens,
        "prefill_seconds": prefill_s,
        "decode_seconds": decode_s,
        "prefill_tokens_per_s": prefill_tokens / prefill_s,
        "decode_tokens_per_s": decode_tokens / decode_s,
    }


def evaluate_hf_method(
    model_dir: str,
    dtype_name: str | None,
    device: str,
    wikitext_path: str,
    max_tokens: int,
    seq_len: int,
    hellaswag_path: str,
    hellaswag_limit: int,
    prefill_tokens: int,
    decode_tokens: int,
    warmup: int,
    repeats: int,
    rtn_bits: int | None = None,
    group_size: int = 128,
    symmetric: bool = True,
) -> dict[str, Any]:
    dtype = resolve_dtype(dtype_name)
    model, tokenizer = load_hf_model(model_dir, dtype=dtype, device=device)
    rtn_stats = maybe_apply_rtn(model, rtn_bits, group_size, symmetric)
    text = load_wikitext(wikitext_path)
    metrics: dict[str, Any] = {}
    metrics.update(wikitext_perplexity(model, tokenizer, text, max_tokens, seq_len, device))
    metrics.update(hellaswag_accuracy(model, tokenizer, hellaswag_path, hellaswag_limit, device))
    metrics.update(
        measure_throughput(
            model,
            tokenizer,
            device,
            prefill_tokens,
            decode_tokens,
            warmup,
            repeats,
        )
    )
    metrics.update(rtn_stats)
    del model
    return metrics
