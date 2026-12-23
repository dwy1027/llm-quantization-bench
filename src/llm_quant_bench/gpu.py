"""GPU-only quantization backends.

These paths are implemented so a CUDA machine can run them, but they are
skipped on CPU-only hosts.
"""

from __future__ import annotations

from typing import Any

import torch


def cuda_available() -> bool:
    return bool(torch.cuda.is_available())


def evaluate_bitsandbytes(
    model_dir: str,
    bits: int,
    **eval_kwargs: Any,
) -> dict[str, Any]:
    if not cuda_available():
        raise RuntimeError("bitsandbytes evaluation requires a CUDA GPU")

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from llm_quant_bench.hf_eval import (
        hellaswag_accuracy,
        measure_throughput,
        wikitext_perplexity,
    )
    from llm_quant_bench.data import load_wikitext

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if bits == 8:
        quant_config = BitsAndBytesConfig(load_in_8bit=True)
    elif bits == 4:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=eval_kwargs.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        raise ValueError(f"bitsandbytes supports 8 or 4 bits, got {bits}")

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        quantization_config=quant_config,
        device_map="auto",
    )
    model.eval()
    device = "cuda"
    text = load_wikitext(eval_kwargs["wikitext_path"])
    metrics: dict[str, Any] = {}
    metrics.update(
        wikitext_perplexity(
            model,
            tokenizer,
            text,
            eval_kwargs["max_tokens"],
            eval_kwargs["seq_len"],
            device,
        )
    )
    metrics.update(
        hellaswag_accuracy(
            model,
            tokenizer,
            eval_kwargs["hellaswag_path"],
            eval_kwargs["hellaswag_limit"],
            device,
        )
    )
    metrics.update(
        measure_throughput(
            model,
            tokenizer,
            device,
            eval_kwargs["prefill_tokens"],
            eval_kwargs["decode_tokens"],
            eval_kwargs["warmup"],
            eval_kwargs["repeats"],
        )
    )
    metrics["peak_cuda_bytes"] = int(torch.cuda.max_memory_allocated())
    return metrics


def evaluate_gptq(model_dir: str, **eval_kwargs: Any) -> dict[str, Any]:
    if not cuda_available():
        raise RuntimeError("GPTQ evaluation requires a CUDA GPU")
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig
    except ImportError as exc:
        raise RuntimeError("GPTQ evaluation requires transformers with GPTQ support") from exc

    from llm_quant_bench.data import load_wikitext
    from llm_quant_bench.hf_eval import (
        hellaswag_accuracy,
        measure_throughput,
        wikitext_perplexity,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    quant = GPTQConfig(bits=int(eval_kwargs.get("bits", 4)), dataset="wikitext2", tokenizer=tokenizer)
    model = AutoModelForCausalLM.from_pretrained(model_dir, quantization_config=quant, device_map="auto")
    model.eval()
    text = load_wikitext(eval_kwargs["wikitext_path"])
    metrics: dict[str, Any] = {}
    metrics.update(
        wikitext_perplexity(
            model, tokenizer, text, eval_kwargs["max_tokens"], eval_kwargs["seq_len"], "cuda"
        )
    )
    metrics.update(
        hellaswag_accuracy(
            model,
            tokenizer,
            eval_kwargs["hellaswag_path"],
            eval_kwargs["hellaswag_limit"],
            "cuda",
        )
    )
    metrics.update(
        measure_throughput(
            model,
            tokenizer,
            "cuda",
            eval_kwargs["prefill_tokens"],
            eval_kwargs["decode_tokens"],
            eval_kwargs["warmup"],
            eval_kwargs["repeats"],
        )
    )
    return metrics


def evaluate_awq(model_dir: str, **eval_kwargs: Any) -> dict[str, Any]:
    if not cuda_available():
        raise RuntimeError("AWQ evaluation requires a CUDA GPU")
    try:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("AWQ evaluation requires the autoawq package") from exc

    from llm_quant_bench.data import load_wikitext
    from llm_quant_bench.hf_eval import (
        hellaswag_accuracy,
        measure_throughput,
        wikitext_perplexity,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoAWQForCausalLM.from_pretrained(model_dir)
    quant_config = {"zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM"}
    model.quantize(tokenizer, quant_config=quant_config)
    hf_model = model.model
    hf_model.eval()
    text = load_wikitext(eval_kwargs["wikitext_path"])
    metrics: dict[str, Any] = {}
    metrics.update(
        wikitext_perplexity(
            hf_model, tokenizer, text, eval_kwargs["max_tokens"], eval_kwargs["seq_len"], "cuda"
        )
    )
    metrics.update(
        hellaswag_accuracy(
            hf_model,
            tokenizer,
            eval_kwargs["hellaswag_path"],
            eval_kwargs["hellaswag_limit"],
            "cuda",
        )
    )
    metrics.update(
        measure_throughput(
            hf_model,
            tokenizer,
            "cuda",
            eval_kwargs["prefill_tokens"],
            eval_kwargs["decode_tokens"],
            eval_kwargs["warmup"],
            eval_kwargs["repeats"],
        )
    )
    return metrics
