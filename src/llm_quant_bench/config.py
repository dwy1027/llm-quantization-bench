"""YAML configuration loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class MethodConfig:
    name: str
    backend: str
    dtype: str | None = None
    bits: int | None = None
    group_size: int = 128
    symmetric: bool = True
    gguf: str | None = None
    requires_gpu: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchConfig:
    run_name: str
    output_dir: Path
    device: str
    seed: int
    model_id: str
    model_dir: Path
    gguf_dir: Path
    llama_cpp_dir: Path
    wikitext_path: Path
    wikitext_max_tokens: int
    wikitext_seq_len: int
    hellaswag_path: Path
    hellaswag_limit: int
    prefill_tokens: int
    decode_tokens: int
    throughput_warmup: int
    throughput_repeats: int
    methods: list[MethodConfig]
    raw: dict[str, Any]


def _as_path(value: str | Path) -> Path:
    return Path(value)


def load_config(path: str | Path) -> BenchConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    model = raw["model"]
    eval_cfg = raw["eval"]
    methods = []
    for item in raw["methods"]:
        known = {
            "name",
            "backend",
            "dtype",
            "bits",
            "group_size",
            "symmetric",
            "gguf",
            "requires_gpu",
        }
        extra = {k: v for k, v in item.items() if k not in known}
        methods.append(
            MethodConfig(
                name=item["name"],
                backend=item["backend"],
                dtype=item.get("dtype"),
                bits=item.get("bits"),
                group_size=int(item.get("group_size", 128)),
                symmetric=bool(item.get("symmetric", True)),
                gguf=item.get("gguf"),
                requires_gpu=bool(item.get("requires_gpu", False)),
                extra=extra,
            )
        )

    return BenchConfig(
        run_name=raw.get("run_name", path.stem),
        output_dir=_as_path(raw.get("output_dir", f"results/{path.stem}")),
        device=raw.get("device", "cpu"),
        seed=int(raw.get("seed", 0)),
        model_id=model["hf_id"],
        model_dir=_as_path(model["local_dir"]),
        gguf_dir=_as_path(model.get("gguf_dir", "models/gguf")),
        llama_cpp_dir=_as_path(raw.get("llama_cpp_dir", "third_party/llama.cpp")),
        wikitext_path=_as_path(eval_cfg["wikitext"]["path"]),
        wikitext_max_tokens=int(eval_cfg["wikitext"]["max_tokens"]),
        wikitext_seq_len=int(eval_cfg["wikitext"]["seq_len"]),
        hellaswag_path=_as_path(eval_cfg["hellaswag"]["path"]),
        hellaswag_limit=int(eval_cfg["hellaswag"]["limit"]),
        prefill_tokens=int(eval_cfg["throughput"]["prefill_tokens"]),
        decode_tokens=int(eval_cfg["throughput"]["decode_tokens"]),
        throughput_warmup=int(eval_cfg["throughput"].get("warmup", 1)),
        throughput_repeats=int(eval_cfg["throughput"].get("repeats", 3)),
        methods=methods,
        raw=raw,
    )
