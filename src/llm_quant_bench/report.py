"""Write CSV/JSON summaries and a Markdown results table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from llm_quant_bench.memory import bytes_to_mib


TABLE_COLUMNS = [
    ("method", "Method"),
    ("status", "Status"),
    ("wikitext_ppl", "WikiText-2 PPL"),
    ("hellaswag_acc_norm", "HellaSwag acc_norm"),
    ("prefill_tokens_per_s", "Prefill tok/s"),
    ("decode_tokens_per_s", "Decode tok/s"),
    ("peak_rss_mib", "Peak RSS (MiB)"),
    ("model_size_mib", "Size (MiB)"),
]


def _fmt(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    if isinstance(value, float):
        if abs(value) >= 100:
            return f"{value:.1f}"
        if abs(value) >= 1:
            return f"{value:.3f}"
        return f"{value:.4f}"
    return str(value)


def results_to_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in results:
        row = dict(item)
        if "peak_rss_bytes" in row and row["peak_rss_bytes"] is not None:
            row["peak_rss_mib"] = bytes_to_mib(row["peak_rss_bytes"])
        if "model_size_bytes" in row and row["model_size_bytes"] is not None:
            row["model_size_mib"] = bytes_to_mib(row["model_size_bytes"])
        rows.append(row)
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame) -> str:
    headers = [label for _key, label in TABLE_COLUMNS]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _idx, row in df.iterrows():
        cells = []
        for key, _label in TABLE_COLUMNS:
            if row.get("status") != "measured" and key not in {"method", "status"}:
                cells.append("not measured")
            else:
                cells.append(_fmt(row.get(key)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_results(results: list[dict[str, Any]], output_dir: str | Path) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "summary.json"
    csv_path = output_dir / "summary.csv"
    md_path = output_dir / "results_table.md"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    df = results_to_frame(results)
    df.to_csv(csv_path, index=False)
    md_path.write_text(markdown_table(df), encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "markdown": md_path}


def update_readme_table(readme_path: str | Path, table_md: str) -> None:
    readme_path = Path(readme_path)
    text = readme_path.read_text(encoding="utf-8")
    start = "<!-- RESULTS_TABLE_START -->"
    end = "<!-- RESULTS_TABLE_END -->"
    if start not in text or end not in text:
        raise ValueError("README.md is missing results table markers")
    before, rest = text.split(start, 1)
    _old, after = rest.split(end, 1)
    new = before + start + "\n" + table_md.strip() + "\n" + end + after
    readme_path.write_text(new, encoding="utf-8")
