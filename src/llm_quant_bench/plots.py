"""Plot measured benchmark results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _measured(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["status"] == "measured"].copy()


def _bar(df: pd.DataFrame, column: str, ylabel: str, title: str, path: Path) -> None:
    subset = df.dropna(subset=[column])
    if subset.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(subset["method"], subset[column], color="#3b6ea5")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_plots(summary_csv: str | Path, output_dir: str | Path) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = _measured(pd.read_csv(summary_csv))
    written: list[Path] = []
    groups = {
        "hf": df[df["backend"].isin(["huggingface", "rtn"])],
        "llamacpp": df[df["backend"] == "llamacpp"],
    }
    specs = [
        ("wikitext_ppl", "WikiText-2 perplexity", "WikiText-2 perplexity (lower is better)"),
        ("hellaswag_acc_norm", "HellaSwag acc_norm", "HellaSwag length-normalized accuracy"),
        ("prefill_tokens_per_s", "tokens/s", "Prefill throughput"),
        ("decode_tokens_per_s", "tokens/s", "Decode throughput"),
        ("peak_rss_mib", "MiB", "Peak RSS"),
        ("model_size_mib", "MiB", "Model size"),
    ]
    for group_name, group_df in groups.items():
        if group_df.empty:
            continue
        for column, ylabel, title in specs:
            if column not in group_df.columns:
                continue
            path = output_dir / f"{group_name}_{column}.png"
            _bar(group_df, column, ylabel, f"{title} [{group_name}]", path)
            if path.exists():
                written.append(path)
    return written
