#!/usr/bin/env python3
"""Download the small model and evaluation sets used by the CPU benchmark."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
import requests
from huggingface_hub import hf_hub_download, snapshot_download
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_DIR = ROOT / "models" / "Qwen2.5-0.5B-Instruct"
WIKI_DIR = ROOT / "data" / "wikitext-2-raw"
HELLA_DIR = ROOT / "data" / "hellaswag"

WIKI_URLS = [
    "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
    "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-raw-v1.zip",
]
HELLA_PARQUET = "data/validation-00000-of-00001.parquet"
HELLA_LLAMA_URL = (
    "https://raw.githubusercontent.com/klosax/hellaswag_text_data/main/hellaswag_val_full.txt"
)


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length") or 0)
        with dest.open("wb") as handle, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    handle.write(chunk)
                    bar.update(len(chunk))


def download_wikitext() -> Path:
    target = WIKI_DIR / "wiki.test.raw"
    if target.is_file() and target.stat().st_size > 0:
        return target
    WIKI_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = WIKI_DIR / "wikitext-2-raw-v1.zip"
    last_error = None
    for url in WIKI_URLS:
        try:
            download(url, zip_path)
            last_error = None
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    if last_error is not None:
        raise RuntimeError(f"failed to download WikiText-2: {last_error}") from last_error
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(WIKI_DIR)
    extracted = list(WIKI_DIR.rglob("wiki.test.raw"))
    if not extracted:
        raise FileNotFoundError("wiki.test.raw not found in WikiText archive")
    if extracted[0] != target:
        target.write_bytes(extracted[0].read_bytes())
    return target


def download_hellaswag() -> Path:
    HELLA_DIR.mkdir(parents=True, exist_ok=True)
    jsonl = HELLA_DIR / "hellaswag_val.jsonl"
    parquet_path = hf_hub_download(
        repo_id="Rowan/hellaswag",
        repo_type="dataset",
        filename=HELLA_PARQUET,
    )
    df = pd.read_parquet(parquet_path)
    with jsonl.open("w", encoding="utf-8") as handle:
        for rec in df.to_dict(orient="records"):
            endings = rec["endings"]
            if hasattr(endings, "tolist"):
                endings = endings.tolist()
            item = {
                "activity_label": rec.get("activity_label", ""),
                "ctx": rec.get("ctx") or f"{rec.get('ctx_a', '')} {rec.get('ctx_b', '')}".strip(),
                "endings": list(endings),
                "label": int(rec["label"]),
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    llama_txt = HELLA_DIR / "hellaswag_val_llama.txt"
    try:
        download(HELLA_LLAMA_URL, llama_txt)
    except Exception:
        lines: list[str] = []
        with jsonl.open("r", encoding="utf-8") as handle:
            for raw in handle:
                item = json.loads(raw)
                query = f"{item.get('activity_label', '')}: {item['ctx']}".strip()
                lines.append(query.replace("\n", " "))
                lines.append(str(int(item["label"])))
                for ending in item["endings"]:
                    lines.append(str(ending).replace("\n", " "))
        llama_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return jsonl


def download_model() -> Path:
    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=str(MODEL_DIR),
    )
    return MODEL_DIR


def main() -> None:
    print(f"model -> {download_model()}")
    print(f"wikitext -> {download_wikitext()}")
    print(f"hellaswag -> {download_hellaswag()}")


if __name__ == "__main__":
    main()
