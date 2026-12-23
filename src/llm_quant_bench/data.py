"""Dataset helpers for WikiText-2 and HellaSwag."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_wikitext(path: str | Path) -> str:
    text = Path(path).read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"WikiText file is empty: {path}")
    return text


def load_hellaswag(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            ctx = item.get("ctx")
            if not ctx:
                ctx = f"{item.get('activity_label', '')}: {item.get('ctx_a', '')} {item.get('ctx_b', '')}".strip()
            endings = item["endings"]
            label = int(item["label"])
            rows.append({"ctx": ctx, "endings": endings, "label": label})
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"no HellaSwag rows loaded from {path}")
    return rows
