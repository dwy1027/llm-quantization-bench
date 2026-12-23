import json
from pathlib import Path

from llm_quant_bench.config import load_config
from llm_quant_bench.data import load_hellaswag
from llm_quant_bench.report import markdown_table, results_to_frame, write_results


def test_load_cpu_config():
    cfg = load_config("configs/cpu_qwen25_05b.yaml")
    assert cfg.model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    names = [m.name for m in cfg.methods]
    assert "rtn_int4_g128" in names
    assert "llamacpp_q4_k_m" in names
    gpu = [m for m in cfg.methods if m.requires_gpu]
    assert {m.name for m in gpu} >= {"bnb_int8", "bnb_nf4", "gptq_int4", "awq_int4"}


def test_hellaswag_loader(tmp_path: Path):
    path = tmp_path / "hs.jsonl"
    rows = [
        {
            "ctx": "A person is cooking.",
            "endings": ["a", "b", "c", "d"],
            "label": 2,
        }
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = load_hellaswag(path, limit=1)
    assert loaded[0]["label"] == 2
    assert len(loaded[0]["endings"]) == 4


def test_report_marks_unmeasured(tmp_path: Path):
    results = [
        {
            "method": "hf_fp32",
            "status": "measured",
            "wikitext_ppl": 12.5,
            "hellaswag_acc_norm": 0.4,
            "prefill_tokens_per_s": 10.0,
            "decode_tokens_per_s": 5.0,
            "peak_rss_bytes": 100 * 1024 * 1024,
            "model_size_bytes": 50 * 1024 * 1024,
        },
        {
            "method": "awq_int4",
            "status": "not measured",
            "reason": "CUDA GPU is not available on this host",
        },
    ]
    paths = write_results(results, tmp_path)
    table = paths["markdown"].read_text(encoding="utf-8")
    assert "hf_fp32" in table
    assert "not measured" in table
    df = results_to_frame(results)
    md = markdown_table(df)
    assert "WikiText-2 PPL" in md
