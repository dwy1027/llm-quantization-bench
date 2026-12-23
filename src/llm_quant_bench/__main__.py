"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm_quant_bench.plots import write_plots
from llm_quant_bench.report import update_readme_table, write_results
from llm_quant_bench.runner import run_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLM quantization benchmark")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run a YAML benchmark config")
    run_p.add_argument("--config", required=True)
    run_p.add_argument("--no-readme", action="store_true")

    report_p = sub.add_parser("report", help="rebuild tables and plots from summary.json")
    report_p.add_argument("--results", required=True)
    report_p.add_argument("--readme", default="README.md")

    args = parser.parse_args(argv)
    if args.command == "run":
        run_benchmark(args.config, update_readme=not args.no_readme)
        return 0

    results_dir = Path(args.results)
    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    paths = write_results(summary, results_dir)
    write_plots(paths["csv"], results_dir / "plots")
    if Path(args.readme).exists():
        update_readme_table(args.readme, paths["markdown"].read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
