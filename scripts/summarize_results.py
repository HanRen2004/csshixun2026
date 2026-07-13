#!/usr/bin/env python3
"""Summarize unified A5 extension experiment results."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def collect_metrics(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(root.rglob("metrics.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["metrics_path"] = str(path)
        data["run_dir"] = str(path.parent)
        rows.append(data)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for row in rows for k in row.keys()})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def md_table(rows: list[dict[str, Any]], task_type: str | None = None) -> str:
    filtered = [r for r in rows if task_type is None or r.get("task_type") == task_type]
    if not filtered:
        return "_No results found._\n"
    if task_type == "math_reasoning":
        cols = ["dataset", "method", "limit", "total", "accuracy", "avg_tokens", "avg_time", "run_dir"]
    elif task_type == "code_generation":
        cols = [
            "dataset",
            "language",
            "method",
            "limit",
            "total",
            "pass_at_1",
            "syntax_pass_rate",
            "test_pass_rate",
            "runtime_error_rate",
            "avg_tokens",
            "avg_time",
            "run_dir",
        ]
    else:
        cols = ["dataset", "task_type", "language", "method", "limit", "total", "accuracy", "pass_at_1", "avg_tokens", "avg_time", "run_dir"]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in filtered:
        lines.append("| " + " | ".join(format_value(row.get(c)) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if value is None:
        return ""
    return str(value)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results_root", type=Path, default=Path("results"))
    p.add_argument("--output_dir", type=Path, default=Path("results/summary"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rows = collect_metrics(args.results_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "all_results.csv", rows)
    (args.output_dir / "all_results.md").write_text(md_table(rows), encoding="utf-8")
    (args.output_dir / "math_results.md").write_text(md_table(rows, "math_reasoning"), encoding="utf-8")
    (args.output_dir / "code_generation_results.md").write_text(md_table(rows, "code_generation"), encoding="utf-8")
    (args.output_dir / "code_execution_results.md").write_text(md_table(rows, "code_execution_reasoning"), encoding="utf-8")
    print(f"Wrote summary files to {args.output_dir}")


if __name__ == "__main__":
    main()
