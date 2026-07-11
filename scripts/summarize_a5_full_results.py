#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize A5 full-test experiment outputs.

The script scans an output root such as ``tts/outputs/full257`` and writes:

- ``a5_full_summary.csv``
- ``a5_full_summary.json``
- ``a5_full_summary.md``

It supports outputs from:

- ``a5_advanced_reasoning.py``: single/bon/repair/bon_repair subfolders
- ``a5_adaptive_reasoning.py``: adaptive_metrics.json
- ``a5_star_cg_reasoning.py``: star_cg_metrics.json

Example:

    python scripts/summarize_a5_full_results.py --root tts/outputs/full257
    python scripts/summarize_a5_full_results.py --root tts/outputs/full257_smoke
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def pick_metric(data: dict[str, Any], plain: str, final: str | None = None) -> Any:
    if plain in data:
        return data.get(plain)
    if final and final in data:
        return data.get(final)
    return None


def metric_row(path: Path, model: str, method: str, strategy: str, data: dict[str, Any]) -> dict[str, Any]:
    total_tests = pick_metric(data, "total_tests", "final_total_tests")
    passed_tests = pick_metric(data, "passed_tests", "final_passed_tests")
    initial_passed_tests = data.get("initial_passed_tests")
    pass_at_1 = pick_metric(data, "pass_at_1", "final_pass_at_1")
    avg_rate = pick_metric(data, "avg_test_pass_rate", "final_avg_test_pass_rate")
    syntax_rate = pick_metric(data, "syntax_pass_rate", "final_syntax_pass_rate")

    return {
        "model": model,
        "method": method,
        "strategy": strategy,
        "metrics_path": str(path),
        "total": data.get("total"),
        "syntax_pass_rate": syntax_rate,
        "pass_at_1": pass_at_1,
        "avg_test_pass_rate": avg_rate,
        "passed_tasks": pick_metric(data, "passed_tasks", "final_passed_tasks"),
        "passed_tests": passed_tests,
        "total_tests": total_tests,
        "initial_passed_tests": initial_passed_tests,
        "delta_passed_tests": data.get("delta_passed_tests"),
        "regression_count": data.get("regression_count"),
        "improved_tasks": data.get("improved_tasks"),
        "worsened_tasks": data.get("worsened_tasks"),
        "total_candidates_scored": data.get("total_candidates_scored"),
        "total_generated_new_tokens": data.get("total_generated_new_tokens"),
        "avg_generated_new_tokens_per_task": data.get("avg_generated_new_tokens_per_task"),
        "elapsed_seconds": data.get("elapsed_seconds"),
        "template_candidates_enabled": data.get("template_candidates_enabled"),
        "template_attempted_tasks": data.get("template_attempted_tasks"),
        "template_success_tasks": data.get("template_success_tasks"),
        "repair_attempted_tasks": data.get("repair_attempted_tasks"),
        "regen_attempted_tasks": data.get("regen_attempted_tasks"),
    }


def discover_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return rows

    for model_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        model = model_dir.name
        for method_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            method = method_dir.name

            # a5_advanced_reasoning.py writes per-strategy metrics into subfolders.
            for metrics_path in sorted(method_dir.glob("*/metrics.json")):
                strategy = metrics_path.parent.name
                rows.append(metric_row(metrics_path, model, method, strategy, read_json(metrics_path)))

            adaptive_path = method_dir / "adaptive_metrics.json"
            if adaptive_path.exists():
                rows.append(metric_row(adaptive_path, model, method, "adaptive", read_json(adaptive_path)))

            star_path = method_dir / "star_cg_metrics.json"
            if star_path.exists():
                strategy = "star_cg_no_template" if method == "star_cg_no_template" else "star_cg"
                rows.append(metric_row(star_path, model, method, strategy, read_json(star_path)))

            comparison_path = method_dir / "comparison_metrics.json"
            if comparison_path.exists() and not list(method_dir.glob("*/metrics.json")):
                data = read_json(comparison_path)
                if isinstance(data, list):
                    for item in data:
                        strategy = str(item.get("strategy") or method)
                        rows.append(metric_row(comparison_path, model, method, strategy, item))

    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "model", "method", "strategy", "total", "syntax_pass_rate", "pass_at_1",
        "avg_test_pass_rate", "passed_tasks", "passed_tests", "total_tests",
        "initial_passed_tests", "delta_passed_tests", "regression_count",
        "improved_tasks", "worsened_tasks", "total_candidates_scored",
        "total_generated_new_tokens", "avg_generated_new_tokens_per_task",
        "elapsed_seconds", "template_candidates_enabled", "template_attempted_tasks",
        "template_success_tasks", "repair_attempted_tasks", "regen_attempted_tasks",
        "metrics_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return ""
    num = as_float(value)
    if num is not None:
        return f"{num:.{digits}f}"
    return str(value)


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    cols = [
        "model", "method", "strategy", "total", "pass_at_1",
        "avg_test_pass_rate", "passed_tests", "total_tests",
        "delta_passed_tests", "total_candidates_scored",
        "total_generated_new_tokens", "elapsed_seconds",
    ]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in rows:
        vals = []
        for col in cols:
            if col == "elapsed_seconds":
                vals.append(fmt(row.get(col), 1))
            elif col in {"pass_at_1", "avg_test_pass_rate"}:
                vals.append(fmt(row.get(col), 4))
            else:
                vals.append("" if row.get(col) is None else str(row.get(col)))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize A5 full experiment metrics.")
    parser.add_argument("--root", type=Path, default=Path("tts/outputs/full257"))
    parser.add_argument("--output_dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.root
    output_dir = args.output_dir or root
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = discover_rows(root)
    rows.sort(key=lambda r: (r.get("model") or "", r.get("method") or "", r.get("strategy") or ""))

    json_path = output_dir / "a5_full_summary.json"
    csv_path = output_dir / "a5_full_summary.csv"
    md_path = output_dir / "a5_full_summary.md"

    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(csv_path, rows)
    write_markdown(md_path, rows)

    print(f"Discovered {len(rows)} metric rows under {root}")
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
