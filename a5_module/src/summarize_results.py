"""Collect standardized A5 metrics into a machine-readable experiment index."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from common import PROJECT_ROOT, resolve_project_path


FIELDS = (
    "dataset", "model_path", "method", "total", "pass_at_1", "accuracy",
    "avg_test_pass_rate", "syntax_pass_rate", "compile_rate", "consistency_rate",
    "passed_tests", "total_tests", "correct", "total_generated_new_tokens", "elapsed_seconds", "metrics_file",
)


def first(metrics: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in metrics:
            return metrics[name]
    return ""


def normalized_record(path: Path, metrics: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(metrics, dict):
        return None
    dataset = metrics.get("dataset")
    method = metrics.get("method")
    if not dataset or not method:
        return None
    return {
        "dataset": dataset,
        "model_path": metrics.get("model_path", ""),
        "method": method,
        "total": metrics.get("total", ""),
        "pass_at_1": first(metrics, "pass_at_1", "final_pass_at_1"),
        "accuracy": metrics.get("accuracy", ""),
        "avg_test_pass_rate": first(metrics, "avg_test_pass_rate", "final_avg_test_pass_rate"),
        "syntax_pass_rate": first(metrics, "syntax_pass_rate", "final_syntax_pass_rate"),
        "compile_rate": metrics.get("compile_rate", ""),
        "consistency_rate": metrics.get("consistency_rate", ""),
        "passed_tests": first(metrics, "passed_tests", "final_passed_tests"),
        "total_tests": first(metrics, "total_tests", "final_total_tests"),
        "correct": metrics.get("correct", ""),
        "total_generated_new_tokens": metrics.get("total_generated_new_tokens", ""),
        "elapsed_seconds": metrics.get("elapsed_seconds", ""),
        "metrics_file": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }


def format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_root", default="a5_module/results")
    parser.add_argument("--output_dir", default="a5_module/results/summary")
    args = parser.parse_args()
    root = resolve_project_path(args.results_root)
    output = resolve_project_path(args.output_dir)
    records: list[dict[str, Any]] = []
    for path in sorted(root.rglob("metrics.json")) if root.exists() else []:
        try:
            record = normalized_record(path, json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, UnicodeDecodeError):
            record = None
        if record:
            records.append(record)
    records.sort(key=lambda row: (str(row["dataset"]), str(row["model_path"]), str(row["method"])))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "experiment_index.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    visible = ("dataset", "model_path", "method", "pass_at_1", "accuracy", "avg_test_pass_rate", "elapsed_seconds")
    lines = ["# A5 Experiment Index", "", f"Collected standardized runs: **{len(records)}**", ""]
    lines += ["| " + " | ".join(visible) + " |", "| " + " | ".join(["---"] * len(visible)) + " |"]
    for record in records:
        lines.append("| " + " | ".join(format_value(record[key]) for key in visible) + " |")
    (output / "experiment_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Collected {len(records)} standardized runs into {output}")


if __name__ == "__main__":
    main()
