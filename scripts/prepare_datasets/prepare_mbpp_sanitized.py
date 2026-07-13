#!/usr/bin/env python3
"""Convert the local MBPP sanitized file into the unified A5 JSONL format."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tts"))
sys.path.insert(0, str(SCRIPT_DIR))

from a5_advanced_reasoning import infer_entry_signature_from_tests, row_reference, row_tests  # noqa: E402
from common import limit_rows, read_json_or_jsonl, write_jsonl  # noqa: E402


def first_text(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).replace("\r\n", "\n").strip()
    return ""


def convert_row(row: dict[str, Any], idx: int, split: str) -> dict[str, Any]:
    prompt = first_text(row, ("prompt", "instruction", "question", "task", "text"))
    tests = row_tests(row)
    sample_id = str(row.get("task_id") or row.get("id") or f"mbpp_sanitized_{split}_{idx:06d}")
    return {
        "id": sample_id,
        "dataset": "mbpp_sanitized",
        "split": split,
        "task_type": "code_generation",
        "language": "python",
        "prompt": prompt,
        "signature": infer_entry_signature_from_tests(row),
        "starter_code": first_text(row, ("starter_code", "code")),
        "reference_solution": row_reference(row),
        "tests": tests,
        "entry_point": "",
        "metadata": {
            "source_keys": sorted(str(k) for k in row.keys()),
            "original_id": row.get("task_id") or row.get("id"),
        },
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("tts/data/mbpp_sanitized_hf_aligned.json"))
    p.add_argument("--output", type=Path, default=Path("datasets/processed/python_code/mbpp_sanitized_test.jsonl"))
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rows = limit_rows(read_json_or_jsonl(args.input), args.limit)
    out_rows = [convert_row(row, i, args.split) for i, row in enumerate(rows)]
    n = write_jsonl(args.output, out_rows)
    print(f"Wrote {n} rows to {args.output}")


if __name__ == "__main__":
    main()
