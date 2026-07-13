#!/usr/bin/env python3
"""Prepare GSM8K into the unified A5 math-reasoning JSONL format."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from common import limit_rows, read_json_or_jsonl, write_jsonl  # noqa: E402


FINAL_RE = re.compile(r"####\s*(.+?)\s*$", re.DOTALL)


def extract_final_answer(answer: Any) -> str:
    text = str(answer or "").strip()
    m = FINAL_RE.search(text)
    if m:
        return m.group(1).strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else text


def load_from_hf(split: str) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except Exception as exc:
        raise RuntimeError(
            "The `datasets` package is required for automatic GSM8K download. "
            "Install it with `pip install -r requirements-datasets.txt`, or pass --input to a local raw json/jsonl file."
        ) from exc
    return [dict(row) for row in load_dataset("gsm8k", "main", split=split)]


def convert_row(row: dict[str, Any], idx: int, split: str) -> dict[str, Any]:
    answer = str(row.get("answer") or row.get("target") or "")
    sample_id = str(row.get("id") or f"gsm8k_{split}_{idx:06d}")
    return {
        "id": sample_id,
        "dataset": "gsm8k",
        "split": split,
        "task_type": "math_reasoning",
        "question": str(row.get("question") or row.get("prompt") or "").strip(),
        "answer": answer,
        "final_answer": extract_final_answer(answer),
        "metadata": {"source": "gsm8k"},
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=None, help="Optional local raw GSM8K json/jsonl file.")
    p.add_argument("--output", type=Path, default=Path("datasets/processed/gsm8k/gsm8k_test.jsonl"))
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_json_or_jsonl(args.input) if args.input else load_from_hf(args.split)
    rows = limit_rows(rows, args.limit)
    out_rows = [convert_row(row, i, args.split) for i, row in enumerate(rows)]
    n = write_jsonl(args.output, out_rows)
    print(f"Wrote {n} rows to {args.output}")


if __name__ == "__main__":
    main()
