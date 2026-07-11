#!/usr/bin/env python3
"""Build A5 MBPP pretest dataset with prompt/code/tests all aligned to HF MBPP parquet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def normalize_text(value: Any) -> str:
    return str(value or "").replace("\r\n", "\n").strip()


def listify(value: Any) -> list[str]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list):
        return [str(x) for x in value if str(x).strip()]
    if str(value).strip():
        return [str(value)]
    return []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_file", type=Path, default=Path("sft/data/mbpp_sanitized_test.json"))
    parser.add_argument("--mbpp_parquet", type=Path, default=Path("external_data/mbpp/sanitized/mbpp-test.parquet"))
    parser.add_argument("--output_file", type=Path, default=Path("tts/data/mbpp_sanitized_pretest_20_hf_aligned.json"))
    parser.add_argument("--full_output_file", type=Path, default=Path("tts/data/mbpp_sanitized_hf_aligned.json"))
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    import pandas as pd

    local_rows = json.loads(args.local_file.read_text(encoding="utf-8"))
    mbpp_rows = pd.read_parquet(args.mbpp_parquet).to_dict("records")

    by_id = {int(row["task_id"]): row for row in mbpp_rows if row.get("task_id") is not None}

    merged = []
    missing = []

    for local in local_rows:
        task_id = int(local["task_id"])
        hf = by_id.get(task_id)
        if hf is None:
            missing.append(task_id)
            continue

        test_list = listify(hf.get("test_list"))
        if not test_list:
            continue

        merged.append({
            "task_id": task_id,
            "instruction": normalize_text(hf.get("prompt")),
            "input": "",
            "output": normalize_text(hf.get("code")),
            "test_imports": listify(hf.get("test_imports")),
            "test_setup_code": normalize_text(hf.get("test_setup_code")),
            "test_list": test_list,
            "challenge_test_list": [],
            "source": {
                "local_task_id_source": str(args.local_file),
                "hf_parquet": str(args.mbpp_parquet),
                "note": "prompt, reference code and tests are aligned from HF MBPP parquet by task_id"
            }
        })

    if missing:
        print(f"Warning: missing task_ids: {missing[:20]} ... total={len(missing)}")

    args.full_output_file.parent.mkdir(parents=True, exist_ok=True)
    args.full_output_file.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pretest = merged[: args.limit] if args.limit > 0 else merged
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(pretest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Loaded local rows: {len(local_rows)}")
    print(f"Loaded HF rows: {len(mbpp_rows)}")
    print(f"Merged aligned rows: {len(merged)}")
    print(f"Wrote full aligned dataset: {args.full_output_file}")
    print(f"Wrote pretest aligned dataset: {args.output_file}")
    print(f"Pretest rows: {len(pretest)}")

    if pretest:
        print("\nFirst row preview:")
        print(json.dumps(pretest[0], ensure_ascii=False, indent=2)[:2000])


if __name__ == "__main__":
    main()
