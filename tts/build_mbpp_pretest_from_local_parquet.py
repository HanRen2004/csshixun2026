#!/usr/bin/env python3
"""Build A5 MBPP pretest dataset by merging local MBPP JSON with local MBPP parquet tests."""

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
    parser.add_argument("--output_file", type=Path, default=Path("tts/data/mbpp_sanitized_pretest_20_with_tests.json"))
    parser.add_argument("--full_output_file", type=Path, default=Path("tts/data/mbpp_sanitized_with_tests.json"))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--include_challenge_tests", action="store_true")
    args = parser.parse_args()

    import pandas as pd

    if not args.local_file.exists():
        raise FileNotFoundError(f"Missing local file: {args.local_file}")
    if not args.mbpp_parquet.exists():
        raise FileNotFoundError(f"Missing MBPP parquet: {args.mbpp_parquet}")

    local_rows = json.loads(args.local_file.read_text(encoding="utf-8"))
    mbpp_rows = pd.read_parquet(args.mbpp_parquet).to_dict("records")

    print(f"Loaded local rows: {len(local_rows)} from {args.local_file}")
    print(f"Loaded MBPP rows: {len(mbpp_rows)} from {args.mbpp_parquet}")

    by_id: dict[int, dict[str, Any]] = {}
    for row in mbpp_rows:
        if row.get("task_id") is not None:
            by_id[int(row["task_id"])] = row

    merged = []
    missing = []

    for local in local_rows:
        task_id = int(local["task_id"])
        mbpp = by_id.get(task_id)
        if mbpp is None:
            missing.append(task_id)
            continue

        test_list = listify(mbpp.get("test_list"))
        challenge_test_list = listify(mbpp.get("challenge_test_list"))

        merged.append(
            {
                "task_id": task_id,
                "instruction": normalize_text(local.get("instruction") or mbpp.get("prompt") or mbpp.get("text")),
                "input": normalize_text(local.get("input")),
                "output": normalize_text(local.get("output") or mbpp.get("code")),
                "test_imports": listify(mbpp.get("test_imports")),
                "test_setup_code": normalize_text(mbpp.get("test_setup_code")),
                "test_list": test_list,
                "challenge_test_list": challenge_test_list if args.include_challenge_tests else [],
                "source": {
                    "local_file": str(args.local_file),
                    "mbpp_parquet": str(args.mbpp_parquet),
                },
            }
        )

    if missing:
        print(f"Warning: missing task_ids: {missing[:20]} ... total={len(missing)}")

    with_tests = [row for row in merged if row["test_list"]]

    print(f"Merged rows: {len(merged)}")
    print(f"Rows with test_list: {len(with_tests)}")

    args.full_output_file.parent.mkdir(parents=True, exist_ok=True)
    args.full_output_file.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pretest = with_tests[: args.limit] if args.limit > 0 else with_tests
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(pretest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote full dataset: {args.full_output_file}")
    print(f"Wrote pretest dataset: {args.output_file}")
    print(f"Pretest rows: {len(pretest)}")

    if pretest:
        print("\nFirst row preview:")
        print(json.dumps(pretest[0], ensure_ascii=False, indent=2)[:2000])


if __name__ == "__main__":
    main()
