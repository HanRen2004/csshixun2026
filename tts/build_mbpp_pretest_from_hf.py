#!/usr/bin/env python3
"""Build a small MBPP pre-experiment dataset with tests for A5.

It uses the local MBPP-style JSON as the task_id anchor, then fills test_list,
test_imports and challenge_test_list from a HuggingFace MBPP dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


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


def normalize_text(value: Any) -> str:
    return str(value or "").replace("\r\n", "\n").strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_file", type=Path, default=Path("sft/data/mbpp_sanitized_test.json"))
    parser.add_argument("--output_file", type=Path, default=Path("tts/data/mbpp_sanitized_pretest_20_with_tests.json"))
    parser.add_argument("--full_output_file", type=Path, default=Path("tts/data/mbpp_sanitized_with_tests.json"))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--dataset_name", default="Muennighoff/mbpp")
    parser.add_argument("--config", default="sanitized")
    parser.add_argument("--split", default="test")
    parser.add_argument("--include_challenge_tests", action="store_true")
    args = parser.parse_args()

    from datasets import load_dataset

    if not args.local_file.exists():
        raise FileNotFoundError(f"Missing local file: {args.local_file}")

    local_rows = json.loads(args.local_file.read_text(encoding="utf-8"))
    print(f"Loaded local rows: {len(local_rows)} from {args.local_file}")

    hf_rows = list(load_dataset(args.dataset_name, args.config, split=args.split))
    print(f"Loaded HF rows: {len(hf_rows)} from {args.dataset_name}/{args.config}/{args.split}")

    by_id: dict[int, dict[str, Any]] = {}
    for row in hf_rows:
        if row.get("task_id") is not None:
            by_id[int(row["task_id"])] = row

    merged = []
    missing = []

    for local in local_rows:
        task_id = int(local["task_id"])
        hf = by_id.get(task_id)
        if hf is None:
            missing.append(task_id)
            continue

        test_imports = listify(hf.get("test_imports"))
        test_list = listify(hf.get("test_list"))
        challenge_test_list = listify(hf.get("challenge_test_list"))

        row = {
            "task_id": task_id,
            "instruction": normalize_text(local.get("instruction") or hf.get("prompt") or hf.get("text")),
            "input": normalize_text(local.get("input")),
            "output": normalize_text(local.get("output") or hf.get("code")),
            "test_imports": test_imports,
            "test_list": test_list,
            "challenge_test_list": challenge_test_list if args.include_challenge_tests else [],
            "source": {
                "local_file": str(args.local_file),
                "hf_dataset": args.dataset_name,
                "hf_config": args.config,
                "hf_split": args.split,
            },
        }
        merged.append(row)

    if missing:
        print(f"Warning: missing task_ids in HF dataset: {missing[:20]} ... total={len(missing)}")

    with_tests = [r for r in merged if r["test_list"]]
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
        first = pretest[0]
        print("First pretest keys:", list(first.keys()))
        print("First task_id:", first["task_id"])
        print("First tests:", first["test_list"])


if __name__ == "__main__":
    main()
