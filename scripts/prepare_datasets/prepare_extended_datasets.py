#!/usr/bin/env python3
"""Prepare the A5 IID/OOD extension datasets into unified JSONL files.

The script intentionally separates dataset preparation from evaluation. Python
code and math rows can be evaluated by the current runner; Java/C++ and
CRUXEval-X rows are prepared for follow-up evaluators.
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from common import write_jsonl  # noqa: E402
from prepare_gsm8k import convert_row as convert_gsm8k_row  # noqa: E402


DATASET_SPECS: dict[str, dict[str, Any]] = {
    "gsm8k": {
        "hf_name": "gsm8k",
        "hf_config": "main",
        "split": "test",
        "output": Path("datasets/processed/gsm8k/gsm8k_test_100.jsonl"),
    },
    "humaneval_plus": {
        "hf_name": "evalplus/humanevalplus",
        "hf_config": None,
        "split": "test",
        "output": Path("datasets/processed/python_code/humaneval_plus_test_100.jsonl"),
    },
    "multipl_e_mbpp_java": {
        "hf_name": "nuprl/MultiPL-E",
        "hf_config": "mbpp-java",
        "split": "test",
        "output": Path("datasets/processed/java_code/multipl_e_mbpp_java_test_100.jsonl"),
    },
    "multipl_e_mbpp_cpp": {
        "hf_name": "nuprl/MultiPL-E",
        "hf_config": "mbpp-cpp",
        "split": "test",
        "output": Path("datasets/processed/cpp_code/multipl_e_mbpp_cpp_test_100.jsonl"),
    },
    "cruxeval_x_python": {
        "hf_name": "xhwl/cruxeval-x",
        "hf_config": None,
        "split": "Python",
        "output": Path("datasets/processed/code_execution/cruxeval_x_python_test_100.jsonl"),
    },
}


ASSERT_RE = re.compile(r"assert\s+candidate\((?P<input>.*?)\)\s*==\s*(?P<output>.*)", re.DOTALL)


def load_hf_dataset(name: str, config: str | None, split: str) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Install `datasets` before preparing extension datasets.") from exc

    if config:
        data = load_dataset(name, config, split=split)
    else:
        data = load_dataset(name, split=split)
    return [dict(row) for row in data]


def sample_rows(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit and limit > 0:
        return rows[:limit]
    return rows


def convert_humaneval_plus(row: dict[str, Any], idx: int, split: str) -> dict[str, Any]:
    task_id = str(row.get("task_id") or f"humaneval_plus_{idx:06d}")
    prompt = str(row.get("prompt") or "").rstrip()
    entry_point = str(row.get("entry_point") or "").strip()
    test_code = str(row.get("test") or "").rstrip()
    if entry_point:
        test_code = f"{test_code}\n\ncheck({entry_point})"
    return {
        "id": task_id,
        "dataset": "humaneval_plus",
        "split": split,
        "task_type": "code_generation",
        "language": "python",
        "prompt": prompt,
        "signature": first_signature_line(prompt),
        "starter_code": prompt,
        "reference_solution": prompt + str(row.get("canonical_solution") or ""),
        "tests": [test_code],
        "entry_point": entry_point,
        "metadata": {"source": "evalplus/humanevalplus"},
    }


def first_signature_line(prompt: str) -> str:
    for line in prompt.splitlines():
        stripped = line.strip()
        if stripped.startswith("def ") and stripped.endswith(":"):
            return stripped
    return ""


def convert_multipl_e(row: dict[str, Any], idx: int, split: str, dataset_name: str, language: str) -> dict[str, Any]:
    sample_id = str(row.get("name") or f"{dataset_name}_{idx:06d}")
    prompt = str(row.get("prompt") or "").rstrip()
    tests = str(row.get("tests") or "").rstrip()
    return {
        "id": sample_id,
        "dataset": dataset_name,
        "split": split,
        "task_type": "code_generation",
        "language": language,
        "prompt": prompt,
        "signature": infer_multipl_e_signature(prompt, language),
        "starter_code": prompt,
        "reference_solution": "",
        "tests": [tests] if tests else [],
        "entry_point": "",
        "metadata": {
            "source": "nuprl/MultiPL-E",
            "original": row.get("original"),
            "stop_tokens": row.get("stop_tokens") or [],
            "prompt_terminology": row.get("prompt_terminology"),
            "evaluator_status": "prepared_only_compile_evaluator_needed",
        },
    }


def infer_multipl_e_signature(prompt: str, language: str) -> str:
    lines = [line.rstrip() for line in prompt.splitlines() if line.strip()]
    if language == "java":
        for line in reversed(lines):
            stripped = line.strip()
            if stripped.endswith("{") and " static " in f" {stripped} ":
                return stripped
    if language == "cpp":
        for line in reversed(lines):
            stripped = line.strip()
            if stripped.endswith("{") and "(" in stripped and ")" in stripped:
                return stripped
    return ""


def convert_cruxeval_x(row: dict[str, Any], idx: int, split: str) -> dict[str, Any]:
    sample_id = str(row.get("id") if row.get("id") is not None else idx)
    code = str(row.get("code") or "").strip()
    output_prompt = str(row.get("output_reasoning") or "").strip()
    answer = extract_cruxeval_output(code)
    question = (
        "Execute the Python function mentally and fill in the missing output marked by ????.\n\n"
        "Code:\n"
        f"```python\n{strip_tests_from_code(code)}\n```\n\n"
        "Query:\n"
        f"```python\n{output_prompt}\n```\n\n"
        "Return only the expression that should replace ????"
    )
    return {
        "id": f"cruxeval_x_python_{sample_id}",
        "dataset": "cruxeval_x",
        "split": split,
        "task_type": "code_execution_reasoning",
        "language": "python",
        "question": question,
        "answer": answer,
        "final_answer": answer,
        "metadata": {
            "source": "xhwl/cruxeval-x",
            "mode": "output_reasoning",
            "input_reasoning": row.get("input_reasoning"),
            "raw_code": code,
            "evaluator_status": "prepared_only_exact_match_runner_needed",
        },
    }


def strip_tests_from_code(code: str) -> str:
    cut = code.find("\ndef check(")
    return code[:cut].strip() if cut >= 0 else code.strip()


def extract_cruxeval_output(code: str) -> str:
    for line in code.splitlines():
        if "assert candidate(" not in line or "==" not in line:
            continue
        m = ASSERT_RE.search(line.strip())
        if not m:
            continue
        output = m.group("output").strip()
        try:
            ast.parse(output, mode="eval")
            return output
        except SyntaxError:
            return output
    return ""


def convert_dataset(name: str, rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    if name == "gsm8k":
        return [convert_gsm8k_row(row, i, split) for i, row in enumerate(rows)]
    if name == "humaneval_plus":
        return [convert_humaneval_plus(row, i, split) for i, row in enumerate(rows)]
    if name == "multipl_e_mbpp_java":
        return [convert_multipl_e(row, i, split, name, "java") for i, row in enumerate(rows)]
    if name == "multipl_e_mbpp_cpp":
        return [convert_multipl_e(row, i, split, name, "cpp") for i, row in enumerate(rows)]
    if name == "cruxeval_x_python":
        return [convert_cruxeval_x(row, i, split) for i, row in enumerate(rows)]
    raise ValueError(f"Unsupported dataset: {name}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--datasets",
        default="gsm8k,humaneval_plus,multipl_e_mbpp_java,multipl_e_mbpp_cpp,cruxeval_x_python",
        help="Comma-separated names from DATASET_SPECS.",
    )
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--output-suffix", default="_100", help="Reserved for future alternate sample naming.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    for name in names:
        if name not in DATASET_SPECS:
            raise SystemExit(f"Unsupported dataset `{name}`. Supported: {', '.join(sorted(DATASET_SPECS))}")
        spec = DATASET_SPECS[name]
        rows = load_hf_dataset(spec["hf_name"], spec["hf_config"], spec["split"])
        sampled = sample_rows(rows, args.limit)
        converted = convert_dataset(name, sampled, spec["split"])
        output = Path(spec["output"])
        n = write_jsonl(output, converted)
        print(f"[prepare_extended] {name}: source={len(rows)} wrote={n} output={output}")


if __name__ == "__main__":
    main()
