#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A5 v5: Fair Signature Alignment + Execution Feedback Self-Repair.

This script is a standalone evaluator/repair pipeline for MBPP-style Python
code generation tasks. It does not modify the existing A5 baseline scripts.

Pipeline
--------
1. Build a prompt with fair signature alignment:
   - infer the public entry function only from visible test_list;
   - do NOT read reference code to build the function signature.
2. Generate initial code with no_think.
3. Execute visible tests.
4. For failed cases, build an execution-feedback repair prompt.
5. Generate repaired code and re-run tests.
6. Select final code by visible-test score by default.
7. Report initial-vs-final metrics.

Example
-------
python tts/evaluate_cot_code_repair.py \
  --input_file tts/data/mbpp_sanitized_pretest_20_hf_aligned.json \
  --model_path Qwen3-0.6b \
  --output_dir tts/outputs/pre_base_cot_mbpp_no_think_v5_repair_debug \
  --limit 20 \
  --batch_size 4 \
  --max_new_tokens 1024 \
  --repair_max_new_tokens 1024 \
  --max_repair_rounds 1
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|\S")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)

COMMON_WRAPPER_CALLS = {
    "set", "list", "tuple", "dict", "sorted", "len", "sum", "min", "max",
    "abs", "all", "any", "str", "int", "float", "bool", "range", "print",
    "round", "enumerate", "zip", "map", "filter", "reversed",
}


# ---------------------------------------------------------------------------
# Basic data utilities
# ---------------------------------------------------------------------------

def normalize_text(value: Any) -> str:
    """Normalize arbitrary input into a stripped text string."""
    return str(value or "").replace("\r\n", "\n").strip()


def listify(value: Any) -> list[str]:
    """Convert scalar/list/numpy-like values into a clean list[str]."""
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list):
        return [str(x) for x in value if str(x).strip()]
    text = str(value).strip()
    return [text] if text else []


def first_text(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    """Return the first non-empty text field from a row."""
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return normalize_text(value)
    return ""


def load_rows(path: Path) -> list[Any]:
    """Load json/jsonl/parquet rows."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if suffix == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if suffix == ".parquet":
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    raise ValueError(f"Unsupported input file type: {path}")


def batch_iter(items: list[Any], batch_size: int) -> Iterable[tuple[int, list[Any]]]:
    """Yield (start_index, batch)."""
    for i in range(0, len(items), batch_size):
        yield i, items[i:i + batch_size]


# ---------------------------------------------------------------------------
# Dataset row parsing
# ---------------------------------------------------------------------------

def row_tests(row: dict[str, Any]) -> list[str]:
    """Return visible tests from one row."""
    tests: list[str] = []
    tests.extend(listify(row.get("test_list")))
    tests.extend(listify(row.get("challenge_test_list")))
    return tests


def row_setup(row: dict[str, Any]) -> str:
    """Return setup/import code for executing tests."""
    imports = "\n".join(listify(row.get("test_imports")))
    setup = normalize_text(row.get("test_setup_code") or row.get("setup_code"))
    return "\n".join(x for x in [imports, setup] if x.strip())


def row_to_reference(row: Any) -> str:
    """Return reference code if present. This is used only for token-F1 logging.

    Important: reference code is NOT used for fair signature alignment.
    """
    if isinstance(row, dict):
        return first_text(row, ("output", "chosen", "answer", "reference", "label", "code"))
    return ""


# ---------------------------------------------------------------------------
# Fair signature alignment from visible tests only
# ---------------------------------------------------------------------------

def extract_test_entry_calls(test: Any) -> list[tuple[str, int]]:
    """Extract non-wrapper function calls from one visible assert/test string.

    Returns
    -------
    list of (function_name, positional_arg_count)

    Example
    -------
    assert set(similar_elements((1, 2), (2, 3))) == set((2,))
    -> [("similar_elements", 2)]
    """
    test_text = str(test or "")
    calls: list[tuple[str, int]] = []

    try:
        tree = ast.parse(test_text)
    except SyntaxError:
        names = re.findall(r"\b([A-Za-z_][A-Za-z_0-9]*)\s*\(", test_text)
        return [(name, 0) for name in names if name not in COMMON_WRAPPER_CALLS]

    class Visitor(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Name):
                name = node.func.id
                if name not in COMMON_WRAPPER_CALLS:
                    calls.append((name, len(node.args)))
            self.generic_visit(node)

    Visitor().visit(tree)
    return calls


def infer_entry_signature_from_tests(row: dict[str, Any]) -> str:
    """Infer public entry signature from visible tests only.

    No reference code or standard answer is used.

    Example
    -------
    assert check(73) == True
    -> def check(arg0):

    assert remove_dirty_chars("abc", "b") == "ac"
    -> def remove_dirty_chars(arg0, arg1):
    """
    tests = row_tests(row)
    if not tests:
        return ""

    call_counts: dict[tuple[str, int], int] = {}
    call_order: list[tuple[str, int]] = []

    for test in tests:
        for call in extract_test_entry_calls(test):
            if call not in call_counts:
                call_order.append(call)
                call_counts[call] = 0
            call_counts[call] += 1

    if not call_order:
        return ""

    # Prefer the visible non-wrapper call that appears most frequently.
    best_name, best_arity = max(
        call_order,
        key=lambda item: (call_counts[item], -call_order.index(item)),
    )

    if best_arity <= 0:
        return f"def {best_name}(*args):"

    args = ", ".join(f"arg{i}" for i in range(best_arity))
    return f"def {best_name}({args}):"


def row_to_task(row: Any) -> str:
    """Build task text with visible tests and fair signature alignment."""
    if isinstance(row, str):
        return normalize_text(row)
    if not isinstance(row, dict):
        return normalize_text(row)

    prompt = first_text(row, ("prompt", "instruction", "question", "task", "text"))
    input_text = first_text(row, ("input", "query"))
    task = f"{prompt}\n\n{input_text}" if prompt and input_text else (prompt or input_text)

    tests = row_tests(row)
    if tests:
        task = f"{task}\n\nYour code should pass these tests:\n" + "\n".join(tests)

    signature = infer_entry_signature_from_tests(row)
    if signature:
        task = (
            f"{task}\n\n"
            "The tests above reveal the required public entry function. "
            "Implement the solution using this exact entry function signature:\n"
            f"```python\n{signature}\n```\n"
            "The parameter names are placeholders inferred from the visible tests. "
            "You may use them directly in your implementation. "
            "The tests will call this exact function name. "
            "If you implement only a helper function or use a different function name, the answer will fail."
        )

    return task


# ---------------------------------------------------------------------------
# Code extraction and execution
# ---------------------------------------------------------------------------

def strip_think_blocks(text: Any) -> str:
    """Remove Qwen-style thinking blocks if they appear."""
    text = str(text or "")
    text = THINK_BLOCK_RE.sub("", text)
    text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE)
    return text.strip()


def extract_final_code(response: Any) -> str:
    """Extract Python code from model response.

    Priority:
    1. Last code block after "Final code"
    2. Last Python code block
    3. Raw cleaned response
    """
    text = strip_think_blocks(response)

    final_pos = text.lower().rfind("final code")
    if final_pos >= 0:
        tail = text[final_pos:]
        blocks = re.findall(r"```(?:python)?\s*(.*?)```", tail, flags=re.DOTALL | re.IGNORECASE)
        if blocks:
            return blocks[-1].strip()

    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()

    return text.strip()


def syntax_ok(code: str) -> bool:
    try:
        ast.parse(code or "")
        return True
    except SyntaxError:
        return False


def classify_stderr(stderr: str) -> str:
    if "SyntaxError" in stderr:
        return "syntax_error"
    if "AssertionError" in stderr:
        return "assertion_error"
    if "NameError" in stderr:
        return "name_error"
    if "TypeError" in stderr:
        return "type_error"
    if "RecursionError" in stderr:
        return "recursion_error"
    if "ZeroDivisionError" in stderr:
        return "zero_division_error"
    if "IndexError" in stderr:
        return "index_error"
    if "KeyError" in stderr:
        return "key_error"
    return "runtime_error"


def run_one_assert(code: str, test: str, setup_code: str = "", timeout: float = 3.0) -> dict[str, Any]:
    """Run one assert in an isolated temporary Python file."""
    program = "\n\n".join(x for x in [setup_code, code, test] if x.strip())

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "candidate_test.py"
        path.write_text(program, encoding="utf-8")

        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")

        try:
            proc = subprocess.run(
                ["python", str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "test": test,
                "passed": False,
                "error_type": "timeout",
                "stdout": exc.stdout or "",
                "stderr": exc.stderr or "TimeoutExpired",
            }

    if proc.returncode == 0:
        return {
            "test": test,
            "passed": True,
            "error_type": None,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }

    stderr = proc.stderr or ""
    return {
        "test": test,
        "passed": False,
        "error_type": classify_stderr(stderr),
        "stdout": proc.stdout,
        "stderr": stderr,
    }


def score_code(code: str, row: dict[str, Any], timeout: float = 3.0) -> dict[str, Any]:
    """Run visible tests and return test score for a candidate code."""
    tests = row_tests(row)
    setup = row_setup(row)
    syn_ok = syntax_ok(code)

    if not tests:
        return {
            "syntax_ok": syn_ok,
            "passed": False,
            "passed_tests": 0,
            "total_tests": 0,
            "test_results": [],
        }

    if not syn_ok:
        return {
            "syntax_ok": False,
            "passed": False,
            "passed_tests": 0,
            "total_tests": len(tests),
            "test_results": [
                {
                    "test": test,
                    "passed": False,
                    "error_type": "syntax_error",
                    "stdout": "",
                    "stderr": "SyntaxError in generated code",
                }
                for test in tests
            ],
        }

    results = [run_one_assert(code, test, setup_code=setup, timeout=timeout) for test in tests]
    passed_tests = sum(1 for r in results if r["passed"])

    return {
        "syntax_ok": True,
        "passed": passed_tests == len(tests),
        "passed_tests": passed_tests,
        "total_tests": len(tests),
        "test_results": results,
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def code_token_f1(pred: str, ref: str) -> float:
    pred_tokens = TOKEN_RE.findall(pred or "")
    ref_tokens = TOKEN_RE.findall(ref or "")

    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counter = Counter(pred_tokens)
    ref_counter = Counter(ref_tokens)
    overlap = sum((pred_counter & ref_counter).values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def aggregate_metrics(cases: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    total = len(cases)
    if total == 0:
        return {}

    syntax_pass = sum(1 for c in cases if c[f"{prefix}_syntax_ok"])
    passed_tasks = sum(1 for c in cases if c[f"{prefix}_passed"])
    total_tests = sum(int(c[f"{prefix}_total_tests"]) for c in cases)
    passed_tests = sum(int(c[f"{prefix}_passed_tests"]) for c in cases)
    token_f1_values = [float(c.get(f"{prefix}_token_f1", 0.0)) for c in cases]

    return {
        f"{prefix}_syntax_pass_rate": syntax_pass / total,
        f"{prefix}_pass_at_1": passed_tasks / total,
        f"{prefix}_avg_test_pass_rate": (passed_tests / total_tests) if total_tests else None,
        f"{prefix}_passed_tasks": passed_tasks,
        f"{prefix}_total_tests": total_tests,
        f"{prefix}_passed_tests": passed_tests,
        f"{prefix}_avg_code_token_f1": sum(token_f1_values) / len(token_f1_values),
    }


def candidate_quality_key(candidate: dict[str, Any]) -> tuple[int, int, int]:
    """Ranking key for best-by-visible-tests selection.

    Higher is better:
    1. passed_tests
    2. syntax_ok
    3. round_id, so later repair wins ties
    """
    return (
        int(candidate["passed_tests"]),
        int(bool(candidate["syntax_ok"])),
        int(candidate.get("round", 0)),
    )


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

def build_initial_messages(task: str) -> list[dict[str, str]]:
    system_prompt = """You are a Python programming assistant. Solve the task carefully and answer in exactly this structure.

Important:
- /no_think
- Do not output <think> blocks.
- Keep the reasoning brief.
- The final answer must contain a complete executable Python code block under Final code.
- Only implement the required function or class.
- Do not include example usage.
- Do not include print statements unless the task explicitly asks for printing.
- Do not include tests, assertions, demo code, or `if __name__ == "__main__"` blocks.
- Do not write anything after the Final code block.

Reasoning:
- Briefly explain the idea.

Key steps:
1. List the implementation steps.

Final code:
```python
# complete executable Python code here
```

Only the code inside Final code will be evaluated."""
    user_prompt = (
        f"{task}\n\n"
        "/no_think\n"
        "Continue with Reasoning, Key steps, and Final code. "
        "Put the complete executable solution in one Python code block under Final code. "
        "Only implement the required function or class. "
        "Do not include example usage, print statements, tests, assertions, demo code, or main blocks. "
        "Do not output <think> blocks. "
        "Do not write anything after the Final code block."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def summarize_failed_tests(test_results: list[dict[str, Any]], max_items: int = 5) -> str:
    parts: list[str] = []

    for result in test_results:
        if result.get("passed"):
            continue

        stderr = result.get("stderr") or ""
        stderr_tail = stderr.splitlines()[-1] if stderr.splitlines() else stderr

        parts.append(
            "Failed test:\n"
            f"{result.get('test')}\n"
            f"Error type: {result.get('error_type')}\n"
            f"Error message: {stderr_tail}"
        )

        if len(parts) >= max_items:
            break

    return "\n\n".join(parts) if parts else "No detailed failure message is available."


def summarize_passed_tests(test_results: list[dict[str, Any]], max_items: int = 3) -> str:
    passed = [r.get("test", "") for r in test_results if r.get("passed")]
    if not passed:
        return "No visible tests passed."
    return "\n".join(passed[:max_items])


def build_repair_messages(task: str, current_code: str, test_results: list[dict[str, Any]]) -> list[dict[str, str]]:
    system_prompt = """You are a Python code repair assistant.

Important:
- /no_think
- Do not output <think> blocks.
- Repair the code according to the task and execution feedback.
- Keep the required public entry function name and arity unchanged.
- Preserve behavior that already passed visible tests.
- Do not include tests, assertions, example usage, print statements, or main blocks.
- Output only one complete Python code block under Final code.
"""
    failed_feedback = summarize_failed_tests(test_results)
    passed_feedback = summarize_passed_tests(test_results)

    user_prompt = f"""Original task and visible tests:
{task}

Current generated code:
```python
{current_code}
```

Passed visible tests, which should remain passed:
{passed_feedback}

Failed visible tests and execution feedback:
{failed_feedback}

Please repair the code so that it passes all visible tests.

Constraints:
- Keep the exact required public entry function from the task.
- You may add helper functions if needed.
- Do not include tests, assertions, example usage, print statements, or main blocks.
- Return the full repaired code.

Final code:
```python
# repaired complete executable Python code here
```"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


# ---------------------------------------------------------------------------
# Model loading and generation
# ---------------------------------------------------------------------------

def format_chat(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Format chat messages, disabling Qwen thinking if supported."""
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    # Fallback for non-chat tokenizers.
    return "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in messages) + "\n\nASSISTANT:\n"


def load_model_and_tokenizer(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def generate_texts(
    model: Any,
    tokenizer: Any,
    messages_batch: list[list[dict[str, str]]],
    max_new_tokens: int,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> list[str]:
    import torch

    prompts = [format_chat(tokenizer, messages) for messages in messages_batch]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True)

    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": do_sample,
    }
    if do_sample:
        gen_kwargs.update({"temperature": temperature, "top_p": top_p})

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    prompt_len = inputs["input_ids"].shape[1]
    decoded: list[str] = []
    for output_ids in outputs:
        new_tokens = output_ids[prompt_len:]
        decoded.append(tokenizer.decode(new_tokens, skip_special_tokens=True))

    return decoded


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def make_initial_case(
    idx: int,
    row: dict[str, Any],
    task: str,
    reference: str,
    response: str,
    timeout: float,
) -> dict[str, Any]:
    clean_response = strip_think_blocks(response)
    code = extract_final_code(clean_response)
    score = score_code(code, row, timeout=timeout)

    return {
        "index": idx,
        "task_id": row.get("task_id"),
        "task": task,
        "reference_code": reference,
        "initial_response": response,
        "initial_clean_response": clean_response,
        "initial_code": code,
        "initial_syntax_ok": score["syntax_ok"],
        "initial_passed": score["passed"],
        "initial_passed_tests": score["passed_tests"],
        "initial_total_tests": score["total_tests"],
        "initial_test_results": score["test_results"],
        "initial_token_f1": code_token_f1(code, reference),
        "repair_rounds": [],
    }


def add_repair_round(
    case: dict[str, Any],
    round_id: int,
    response: str,
    row: dict[str, Any],
    timeout: float,
) -> None:
    clean_response = strip_think_blocks(response)
    code = extract_final_code(clean_response)
    score = score_code(code, row, timeout=timeout)

    case["repair_rounds"].append(
        {
            "round": round_id,
            "repair_response": response,
            "repair_clean_response": clean_response,
            "repaired_code": code,
            "syntax_ok": score["syntax_ok"],
            "passed": score["passed"],
            "passed_tests": score["passed_tests"],
            "total_tests": score["total_tests"],
            "test_results": score["test_results"],
            "token_f1": code_token_f1(code, case["reference_code"]),
        }
    )


def choose_final_candidate(case: dict[str, Any], keep_best: bool = True) -> dict[str, Any]:
    """Choose final candidate from initial and repair rounds."""
    initial_candidate = {
        "round": 0,
        "code": case["initial_code"],
        "syntax_ok": case["initial_syntax_ok"],
        "passed": case["initial_passed"],
        "passed_tests": case["initial_passed_tests"],
        "total_tests": case["initial_total_tests"],
        "test_results": case["initial_test_results"],
        "token_f1": case["initial_token_f1"],
    }

    repair_candidates = [
        {
            "round": r["round"],
            "code": r["repaired_code"],
            "syntax_ok": r["syntax_ok"],
            "passed": r["passed"],
            "passed_tests": r["passed_tests"],
            "total_tests": r["total_tests"],
            "test_results": r["test_results"],
            "token_f1": r["token_f1"],
        }
        for r in case["repair_rounds"]
    ]

    candidates = [initial_candidate] + repair_candidates

    if not repair_candidates:
        return initial_candidate

    if keep_best:
        return max(candidates, key=candidate_quality_key)

    return repair_candidates[-1]


def finalize_case(case: dict[str, Any], keep_best: bool = True) -> None:
    final = choose_final_candidate(case, keep_best=keep_best)

    case["final_selected_round"] = final["round"]
    case["final_code"] = final["code"]
    case["final_syntax_ok"] = final["syntax_ok"]
    case["final_passed"] = final["passed"]
    case["final_passed_tests"] = final["passed_tests"]
    case["final_total_tests"] = final["total_tests"]
    case["final_test_results"] = final["test_results"]
    case["final_token_f1"] = final["token_f1"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=Path, required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)

    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--repair_max_new_tokens", type=int, default=1024)
    parser.add_argument("--max_repair_rounds", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=3.0)

    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)

    parser.add_argument(
        "--repair_only_partial",
        action="store_true",
        help="Only repair failed cases with at least one passed test.",
    )
    parser.add_argument(
        "--no_keep_best",
        action="store_true",
        help="Use the last repaired code as final code instead of selecting best by visible tests.",
    )

    args = parser.parse_args()

    rows_raw = load_rows(args.input_file)
    if args.limit and args.limit > 0:
        rows_raw = rows_raw[: args.limit]

    rows: list[dict[str, Any]] = []
    for row in rows_raw:
        if not isinstance(row, dict):
            raise ValueError("This repair evaluator expects dict rows with test_list.")
        rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    tasks = [row_to_task(row) for row in rows]
    references = [row_to_reference(row) for row in rows]

    model, tokenizer = load_model_and_tokenizer(args.model_path)

    # ------------------------------------------------------------------
    # Initial generation
    # ------------------------------------------------------------------
    initial_responses: list[str] = []

    for start, task_batch in batch_iter(tasks, args.batch_size):
        messages_batch = [build_initial_messages(task) for task in task_batch]
        outputs = generate_texts(
            model=model,
            tokenizer=tokenizer,
            messages_batch=messages_batch,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.do_sample,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        initial_responses.extend(outputs)
        print(f"initial generated {min(start + len(task_batch), len(tasks))}/{len(tasks)}", flush=True)

    cases = [
        make_initial_case(
            idx=idx,
            row=row,
            task=task,
            reference=reference,
            response=response,
            timeout=args.timeout,
        )
        for idx, (row, task, reference, response)
        in enumerate(zip(rows, tasks, references, initial_responses))
    ]

    # ------------------------------------------------------------------
    # Repair loop
    # ------------------------------------------------------------------
    for round_id in range(1, args.max_repair_rounds + 1):
        failed_indices: list[int] = []

        for idx, case in enumerate(cases):
            if case["initial_passed"]:
                continue

            if case["repair_rounds"] and case["repair_rounds"][-1]["passed"]:
                continue

            current_passed_tests = (
                case["repair_rounds"][-1]["passed_tests"]
                if case["repair_rounds"]
                else case["initial_passed_tests"]
            )
            current_total_tests = (
                case["repair_rounds"][-1]["total_tests"]
                if case["repair_rounds"]
                else case["initial_total_tests"]
            )

            if args.repair_only_partial and current_passed_tests == 0:
                continue

            if current_total_tests == 0:
                continue

            failed_indices.append(idx)

        if not failed_indices:
            print(f"repair round {round_id}: no failed cases to repair", flush=True)
            break

        print(f"repair round {round_id}: failed cases = {len(failed_indices)}", flush=True)

        for pos, idx in enumerate(failed_indices, start=1):
            case = cases[idx]

            if case["repair_rounds"]:
                current_code = case["repair_rounds"][-1]["repaired_code"]
                current_results = case["repair_rounds"][-1]["test_results"]
                before_passed = case["repair_rounds"][-1]["passed_tests"]
                before_total = case["repair_rounds"][-1]["total_tests"]
            else:
                current_code = case["initial_code"]
                current_results = case["initial_test_results"]
                before_passed = case["initial_passed_tests"]
                before_total = case["initial_total_tests"]

            messages = build_repair_messages(case["task"], current_code, current_results)
            repair_response = generate_texts(
                model=model,
                tokenizer=tokenizer,
                messages_batch=[messages],
                max_new_tokens=args.repair_max_new_tokens,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
            )[0]

            add_repair_round(
                case=case,
                round_id=round_id,
                response=repair_response,
                row=rows[idx],
                timeout=args.timeout,
            )

            after = case["repair_rounds"][-1]
            print(
                f"repair {pos}/{len(failed_indices)} case={idx} "
                f"{before_passed}/{before_total} -> "
                f"{after['passed_tests']}/{after['total_tests']}",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Final selection and metrics
    # ------------------------------------------------------------------
    keep_best = not args.no_keep_best
    for case in cases:
        finalize_case(case, keep_best=keep_best)

    initial_metrics = aggregate_metrics(cases, "initial")
    final_metrics = aggregate_metrics(cases, "final")

    initially_failed = [c for c in cases if not c["initial_passed"]]
    repaired_attempted = [c for c in cases if c["repair_rounds"]]
    repaired_success = [c for c in initially_failed if c["final_passed"]]
    improved = [c for c in cases if c["final_passed_tests"] > c["initial_passed_tests"]]
    worsened = [c for c in cases if c["final_passed_tests"] < c["initial_passed_tests"]]
    regressions = [c for c in cases if c["initial_passed"] and not c["final_passed"]]

    metrics = {
        "model_path": args.model_path,
        "input_file": str(args.input_file),
        "total": len(cases),
        "max_repair_rounds": args.max_repair_rounds,
        "selection_policy": "best_by_visible_tests" if keep_best else "last_repair",
        "repair_only_partial": args.repair_only_partial,

        **initial_metrics,
        **final_metrics,

        "repair_attempted_tasks": len(repaired_attempted),
        "initially_failed_tasks": len(initially_failed),
        "repair_success_tasks": len(repaired_success),
        "repair_success_rate": (
            len(repaired_success) / len(initially_failed)
            if initially_failed else None
        ),
        "improved_tasks": len(improved),
        "worsened_tasks": len(worsened),
        "regression_count": len(regressions),

        "delta_pass_at_1": final_metrics["final_pass_at_1"] - initial_metrics["initial_pass_at_1"],
        "delta_avg_test_pass_rate": (
            final_metrics["final_avg_test_pass_rate"] - initial_metrics["initial_avg_test_pass_rate"]
            if (
                final_metrics["final_avg_test_pass_rate"] is not None
                and initial_metrics["initial_avg_test_pass_rate"] is not None
            )
            else None
        ),
        "delta_passed_tests": final_metrics["final_passed_tests"] - initial_metrics["initial_passed_tests"],
    }

    metrics_path = args.output_dir / "repair_metrics.json"
    cases_path = args.output_dir / "repair_cases.jsonl"

    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with cases_path.open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Wrote metrics to {metrics_path}")
    print(f"Wrote cases to {cases_path}")


if __name__ == "__main__":
    main()
