#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A5 Advanced Test-Time Reasoning Engine for MBPP-style code generation.

This script is designed for the A5 "reasoning enhancement" module. It provides a
single runnable implementation that covers the current pre-experiment baseline
and several advanced test-time strategies:

1. Fair Signature Alignment
   - infer the required public entry function from visible test_list only;
   - do not use reference code to construct function signatures.

2. Multi-Candidate Generation / Best-of-N
   - generate N candidate programs with diversified prompts;
   - execute visible tests;
   - select the best candidate by test pass count.

3. Reflexion-style Execution Feedback Repair
   - execute tests on the selected candidate;
   - collect failed asserts, error types, and actual-vs-expected feedback when possible;
   - ask the model to repair the code;
   - keep the best candidate by visible-test score.

4. Test-Time Scaling Comparison
   - run several strategies in one invocation;
   - report performance, generation calls, token count, and wall-clock time.

Recommended quick pre-experiment:

python a5_module/src/engines/a5_advanced_reasoning.py \
  --input_file test/sanitized/test-00000-of-00001.parquet \
  --model_path Qwen3-0.6b \
  --output_dir a5_module/results/a5_advanced_pretest20 \
  --limit 20 \
  --strategies single,bon,repair,bon_repair \
  --num_candidates 3 \
  --max_repair_rounds 1 \
  --batch_size 4 \
  --max_new_tokens 1024 \
  --repair_max_new_tokens 1024

中文说明：
- 本文件是 A5 进阶 baseline 的统一 runner，覆盖 single、Best-of-N、
  self-consistency、repair、bon_repair 等方法。
- 它的目的不是实现最终 STAR-CG，而是提供可比较的 test-time scaling 基线：
  同一模型、同一数据、同一执行评分器下，比较候选数、修复轮数、token 成本和收益。
- 后续 STAR-CG 的很多组件都继承自这里：fair signature alignment、
  visible-test execution、actual/expected diagnosis、candidate selector。
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is optional
    tqdm = None


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+|\S")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)

COMMON_WRAPPER_CALLS = {
    "set", "list", "tuple", "dict", "sorted", "len", "sum", "min", "max",
    "abs", "all", "any", "str", "int", "float", "bool", "range", "print",
    "round", "enumerate", "zip", "map", "filter", "reversed",
}


# ---------------------------------------------------------------------------
# Basic utilities
# ---------------------------------------------------------------------------

def progress_iter(iterable: Iterable[Any], *, total: int | None = None, desc: str = "", unit: str = "it"):
    if tqdm is None:
        return iterable
    return tqdm(iterable, total=total, desc=desc, unit=unit, dynamic_ncols=True)


def batch_count(total_items: int, batch_size: int) -> int:
    return (total_items + batch_size - 1) // batch_size if batch_size > 0 else total_items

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
    text = str(value).strip()
    return [text] if text else []


def first_text(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return normalize_text(value)
    return ""


def load_rows(path: Path) -> list[Any]:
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
    for i in range(0, len(items), batch_size):
        yield i, items[i:i + batch_size]


def strip_think_blocks(text: Any) -> str:
    text = str(text or "")
    text = THINK_BLOCK_RE.sub("", text)
    text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE)
    return text.strip()


# ---------------------------------------------------------------------------
# Row parsing and fair signature alignment
# ---------------------------------------------------------------------------

def row_tests(row: dict[str, Any]) -> list[str]:
    tests: list[str] = []
    tests.extend(listify(row.get("test_list")))
    tests.extend(listify(row.get("challenge_test_list")))
    return tests


def row_setup(row: dict[str, Any]) -> str:
    imports = "\n".join(listify(row.get("test_imports")))
    setup = normalize_text(row.get("test_setup_code") or row.get("setup_code"))
    return "\n".join(x for x in [imports, setup] if x.strip())


def row_reference(row: dict[str, Any]) -> str:
    """Return reference code if present. Used only for analysis metrics.

    Important: reference code is NOT used for fair signature alignment.
    """
    return first_text(row, ("output", "chosen", "answer", "reference", "label", "code"))


def extract_test_entry_calls(test: Any) -> list[tuple[str, int]]:
    """Extract visible non-wrapper function calls from one assert/test string.

    Example:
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
    """Infer public entry function signature from visible tests only."""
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

    best_name, best_arity = max(
        call_order,
        key=lambda item: (call_counts[item], -call_order.index(item)),
    )

    if best_arity <= 0:
        return f"def {best_name}(*args):"

    args = ", ".join(f"arg{i}" for i in range(best_arity))
    return f"def {best_name}({args}):"


def build_task(row: dict[str, Any], include_tests: bool = True, include_signature: bool = True) -> str:
    prompt = first_text(row, ("prompt", "instruction", "question", "task", "text"))
    input_text = first_text(row, ("input", "query"))
    task = f"{prompt}\n\n{input_text}" if prompt and input_text else (prompt or input_text)

    tests = row_tests(row)
    if include_tests and tests:
        task = f"{task}\n\nYour code should pass these tests:\n" + "\n".join(tests)

    if include_signature:
        signature = normalize_text(row.get("entry_signature") or row.get("signature")) or infer_entry_signature_from_tests(row)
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

def extract_final_code(response: Any) -> str:
    """Extract candidate Python code from model response."""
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


def run_python_program(program: str, timeout: float) -> subprocess.CompletedProcess[str] | dict[str, str]:
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "candidate_test.py"
        path.write_text(program, encoding="utf-8")
        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")

        try:
            return subprocess.run(
                ["python", str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "timeout": "1",
                "stdout": exc.stdout or "",
                "stderr": exc.stderr or "TimeoutExpired",
            }


def run_one_assert(code: str, test: str, setup_code: str = "", timeout: float = 3.0) -> dict[str, Any]:
    program = "\n\n".join(x for x in [setup_code, code, test] if x.strip())
    proc = run_python_program(program, timeout=timeout)

    if isinstance(proc, dict):
        return {
            "test": test,
            "passed": False,
            "error_type": "timeout",
            "stdout": proc.get("stdout", ""),
            "stderr": proc.get("stderr", "TimeoutExpired"),
            "diagnosis": None,
        }

    if proc.returncode == 0:
        return {
            "test": test,
            "passed": True,
            "error_type": None,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "diagnosis": None,
        }

    stderr = proc.stderr or ""
    return {
        "test": test,
        "passed": False,
        "error_type": classify_stderr(stderr),
        "stdout": proc.stdout,
        "stderr": stderr,
        "diagnosis": None,
    }


def expression_source(expr: ast.AST) -> str:
    try:
        return ast.unparse(expr)
    except Exception:
        return ""


def diagnose_assert_actual_expected(
    code: str,
    test: str,
    setup_code: str = "",
    timeout: float = 3.0,
) -> dict[str, Any] | None:
    """For simple assert comparisons, compute actual/expected values.

    Example:
        assert check(73) == True
    returns:
        left_expr=check(73), left_value=False, right_expr=True, right_value=True
    """
    try:
        module = ast.parse(test)
    except SyntaxError:
        return None

    if not module.body or not isinstance(module.body[0], ast.Assert):
        return None

    assert_node = module.body[0]
    condition = assert_node.test

    if not isinstance(condition, ast.Compare) or len(condition.ops) != 1 or len(condition.comparators) != 1:
        return None

    left_expr = expression_source(condition.left)
    right_expr = expression_source(condition.comparators[0])
    op_name = type(condition.ops[0]).__name__

    if not left_expr or not right_expr:
        return None

    diag_code = f"""
import json
try:
    _left_value = eval({left_expr!r})
    _right_value = eval({right_expr!r})
    print(json.dumps({{
        "left_expr": {left_expr!r},
        "left_value": repr(_left_value),
        "right_expr": {right_expr!r},
        "right_value": repr(_right_value),
        "op": {op_name!r}
    }}, ensure_ascii=False))
except Exception as _e:
    print(json.dumps({{
        "left_expr": {left_expr!r},
        "right_expr": {right_expr!r},
        "op": {op_name!r},
        "diagnosis_error": repr(_e)
    }}, ensure_ascii=False))
"""
    program = "\n\n".join(x for x in [setup_code, code, diag_code] if x.strip())
    proc = run_python_program(program, timeout=timeout)

    if isinstance(proc, dict):
        return None
    if proc.returncode != 0:
        return None

    try:
        return json.loads((proc.stdout or "").strip().splitlines()[-1])
    except Exception:
        return None


def score_code(code: str, row: dict[str, Any], timeout: float = 3.0, diagnose: bool = True) -> dict[str, Any]:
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
                    "diagnosis": None,
                }
                for test in tests
            ],
        }

    results = [run_one_assert(code, test, setup_code=setup, timeout=timeout) for test in tests]

    if diagnose:
        for result in results:
            if result.get("passed"):
                continue
            if result.get("error_type") == "assertion_error":
                result["diagnosis"] = diagnose_assert_actual_expected(
                    code=code,
                    test=result["test"],
                    setup_code=setup,
                    timeout=timeout,
                )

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


def candidate_quality_key(candidate: dict[str, Any]) -> tuple[int, int, int, int]:
    """Higher is better."""
    return (
        int(candidate.get("passed_tests", 0)),
        int(bool(candidate.get("syntax_ok", False))),
        int(candidate.get("candidate_rank_bonus", 0)),
        -int(candidate.get("code_len", 0)),
    )


def aggregate_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(cases)
    if total == 0:
        return {}

    syntax_pass = sum(1 for c in cases if c["final_syntax_ok"])
    passed_tasks = sum(1 for c in cases if c["final_passed"])
    total_tests = sum(int(c["final_total_tests"]) for c in cases)
    passed_tests = sum(int(c["final_passed_tests"]) for c in cases)
    avg_token_f1 = sum(float(c.get("final_token_f1", 0.0)) for c in cases) / total

    return {
        "syntax_pass_rate": syntax_pass / total,
        "pass_at_1": passed_tasks / total,
        "avg_test_pass_rate": (passed_tests / total_tests) if total_tests else None,
        "passed_tasks": passed_tasks,
        "total_tests": total_tests,
        "passed_tests": passed_tests,
        "avg_code_token_f1": avg_token_f1,
    }


def compare_initial_final(cases: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(cases)
    initial_passed_tasks = sum(1 for c in cases if c["initial_passed"])
    final_passed_tasks = sum(1 for c in cases if c["final_passed"])
    initial_tests = sum(c["initial_total_tests"] for c in cases)
    initial_passed_tests = sum(c["initial_passed_tests"] for c in cases)
    final_tests = sum(c["final_total_tests"] for c in cases)
    final_passed_tests = sum(c["final_passed_tests"] for c in cases)

    initially_failed = [c for c in cases if not c["initial_passed"]]
    repaired_attempted = [c for c in cases if c.get("repair_rounds")]
    repaired_success = [c for c in initially_failed if c["final_passed"]]
    improved = [c for c in cases if c["final_passed_tests"] > c["initial_passed_tests"]]
    worsened = [c for c in cases if c["final_passed_tests"] < c["initial_passed_tests"]]
    regressions = [c for c in cases if c["initial_passed"] and not c["final_passed"]]

    return {
        "initial_pass_at_1": initial_passed_tasks / total if total else None,
        "initial_avg_test_pass_rate": (initial_passed_tests / initial_tests) if initial_tests else None,
        "initial_passed_tasks": initial_passed_tasks,
        "initial_total_tests": initial_tests,
        "initial_passed_tests": initial_passed_tests,
        "final_pass_at_1": final_passed_tasks / total if total else None,
        "final_avg_test_pass_rate": (final_passed_tests / final_tests) if final_tests else None,
        "final_passed_tasks": final_passed_tasks,
        "final_total_tests": final_tests,
        "final_passed_tests": final_passed_tests,
        "repair_attempted_tasks": len(repaired_attempted),
        "initially_failed_tasks": len(initially_failed),
        "repair_success_tasks": len(repaired_success),
        "repair_success_rate": len(repaired_success) / len(initially_failed) if initially_failed else None,
        "improved_tasks": len(improved),
        "worsened_tasks": len(worsened),
        "regression_count": len(regressions),
        "delta_pass_at_1": (final_passed_tasks - initial_passed_tasks) / total if total else None,
        "delta_avg_test_pass_rate": (
            (final_passed_tests / final_tests) - (initial_passed_tests / initial_tests)
            if final_tests and initial_tests else None
        ),
        "delta_passed_tests": final_passed_tests - initial_passed_tests,
    }


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------
# 这里是进阶 baseline 的 prompt 层：
# - initial prompt 支持 candidate style，用于 Best-of-N / self-consistency；
# - repair prompt 对应 Reflexion，把执行反馈回填给模型；
# - 所有 prompt 都要求 /no_think 和 Final code，降低模型输出格式噪声。
# 整体可拆为三类信息：task 描述“要解决什么”，candidate style 控制“从什么角度生成”，
# execution feedback 描述“上一版代码哪里失败”。三者分离后，不同 TTS 方法可以共享同一任务
# 和评测协议，只改变候选数量、生成策略或是否进入 repair，便于公平比较效果与成本。

CANDIDATE_STYLES = [
    "Use the simplest correct implementation. Pay attention to exact function behavior.",
    "Focus on edge cases and input/output types before writing code.",
    "Derive the algorithm carefully from the visible tests and task statement.",
    "Prefer clear Python built-ins and concise logic when possible.",
    "Use a robust implementation that generalizes beyond the given tests.",
]


def build_initial_messages(task: str, candidate_id: int = 0, total_candidates: int = 1) -> list[dict[str, str]]:
    """构造 initial generation prompt。

    system prompt 固定输出协议、代码边界和禁止项；user prompt 承载任务文本，
    并在 total_candidates > 1 时给不同候选注入轻微不同的 style。
    这样 Best-of-N / self-consistency 获得可比较但不完全重复的候选，
    同时各候选仍使用相同函数接口、可见测试和代码提取规则。
    """
    style = CANDIDATE_STYLES[candidate_id % len(CANDIDATE_STYLES)]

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

    diversify = ""
    if total_candidates > 1:
        diversify = (
            f"\nCandidate style {candidate_id + 1}/{total_candidates}: {style}\n"
            "Try to produce a solution that is independently reasoned, not a copy of other candidates.\n"
        )

    user_prompt = (
        f"{task}\n"
        f"{diversify}\n"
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
    """压缩 failed tests，用于 repair prompt。

    这里会尽量包含 error type 和 actual-vs-expected 诊断，
    对应 Reflexion 中“把环境反馈转成语言反馈”的步骤。
    """
    parts: list[str] = []

    for result in test_results:
        if result.get("passed"):
            continue

        stderr = result.get("stderr") or ""
        stderr_tail = stderr.splitlines()[-1] if stderr.splitlines() else stderr
        diagnosis = result.get("diagnosis")

        block = [
            "Failed test:",
            str(result.get("test")),
            f"Error type: {result.get('error_type')}",
            f"Error message: {stderr_tail}",
        ]

        if diagnosis:
            block.extend(
                [
                    "Actual-vs-expected diagnosis:",
                    f"  left expression: {diagnosis.get('left_expr')}",
                    f"  left value: {diagnosis.get('left_value')}",
                    f"  right expression: {diagnosis.get('right_expr')}",
                    f"  right value: {diagnosis.get('right_value')}",
                    f"  comparison operator: {diagnosis.get('op')}",
                ]
            )

        parts.append("\n".join(block))

        if len(parts) >= max_items:
            break

    return "\n\n".join(parts) if parts else "No detailed failure message is available."


def summarize_passed_tests(test_results: list[dict[str, Any]], max_items: int = 3) -> str:
    passed = [str(r.get("test", "")) for r in test_results if r.get("passed")]
    if not passed:
        return "No visible tests passed."
    return "\n".join(passed[:max_items])


def build_repair_messages(task: str, current_code: str, test_results: list[dict[str, Any]]) -> list[dict[str, str]]:
    """构造 Reflexion-style repair prompt。

    repair 方法只修当前最佳候选，不重新生成整个候选池；
    因此成本低于 BoN+Repair，但也更依赖当前代码已经接近正确。
    prompt 不读取 reference code，只注入当前代码及可见测试的结构化执行反馈：
    passed_feedback 用于约束不能回归的行为，failed_feedback 提供 error type、
    stderr 尾部和 actual-vs-expected，帮助模型把失败定位到具体逻辑。
    """
    system_prompt = """You are a Python code repair assistant.

Important:
- /no_think
- Do not output <think> blocks.
- The previous code failed at least one visible test, so do not copy it unchanged.
- Repair the code according to the task and execution feedback.
- If actual-vs-expected values are shown, use them to locate the wrong logic.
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

The current code failed. You must modify the implementation logic if the failed tests indicate an incorrect result.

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

@dataclass
class GenerationResult:
    text: str
    new_tokens: int


def format_chat(tokenizer: Any, messages: list[dict[str, str]]) -> str:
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


def generate_batch(
    model: Any,
    tokenizer: Any,
    messages_batch: list[list[dict[str, str]]],
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
) -> list[GenerationResult]:
    import torch

    prompts = [format_chat(tokenizer, messages) for messages in messages_batch]
    # HumanEval+ 等数据可能把完整测试程序放入 visible tests，单条文本可达数万字符。
    # 执行评测仍使用完整测试；这里只限制送入模型的上下文，避免注意力显存按序列长度失控。
    # 可在 runtime.env 中用 A5_MAX_INPUT_TOKENS 调高，设为 0 则关闭保护。
    max_input_tokens = int(os.environ.get("A5_MAX_INPUT_TOKENS", "4096"))
    tokenizer_kwargs: dict[str, Any] = {"return_tensors": "pt", "padding": True}
    if max_input_tokens > 0:
        tokenizer_kwargs.update({"truncation": True, "max_length": max_input_tokens})
    inputs = tokenizer(prompts, **tokenizer_kwargs)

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
    results: list[GenerationResult] = []

    for output_ids in outputs:
        new_token_ids = output_ids[prompt_len:]
        text = tokenizer.decode(new_token_ids, skip_special_tokens=True)
        results.append(GenerationResult(text=text, new_tokens=len(new_token_ids)))

    return results


# ---------------------------------------------------------------------------
# Candidate generation, scoring, repair
# ---------------------------------------------------------------------------
# 候选层是本文件和 STAR-CG 共享的核心思想：
# 所有候选都必须通过本地 visible tests 执行评分，而不是依赖模型自评。

def make_candidate(
    *,
    row: dict[str, Any],
    task: str,
    reference: str,
    response: str,
    candidate_id: int,
    candidate_type: str,
    round_id: int,
    new_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    """从一次模型输出构造 candidate，并立即执行 visible tests 评分。"""
    clean_response = strip_think_blocks(response)
    code = extract_final_code(clean_response)
    score = score_code(code, row, timeout=timeout, diagnose=True)

    return {
        "candidate_id": candidate_id,
        "candidate_type": candidate_type,
        "round": round_id,
        "response": response,
        "clean_response": clean_response,
        "code": code,
        "syntax_ok": score["syntax_ok"],
        "passed": score["passed"],
        "passed_tests": score["passed_tests"],
        "total_tests": score["total_tests"],
        "test_results": score["test_results"],
        "token_f1": code_token_f1(code, reference),
        "new_tokens": new_tokens,
        "code_len": len(code),
        "candidate_rank_bonus": 1 if candidate_type == "repair" else 0,
    }


def select_best_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """选择当前分数最高的候选。

    baseline selector 主要看 passed_tests / syntax / rank bonus；
    v2 的 robust selector 是在这个思想上继续细化风险控制。
    """
    if not candidates:
        raise ValueError("No candidates to select from.")
    return max(candidates, key=candidate_quality_key)


def candidate_behavior_signature(candidate: dict[str, Any]) -> tuple[Any, ...]:
    """Represent observable behavior without comparing raw source text.

    Two independently sampled programs are considered consistent when they
    exhibit the same pass/fail pattern on the visible tests. Error classes are
    retained for failed tests so that unrelated failures do not form a false
    majority merely because both candidates failed.
    """
    results = candidate.get("test_results") or []
    if not results:
        return ("no_tests", bool(candidate.get("syntax_ok")))
    return tuple(
        (bool(result.get("passed")), "" if result.get("passed") else str(result.get("error_type") or "unknown"))
        for result in results
    )


def select_self_consistent_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the strongest candidate from the majority behavior group."""
    if not candidates:
        raise ValueError("No candidates to select from.")
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for candidate in candidates:
        groups.setdefault(candidate_behavior_signature(candidate), []).append(candidate)
    winning_group = max(
        groups.values(),
        key=lambda group: (len(group), max(candidate_quality_key(candidate) for candidate in group)),
    )
    return max(winning_group, key=candidate_quality_key)


def set_initial_selection(case: dict[str, Any], best: dict[str, Any]) -> None:
    case["initial_selected_candidate_id"] = best["candidate_id"]
    case["initial_code"] = best["code"]
    case["initial_syntax_ok"] = best["syntax_ok"]
    case["initial_passed"] = best["passed"]
    case["initial_passed_tests"] = best["passed_tests"]
    case["initial_total_tests"] = best["total_tests"]
    case["initial_test_results"] = best["test_results"]
    case["initial_token_f1"] = best["token_f1"]


def run_generation_stage(
    *,
    rows: list[dict[str, Any]],
    tasks: list[str],
    references: list[str],
    model: Any,
    tokenizer: Any,
    num_candidates: int,
    batch_size: int,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    timeout: float,
) -> list[dict[str, Any]]:
    """Generate and score initial candidates for all rows."""
    request_items: list[tuple[int, int, list[dict[str, str]]]] = []

    for row_idx, task in enumerate(tasks):
        for cand_idx in range(num_candidates):
            messages = build_initial_messages(task, candidate_id=cand_idx, total_candidates=num_candidates)
            request_items.append((row_idx, cand_idx, messages))

    responses: list[tuple[int, int, GenerationResult]] = []

    for start, batch in progress_iter(
        batch_iter(request_items, batch_size),
        total=batch_count(len(request_items), batch_size),
        desc="initial generation",
        unit="batch",
    ):
        messages_batch = [item[2] for item in batch]
        results = generate_batch(
            model=model,
            tokenizer=tokenizer,
            messages_batch=messages_batch,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
        )
        for item, result in zip(batch, results):
            responses.append((item[0], item[1], result))
        print(f"initial generated {min(start + len(batch), len(request_items))}/{len(request_items)}", flush=True)

    cases: list[dict[str, Any]] = [
        {
            "index": idx,
            "task_id": row.get("task_id"),
            "task": tasks[idx],
            "reference_code": references[idx],
            "candidates": [],
            "repair_rounds": [],
        }
        for idx, row in enumerate(rows)
    ]

    for row_idx, cand_idx, result in progress_iter(
        responses,
        total=len(responses),
        desc="score initial candidates",
        unit="candidate",
    ):
        candidate = make_candidate(
            row=rows[row_idx],
            task=tasks[row_idx],
            reference=references[row_idx],
            response=result.text,
            candidate_id=cand_idx,
            candidate_type="initial",
            round_id=0,
            new_tokens=result.new_tokens,
            timeout=timeout,
        )
        cases[row_idx]["candidates"].append(candidate)

    for case in progress_iter(cases, total=len(cases), desc="select initial best", unit="case"):
        best = select_best_candidate(case["candidates"])
        set_initial_selection(case, best)

    return cases


def run_repair_stage(
    *,
    cases: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    max_repair_rounds: int,
    batch_size: int,
    repair_max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    timeout: float,
    repair_only_partial: bool,
) -> None:
    """Repair currently best failed candidate for each failed case."""
    for round_id in range(1, max_repair_rounds + 1):
        repair_items: list[tuple[int, list[dict[str, str]], dict[str, Any]]] = []

        for case_idx, case in enumerate(cases):
            current_best = select_best_candidate(case["candidates"])

            if current_best["passed"]:
                continue
            if current_best["total_tests"] == 0:
                continue
            if repair_only_partial and current_best["passed_tests"] == 0:
                continue

            messages = build_repair_messages(
                task=case["task"],
                current_code=current_best["code"],
                test_results=current_best["test_results"],
            )
            repair_items.append((case_idx, messages, current_best))

        if not repair_items:
            print(f"repair round {round_id}: no failed candidates to repair", flush=True)
            break

        print(f"repair round {round_id}: repair candidates = {len(repair_items)}", flush=True)

        responses: list[tuple[int, GenerationResult, dict[str, Any]]] = []

        for start, batch in progress_iter(
            batch_iter(repair_items, batch_size),
            total=batch_count(len(repair_items), batch_size),
            desc=f"repair round {round_id}",
            unit="batch",
        ):
            messages_batch = [item[1] for item in batch]
            results = generate_batch(
                model=model,
                tokenizer=tokenizer,
                messages_batch=messages_batch,
                max_new_tokens=repair_max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
            )
            for item, result in zip(batch, results):
                responses.append((item[0], result, item[2]))

            print(f"repair generated {min(start + len(batch), len(repair_items))}/{len(repair_items)}", flush=True)

        for case_idx, result, before_candidate in responses:
            candidate_id = len(cases[case_idx]["candidates"])
            candidate = make_candidate(
                row=rows[case_idx],
                task=cases[case_idx]["task"],
                reference=cases[case_idx]["reference_code"],
                response=result.text,
                candidate_id=candidate_id,
                candidate_type="repair",
                round_id=round_id,
                new_tokens=result.new_tokens,
                timeout=timeout,
            )
            candidate["repaired_from_candidate_id"] = before_candidate["candidate_id"]
            cases[case_idx]["candidates"].append(candidate)
            cases[case_idx]["repair_rounds"].append(
                {
                    "round": round_id,
                    "from_candidate_id": before_candidate["candidate_id"],
                    "to_candidate_id": candidate_id,
                    "before_passed_tests": before_candidate["passed_tests"],
                    "after_passed_tests": candidate["passed_tests"],
                }
            )
            print(
                f"repair case={case_idx} "
                f"{before_candidate['passed_tests']}/{before_candidate['total_tests']} -> "
                f"{candidate['passed_tests']}/{candidate['total_tests']}",
                flush=True,
            )


def finalize_cases(cases: list[dict[str, Any]], selector: Any = select_best_candidate) -> None:
    for case in cases:
        best = selector(case["candidates"])
        case["final_selected_candidate_id"] = best["candidate_id"]
        case["final_selected_candidate_type"] = best["candidate_type"]
        case["final_selected_round"] = best["round"]
        case["final_code"] = best["code"]
        case["final_syntax_ok"] = best["syntax_ok"]
        case["final_passed"] = best["passed"]
        case["final_passed_tests"] = best["passed_tests"]
        case["final_total_tests"] = best["total_tests"]
        case["final_test_results"] = best["test_results"]
        case["final_token_f1"] = best["token_f1"]


# ---------------------------------------------------------------------------
# Strategy runner
# ---------------------------------------------------------------------------

def strategy_config(strategy: str, default_candidates: int, default_repair_rounds: int) -> tuple[int, int]:
    """将策略名映射为候选数和修复轮数。

    single: 1 个候选；
    bon/self_consistency: 多候选、不修复；
    repair: 单候选 + repair；
    bon_repair/full: 多候选 + repair，是朴素 TTS 堆叠 baseline。
    """
    if strategy == "single":
        return 1, 0
    if strategy in {"bon", "self_consistency"}:
        return max(2, default_candidates), 0
    if strategy == "repair":
        return 1, max(1, default_repair_rounds)
    if strategy in {"bon_repair", "full"}:
        return max(2, default_candidates), max(1, default_repair_rounds)
    raise ValueError(
        f"Unknown strategy: {strategy}. "
        "Choose from single, bon, self_consistency, repair, bon_repair, full."
    )


def run_strategy(
    *,
    strategy: str,
    rows: list[dict[str, Any]],
    tasks: list[str],
    references: list[str],
    model: Any,
    tokenizer: Any,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """运行一个 test-time scaling 策略并返回 summary/cases。

    这个函数是后续“复现 TTS 方法”的直接入口：同一套 runner 可以控制
    candidate 数、repair 轮数、采样开关和 token budget。
    """
    t0 = time.time()

    num_candidates, repair_rounds = strategy_config(
        strategy,
        default_candidates=args.num_candidates,
        default_repair_rounds=args.max_repair_rounds,
    )

    # Multiple candidates require sampling to be useful. Deterministic mode is kept for single.
    do_sample_initial = args.do_sample or num_candidates > 1

    cases = run_generation_stage(
        rows=rows,
        tasks=tasks,
        references=references,
        model=model,
        tokenizer=tokenizer,
        num_candidates=num_candidates,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        do_sample=do_sample_initial,
        temperature=args.temperature,
        top_p=args.top_p,
        timeout=args.timeout,
    )

    selector = select_self_consistent_candidate if strategy == "self_consistency" else select_best_candidate
    if strategy == "self_consistency":
        for case in cases:
            set_initial_selection(case, selector(case["candidates"]))

    if repair_rounds > 0:
        run_repair_stage(
            cases=cases,
            rows=rows,
            model=model,
            tokenizer=tokenizer,
            max_repair_rounds=repair_rounds,
            batch_size=args.batch_size,
            repair_max_new_tokens=args.repair_max_new_tokens,
            do_sample=args.do_sample_repair,
            temperature=args.repair_temperature,
            top_p=args.top_p,
            timeout=args.timeout,
            repair_only_partial=args.repair_only_partial,
        )

    finalize_cases(cases, selector=selector)

    metrics = aggregate_cases(cases)
    delta_metrics = compare_initial_final(cases)

    total_candidates = sum(len(c["candidates"]) for c in cases)
    total_new_tokens = sum(cand["new_tokens"] for c in cases for cand in c["candidates"])
    elapsed = time.time() - t0

    summary = {
        "strategy": strategy,
        "num_initial_candidates": num_candidates,
        "max_repair_rounds": repair_rounds,
        "total": len(cases),
        "elapsed_seconds": elapsed,
        "total_candidates_scored": total_candidates,
        "total_generated_new_tokens": total_new_tokens,
        "avg_generated_new_tokens_per_task": total_new_tokens / len(cases) if cases else None,
        **metrics,
        **delta_metrics,
    }

    return summary, cases


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def write_strategy_outputs(output_dir: Path, strategy: str, summary: dict[str, Any], cases: list[dict[str, Any]]) -> None:
    strategy_dir = output_dir / strategy
    strategy_dir.mkdir(parents=True, exist_ok=True)

    (strategy_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    with (strategy_dir / "cases.jsonl").open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")


def write_comparison(output_dir: Path, summaries: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "comparison_metrics.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    headers = [
        "strategy",
        "pass_at_1",
        "avg_test_pass_rate",
        "passed_tasks",
        "passed_tests",
        "total_tests",
        "elapsed_seconds",
        "total_candidates_scored",
        "total_generated_new_tokens",
        "avg_generated_new_tokens_per_task",
        "delta_pass_at_1",
        "delta_passed_tests",
        "repair_success_rate",
    ]

    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]

    for s in summaries:
        row = []
        for h in headers:
            v = s.get(h)
            if isinstance(v, float):
                row.append(f"{v:.4f}")
            else:
                row.append(str(v))
        lines.append("| " + " | ".join(row) + " |")

    (output_dir / "comparison_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A5 advanced test-time reasoning evaluator.")

    parser.add_argument("--input_file", type=Path, required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)

    parser.add_argument(
        "--strategies",
        default="single,bon,repair,bon_repair",
        help="Comma-separated strategies: single, bon, self_consistency, repair, bon_repair, full.",
    )

    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_candidates", type=int, default=3)
    parser.add_argument("--max_repair_rounds", type=int, default=1)

    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--repair_max_new_tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=3.0)

    parser.add_argument("--do_sample", action="store_true", help="Force sampling for initial generation.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)

    parser.add_argument(
        "--do_sample_repair",
        action="store_true",
        help="Use sampling during repair. Default is deterministic repair.",
    )
    parser.add_argument("--repair_temperature", type=float, default=0.3)
    parser.add_argument(
        "--repair_only_partial",
        action="store_true",
        help="Only repair failed cases with at least one passed test.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    rows_raw = load_rows(args.input_file)
    if args.limit and args.limit > 0:
        rows_raw = rows_raw[: args.limit]

    rows: list[dict[str, Any]] = []
    for row in rows_raw:
        if not isinstance(row, dict):
            raise ValueError("This script expects dict rows with test_list.")
        rows.append(row)

    tasks = [build_task(row, include_tests=True, include_signature=True) for row in rows]
    references = [row_reference(row) for row in rows]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded rows: {len(rows)}")
    print(f"Strategies: {args.strategies}")

    model, tokenizer = load_model_and_tokenizer(args.model_path)

    summaries: list[dict[str, Any]] = []

    for strategy in [s.strip() for s in args.strategies.split(",") if s.strip()]:
        print("=" * 100, flush=True)
        print(f"Running strategy: {strategy}", flush=True)

        summary, cases = run_strategy(
            strategy=strategy,
            rows=rows,
            tasks=tasks,
            references=references,
            model=model,
            tokenizer=tokenizer,
            args=args,
        )

        write_strategy_outputs(args.output_dir, strategy, summary, cases)
        summaries.append(summary)

        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    write_comparison(args.output_dir, summaries)

    print("=" * 100)
    print(f"Wrote comparison to {args.output_dir / 'comparison_metrics.json'}")
    print(f"Wrote table to {args.output_dir / 'comparison_table.md'}")


if __name__ == "__main__":
    main()
