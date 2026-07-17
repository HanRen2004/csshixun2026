#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A5 Adaptive Test-Time Reasoning Pipeline.

This script implements a fused A5 advanced reasoning strategy for MBPP-style
Python code generation tasks.

Core idea
---------
Instead of blindly stacking all advanced strategies for every sample, this
pipeline uses an adaptive policy:

1. Fair Signature Alignment
   Infer the public entry function from visible tests only. This avoids
   reference-code signature leakage and improves callability.

2. Low-cost Single Generation
   Generate one deterministic no_think candidate as the strong baseline.

3. Execute Tests and Route by Failure Type
   - all tests passed: directly accept;
   - partially passed: use execution-feedback Reflexion repair;
   - zero passed / severe failure: use targeted Best-of-K regeneration;
   - after targeted regeneration, optionally repair the best partial candidate.

4. Best-by-visible-tests Selection
   Keep all candidates and choose the one with the highest visible-test score.
   This avoids regressions from failed repair/regeneration.

This covers the A5 advanced requirements in an integrated way:
- Reflexion: execution-feedback repair;
- Best-of-N / Self-Consistency: targeted multi-candidate regeneration;
- Test-Time Scaling comparison: records candidates, tokens, time, and gains;
- Extra task-specific enhancement: fair signature alignment.

中文说明：
- 本文件是从“朴素多候选堆叠”走向 STAR-CG 的过渡版本。
- 核心思想是：不是所有样本都值得花同样推理预算，而是先看 initial candidate
  的 visible-test 结果，再决定 accept / repair / targeted regeneration。
- 这解释了为什么后续 STAR-CG 需要 route_case：自适应路由比固定 BoN+Repair
  更稳定，也更容易控制推理成本。

Example
-------
python a5_module/src/engines/a5_adaptive_reasoning.py \
  --input_file test/sanitized/test-00000-of-00001.parquet \
  --model_path Qwen3-0.6b \
  --output_dir a5_module/results/a5_adaptive_pretest20 \
  --limit 20 \
  --batch_size 4 \
  --targeted_candidates 3 \
  --max_repair_rounds 1 \
  --max_new_tokens 1024 \
  --repair_max_new_tokens 1024 \
  --regen_max_new_tokens 1024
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

SEVERE_ERROR_TYPES = {"syntax_error", "name_error", "type_error", "recursion_error", "timeout"}

# 这些错误通常表示当前代码结构不可靠。
# adaptive 策略遇到它们时更倾向 targeted regeneration，而不是局部 repair。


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
    """Reference code is used only for analysis metrics, never for signature alignment."""
    return first_text(row, ("output", "chosen", "answer", "reference", "label", "code"))


def extract_test_entry_calls(test: Any) -> list[tuple[str, int]]:
    """Extract visible non-wrapper function calls from one assert/test string."""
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

    Example:
      assert check(73) == True
    -> def check(arg0):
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

    best_name, best_arity = max(
        call_order,
        key=lambda item: (call_counts[item], -call_order.index(item)),
    )

    if best_arity <= 0:
        return f"def {best_name}(*args):"

    args = ", ".join(f"arg{i}" for i in range(best_arity))
    return f"def {best_name}({args}):"


def build_task(row: dict[str, Any]) -> str:
    """Build task with visible tests and fair signature alignment."""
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
# 与 advanced/star-cg 共用的执行评分思想：
# 只评估 Final code 中抽取出的可执行代码，对每条 visible test 单独运行，
# 并尽量记录 actual/expected，供后续 repair 或 regeneration 使用。

def extract_final_code(response: Any) -> str:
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
    """Compute actual/expected values for simple assert comparisons."""
    try:
        module = ast.parse(test)
    except SyntaxError:
        return None

    if not module.body or not isinstance(module.body[0], ast.Assert):
        return None

    condition = module.body[0].test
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

    if isinstance(proc, dict) or proc.returncode != 0:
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

    passed_tests = sum(1 for result in results if result["passed"])
    return {
        "syntax_ok": True,
        "passed": passed_tests == len(tests),
        "passed_tests": passed_tests,
        "total_tests": len(tests),
        "test_results": results,
    }


# ---------------------------------------------------------------------------
# Metrics and selection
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


def candidate_quality_key(candidate: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """Ranking key. Higher is better."""
    return (
        int(candidate.get("passed_tests", 0)),
        int(bool(candidate.get("syntax_ok", False))),
        int(candidate.get("public_entry_ok", True)),
        int(candidate.get("candidate_rank_bonus", 0)),
        -int(candidate.get("code_len", 0)),
    )


def select_best_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    if not candidates:
        raise ValueError("No candidates available.")
    return max(candidates, key=candidate_quality_key)


def aggregate_stage(cases: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    total = len(cases)
    if total == 0:
        return {}

    syntax_pass = sum(1 for case in cases if case[f"{prefix}_syntax_ok"])
    passed_tasks = sum(1 for case in cases if case[f"{prefix}_passed"])
    total_tests = sum(int(case[f"{prefix}_total_tests"]) for case in cases)
    passed_tests = sum(int(case[f"{prefix}_passed_tests"]) for case in cases)
    avg_token_f1 = sum(float(case.get(f"{prefix}_token_f1", 0.0)) for case in cases) / total

    return {
        f"{prefix}_syntax_pass_rate": syntax_pass / total,
        f"{prefix}_pass_at_1": passed_tasks / total,
        f"{prefix}_avg_test_pass_rate": (passed_tests / total_tests) if total_tests else None,
        f"{prefix}_passed_tasks": passed_tasks,
        f"{prefix}_total_tests": total_tests,
        f"{prefix}_passed_tests": passed_tests,
        f"{prefix}_avg_code_token_f1": avg_token_f1,
    }


def compute_delta_metrics(cases: list[dict[str, Any]]) -> dict[str, Any]:
    initial = aggregate_stage(cases, "initial")
    final = aggregate_stage(cases, "final")

    initially_failed = [case for case in cases if not case["initial_passed"]]
    repaired_attempted = [case for case in cases if any(c["candidate_type"] == "repair" for c in case["candidates"])]
    regen_attempted = [case for case in cases if any(c["candidate_type"] == "targeted_regen" for c in case["candidates"])]
    repaired_success = [case for case in initially_failed if case["final_passed"]]
    improved = [case for case in cases if case["final_passed_tests"] > case["initial_passed_tests"]]
    worsened = [case for case in cases if case["final_passed_tests"] < case["initial_passed_tests"]]
    regressions = [case for case in cases if case["initial_passed"] and not case["final_passed"]]

    return {
        **initial,
        **final,
        "initially_failed_tasks": len(initially_failed),
        "repair_attempted_tasks": len(repaired_attempted),
        "regen_attempted_tasks": len(regen_attempted),
        "adaptive_success_tasks": len(repaired_success),
        "adaptive_success_rate": len(repaired_success) / len(initially_failed) if initially_failed else None,
        "improved_tasks": len(improved),
        "worsened_tasks": len(worsened),
        "regression_count": len(regressions),
        "delta_pass_at_1": final["final_pass_at_1"] - initial["initial_pass_at_1"],
        "delta_avg_test_pass_rate": (
            final["final_avg_test_pass_rate"] - initial["initial_avg_test_pass_rate"]
            if final["final_avg_test_pass_rate"] is not None and initial["initial_avg_test_pass_rate"] is not None
            else None
        ),
        "delta_passed_tests": final["final_passed_tests"] - initial["initial_passed_tests"],
    }


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
# Adaptive baseline 的 prompt 由路由结果决定：初始阶段只做一次低成本 probe；
# 部分通过、代码结构可用时进入 repair；严重失败或需要探索新解法时进入 targeted regen。
# repair prompt 强调保留已通过行为，regen prompt 强调重新推导并通过 style 制造候选差异。
# 这种“先根据执行反馈选动作，再构造对应 prompt”的方式也是 STAR-CG v2 路由层的前身。

INITIAL_STYLES = [
    "Use the simplest correct implementation.",
]

REGEN_STYLES = [
    "Rethink the task from scratch and write a simple correct implementation.",
    "Focus on edge cases, return type, and exact behavior shown by the visible tests.",
    "Derive the rule from the task statement and visible tests, then implement robustly.",
    "Use concise Python built-ins where appropriate, but do not overfit to one test.",
]


def build_initial_messages(task: str) -> list[dict[str, str]]:
    """构造 adaptive 的初始 probe prompt。

    system prompt 固定可执行代码的输出协议，user prompt 只注入当前 task。
    这一阶段保持单候选和低成本，生成结果经过可见测试后才决定是否扩展计算。
    """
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
    passed = [str(result.get("test", "")) for result in test_results if result.get("passed")]
    if not passed:
        return "No visible tests passed."
    return "\n".join(passed[:max_items])


def build_repair_messages(task: str, current_code: str, test_results: list[dict[str, Any]]) -> list[dict[str, str]]:
    """为部分通过且代码结构可用的样本构造局部 repair prompt。

    user prompt 依次放入原任务、当前代码、已通过测试和失败诊断；已通过测试用于
    约束修复不能破坏已有行为，失败诊断用于指出需要修改的局部逻辑。该过程不读取
    reference code，模型能看到的监督信号仅来自任务文本和可见测试的执行结果。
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


def build_targeted_regen_messages(
    task: str,
    failed_code: str,
    test_results: list[dict[str, Any]],
    candidate_id: int,
    total_candidates: int,
) -> list[dict[str, str]]:
    """为严重失败样本构造 targeted regeneration prompt。

    与 repair 不同，regen 明确要求不要复制失败实现，而要根据任务和失败证据重新推导。
    candidate_id 对应不同 REGEN_STYLES，使多候选在算法简洁性、边界条件和泛化性上
    形成受控差异；随后仍由同一可见测试执行器和 selector 统一评分。
    """
    style = REGEN_STYLES[candidate_id % len(REGEN_STYLES)]
    failed_feedback = summarize_failed_tests(test_results)
    passed_feedback = summarize_passed_tests(test_results)

    system_prompt = """You are a Python programming assistant specialized in regenerating code after failures.

Important:
- /no_think
- Do not output <think> blocks.
- Rethink the solution from scratch; do not copy the failed implementation.
- Keep the required public entry function name and arity from the task.
- Do not include tests, assertions, example usage, print statements, or main blocks.
- Output only one complete Python code block under Final code.
"""

    user_prompt = f"""Original task and visible tests:
{task}

The previous implementation failed and should not be copied:
```python
{failed_code}
```

Visible tests that already passed, if any:
{passed_feedback}

Failed tests and execution feedback:
{failed_feedback}

Regeneration candidate {candidate_id + 1}/{total_candidates}.
Strategy: {style}

Please write a fresh complete solution.

Final code:
```python
# complete executable Python code here
```"""
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


# ---------------------------------------------------------------------------
# Model generation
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
# Candidate and adaptive routing
# ---------------------------------------------------------------------------

def make_candidate(
    *,
    row: dict[str, Any],
    reference: str,
    response: str,
    candidate_id: int,
    candidate_type: str,
    new_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    clean_response = strip_think_blocks(response)
    code = extract_final_code(clean_response)
    score = score_code(code, row, timeout=timeout, diagnose=True)

    return {
        "candidate_id": candidate_id,
        "candidate_type": candidate_type,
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
        "candidate_rank_bonus": 1 if candidate_type in {"repair", "targeted_regen"} else 0,
    }


def case_failure_route(case: dict[str, Any]) -> str:
    """Return adaptive route for current best candidate.

    这是 adaptive 方法的核心：先用最低成本 initial candidate 探测样本难度，
    再按测试通过情况分配额外预算。它是 v2 route_case 的前身。
    """
    best = select_best_candidate(case["candidates"])

    if best["passed"]:
        return "accept"

    total = int(best.get("total_tests", 0))
    passed = int(best.get("passed_tests", 0))
    error_types = {r.get("error_type") for r in best.get("test_results", []) if not r.get("passed")}

    if total == 0:
        return "accept"

    if passed > 0:
        return "repair"

    if error_types & SEVERE_ERROR_TYPES:
        return "targeted_regen"

    return "targeted_regen"


def finalise_case(case: dict[str, Any]) -> None:
    """记录 initial/final 对比结果，供指标统计和 case analysis 使用。"""
    best = select_best_candidate(case["candidates"])
    initial = case["candidates"][0]

    case["initial_code"] = initial["code"]
    case["initial_syntax_ok"] = initial["syntax_ok"]
    case["initial_passed"] = initial["passed"]
    case["initial_passed_tests"] = initial["passed_tests"]
    case["initial_total_tests"] = initial["total_tests"]
    case["initial_test_results"] = initial["test_results"]
    case["initial_token_f1"] = initial["token_f1"]

    case["final_selected_candidate_id"] = best["candidate_id"]
    case["final_selected_candidate_type"] = best["candidate_type"]
    case["final_code"] = best["code"]
    case["final_syntax_ok"] = best["syntax_ok"]
    case["final_passed"] = best["passed"]
    case["final_passed_tests"] = best["passed_tests"]
    case["final_total_tests"] = best["total_tests"]
    case["final_test_results"] = best["test_results"]
    case["final_token_f1"] = best["token_f1"]


def run_initial_generation(
    rows: list[dict[str, Any]],
    tasks: list[str],
    references: list[str],
    model: Any,
    tokenizer: Any,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """执行 single baseline，并为 adaptive 路由提供初始测试反馈。"""
    messages_batch_all = [build_initial_messages(task) for task in tasks]
    responses: list[GenerationResult] = []

    for start, batch in progress_iter(
        batch_iter(messages_batch_all, args.batch_size),
        total=batch_count(len(messages_batch_all), args.batch_size),
        desc="initial generation",
        unit="batch",
    ):
        results = generate_batch(
            model=model,
            tokenizer=tokenizer,
            messages_batch=batch,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        responses.extend(results)
        print(f"initial generated {min(start + len(batch), len(messages_batch_all))}/{len(messages_batch_all)}", flush=True)

    cases: list[dict[str, Any]] = []

    for idx, (row, task, reference, result) in progress_iter(
        enumerate(zip(rows, tasks, references, responses)),
        total=len(responses),
        desc="score initial candidates",
        unit="case",
    ):
        candidate = make_candidate(
            row=row,
            reference=reference,
            response=result.text,
            candidate_id=0,
            candidate_type="initial",
            new_tokens=result.new_tokens,
            timeout=args.timeout,
        )

        cases.append(
            {
                "index": idx,
                "task_id": row.get("task_id"),
                "task": task,
                "reference_code": reference,
                "candidates": [candidate],
                "actions": [],
            }
        )

    return cases


def run_adaptive_steps(
    cases: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    args: argparse.Namespace,
) -> None:
    """执行 adaptive test-time reasoning。

    Step A 根据 initial failure route 分流；
    Step B 对部分通过样本做 Reflexion repair；
    Step C 对 0 通过或严重错误样本做 targeted Best-of-K regeneration；
    Step D 对 regeneration 后的最佳部分通过候选再做一次 repair。
    """
    # Step A: route by initial failure type.
    repair_items: list[tuple[int, list[dict[str, str]], dict[str, Any]]] = []
    regen_items: list[tuple[int, int, list[dict[str, str]], dict[str, Any]]] = []

    for case_idx, case in enumerate(cases):
        route = case_failure_route(case)
        case["initial_route"] = route
        best = select_best_candidate(case["candidates"])

        if route == "accept":
            continue

        if route == "repair":
            messages = build_repair_messages(case["task"], best["code"], best["test_results"])
            repair_items.append((case_idx, messages, best))
            case["actions"].append({"stage": "route", "action": "repair", "from_candidate_id": best["candidate_id"]})

        elif route == "targeted_regen":
            for k in range(args.targeted_candidates):
                messages = build_targeted_regen_messages(
                    task=case["task"],
                    failed_code=best["code"],
                    test_results=best["test_results"],
                    candidate_id=k,
                    total_candidates=args.targeted_candidates,
                )
                regen_items.append((case_idx, k, messages, best))
            case["actions"].append(
                {
                    "stage": "route",
                    "action": "targeted_regen",
                    "from_candidate_id": best["candidate_id"],
                    "num_candidates": args.targeted_candidates,
                }
            )

    # Step B: run repair for partial cases.
    if repair_items:
        print(f"adaptive repair: {len(repair_items)} cases", flush=True)
        for start, batch in progress_iter(
            batch_iter(repair_items, args.batch_size),
            total=batch_count(len(repair_items), args.batch_size),
            desc="adaptive repair",
            unit="batch",
        ):
            results = generate_batch(
                model=model,
                tokenizer=tokenizer,
                messages_batch=[item[1] for item in batch],
                max_new_tokens=args.repair_max_new_tokens,
                do_sample=args.do_sample_repair,
                temperature=args.repair_temperature,
                top_p=args.top_p,
            )
            for item, result in zip(batch, results):
                case_idx, _, before = item
                candidate_id = len(cases[case_idx]["candidates"])
                candidate = make_candidate(
                    row=rows[case_idx],
                    reference=cases[case_idx]["reference_code"],
                    response=result.text,
                    candidate_id=candidate_id,
                    candidate_type="repair",
                    new_tokens=result.new_tokens,
                    timeout=args.timeout,
                )
                candidate["from_candidate_id"] = before["candidate_id"]
                cases[case_idx]["candidates"].append(candidate)
                cases[case_idx]["actions"].append(
                    {
                        "stage": "repair",
                        "from_candidate_id": before["candidate_id"],
                        "to_candidate_id": candidate_id,
                        "before_passed_tests": before["passed_tests"],
                        "after_passed_tests": candidate["passed_tests"],
                    }
                )
                print(
                    f"repair case={case_idx}: "
                    f"{before['passed_tests']}/{before['total_tests']} -> "
                    f"{candidate['passed_tests']}/{candidate['total_tests']}",
                    flush=True,
                )

    # Step C: run targeted regeneration for zero-pass/severe cases.
    if regen_items:
        print(f"adaptive targeted regeneration: {len(regen_items)} candidates", flush=True)
        for start, batch in progress_iter(
            batch_iter(regen_items, args.batch_size),
            total=batch_count(len(regen_items), args.batch_size),
            desc="adaptive regeneration",
            unit="batch",
        ):
            results = generate_batch(
                model=model,
                tokenizer=tokenizer,
                messages_batch=[item[2] for item in batch],
                max_new_tokens=args.regen_max_new_tokens,
                do_sample=args.do_sample_regen,
                temperature=args.regen_temperature,
                top_p=args.top_p,
            )
            for item, result in zip(batch, results):
                case_idx, regen_id, _, before = item
                candidate_id = len(cases[case_idx]["candidates"])
                candidate = make_candidate(
                    row=rows[case_idx],
                    reference=cases[case_idx]["reference_code"],
                    response=result.text,
                    candidate_id=candidate_id,
                    candidate_type="targeted_regen",
                    new_tokens=result.new_tokens,
                    timeout=args.timeout,
                )
                candidate["from_candidate_id"] = before["candidate_id"]
                candidate["regen_id"] = regen_id
                cases[case_idx]["candidates"].append(candidate)
                cases[case_idx]["actions"].append(
                    {
                        "stage": "targeted_regen",
                        "from_candidate_id": before["candidate_id"],
                        "to_candidate_id": candidate_id,
                        "before_passed_tests": before["passed_tests"],
                        "after_passed_tests": candidate["passed_tests"],
                    }
                )
                print(
                    f"regen case={case_idx} cand={regen_id}: "
                    f"{before['passed_tests']}/{before['total_tests']} -> "
                    f"{candidate['passed_tests']}/{candidate['total_tests']}",
                    flush=True,
                )

    # Step D: optional repair after targeted regeneration if best candidate becomes partial.
    if not args.repair_after_regen:
        return

    post_regen_repair_items: list[tuple[int, list[dict[str, str]], dict[str, Any]]] = []

    for case_idx, case in enumerate(cases):
        if not any(c["candidate_type"] == "targeted_regen" for c in case["candidates"]):
            continue

        best = select_best_candidate(case["candidates"])
        if best["passed"]:
            continue
        if best["total_tests"] > 0 and best["passed_tests"] > 0:
            messages = build_repair_messages(case["task"], best["code"], best["test_results"])
            post_regen_repair_items.append((case_idx, messages, best))
            case["actions"].append(
                {
                    "stage": "post_regen_route",
                    "action": "repair_after_regen",
                    "from_candidate_id": best["candidate_id"],
                }
            )

    if not post_regen_repair_items:
        return

    print(f"adaptive post-regen repair: {len(post_regen_repair_items)} cases", flush=True)

    for start, batch in progress_iter(
        batch_iter(post_regen_repair_items, args.batch_size),
        total=batch_count(len(post_regen_repair_items), args.batch_size),
        desc="post-regen repair",
        unit="batch",
    ):
        results = generate_batch(
            model=model,
            tokenizer=tokenizer,
            messages_batch=[item[1] for item in batch],
            max_new_tokens=args.repair_max_new_tokens,
            do_sample=args.do_sample_repair,
            temperature=args.repair_temperature,
            top_p=args.top_p,
        )
        for item, result in zip(batch, results):
            case_idx, _, before = item
            candidate_id = len(cases[case_idx]["candidates"])
            candidate = make_candidate(
                row=rows[case_idx],
                reference=cases[case_idx]["reference_code"],
                response=result.text,
                candidate_id=candidate_id,
                candidate_type="post_regen_repair",
                new_tokens=result.new_tokens,
                timeout=args.timeout,
            )
            candidate["from_candidate_id"] = before["candidate_id"]
            cases[case_idx]["candidates"].append(candidate)
            cases[case_idx]["actions"].append(
                {
                    "stage": "post_regen_repair",
                    "from_candidate_id": before["candidate_id"],
                    "to_candidate_id": candidate_id,
                    "before_passed_tests": before["passed_tests"],
                    "after_passed_tests": candidate["passed_tests"],
                }
            )
            print(
                f"post-regen repair case={case_idx}: "
                f"{before['passed_tests']}/{before['total_tests']} -> "
                f"{candidate['passed_tests']}/{candidate['total_tests']}",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_outputs(output_dir: Path, metrics: dict[str, Any], cases: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "adaptive_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    with (output_dir / "adaptive_cases.jsonl").open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")

    headers = [
        "initial_pass_at_1",
        "final_pass_at_1",
        "delta_pass_at_1",
        "initial_avg_test_pass_rate",
        "final_avg_test_pass_rate",
        "delta_avg_test_pass_rate",
        "initial_passed_tests",
        "final_passed_tests",
        "delta_passed_tests",
        "repair_attempted_tasks",
        "regen_attempted_tasks",
        "adaptive_success_tasks",
        "total_candidates_scored",
        "elapsed_seconds",
    ]

    lines = ["| metric | value |", "| --- | --- |"]
    for key in headers:
        value = metrics.get(key)
        if isinstance(value, float):
            value = f"{value:.4f}"
        lines.append(f"| {key} | {value} |")

    (output_dir / "adaptive_summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A5 adaptive reasoning pipeline.")

    parser.add_argument("--input_file", type=Path, required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)

    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)

    parser.add_argument("--targeted_candidates", type=int, default=3)
    parser.add_argument("--repair_after_regen", action="store_true", default=True)
    parser.add_argument("--no_repair_after_regen", action="store_false", dest="repair_after_regen")

    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--repair_max_new_tokens", type=int, default=1024)
    parser.add_argument("--regen_max_new_tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=3.0)

    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--regen_temperature", type=float, default=0.7)
    parser.add_argument("--repair_temperature", type=float, default=0.3)
    parser.add_argument("--top_p", type=float, default=0.95)

    parser.add_argument("--do_sample_regen", action="store_true", help="Use sampling for targeted regeneration.")
    parser.add_argument("--do_sample_repair", action="store_true", help="Use sampling for repair.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()

    rows_raw = load_rows(args.input_file)
    if args.limit and args.limit > 0:
        rows_raw = rows_raw[: args.limit]

    rows: list[dict[str, Any]] = []
    for row in rows_raw:
        if not isinstance(row, dict):
            raise ValueError("This script expects dict rows with test_list.")
        rows.append(row)

    tasks = [build_task(row) for row in rows]
    references = [row_reference(row) for row in rows]

    print(f"Loaded rows: {len(rows)}")
    print("Pipeline: single -> route(partial:repair, zero/severe:targeted_regen) -> best_by_visible_tests")

    model, tokenizer = load_model_and_tokenizer(args.model_path)

    cases = run_initial_generation(
        rows=rows,
        tasks=tasks,
        references=references,
        model=model,
        tokenizer=tokenizer,
        args=args,
    )

    run_adaptive_steps(
        cases=cases,
        rows=rows,
        model=model,
        tokenizer=tokenizer,
        args=args,
    )

    for case in cases:
        finalise_case(case)

    elapsed = time.time() - t0

    metrics = {
        "model_path": args.model_path,
        "input_file": str(args.input_file),
        "total": len(cases),
        "pipeline": "single + adaptive routing + best_by_visible_tests",
        "targeted_candidates": args.targeted_candidates,
        "repair_after_regen": args.repair_after_regen,
        **compute_delta_metrics(cases),
    }

    total_candidates = sum(len(case["candidates"]) for case in cases)
    total_tokens = sum(cand["new_tokens"] for case in cases for cand in case["candidates"])

    metrics.update(
        {
            "total_candidates_scored": total_candidates,
            "total_generated_new_tokens": total_tokens,
            "avg_generated_new_tokens_per_task": total_tokens / len(cases) if cases else None,
            "elapsed_seconds": elapsed,
        }
    )

    write_outputs(args.output_dir, metrics, cases)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Wrote metrics to {args.output_dir / 'adaptive_metrics.json'}")
    print(f"Wrote cases to {args.output_dir / 'adaptive_cases.jsonl'}")
    print(f"Wrote summary table to {args.output_dir / 'adaptive_summary_table.md'}")


if __name__ == "__main__":
    main()
