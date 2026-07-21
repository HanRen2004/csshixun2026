#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STAR-CG v2.1 final inference runner.

v2.1 deliberately keeps the v2 pipeline shape intact. It patches only three
low-risk pieces:

1. refined failure classes for format/signature/demo-code issues;
2. a stricter minimal-preservation repair prompt;
3. case-level selector audit fields for later analysis.

This final refinement improves evidence handling and repair specialization
without changing the validated v2 routing framework.

中文说明：
- v2.1 不是重新实现一套 STAR-CG，而是在 v2 主流程上做低风险 patch。
- 它只替换两个关键点：failure analysis 和 repair prompt；同时增加 selector audit。
- 这样可以比较“证据处理和修复提示词优化”本身是否有效，而不把变量混到路由框架里。
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import time
from pathlib import Path
from typing import Any

import a5_star_cg_v2_reasoning as v2
from a5_star_cg_reasoning import failed_summary, passed_summary


ENTRY_RE = re.compile(r"Implement the solution using this exact entry function signature:\s*```python\s*(def\s+[A-Za-z_][A-Za-z_0-9]*\s*\(.*?\):)", re.S)

# v2.1 从 task prompt 中反向解析 required entry function。
# 这用于识别“模型写了 helper 但没有写 public entry function”的常见失败。
# 常见于java等结构严谨的语言编写，或者微调模型在接口漂移时。


def infer_required_name_from_task(task: str) -> str:
    """从 prompt 中提取 visible tests 要求的 public entry function 名。"""
    match = ENTRY_RE.search(task or "")
    if not match:
        return ""
    name, _ = v2.parse_sig(match.group(1))
    return name


def defined_functions(code: str) -> set[str]:
    """静态解析候选代码中实际定义了哪些函数，用于检测 signature/entry 错误。"""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return set()
    return {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}


def has_top_level_demo_code(code: str) -> bool:
    """检测候选是否混入 demo/test/print/main 等顶层代码。

    这类输出格式问题在小模型和微调模型中很常见，会导致明明函数逻辑接近，
    但评测时因为额外输出或顶层 assert 失败。
    """
    text = code or ""
    if "__main__" in text:
        return True
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Name) and fn.id == "print":
                return True
    return False


def analyze_failures_v21(
    task: str,
    code: str,
    test_results: list[dict[str, Any]],
    passed_tests: int,
    total_tests: int,
) -> dict[str, Any]:
    """Extend v2 failure analysis with format/signature-specific evidence."""
    # 先复用 v2 的动态测试失败分析，再叠加 v2.1 的静态接口检查。
    # 这样不会改变原有 assertion/runtime 分类，只补充小模型常见的格式和入口错误。
    out = v2._ORIGINAL_ANALYZE_FAILURES(task, code, test_results, passed_tests, total_tests)
    if out.get("severity") == "passed":
        out["v21_failure_refinements"] = []
        return out

    classes = set(out.get("failure_classes") or [])
    notes = list(out.get("notes") or [])
    refinements: list[str] = []
    required_name = infer_required_name_from_task(task)
    funcs = defined_functions(code)
    stripped = (code or "").strip()

    # 未抽取到代码时优先标记 format_error，避免继续做无意义的逻辑修复。
    if not stripped:
        classes.add("format_error")
        refinements.append("empty_code")
        notes.append("No executable code was extracted from the model response.")
    # 代码语法正确但没有测试要求的 public entry，属于接口漂移而非算法错误。
    if required_name and required_name not in funcs and v2.syntax_ok(code):
        classes.update({"missing_entry_function", "signature_mismatch"})
        refinements.append("missing_entry_function")
        notes.append(f"Required public function `{required_name}` is not defined.")
    # 顶层 print/assert/main 会污染评测环境，需要在 repair prompt 中明确移除。
    if has_top_level_demo_code(code):
        classes.add("extra_demo_code")
        refinements.append("extra_demo_code")
        notes.append("Candidate includes top-level demo/test/print code.")

    # 接口错误优先级高于普通 assertion error，路由器应先恢复可执行、可调用状态。
    if refinements:
        priority = ["missing_entry_function", "format_error", "extra_demo_code"]
        out["primary_failure_class"] = next((p for p in priority if p in classes), out.get("primary_failure_class"))
        out["pattern_confidence"] = max(float(out.get("pattern_confidence") or 0.0), 0.72)
        out["failure_classes"] = sorted(classes)
        out["notes"] = notes
    out["v21_failure_refinements"] = refinements
    out["required_entry_name"] = required_name
    out["defined_functions"] = sorted(funcs)
    return out


def build_repair_messages_v21(task: str, code: str, results: list[dict[str, Any]], hints: str):
    """构造 v2.1 的保守修复 prompt。

    相比 v1/v2，v2.1 不鼓励模型大范围重写，而是明确要求“最小必要修改”：
    prompt 按 task -> 当前代码 -> 已通过测试 -> 失败反馈 -> hints -> repair policy
    的顺序组织，让模型先识别必须保留的行为，再定位需要修改的局部逻辑。

    这一版还额外强调 public entry、顶层 demo/print/assert 清理和完整代码输出，
    用于缓解微调模型常见的接口漂移、夹带示例代码和修复时回归等问题。
    """
    # system prompt 固定行为边界与输出协议；user prompt 注入当前样本的结构化证据。
    # 两者分离后，模型约束在所有样本上保持一致，而测试反馈只随 case 变化。
    system = """You are a Python code repair assistant.
- /no_think
- Do not output <think> blocks.
- Make the smallest change that can fix the failing visible tests.
- Preserve the exact public entry function name and arity required by the task.
- Preserve behavior that already passed visible tests.
- Remove any top-level demo code, print statements, assertions, or main blocks.
- Do not copy the failed code unchanged.
- Output only one complete Python code block under Final code."""
    user = f"""Original task and visible tests:
{task}

Current generated code:
```python
{code}
```

Visible tests already passed and must stay passed:
{passed_summary(results)}

Failed visible tests and execution feedback:
{failed_summary(results)}

Counterexample-guided repair hints:
{hints}

Repair policy:
- Prefer a minimal local edit when the function structure is usable.
- If the required public function is missing, add that exact function and keep helpers private.
- If the code has syntax or formatting problems, first make it executable, then fix logic.
- Return only the required implementation.

Final code:
```python
# repaired complete executable Python code here
```"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def candidate_score_breakdown(candidate: dict[str, Any], initial: dict[str, Any]) -> dict[str, Any]:
    """把 selector 用到的关键信息展开，方便 case analysis。

    v2 selector 本身返回一个排序 key；v2.1 将这个 key 和候选 metadata 保存下来，
    用于解释“为什么这个候选被选中，哪些候选被拒绝”。
    """
    errors = sorted({r.get("error_type") for r in candidate.get("test_results", []) if not r.get("passed") and r.get("error_type")})
    return {
        "candidate_id": candidate.get("candidate_id"),
        "candidate_type": candidate.get("candidate_type"),
        "visible_score": candidate.get("score"),
        "passed_tests": candidate.get("passed_tests"),
        "total_tests": candidate.get("total_tests"),
        "syntax_ok": candidate.get("syntax_ok"),
        "runtime_error_types": errors,
        "non_regression_vs_initial": int(candidate.get("passed_tests", 0)) >= int(initial.get("passed_tests", 0)),
        "code_len": candidate.get("code_len"),
        "new_tokens": candidate.get("new_tokens", 0),
        "score_key": list(v2.candidate_score_key(candidate, initial)),
    }


def enrich_case_audit(cases: list[dict[str, Any]]) -> None:
    """为每个 case 增加 selector_audit 和 stage_costs。

    selector_audit 用于报告中的案例分析；
    stage_costs 用于拆分 initial/repair/regen/pattern 的 token 成本。
    """
    for case in cases:
        cands = case.get("candidates", [])
        if not cands:
            continue
        initial = cands[0]
        selected_id = case.get("final_selected_candidate_id")
        breakdowns = [candidate_score_breakdown(c, initial) for c in cands]
        ranked = sorted(breakdowns, key=lambda b: tuple(b["score_key"]), reverse=True)
        selected = next((b for b in breakdowns if b.get("candidate_id") == selected_id), None)
        case["selector_audit"] = {
            "selected": selected,
            "top_ranked_candidate_ids": [b.get("candidate_id") for b in ranked[:5]],
            "top_rejected": [b for b in ranked if b.get("candidate_id") != selected_id][:3],
            "why_selected": build_why_selected(case, selected),
        }
        case["stage_costs"] = {
            "initial_tokens": sum(int(c.get("new_tokens", 0)) for c in cands if c.get("candidate_type") == "initial"),
            "repair_tokens": sum(int(c.get("new_tokens", 0)) for c in cands if c.get("candidate_type") in {"minimal_repair", "hint_guided_repair"}),
            "regen_tokens": sum(int(c.get("new_tokens", 0)) for c in cands if c.get("candidate_type") == "targeted_regeneration"),
            "pattern_tokens": sum(int(c.get("new_tokens", 0)) for c in cands if c.get("candidate_type") == "pattern_candidate"),
        }


def build_why_selected(case: dict[str, Any], selected: dict[str, Any] | None) -> str:
    """生成一句可读解释，描述最终候选被选中的主要原因。"""
    if not selected:
        return "No selected candidate audit available."
    if selected.get("candidate_type") == "initial":
        if case.get("regression_control_applied"):
            return "Initial kept by regression control because enhanced candidates were worse."
        return "Initial candidate remained the best visible-test candidate."
    return (
        f"Selected {selected.get('candidate_type')} because it achieved "
        f"{selected.get('passed_tests')}/{selected.get('total_tests')} visible tests "
        f"without regressing below the initial candidate."
    )


def build_metrics_v21(cases: list[dict[str, Any]], args: argparse.Namespace, elapsed: float, mode_name: str = "full") -> dict[str, Any]:
    """在 v2 metrics 基础上追加 v2.1 特有指标。"""
    metrics = v2.build_metrics(cases, args, elapsed, mode_name)
    metrics["pipeline"] = f"STAR-CG v2.1 ({mode_name}): v2 + refined failure classes + minimal repair prompt + selector audit"
    metrics["v21_refined_failure_cases"] = sum(1 for c in cases if c.get("failure_analysis", {}).get("v21_failure_refinements"))
    metrics["v21_missing_entry_cases"] = sum(1 for c in cases if "missing_entry_function" in c.get("failure_analysis", {}).get("failure_classes", []))
    metrics["v21_extra_demo_code_cases"] = sum(1 for c in cases if "extra_demo_code" in c.get("failure_analysis", {}).get("failure_classes", []))
    metrics["v21_format_error_cases"] = sum(1 for c in cases if "format_error" in c.get("failure_analysis", {}).get("failure_classes", []))
    metrics["stage_generated_tokens"] = {
        "initial": sum(c.get("stage_costs", {}).get("initial_tokens", 0) for c in cases),
        "repair": sum(c.get("stage_costs", {}).get("repair_tokens", 0) for c in cases),
        "regen": sum(c.get("stage_costs", {}).get("regen_tokens", 0) for c in cases),
        "pattern": sum(c.get("stage_costs", {}).get("pattern_tokens", 0) for c in cases),
    }
    return metrics


def patch_v2() -> None:
    """把 v2 的 failure analyzer 和 repair prompt 替换为 v2.1 版本。

    这是 v2.1 的核心工程技巧：复用 v2 完整 pipeline，
    只测量细粒度失败识别和保守 repair prompt 的增量贡献。
    """
    if not hasattr(v2, "_ORIGINAL_ANALYZE_FAILURES"):
        v2._ORIGINAL_ANALYZE_FAILURES = v2.analyze_failures
    if not hasattr(v2, "_ORIGINAL_BUILD_REPAIR_MESSAGES"):
        v2._ORIGINAL_BUILD_REPAIR_MESSAGES = v2.build_repair_messages
    v2.analyze_failures = analyze_failures_v21
    v2.build_repair_messages = build_repair_messages_v21


def run_once(rows: list[dict[str, Any]], model: Any, tok: Any, args: argparse.Namespace, mode: str):
    """运行一次 v2.1，并在 v2 输出基础上补 selector audit。"""
    t0 = time.time()
    cases = v2.run_v2_pipeline(rows, model, tok, args, mode)
    enrich_case_audit(cases)
    metrics = build_metrics_v21(cases, args, time.time() - t0, mode)
    return cases, metrics


def main() -> None:
    """安装 v2.1 低风险补丁后运行 v2 主流程并追加候选审计。"""
    patch_v2()
    args = v2.parse_args()
    rows = v2.load_rows(args.input_file)
    rows = rows[: args.limit] if args.limit and args.limit > 0 else rows
    rows = [r for r in rows if isinstance(r, dict)]
    print(f"Loaded rows: {len(rows)}")
    print("Pipeline: STAR-CG v2.1 = v2 + refined failure classes + minimal repair prompt + selector audit")
    model, tok = v2.load_model_v2(args.model_path, args.device_map)

    if args.run_ablations:
        ablation_rows = []
        first_cases: list[dict[str, Any]] = []
        for mode in [m.strip() for m in args.ablation_modes.split(",") if m.strip()]:
            mode_args = v2.ablation_args(args, mode)
            mode_dir = args.output_dir / mode.replace("/", "")
            print(f"\n[ABLATION v2.1] {mode}", flush=True)
            cases, metrics = run_once(rows, model, tok, mode_args, mode)
            ablation_rows.append({"mode": mode, **metrics})
            v2.write_outputs(mode_dir, metrics, cases)
            if not first_cases:
                first_cases = cases
        aggregate = {"pipeline": "STAR-CG v2.1 ablation aggregate", "total": len(rows), "model_path": args.model_path, "input_file": str(args.input_file), **ablation_rows[0]}
        v2.write_outputs(args.output_dir, aggregate, first_cases, ablation_rows)
        print(f"Wrote ablation table to {args.output_dir / 'star_cg_v2_ablation_table.md'}")
        return

    cases, metrics = run_once(rows, model, tok, args, "full")
    v2.write_outputs(args.output_dir, metrics, cases)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Wrote metrics to {args.output_dir / 'star_cg_v2_metrics.json'}")
    print(f"Wrote cases to {args.output_dir / 'star_cg_v2_cases.jsonl'}")
    print(f"Wrote summary table to {args.output_dir / 'star_cg_v2_summary_table.md'}")


if __name__ == "__main__":
    main()
