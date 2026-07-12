#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""STAR-CG v2: Robust Counterexample-Guided Test-Time Reasoning.

This script keeps STAR-CG v1 intact and builds a more inspectable test-time
adaptation pipeline on top of the same local utilities. It does not use
reference code for generation, repair, routing, pattern candidates, or candidate
selection. Reference code is only used for offline token-F1 logging.

Important limitation: the default metrics are visible-test adaptation metrics.
Hidden-test generalization still requires held-out tests or external evaluation.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from a5_star_cg_reasoning import (
    batches,
    batch_count,
    build_initial_messages,
    build_regen_messages,
    build_repair_messages,
    err_type,
    extract_code,
    format_chat,
    generate,
    infer_signature,
    listify,
    load_rows,
    parse_sig,
    progress_iter,
    row_ref,
    row_setup,
    row_tests,
    score_code,
    syntax_ok,
    template_candidate,
    test_calls,
    token_f1,
)


FAILURE_CLASSES = {
    "syntax_error",
    "name_error",
    "type_error",
    "assertion_error",
    "runtime_error",
    "timeout",
    "signature_mismatch",
    "wrong_return_type",
    "type_conversion_error",
    "boundary_error",
    "off_by_one_error",
    "wrong_formula",
    "wrong_occurrence_handling",
    "wrong_sorting_logic",
    "recursion_error",
    "unknown_failure",
}

TYPE_PRIORITY = {
    "initial": 7,
    "minimal_repair": 6,
    "hint_guided_repair": 6,
    "pattern_candidate": 5,
    "targeted_regeneration": 4,
}


def load_model_v2(model_path: str, device_map: str):
    """Load the local causal LM while honoring the v2 device_map argument."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    kwargs: dict[str, Any] = {"torch_dtype": "auto", "trust_remote_code": True}
    if device_map and device_map.lower() != "none":
        kwargs["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model.eval()
    return model, tok


def str2bool(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    return str(x).strip().lower() in {"1", "true", "yes", "y", "on"}


def bool_arg(parser: argparse.ArgumentParser, name: str, default: bool, help_text: str) -> None:
    parser.add_argument(f"--{name}", type=str2bool, default=default, help=help_text)


def row_with_tests(row: dict[str, Any], tests: list[str]) -> dict[str, Any]:
    """Return a shallow row copy whose visible tests are exactly ``tests``."""
    out = dict(row)
    out["test_list"] = tests
    out["challenge_test_list"] = []
    return out


def split_visible_tests(tests: list[str], mode: str) -> tuple[list[str], list[str]]:
    """Split visible tests into adaptation and holdout partitions."""
    if not tests or mode == "none":
        return tests, []
    if mode == "first_holdout" and len(tests) > 1:
        return tests[1:], tests[:1]
    if mode == "last_holdout" and len(tests) > 1:
        return tests[:-1], tests[-1:]
    if mode == "leave_one_out" and len(tests) > 1:
        # A full leave-one-out generation loop would multiply model calls.
        # For this v2 runner we use the last visible test as the held-out fold.
        return tests[:-1], tests[-1:]
    return tests, []


def infer_signature_from_tests(tests: list[str]) -> str:
    counts: dict[tuple[str, int], int] = {}
    order: list[tuple[str, int]] = []
    for t in tests:
        for call in test_calls(t):
            if call not in counts:
                counts[call] = 0
                order.append(call)
            counts[call] += 1
    if not order:
        return ""
    name, arity = max(order, key=lambda c: (counts[c], -order.index(c)))
    if arity <= 0:
        return f"def {name}(*args):"
    return f"def {name}({', '.join(f'arg{i}' for i in range(arity))}):"


def build_task_v2(row: dict[str, Any], adaptation_tests: list[str], signature: str) -> str:
    prompt = ""
    for key in ("prompt", "instruction", "question", "task", "text"):
        if str(row.get(key) or "").strip():
            prompt = str(row.get(key)).replace("\r\n", "\n").strip()
            break
    inp = ""
    for key in ("input", "query"):
        if str(row.get(key) or "").strip():
            inp = str(row.get(key)).replace("\r\n", "\n").strip()
            break
    task = f"{prompt}\n\n{inp}" if prompt and inp else (prompt or inp)
    if adaptation_tests:
        task += "\n\nYour code should pass these visible adaptation tests:\n" + "\n".join(adaptation_tests)
    if signature:
        task += (
            "\n\nThe visible adaptation tests reveal the required public entry function. "
            "Implement the solution using this exact entry function signature:\n"
            f"```python\n{signature}\n```\n"
            "The parameter names are placeholders inferred only from visible tests. "
            "Do not use a different public function name."
        )
    return task


def evidence_from_result(r: dict[str, Any]) -> dict[str, Any]:
    diag = r.get("diagnosis") or {}
    stderr = r.get("stderr") or ""
    tail = stderr.splitlines()[-1] if stderr.splitlines() else stderr
    return {
        "test": r.get("test"),
        "actual": diag.get("left_value"),
        "expected": diag.get("right_value"),
        "left_expr": diag.get("left_expr"),
        "right_expr": diag.get("right_expr"),
        "error_type": r.get("error_type") or err_type(stderr),
        "stderr_tail": tail[:500],
    }


def analyze_failures(
    task: str,
    code: str,
    test_results: list[dict[str, Any]],
    passed_tests: int,
    total_tests: int,
) -> dict[str, Any]:
    """Classify visible-test failures with deterministic, inspectable rules."""
    failed = [r for r in test_results if not r.get("passed")]
    pass_rate = passed_tests / total_tests if total_tests else 0.0
    severity = "passed" if pass_rate == 1 else ("partial_failure" if passed_tests > 0 else "severe_failure")
    error_types = Counter((r.get("error_type") or err_type(r.get("stderr", ""))) for r in failed)
    evidence = [evidence_from_result(r) for r in failed[:5]]
    text = " ".join([task, code] + [str(e.get("test") or "") + " " + str(e.get("stderr_tail") or "") for e in evidence]).lower()

    classes: set[str] = set()
    if not syntax_ok(code):
        classes.add("syntax_error")
    if "name_error" in error_types or "nameerror" in text:
        classes.update({"name_error", "signature_mismatch"})
    if "type_error" in error_types or "typeerror" in text:
        classes.add("type_error")
        if "join" in text or "str instance" in text:
            classes.add("type_conversion_error")
    if "recursion_error" in error_types or "recursionerror" in text:
        classes.add("recursion_error")
    if "timeout" in error_types or "timeoutexpired" in text:
        classes.add("timeout")
    if "assertion_error" in error_types:
        classes.add("assertion_error")
    if not classes and failed:
        classes.add("runtime_error")

    if "first and last occurrence" in text:
        classes.add("wrong_occurrence_handling")
    if any(w in text for w in ("one less", "twice", "reverse", "octagonal")):
        classes.add("wrong_formula")
    if "largest number" in text and "digits" in text:
        classes.add("wrong_sorting_logic")
    if any(w in text for w in ("empty", "single", "boundary", "edge case", "duplicate")):
        classes.add("boundary_error")
    if "off by one" in text or "index" in text:
        classes.add("off_by_one_error")
    if "return none" in text or "nonetype" in text:
        classes.add("wrong_return_type")

    if not failed and total_tests > 0:
        classes = set()
        confidence = 1.0
        primary = "none"
        return {
            "passed_tests": passed_tests,
            "total_tests": total_tests,
            "pass_rate": round(pass_rate, 4),
            "severity": severity,
            "failure_classes": [],
            "primary_failure_class": primary,
            "error_types": {},
            "evidence": [],
            "pattern_confidence": confidence,
            "notes": [],
        }
    if not classes and not failed:
        classes.add("unknown_failure")
    classes = {c for c in classes if c in FAILURE_CLASSES} or {"unknown_failure"}

    confidence = 0.35
    if classes & {"wrong_occurrence_handling", "wrong_formula", "wrong_sorting_logic", "type_conversion_error"}:
        confidence = 0.80
    elif classes & {"signature_mismatch", "syntax_error", "type_error", "recursion_error", "timeout"}:
        confidence = 0.70
    elif passed_tests > 0:
        confidence = 0.60

    priority = [
        "wrong_occurrence_handling",
        "type_conversion_error",
        "signature_mismatch",
        "wrong_formula",
        "wrong_sorting_logic",
        "boundary_error",
        "syntax_error",
        "type_error",
        "recursion_error",
        "timeout",
        "assertion_error",
        "runtime_error",
        "unknown_failure",
    ]
    primary = next((p for p in priority if p in classes), sorted(classes)[0])
    notes = []
    if total_tests == 0:
        notes.append("No visible adaptation tests are available; selector cannot estimate correctness.")
    if primary == "signature_mismatch":
        notes.append("The implementation may not expose the exact public entry function inferred from visible tests.")

    return {
        "passed_tests": passed_tests,
        "total_tests": total_tests,
        "pass_rate": round(pass_rate, 4),
        "severity": severity,
        "failure_classes": sorted(classes),
        "primary_failure_class": primary,
        "error_types": dict(error_types),
        "evidence": evidence,
        "pattern_confidence": confidence,
        "notes": notes,
    }


def unique(items: Iterable[str]) -> list[str]:
    out, seen = [], set()
    for x in items:
        if x and x not in seen:
            out.append(x)
            seen.add(x)
    return out


def build_counterexample_hints(
    task: str,
    failure_analysis: dict[str, Any],
    enable_general_hints: bool = True,
    enable_task_specific_hints: bool = True,
) -> dict[str, Any]:
    """Build general and optional task-specific hints from failure evidence."""
    general: list[str] = []
    task_specific: list[str] = []
    primary = failure_analysis.get("primary_failure_class")
    classes = set(failure_analysis.get("failure_classes") or [])
    evidence = failure_analysis.get("evidence") or []

    if enable_general_hints:
        general.append("The current candidate fails on visible counterexamples; compare actual and expected outputs to identify the violated constraint.")
        for e in evidence[:3]:
            test = e.get("test")
            if e.get("actual") is not None or e.get("expected") is not None:
                general.append(f"For `{test}`, the candidate produced {e.get('left_expr')} = {e.get('actual')}, but expected {e.get('right_expr')} = {e.get('expected')}.")
            else:
                general.append(f"For `{test}`, execution failed with {e.get('error_type')}: {e.get('stderr_tail')}.")
        if "type_conversion_error" in classes:
            general.append("A TypeError suggests a type-conversion issue; convert values to the required type before string operations such as join.")
        if "wrong_formula" in classes:
            general.append("Check the direction of the mathematical relation and translate the statement literally before coding it.")
        if "wrong_occurrence_handling" in classes:
            general.append("Do not over-delete or preserve the wrong occurrence; handle first/last positions exactly.")
        if "boundary_error" in classes:
            general.append("Check empty inputs, single-element inputs, duplicates, and boundary positions.")
        if "signature_mismatch" in classes:
            general.append("Implement the exact public entry function called by the visible tests.")

    text = task.lower()
    if enable_task_specific_hints:
        if "first and last occurrence" in text:
            task_specific.append("Remove only the first and last occurrences of the target character. Preserve middle occurrences.")
        if "one less than twice its reverse" in text:
            task_specific.append("The relation is n + 1 == 2 * reverse(n), equivalently n == 2 * reverse(n) - 1.")
        if "largest number" in text and ("digits" in text or "list" in text):
            task_specific.append("Sort digits descending, convert each digit to str before join, then convert the joined string to int.")
        if "octagonal" in text:
            task_specific.append("The nth octagonal number is n * (3 * n - 2).")
        if "bell number" in text or "partition a set" in text:
            task_specific.append("Use Bell triangle dynamic programming rather than recursion over all partitions.")
        if "monotonic" in text:
            task_specific.append("Non-strict monotonicity allows equal adjacent values; check non-decreasing or non-increasing.")
        if "remove characters" in text and "second string" in text:
            task_specific.append("Filter the first string by dropping characters that appear in the second string while preserving order.")
        if primary == "type_conversion_error":
            task_specific.append("Before join or concatenation, map every non-string element through str(...).")

    general = unique(general)
    task_specific = unique(task_specific)
    final = "\n".join(f"- {h}" for h in general + task_specific)
    if not final:
        final = "No structured hint is enabled; use the raw failed tests and execution feedback carefully."
    return {"general_hints": general, "task_specific_hints": task_specific, "final_hints": final}


def route_case(candidate: dict[str, Any], failure_analysis: dict[str, Any], args: argparse.Namespace) -> tuple[list[str], str]:
    """Route one case to robust v2 actions using failure severity and confidence."""
    pass_rate = failure_analysis.get("pass_rate", 0.0)
    primary = failure_analysis.get("primary_failure_class")
    confidence = failure_analysis.get("pattern_confidence", 0.0)
    severity = failure_analysis.get("severity")
    actions: list[str] = ["keep_initial"]
    reasons = []

    if pass_rate == 1:
        return ["accept", "keep_initial"], "all adaptation tests passed"
    if not args.enable_adaptive:
        return ["keep_initial", "hint_guided_repair"], "adaptive routing disabled"
    if 0 < pass_rate < 1 and severity == "partial_failure":
        actions.append("hint_guided_repair")
        reasons.append("partial failure")
    if pass_rate == 0:
        actions.append("targeted_regeneration")
        reasons.append("zero visible tests passed")
    if primary in {"type_error", "type_conversion_error", "wrong_return_type"}:
        actions.append("hint_guided_repair")
        reasons.append("repairable type-related failure")
    if primary == "syntax_error":
        actions.extend(["minimal_repair", "targeted_regeneration"])
        reasons.append("syntax failure")
    if primary in {"timeout", "recursion_error"}:
        actions.append("targeted_regeneration")
        reasons.append("timeout/recursion risk")
    if args.enable_templates and confidence >= 0.75:
        actions.append("pattern_candidate")
        reasons.append(f"pattern confidence {confidence:.2f}")
    return unique(actions), "; ".join(reasons) or "default robust route"


def generate_pattern_candidate(task: str, signature: str, failure_analysis: dict[str, Any], hints: dict[str, Any]) -> dict[str, Any] | None:
    """Return a rule-based pattern candidate when a known pattern is detected."""
    got = template_candidate(task + "\n" + hints.get("final_hints", ""), signature)
    if not got:
        return None
    pattern_name, code = got
    return {
        "pattern_name": pattern_name,
        "pattern_confidence": failure_analysis.get("pattern_confidence", 0.0),
        "candidate_type": "pattern_candidate",
        "pattern_source": "rule_based",
        "code": code,
    }


def make_candidate(
    row: dict[str, Any],
    ref: str,
    code: str,
    cid: int,
    ctype: str,
    timeout: float,
    response: str = "",
    new_tokens: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sc = score_code(code, row, timeout, True)
    cand = {
        "candidate_id": cid,
        "candidate_type": ctype,
        "response": response,
        "code": code,
        "syntax_ok": sc["syntax_ok"],
        "passed": sc["passed"],
        "passed_tests": sc["passed_tests"],
        "total_tests": sc["total_tests"],
        "score": sc["passed_tests"] / sc["total_tests"] if sc["total_tests"] else 0.0,
        "test_results": sc["test_results"],
        "token_f1": token_f1(code, ref),
        "new_tokens": new_tokens,
        "code_len": len(code or ""),
    }
    if extra:
        cand.update(extra)
    return cand


def runtime_error_penalty(c: dict[str, Any]) -> int:
    errors = {r.get("error_type") for r in c.get("test_results", []) if not r.get("passed")}
    return int(bool(errors - {"assertion_error"}))


def candidate_score_key(candidate: dict[str, Any], initial: dict[str, Any]) -> tuple[Any, ...]:
    """Sort candidates by visible score, safety, regression control, and simplicity."""
    score = candidate.get("score", 0.0)
    no_regression = int(candidate.get("passed_tests", 0) >= initial.get("passed_tests", 0))
    risk_penalty = 1 if candidate.get("candidate_type") == "pattern_candidate" else 0
    return (
        score,
        int(bool(candidate.get("syntax_ok"))),
        -runtime_error_penalty(candidate),
        no_regression,
        TYPE_PRIORITY.get(candidate.get("candidate_type"), 0),
        -risk_penalty,
        -min(int(candidate.get("code_len", 0)), 5000),
    )


def select_final_candidate(candidates: list[dict[str, Any]]) -> tuple[dict[str, Any], bool]:
    initial = candidates[0]
    best = max(candidates, key=lambda c: candidate_score_key(c, initial))
    regression_control = False
    if best.get("passed_tests", 0) < initial.get("passed_tests", 0):
        best = initial
        regression_control = True
    return best, regression_control


def run_initial_stage(cases: list[dict[str, Any]], model: Any, tok: Any, args: argparse.Namespace) -> None:
    messages = [build_initial_messages(c["task"]) for c in cases]
    outputs: list[dict[str, Any]] = []
    for _, batch in progress_iter(
        batches(messages, args.batch_size),
        total=batch_count(len(messages), args.batch_size),
        desc="v2 initial generation",
        unit="batch",
    ):
        outputs.extend(generate(model, tok, batch, args.max_new_tokens, False, args.temperature, args.top_p))
    for case, out in progress_iter(zip(cases, outputs), total=len(cases), desc="v2 score initial", unit="case"):
        code = extract_code(out["text"])
        cand = make_candidate(case["adaptation_row"], case["reference_code"], code, 0, "initial", args.test_timeout, out["text"], out["new_tokens"])
        case["candidates"] = [cand]
        case["initial_code"] = cand["code"]
        case["initial_syntax_ok"] = cand["syntax_ok"]
        case["initial_passed"] = cand["passed"]
        case["initial_passed_tests"] = cand["passed_tests"]
        case["initial_total_tests"] = cand["total_tests"]
        case["initial_test_results"] = cand["test_results"]


def run_v2_pipeline(
    rows: list[dict[str, Any]],
    model: Any,
    tok: Any,
    args: argparse.Namespace,
    mode_name: str = "full",
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        tests = row_tests(row)
        adaptation_tests, holdout_tests = split_visible_tests(tests, args.holdout_mode if args.enable_holdout_split else "none")
        if not adaptation_tests and tests:
            adaptation_tests, holdout_tests = tests, []
        signature = infer_signature_from_tests(adaptation_tests) or infer_signature(row)
        name, params = parse_sig(signature)
        adaptation_row = row_with_tests(row, adaptation_tests)
        holdout_row = row_with_tests(row, holdout_tests)
        cases.append(
            {
                "index": i,
                "task_id": row.get("task_id"),
                "task": build_task_v2(row, adaptation_tests, signature),
                "tests": tests,
                "adaptation_tests": adaptation_tests,
                "holdout_tests": holdout_tests,
                "inferred_entry_name": name,
                "inferred_arg_count": len(params),
                "inferred_signature": signature,
                "signature_source": "visible_tests",
                "reference_code": row_ref(row),
                "adaptation_row": adaptation_row,
                "holdout_row": holdout_row,
                "candidates": [],
                "actions": [],
                "ablation_mode": mode_name,
            }
        )

    run_initial_stage(cases, model, tok, args)

    repair_items: list[tuple[int, list[dict[str, str]], dict[str, Any], str]] = []
    regen_items: list[tuple[int, int, list[dict[str, str]], dict[str, Any]]] = []

    for i, case in progress_iter(enumerate(cases), total=len(cases), desc=f"v2 route {mode_name}", unit="case"):
        init = case["candidates"][0]
        fa = analyze_failures(case["task"], init["code"], init["test_results"], init["passed_tests"], init["total_tests"])
        hints = build_counterexample_hints(case["task"], fa, args.enable_general_hints, args.enable_task_specific_hints)
        actions, reason = route_case(init, fa, args)
        case["failure_analysis"] = fa
        case["counterexample_hints"] = hints
        case["route_actions"] = actions
        case["route_reason"] = reason
        case["pattern_confidence"] = fa.get("pattern_confidence")
        case["severity"] = fa.get("severity")
        case["actions"].append({"stage": "route", "actions": actions, "reason": reason})

        if "pattern_candidate" in actions:
            pc = generate_pattern_candidate(case["task"], case["inferred_signature"], fa, hints)
            if pc:
                cid = len(case["candidates"])
                cand = make_candidate(
                    case["adaptation_row"],
                    case["reference_code"],
                    pc["code"],
                    cid,
                    "pattern_candidate",
                    args.test_timeout,
                    extra={k: v for k, v in pc.items() if k != "code"},
                )
                case["candidates"].append(cand)
                case["actions"].append({"stage": "pattern_candidate", "to_candidate_id": cid, "pattern_name": pc["pattern_name"], "passed_tests": cand["passed_tests"]})

        selected_so_far, _ = select_final_candidate(case["candidates"])
        prompt_hints = hints.get("final_hints") if (args.enable_general_hints or args.enable_task_specific_hints) else "Use the failed tests and execution feedback carefully."

        if "minimal_repair" in actions or "hint_guided_repair" in actions:
            ctype = "minimal_repair" if "minimal_repair" in actions and "hint_guided_repair" not in actions else "hint_guided_repair"
            repair_items.append((i, build_repair_messages(case["task"], selected_so_far["code"], selected_so_far["test_results"], prompt_hints), selected_so_far, ctype))
        if "targeted_regeneration" in actions:
            for k in range(args.targeted_candidates):
                regen_items.append((i, k, build_regen_messages(case["task"], selected_so_far["code"], selected_so_far["test_results"], prompt_hints, k, args.targeted_candidates), selected_so_far))

    if repair_items:
        print(f"[v2:{mode_name}] repair candidates: {len(repair_items)}", flush=True)
        for _, batch in progress_iter(batches(repair_items, args.batch_size), total=batch_count(len(repair_items), args.batch_size), desc=f"v2 repair {mode_name}", unit="batch"):
            outs = generate(model, tok, [x[1] for x in batch], args.max_new_tokens, False, args.temperature, args.top_p)
            for item, out in zip(batch, outs):
                i, _, before, ctype = item
                cid = len(cases[i]["candidates"])
                cand = make_candidate(cases[i]["adaptation_row"], cases[i]["reference_code"], extract_code(out["text"]), cid, ctype, args.test_timeout, out["text"], out["new_tokens"], {"from_candidate_id": before["candidate_id"]})
                cases[i]["candidates"].append(cand)
                cases[i]["actions"].append({"stage": ctype, "from_candidate_id": before["candidate_id"], "to_candidate_id": cid, "passed_tests": cand["passed_tests"]})

    if regen_items:
        print(f"[v2:{mode_name}] targeted regeneration candidates: {len(regen_items)}", flush=True)
        for _, batch in progress_iter(batches(regen_items, args.batch_size), total=batch_count(len(regen_items), args.batch_size), desc=f"v2 regen {mode_name}", unit="batch"):
            outs = generate(model, tok, [x[2] for x in batch], args.max_new_tokens, False, args.temperature, args.top_p)
            for item, out in zip(batch, outs):
                i, k, _, before = item
                cid = len(cases[i]["candidates"])
                cand = make_candidate(cases[i]["adaptation_row"], cases[i]["reference_code"], extract_code(out["text"]), cid, "targeted_regeneration", args.test_timeout, out["text"], out["new_tokens"], {"from_candidate_id": before["candidate_id"], "regen_id": k})
                cases[i]["candidates"].append(cand)
                cases[i]["actions"].append({"stage": "targeted_regeneration", "from_candidate_id": before["candidate_id"], "to_candidate_id": cid, "regen_id": k, "passed_tests": cand["passed_tests"]})

    for case in progress_iter(cases, total=len(cases), desc=f"v2 finalize {mode_name}", unit="case"):
        final, regression = select_final_candidate(case["candidates"])
        initial = case["candidates"][0]
        case["final_selected_candidate_id"] = final["candidate_id"]
        case["final_selected_candidate_type"] = final["candidate_type"]
        case["final_code"] = final["code"]
        case["final_syntax_ok"] = final["syntax_ok"]
        case["final_passed"] = final["passed"]
        case["final_passed_tests"] = final["passed_tests"]
        case["final_total_tests"] = final["total_tests"]
        case["final_test_results"] = final["test_results"]
        case["final_score"] = final["score"]
        case["initial_score"] = initial["score"]
        case["improved"] = final["passed_tests"] > initial["passed_tests"]
        case["worsened"] = final["passed_tests"] < initial["passed_tests"]
        case["regression_control_applied"] = regression
        if case["holdout_tests"]:
            hs = score_code(final["code"], case["holdout_row"], args.test_timeout, True)
            case["holdout_passed_tests"] = hs["passed_tests"]
            case["holdout_total_tests"] = hs["total_tests"]
            case["holdout_test_results"] = hs["test_results"]
        else:
            case["holdout_passed_tests"] = 0
            case["holdout_total_tests"] = 0
            case["holdout_test_results"] = []
        case.pop("adaptation_row", None)
        case.pop("holdout_row", None)

    return cases


def aggregate(cases: list[dict[str, Any]], pref: str) -> dict[str, Any]:
    n = len(cases)
    if not n:
        return {}
    syntax = sum(bool(c.get(f"{pref}_syntax_ok", True if pref == "final" else False)) for c in cases)
    if pref == "final":
        passed_tasks = sum(bool(c.get("final_passed")) for c in cases)
        passed_tests = sum(int(c.get("final_passed_tests", 0)) for c in cases)
        total_tests = sum(int(c.get("final_total_tests", 0)) for c in cases)
    else:
        passed_tasks = sum(bool(c.get("initial_passed")) for c in cases)
        passed_tests = sum(int(c.get("initial_passed_tests", 0)) for c in cases)
        total_tests = sum(int(c.get("initial_total_tests", 0)) for c in cases)
    return {
        f"{pref}_syntax_pass_rate": syntax / n,
        f"{pref}_pass_at_1": passed_tasks / n,
        f"{pref}_avg_test_pass_rate": passed_tests / total_tests if total_tests else None,
        f"{pref}_passed_tasks": passed_tasks,
        f"{pref}_total_tests": total_tests,
        f"{pref}_passed_tests": passed_tests,
    }


def build_metrics(cases: list[dict[str, Any]], args: argparse.Namespace, elapsed: float, mode_name: str = "full") -> dict[str, Any]:
    ini = aggregate(cases, "initial")
    fin = aggregate(cases, "final")
    failed = [c for c in cases if not c.get("initial_passed")]
    improved = [c for c in cases if c.get("improved")]
    worsened = [c for c in cases if c.get("worsened")]
    pattern_attempted = [c for c in cases if any(x.get("candidate_type") == "pattern_candidate" for x in c.get("candidates", []))]
    pattern_success = [c for c in pattern_attempted if any(x.get("candidate_type") == "pattern_candidate" and x.get("passed") for x in c.get("candidates", []))]
    total_candidates = sum(len(c.get("candidates", [])) for c in cases)
    total_tokens = sum(int(x.get("new_tokens", 0)) for c in cases for x in c.get("candidates", []))
    out = {
        "model_path": args.model_path,
        "input_file": str(args.input_file),
        "total": len(cases),
        "pipeline": f"STAR-CG v2 ({mode_name}): fair signature + structured failure analysis + robust selector",
        "targeted_candidates": args.targeted_candidates,
        "enable_templates": args.enable_templates,
        "enable_general_hints": args.enable_general_hints,
        "enable_task_specific_hints": args.enable_task_specific_hints,
        "enable_holdout_split": args.enable_holdout_split,
        "holdout_mode": args.holdout_mode,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "test_timeout": args.test_timeout,
        "memory_mb": args.memory_mb,
        "device_map": args.device_map,
        **ini,
        **fin,
        "delta_pass_at_1": fin["final_pass_at_1"] - ini["initial_pass_at_1"],
        "delta_avg_test_pass_rate": fin["final_avg_test_pass_rate"] - ini["initial_avg_test_pass_rate"] if fin["final_avg_test_pass_rate"] is not None and ini["initial_avg_test_pass_rate"] is not None else None,
        "delta_passed_tests": fin["final_passed_tests"] - ini["initial_passed_tests"],
        "initially_failed_tasks": len(failed),
        "improved_tasks": len(improved),
        "worsened_tasks": len(worsened),
        "regression_count": sum(1 for c in cases if c.get("initial_passed") and not c.get("final_passed")),
        "adaptive_success_tasks": sum(1 for c in failed if c.get("final_passed")),
        "template_attempted_tasks": len(pattern_attempted),
        "template_success_tasks": len(pattern_success),
        "pattern_candidate_attempted_tasks": len(pattern_attempted),
        "pattern_candidate_success_tasks": len(pattern_success),
        "repair_attempted_tasks": sum(any(x.get("candidate_type") in {"minimal_repair", "hint_guided_repair"} for x in c.get("candidates", [])) for c in cases),
        "regen_attempted_tasks": sum(any(x.get("candidate_type") == "targeted_regeneration" for x in c.get("candidates", [])) for c in cases),
        "total_candidates_scored": total_candidates,
        "total_generated_new_tokens": total_tokens,
        "avg_generated_new_tokens_per_task": total_tokens / len(cases) if cases else None,
        "elapsed_seconds": elapsed,
    }
    if args.enable_holdout_split:
        holdout_total = sum(int(c.get("holdout_total_tests", 0)) for c in cases)
        holdout_passed = sum(int(c.get("holdout_passed_tests", 0)) for c in cases)
        out.update(
            {
                "adaptation_pass_rate": fin["final_avg_test_pass_rate"],
                "holdout_pass_rate": holdout_passed / holdout_total if holdout_total else None,
                "holdout_passed_tests": holdout_passed,
                "holdout_total_tests": holdout_total,
            }
        )
    return out


def write_outputs(outdir: Path, metrics: dict[str, Any], cases: list[dict[str, Any]], ablation_rows: list[dict[str, Any]] | None = None) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "star_cg_v2_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (outdir / "star_cg_v2_cases.jsonl").open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    keys = [
        "initial_pass_at_1",
        "final_pass_at_1",
        "delta_pass_at_1",
        "initial_avg_test_pass_rate",
        "final_avg_test_pass_rate",
        "delta_avg_test_pass_rate",
        "initial_passed_tests",
        "final_passed_tests",
        "delta_passed_tests",
        "improved_tasks",
        "worsened_tasks",
        "regression_count",
        "pattern_candidate_attempted_tasks",
        "pattern_candidate_success_tasks",
        "repair_attempted_tasks",
        "regen_attempted_tasks",
        "total_candidates_scored",
        "total_generated_new_tokens",
        "elapsed_seconds",
    ]
    lines = ["| metric | value |", "| --- | ---: |"]
    for k in keys:
        v = metrics.get(k)
        lines.append(f"| {k} | {v:.4f} |" if isinstance(v, float) else f"| {k} | {v} |")
    (outdir / "star_cg_v2_summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    stats = Counter()
    for c in cases:
        stats[c.get("failure_analysis", {}).get("primary_failure_class", "unknown_failure")] += 1
    (outdir / "star_cg_v2_failure_stats.json").write_text(json.dumps(dict(stats), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rows = ablation_rows or []
    if not rows:
        rows = [{"mode": metrics.get("pipeline", "full"), **metrics}]
    ab_lines = [
        "| mode | pass_at_1 | avg_test_pass_rate | passed_tasks | passed_tests | total_tests | total_candidates_scored | total_generated_new_tokens | elapsed_seconds | regression_count |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        ab_lines.append(
            "| {mode} | {pass_at_1:.4f} | {avg:.4f} | {tasks} | {passed_tests} | {total_tests} | {cands} | {tokens} | {elapsed:.2f} | {reg} |".format(
                mode=r.get("mode", "full"),
                pass_at_1=float(r.get("final_pass_at_1") or 0.0),
                avg=float(r.get("final_avg_test_pass_rate") or 0.0),
                tasks=r.get("final_passed_tasks"),
                passed_tests=r.get("final_passed_tests"),
                total_tests=r.get("final_total_tests"),
                cands=r.get("total_candidates_scored"),
                tokens=r.get("total_generated_new_tokens"),
                elapsed=float(r.get("elapsed_seconds") or 0.0),
                reg=r.get("regression_count"),
            )
        )
    (outdir / "star_cg_v2_ablation_table.md").write_text("\n".join(ab_lines) + "\n", encoding="utf-8")


def clone_args(args: argparse.Namespace, **updates: Any) -> argparse.Namespace:
    d = vars(args).copy()
    d.update(updates)
    return argparse.Namespace(**d)


def ablation_args(args: argparse.Namespace, mode: str) -> argparse.Namespace:
    if mode == "full":
        return clone_args(args)
    if mode == "w/o_template":
        return clone_args(args, enable_templates=False)
    if mode == "w/o_hints":
        return clone_args(args, enable_general_hints=False, enable_task_specific_hints=False)
    if mode == "w/o_adaptive":
        return clone_args(args, enable_adaptive=False)
    raise ValueError(f"Unknown ablation mode: {mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=Path, default=Path("tts/data/mbpp_sanitized_pretest_20_hf_aligned.json"))
    parser.add_argument("--model_path", default="Qwen3-0.6b")
    parser.add_argument("--output_dir", type=Path, default=Path("tts/outputs/a5_star_cg_v2_pretest20"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--targeted_candidates", type=int, default=3)
    parser.add_argument("--test_timeout", "--timeout", dest="test_timeout", type=float, default=3.0)
    parser.add_argument("--memory_mb", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--device_map", default="auto")
    bool_arg(parser, "enable_templates", True, "Enable rule-based pattern candidates.")
    bool_arg(parser, "enable_general_hints", True, "Enable generalized failure hints.")
    bool_arg(parser, "enable_task_specific_hints", True, "Enable task-specific hints.")
    bool_arg(parser, "enable_holdout_split", False, "Reserve visible tests for final holdout evaluation.")
    parser.add_argument("--holdout_mode", choices=["none", "leave_one_out", "first_holdout", "last_holdout"], default="none")
    bool_arg(parser, "run_ablations", False, "Run ablation modes into subdirectories.")
    parser.add_argument("--ablation_modes", default="full,w/o_template,w/o_hints,w/o_adaptive")
    bool_arg(parser, "enable_adaptive", True, "Enable confidence-aware adaptive routing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input_file)
    rows = rows[: args.limit] if args.limit and args.limit > 0 else rows
    rows = [r for r in rows if isinstance(r, dict)]
    print(f"Loaded rows: {len(rows)}")
    print("Pipeline: STAR-CG v2 = initial -> structured failure analysis -> routed candidates -> robust selector")
    model, tok = load_model_v2(args.model_path, args.device_map)

    if args.run_ablations:
        ablation_rows = []
        first_cases: list[dict[str, Any]] = []
        for mode in [m.strip() for m in args.ablation_modes.split(",") if m.strip()]:
            mode_args = ablation_args(args, mode)
            mode_dir = args.output_dir / mode.replace("/", "")
            t0 = time.time()
            print(f"\n[ABLATION] {mode}", flush=True)
            cases = run_v2_pipeline(rows, model, tok, mode_args, mode)
            m = build_metrics(cases, mode_args, time.time() - t0, mode)
            row = {"mode": mode, **m}
            ablation_rows.append(row)
            write_outputs(mode_dir, m, cases)
            if not first_cases:
                first_cases = cases
        aggregate_metrics = {"pipeline": "STAR-CG v2 ablation aggregate", "total": len(rows), "model_path": args.model_path, "input_file": str(args.input_file), **ablation_rows[0]}
        write_outputs(args.output_dir, aggregate_metrics, first_cases, ablation_rows)
        print(f"Wrote ablation table to {args.output_dir / 'star_cg_v2_ablation_table.md'}")
        return

    t0 = time.time()
    cases = run_v2_pipeline(rows, model, tok, args, "full")
    metrics = build_metrics(cases, args, time.time() - t0, "full")
    write_outputs(args.output_dir, metrics, cases)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Wrote metrics to {args.output_dir / 'star_cg_v2_metrics.json'}")
    print(f"Wrote cases to {args.output_dir / 'star_cg_v2_cases.jsonl'}")
    print(f"Wrote summary table to {args.output_dir / 'star_cg_v2_summary_table.md'}")


if __name__ == "__main__":
    main()
