#!/usr/bin/env python3
"""Unified small-scale runner for A5 dataset-extension experiments.

The runner intentionally starts narrow: math reasoning and Python MBPP-style
code generation. Existing STAR-CG scripts remain the recommended path for full
MBPP v2/v2.1 runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import yaml
except Exception as exc:  # pragma: no cover
    raise RuntimeError("PyYAML is required. Install with `pip install -r requirements-datasets.txt`.") from exc

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "tts"))

from a5_advanced_reasoning import (  # noqa: E402
    build_initial_messages,
    build_repair_messages,
    build_task,
    extract_final_code,
    generate_batch,
    load_model_and_tokenizer,
    score_code,
)
import a5_star_cg_v2_reasoning as star_v2  # noqa: E402


NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
FINAL_ANSWER_RE = re.compile(r"final answer\s*[:：]\s*(.+)", re.IGNORECASE | re.DOTALL)
THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def iter_progress(items: list[Any], desc: str):
    if tqdm is None:
        return items
    return tqdm(items, desc=desc, unit="case", dynamic_ncols=True)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Processed data file does not exist: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def strip_think(text: str) -> str:
    text = THINK_RE.sub("", str(text or ""))
    return re.sub(r"</?think>", "", text, flags=re.IGNORECASE).strip()


def normalize_answer(text: Any) -> str:
    s = str(text or "").strip()
    s = s.replace(",", "")
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(".")


def extract_math_answer(output: str) -> str:
    text = strip_think(output)
    m = FINAL_ANSWER_RE.search(text)
    if m:
        tail = m.group(1).strip().splitlines()[0]
        nums = NUMBER_RE.findall(tail)
        return normalize_answer(nums[-1] if nums else tail)
    nums = NUMBER_RE.findall(text)
    return normalize_answer(nums[-1] if nums else text.splitlines()[-1] if text.splitlines() else text)


def math_messages(question: str, method: str) -> list[dict[str, str]]:
    if method == "baseline_direct":
        instruction = "Solve the problem. Give only one line: Final answer: <answer>."
    else:
        instruction = (
            "Solve the problem step by step. Keep the reasoning concise. "
            "End with exactly one line: Final answer: <answer>."
        )
    return [
        {
            "role": "system",
            "content": "You are a careful math reasoning assistant. /no_think Do not output <think> blocks.",
        },
        {"role": "user", "content": f"{instruction}\n\nProblem:\n{question}\n/no_think"},
    ]


def math_star_verify_messages(question: str, initial_output: str, initial_answer: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a strict math verifier. /no_think Do not output <think> blocks. "
                "Check the solution arithmetically and correct it if needed."
            ),
        },
        {
            "role": "user",
            "content": (
                "Problem:\n"
                f"{question}\n\n"
                "Candidate solution:\n"
                f"{strip_think(initial_output)}\n\n"
                f"Candidate final answer: {initial_answer}\n\n"
                "Verify every arithmetic step. If the candidate is correct, repeat the same answer. "
                "If it is wrong, give the corrected answer. End with exactly one line:\n"
                "Final answer: <answer>\n/no_think"
            ),
        },
    ]


def math_star_regen_messages(question: str, initial_output: str, verified_answer: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a careful independent math solver. /no_think Do not output <think> blocks. "
                "Solve independently and be alert to arithmetic mistakes."
            ),
        },
        {
            "role": "user",
            "content": (
                "Problem:\n"
                f"{question}\n\n"
                "A previous attempt was:\n"
                f"{strip_think(initial_output)}\n\n"
                f"A verifier suggested final answer: {verified_answer}\n\n"
                "Now solve the problem independently. Keep the reasoning concise. "
                "End with exactly one line:\nFinal answer: <answer>\n/no_think"
            ),
        },
    ]


def select_math_star_answer(candidates: list[dict[str, Any]]) -> tuple[str, str]:
    answers = [normalize_answer(c.get("answer")) for c in candidates if normalize_answer(c.get("answer"))]
    if not answers:
        return "", "empty"
    counts = Counter(answers)
    answer, count = counts.most_common(1)[0]
    if count >= 2:
        return answer, "majority"
    for preferred in ("verified", "regen", "initial"):
        for cand in candidates:
            if cand.get("type") == preferred and normalize_answer(cand.get("answer")):
                return normalize_answer(cand.get("answer")), f"fallback_{preferred}"
    return answer, "fallback_first"


def run_math_star_cg_v21(rows: list[dict[str, Any]], model: Any, tok: Any, args: argparse.Namespace, config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gen_cfg = config.get("generation_config", {})
    max_new_tokens = args.max_new_tokens or int(gen_cfg.get("max_new_tokens", 512))
    temperature = args.temperature if args.temperature is not None else float(gen_cfg.get("temperature", 0.0))
    top_p = args.top_p if args.top_p is not None else float(gen_cfg.get("top_p", 0.9))
    do_sample = temperature > 0

    predictions: list[dict[str, Any]] = []
    total_tokens = 0
    total_time = 0.0

    for row in iter_progress(rows, f"{config['dataset_name']} {args.method}"):
        question = row["question"]
        t0 = time.time()

        initial = generate_batch(model, tok, [math_messages(question, "cot")], max_new_tokens, do_sample, temperature, top_p)[0]
        initial_answer = extract_math_answer(initial.text)

        verified = generate_batch(
            model,
            tok,
            [math_star_verify_messages(question, initial.text, initial_answer)],
            max_new_tokens,
            False,
            temperature,
            top_p,
        )[0]
        verified_answer = extract_math_answer(verified.text)

        regen = generate_batch(
            model,
            tok,
            [math_star_regen_messages(question, initial.text, verified_answer)],
            max_new_tokens,
            False,
            temperature,
            top_p,
        )[0]
        regen_answer = extract_math_answer(regen.text)

        candidates = [
            {"type": "initial", "answer": initial_answer, "raw_output": initial.text, "new_tokens": initial.new_tokens},
            {"type": "verified", "answer": verified_answer, "raw_output": verified.text, "new_tokens": verified.new_tokens},
            {"type": "regen", "answer": regen_answer, "raw_output": regen.text, "new_tokens": regen.new_tokens},
        ]
        selected_answer, selector_reason = select_math_star_answer(candidates)
        elapsed = time.time() - t0
        tokens = sum(int(c["new_tokens"]) for c in candidates)
        total_tokens += tokens
        total_time += elapsed
        gold = normalize_answer(row.get("final_answer"))

        predictions.append(
            {
                "id": row.get("id"),
                "dataset": row.get("dataset"),
                "task_type": row.get("task_type"),
                "method": args.method,
                "question": question,
                "gold_answer": row.get("final_answer"),
                "prediction": selected_answer,
                "correct": normalize_answer(selected_answer) == gold,
                "candidates": candidates,
                "selector_reason": selector_reason,
                "changed_by_verifier": normalize_answer(verified_answer) != normalize_answer(initial_answer),
                "changed_by_selector": normalize_answer(selected_answer) != normalize_answer(initial_answer),
                "elapsed_seconds": elapsed,
                "new_tokens": tokens,
            }
        )

    total = len(predictions)
    correct = sum(1 for p in predictions if p["correct"])
    initial_correct = sum(1 for p in predictions if normalize_answer(p["candidates"][0]["answer"]) == normalize_answer(p["gold_answer"]))
    verified_correct = sum(1 for p in predictions if normalize_answer(p["candidates"][1]["answer"]) == normalize_answer(p["gold_answer"]))
    regen_correct = sum(1 for p in predictions if normalize_answer(p["candidates"][2]["answer"]) == normalize_answer(p["gold_answer"]))
    metrics = {
        "dataset": config["dataset_name"],
        "task_type": "math_reasoning",
        "method": args.method,
        "pipeline": "Math-STAR-CG v2.1: CoT initial + verifier correction + independent regeneration + majority selector",
        "model_path": args.model_path,
        "limit": args.limit,
        "total": total,
        "accuracy": correct / total if total else None,
        "exact_match": correct / total if total else None,
        "correct": correct,
        "initial_accuracy": initial_correct / total if total else None,
        "verified_accuracy": verified_correct / total if total else None,
        "regen_accuracy": regen_correct / total if total else None,
        "changed_by_verifier": sum(1 for p in predictions if p["changed_by_verifier"]),
        "changed_by_selector": sum(1 for p in predictions if p["changed_by_selector"]),
        "consensus_rate": sum(1 for p in predictions if p["selector_reason"] == "majority") / total if total else None,
        "avg_tokens": total_tokens / total if total else 0.0,
        "avg_time": total_time / total if total else 0.0,
    }
    return predictions, metrics


def run_math(rows: list[dict[str, Any]], model: Any, tok: Any, args: argparse.Namespace, config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if args.method == "math_star_cg_v21":
        return run_math_star_cg_v21(rows, model, tok, args, config)

    gen_cfg = config.get("generation_config", {})
    num_samples = args.num_samples or int(gen_cfg.get("num_samples") or 1)
    if args.method == "self_consistency":
        num_samples = max(num_samples, 3)
    do_sample = args.method == "self_consistency" and num_samples > 1
    temperature = args.temperature if args.temperature is not None else (0.7 if do_sample else float(gen_cfg.get("temperature", 0.0)))
    top_p = args.top_p if args.top_p is not None else float(gen_cfg.get("top_p", 0.9))
    max_new_tokens = args.max_new_tokens or int(gen_cfg.get("max_new_tokens", 512))

    predictions: list[dict[str, Any]] = []
    total_tokens = 0
    total_time = 0.0

    for row in iter_progress(rows, f"{config['dataset_name']} {args.method}"):
        sample_outputs: list[dict[str, Any]] = []
        messages = [math_messages(row["question"], args.method) for _ in range(num_samples)]
        t0 = time.time()
        gens = generate_batch(model, tok, messages, max_new_tokens, do_sample, temperature, top_p)
        elapsed = time.time() - t0
        total_time += elapsed
        total_tokens += sum(g.new_tokens for g in gens)

        answers = []
        for g in gens:
            extracted = extract_math_answer(g.text)
            answers.append(extracted)
            sample_outputs.append({"raw_output": g.text, "extracted_answer": extracted, "new_tokens": g.new_tokens})

        vote = Counter(answers).most_common(1)[0][0] if answers else ""
        gold = normalize_answer(row.get("final_answer"))
        correct = normalize_answer(vote) == gold
        predictions.append(
            {
                "id": row.get("id"),
                "dataset": row.get("dataset"),
                "task_type": row.get("task_type"),
                "method": args.method,
                "question": row.get("question"),
                "gold_answer": row.get("final_answer"),
                "prediction": vote,
                "correct": correct,
                "samples": sample_outputs,
                "elapsed_seconds": elapsed,
            }
        )

    total = len(predictions)
    correct = sum(1 for p in predictions if p["correct"])
    metrics = {
        "dataset": config["dataset_name"],
        "task_type": "math_reasoning",
        "method": args.method,
        "model_path": args.model_path,
        "limit": args.limit,
        "total": total,
        "accuracy": correct / total if total else None,
        "exact_match": correct / total if total else None,
        "correct": correct,
        "avg_tokens": total_tokens / total if total else 0.0,
        "avg_time": total_time / total if total else 0.0,
    }
    return predictions, metrics


def unified_to_mbpp_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt": row.get("prompt", ""),
        "test_list": row.get("tests") or [],
        "challenge_test_list": [],
        "output": row.get("reference_solution", ""),
        "test_setup_code": row.get("metadata", {}).get("test_setup_code", ""),
        "entry_signature": row.get("signature", ""),
    }


def code_messages(row: dict[str, Any], method: str) -> list[dict[str, str]]:
    mbpp_row = unified_to_mbpp_row(row)
    if method == "baseline_direct":
        task = build_task(mbpp_row, include_tests=False, include_signature=False)
    else:
        task = build_task(mbpp_row, include_tests=False, include_signature=True)
    return build_initial_messages(task)


def run_code_generation(rows: list[dict[str, Any]], model: Any, tok: Any, args: argparse.Namespace, config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if config.get("language") != "python":
        raise NotImplementedError("The initial runner only supports Python code generation.")
    if args.method in {"star_cg_v2", "star_cg_v21"}:
        return run_star_cg(rows, model, tok, args, config)

    gen_cfg = config.get("generation_config", {})
    max_new_tokens = args.max_new_tokens or int(gen_cfg.get("max_new_tokens", 1024))
    temperature = args.temperature if args.temperature is not None else float(gen_cfg.get("temperature", 0.0))
    top_p = args.top_p if args.top_p is not None else float(gen_cfg.get("top_p", 0.9))
    do_sample = temperature > 0
    timeout = float(args.timeout or config.get("timeout") or 3.0)

    predictions: list[dict[str, Any]] = []
    total_tokens = 0
    total_time = 0.0

    for row in iter_progress(rows, f"{config['dataset_name']} {args.method}"):
        mbpp_row = unified_to_mbpp_row(row)
        t0 = time.time()
        gen = generate_batch(model, tok, [code_messages(row, args.method)], max_new_tokens, do_sample, temperature, top_p)[0]
        code = extract_final_code(gen.text)
        score = score_code(code, mbpp_row, timeout=timeout)
        final_code = code
        final_score = score
        repair_output = None
        repair_tokens = 0

        if args.method == "single_round_repair" and not score.get("passed"):
            task = build_task(mbpp_row, include_tests=True, include_signature=True)
            repair_messages = build_repair_messages(task, code, score.get("test_results", []))
            repair = generate_batch(model, tok, [repair_messages], max_new_tokens, False, temperature, top_p)[0]
            repair_code = extract_final_code(repair.text)
            repair_score = score_code(repair_code, mbpp_row, timeout=timeout)
            repair_output = repair.text
            repair_tokens = repair.new_tokens
            if int(repair_score.get("passed_tests", 0)) >= int(score.get("passed_tests", 0)):
                final_code = repair_code
                final_score = repair_score

        elapsed = time.time() - t0
        total_time += elapsed
        total_tokens += gen.new_tokens + repair_tokens
        predictions.append(
            {
                "id": row.get("id"),
                "dataset": row.get("dataset"),
                "task_type": row.get("task_type"),
                "language": row.get("language"),
                "method": args.method,
                "prompt": row.get("prompt"),
                "raw_output": gen.text,
                "extracted_code": code,
                "repair_output": repair_output,
                "final_code": final_code,
                "syntax_ok": bool(final_score.get("syntax_ok")),
                "passed": bool(final_score.get("passed")),
                "passed_tests": int(final_score.get("passed_tests", 0)),
                "total_tests": int(final_score.get("total_tests", 0)),
                "test_results": final_score.get("test_results", []),
                "new_tokens": gen.new_tokens + repair_tokens,
                "elapsed_seconds": elapsed,
            }
        )

    total = len(predictions)
    passed_tasks = sum(1 for p in predictions if p["passed"])
    syntax_ok = sum(1 for p in predictions if p["syntax_ok"])
    total_tests = sum(p["total_tests"] for p in predictions)
    passed_tests = sum(p["passed_tests"] for p in predictions)
    runtime_error_types = {
        "name_error",
        "type_error",
        "recursion_error",
        "zero_division_error",
        "index_error",
        "key_error",
        "runtime_error",
        "timeout",
    }
    runtime_errors = sum(
        1
        for p in predictions
        if any((r.get("error_type") or "") in runtime_error_types for r in p.get("test_results", []) if not r.get("passed"))
    )
    metrics = {
        "dataset": config["dataset_name"],
        "task_type": "code_generation",
        "language": "python",
        "method": args.method,
        "model_path": args.model_path,
        "limit": args.limit,
        "total": total,
        "pass_at_1": passed_tasks / total if total else None,
        "passed_tasks": passed_tasks,
        "syntax_pass_rate": syntax_ok / total if total else None,
        "test_pass_rate": passed_tests / total_tests if total_tests else None,
        "passed_tests": passed_tests,
        "total_tests": total_tests,
        "runtime_error_rate": runtime_errors / total if total else None,
        "avg_tokens": total_tokens / total if total else 0.0,
        "avg_time": total_time / total if total else 0.0,
    }
    return predictions, metrics


def star_args(args: argparse.Namespace, config: dict[str, Any]) -> argparse.Namespace:
    gen_cfg = config.get("generation_config", {})
    return argparse.Namespace(
        input_file=Path(config["processed_path"]),
        model_path=args.model_path,
        output_dir=args.output_dir,
        limit=args.limit,
        batch_size=args.batch_size,
        targeted_candidates=args.targeted_candidates,
        max_new_tokens=args.max_new_tokens or int(gen_cfg.get("max_new_tokens", 1024)),
        test_timeout=float(args.timeout or config.get("timeout") or 3.0),
        memory_mb=args.memory_mb,
        temperature=args.temperature if args.temperature is not None else float(gen_cfg.get("temperature", 0.0)),
        top_p=args.top_p if args.top_p is not None else float(gen_cfg.get("top_p", 0.9)),
        device_map=args.device_map,
        enable_templates=args.enable_templates,
        enable_general_hints=args.enable_general_hints,
        enable_task_specific_hints=args.enable_task_specific_hints,
        enable_adaptive=args.enable_adaptive,
        enable_holdout_split=False,
        holdout_mode="none",
        run_ablations=False,
        ablation_modes="full,w/o_template,w/o_hints,w/o_adaptive",
    )


def run_star_cg(rows: list[dict[str, Any]], model: Any, tok: Any, args: argparse.Namespace, config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    mbpp_rows = [unified_to_mbpp_row(row) for row in rows]
    sargs = star_args(args, config)
    t0 = time.time()
    if args.method == "star_cg_v21":
        import a5_star_cg_v21_reasoning as star_v21

        star_v21.patch_v2()
        cases, metrics = star_v21.run_once(mbpp_rows, model, tok, sargs, "full")
    else:
        cases = star_v2.run_v2_pipeline(mbpp_rows, model, tok, sargs, "full")
        metrics = star_v2.build_metrics(cases, sargs, time.time() - t0, "full")

    metrics.update(
        {
            "dataset": config["dataset_name"],
            "task_type": "code_generation",
            "language": "python",
            "method": args.method,
            "model_path": args.model_path,
            "limit": args.limit,
            "pass_at_1": metrics.get("final_pass_at_1"),
            "passed_tasks": metrics.get("final_passed_tasks"),
            "syntax_pass_rate": metrics.get("final_syntax_pass_rate"),
            "test_pass_rate": metrics.get("final_avg_test_pass_rate"),
            "passed_tests": metrics.get("final_passed_tests"),
            "total_tests": metrics.get("final_total_tests"),
            "runtime_error_rate": None,
            "avg_tokens": metrics.get("avg_generated_new_tokens_per_task"),
            "avg_time": (metrics.get("elapsed_seconds") / len(cases)) if cases else 0.0,
        }
    )
    for source, case in zip(rows, cases):
        case["id"] = source.get("id")
        case["dataset"] = source.get("dataset")
        case["task_type"] = source.get("task_type")
        case["language"] = source.get("language")
        case["method"] = args.method
    return cases, metrics


def write_outputs(outdir: Path, predictions: list[dict[str, Any]], metrics: dict[str, Any], args: argparse.Namespace, config: dict[str, Any]) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    write_jsonl(outdir / "predictions.jsonl", predictions)
    failed = [p for p in predictions if not prediction_success(p)]
    write_jsonl(outdir / "failed_cases.jsonl", failed)
    (outdir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    run_config = {"args": json_safe(vars(args)), "config": json_safe(config)}
    (outdir / "run_config.yaml").write_text(yaml.safe_dump(run_config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (outdir / "summary.md").write_text(summary_markdown(metrics), encoding="utf-8")


def prediction_success(prediction: dict[str, Any]) -> bool:
    if "correct" in prediction:
        return bool(prediction.get("correct"))
    if "passed" in prediction:
        return bool(prediction.get("passed"))
    if "final_passed" in prediction:
        return bool(prediction.get("final_passed"))
    return False


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [json_safe(v) for v in value]
    return value


def summary_markdown(metrics: dict[str, Any]) -> str:
    lines = ["# Experiment Summary", ""]
    for key, value in metrics.items():
        lines.append(f"- `{key}`: {value}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--model_path", default="Qwen3-0.6b")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--max_new_tokens", type=int, default=0)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top_p", type=float, default=None)
    p.add_argument("--num_samples", type=int, default=0)
    p.add_argument("--timeout", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--targeted_candidates", type=int, default=3)
    p.add_argument("--memory_mb", type=int, default=1024)
    p.add_argument("--device_map", default="auto")
    p.add_argument("--enable_templates", type=str2bool, default=True)
    p.add_argument("--enable_general_hints", type=str2bool, default=True)
    p.add_argument("--enable_task_specific_hints", type=str2bool, default=True)
    p.add_argument("--enable_adaptive", type=str2bool, default=True)
    return p.parse_args()


def str2bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    rows = load_jsonl(Path(config["processed_path"]))
    if args.limit and args.limit > 0:
        rows = rows[: args.limit]

    print(f"[A5 dataset] dataset={config['dataset_name']} task={config['task_type']} method={args.method}")
    print(f"[A5 dataset] rows={len(rows)} model={args.model_path} output={args.output_dir}")

    model, tok = load_model_and_tokenizer(args.model_path)
    if config["task_type"] == "math_reasoning":
        predictions, metrics = run_math(rows, model, tok, args, config)
    elif config["task_type"] == "code_generation":
        predictions, metrics = run_code_generation(rows, model, tok, args, config)
    else:
        raise NotImplementedError(f"Unsupported task type in initial runner: {config['task_type']}")
    write_outputs(args.output_dir, predictions, metrics, args, config)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Wrote results to {args.output_dir}")


if __name__ == "__main__":
    main()
