"""面向 Python、Java 与答案推理数据集的 Tree of Thoughts 运行器。

搜索过程显式且可审计：扩展中间计划、让模型评估计划、保留有界 beam，
再为每个幸存计划生成最终候选，并使用任务对应的外部证据完成选择。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from tqdm import tqdm

from common import PROJECT_ROOT, dataset_spec, limit_rows, load_rows, write_json, write_jsonl
from run_answer_reasoning import normalize
from run_java_method import evaluate_java, extract_completion, quality as java_quality
from run_python_method import normalize_row

sys.path.insert(0, str(PROJECT_ROOT / "tts"))
import a5_advanced_reasoning as advanced  # noqa: E402


def batched_generate(
    model: Any,
    tokenizer: Any,
    messages: list[list[dict[str, str]]],
    args: argparse.Namespace,
    *,
    sample: bool,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    """按 ``batch_size`` 分块生成，统一返回文本与新增 Token。"""
    outputs: list[dict[str, Any]] = []
    for start in range(0, len(messages), args.batch_size):
        batch = advanced.generate_batch(
            model, tokenizer, messages[start : start + args.batch_size], max_new_tokens,
            sample, args.temperature if sample else 0.0, args.top_p,
        )
        outputs.extend({"text": item.text, "new_tokens": item.new_tokens} for item in batch)
    return outputs


def task_text(row: dict[str, Any], task_type: str) -> str:
    """为不同任务类型构造用于规划阶段的完整任务文本。"""
    if task_type == "python_code_generation":
        return advanced.build_task(row, include_tests=True, include_signature=True)
    return str(row.get("question") or row.get("prompt") or row.get("instruction") or "")


def expand_messages(task: str, current: str, depth: int, branch: int) -> list[dict[str, str]]:
    """要求模型从当前思路扩展一个不同分支，但暂不输出最终答案。"""
    prior = current or "No plan has been written yet."
    return [
        {"role": "system", "content": "You are exploring one branch in a Tree of Thoughts. Return a plan, not the final answer."},
        {"role": "user", "content": (
            f"Task:\n{task}\n\nCurrent plan:\n{prior}\n\n"
            f"At search depth {depth + 1}, extend branch {branch + 1} with a distinct, concrete reasoning plan. "
            "Check constraints, edge cases and likely failure points. Do not output final code or a final answer yet."
        )},
    ]


def score_messages(task: str, thought: str) -> list[dict[str, str]]:
    """构造计划价值评估 Prompt，强制以可解析分数结尾。"""
    return [
        {"role": "system", "content": "You are a strict Tree of Thoughts value function."},
        {"role": "user", "content": (
            f"Task:\n{task}\n\nCandidate plan:\n{thought}\n\n"
            "Score this plan from 0 to 10 for correctness, completeness, constraint coverage and executability. "
            "Penalize vague or circular plans. End with exactly `Score: <number>`."
        )},
    ]


def parse_score(text: str) -> float:
    """抽取并裁剪模型给出的 0--10 计划分数。"""
    matches = re.findall(r"(?i)score\s*:\s*(10(?:\.0+)?|[0-9](?:\.\d+)?)", text)
    if not matches:
        return 0.0
    return max(0.0, min(10.0, float(matches[-1])))


def final_messages(task: str, plan: str, task_type: str) -> list[dict[str, str]]:
    """把选中的计划转换为符合 Python/Java/答案输出协议的 Prompt。"""
    if task_type == "python_code_generation":
        contract = (
            "Follow the selected plan and return a complete executable Python solution. End with `Final code:` followed "
            "by exactly one Python code block. Do not include tests or example usage."
        )
    elif task_type == "java_code_generation":
        contract = (
            "Follow the selected plan and return only statements inside the requested Java method body. "
            "Do not repeat imports, class, signature or the closing method brace."
        )
    else:
        contract = "Follow the selected plan, solve the task, and end with exactly `Final answer: <answer>`."
    return [
        {"role": "system", "content": "You convert a selected reasoning plan into the final task output."},
        {"role": "user", "content": f"Task:\n{task}\n\nSelected plan:\n{plan}\n\n{contract}"},
    ]


def search_plans(task: str, model: Any, tokenizer: Any, args: argparse.Namespace) -> tuple[list[dict[str, Any]], int]:
    """执行逐层扩展、模型打分和 beam 剪枝，并累计搜索 Token。"""
    beams = [{"thought": "", "score": 0.0, "path": []}]
    generated_tokens = 0
    for depth in range(args.tree_depth):
        # 第一层使用 tree_width 探索，后续每个幸存节点按 branching_factor 扩展。
        branch_count = args.tree_width if depth == 0 else args.branching_factor
        requests: list[list[dict[str, str]]] = []
        parents: list[tuple[dict[str, Any], int]] = []
        for beam in beams:
            for branch in range(branch_count):
                requests.append(expand_messages(task, beam["thought"], depth, branch))
                parents.append((beam, branch))
        expansions = batched_generate(model, tokenizer, requests, args, sample=True, max_new_tokens=args.thought_tokens)
        score_requests = [score_messages(task, item["text"]) for item in expansions]
        scores = batched_generate(model, tokenizer, score_requests, args, sample=False, max_new_tokens=args.score_tokens)
        candidates: list[dict[str, Any]] = []
        for (parent, branch), expansion, score_output in zip(parents, expansions, scores):
            generated_tokens += int(expansion["new_tokens"]) + int(score_output["new_tokens"])
            value = parse_score(score_output["text"])
            candidates.append({
                "thought": expansion["text"].strip(),
                "score": value,
                "value_response": score_output["text"],
                "path": parent["path"] + [{"depth": depth + 1, "branch": branch + 1, "score": value}],
            })
        # 同分时偏向更简洁的计划，始终把活跃节点限制在 tree_width 内。
        beams = sorted(candidates, key=lambda item: (item["score"], -len(item["thought"])), reverse=True)[: args.tree_width]
    return beams, generated_tokens


def evaluate_candidate(row: dict[str, Any], response: str, plan: dict[str, Any], task_type: str, args: argparse.Namespace) -> dict[str, Any]:
    """使用任务对应的外部 evaluator 评估某个计划产生的最终候选。"""
    base = {"response": response, "plan": plan["thought"], "plan_score": plan["score"], "search_path": plan["path"]}
    if task_type == "python_code_generation":
        code = advanced.extract_final_code(advanced.strip_think_blocks(response))
        score = advanced.score_code(code, row, timeout=args.test_timeout, diagnose=True)
        return base | {"code": code, **score}
    if task_type == "java_code_generation":
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        completion = extract_completion(response, str(row["prompt"]), list(metadata.get("stop_tokens") or ["\n    }\n"]))
        return base | {"completion": completion, **evaluate_java(row, completion, args)}
    prediction = normalize(response, args.answer_type)
    return base | {"prediction": prediction}


def python_quality(candidate: dict[str, Any]) -> tuple[int, int, int, float, int]:
    """构造 Python 候选的执行优先词典序质量键。"""
    return (
        int(candidate.get("passed", False)), int(candidate.get("passed_tests", 0)),
        int(candidate.get("syntax_ok", False)), float(candidate.get("plan_score", 0.0)),
        -len(candidate.get("code", "")),
    )


def select_candidate(candidates: list[dict[str, Any]], task_type: str) -> dict[str, Any]:
    """代码任务按执行证据选择，答案任务按多数答案与计划分数组合选择。"""
    if task_type == "python_code_generation":
        return max(candidates, key=python_quality)
    if task_type == "java_code_generation":
        return max(candidates, key=lambda item: (*java_quality(item), float(item.get("plan_score", 0.0))))
    counts = Counter(item["prediction"] for item in candidates)
    return max(candidates, key=lambda item: (counts[item["prediction"]], item["plan_score"]))


def run_case(row: dict[str, Any], task_type: str, model: Any, tokenizer: Any, args: argparse.Namespace) -> dict[str, Any]:
    """完成单题计划搜索、最终生成、外部验证与选择。"""
    task = task_text(row, task_type)
    plans, search_tokens = search_plans(task, model, tokenizer, args)
    requests = [final_messages(task, plan["thought"], task_type) for plan in plans]
    outputs = batched_generate(model, tokenizer, requests, args, sample=False, max_new_tokens=args.max_new_tokens)
    candidates = [evaluate_candidate(row, output["text"], plan, task_type, args) for plan, output in zip(plans, outputs)]
    selected = select_candidate(candidates, task_type)
    total_tokens = search_tokens + sum(int(output["new_tokens"]) for output in outputs)
    case: dict[str, Any] = {
        "id": row.get("id") or row.get("task_id"), "selected": selected,
        "candidates": candidates, "search_beams": plans, "new_tokens": total_tokens,
    }
    if task_type == "answer_reasoning":
        reference = normalize(str(row.get("final_answer") or row.get("answer") or ""), args.answer_type)
        case.update({"prediction": selected["prediction"], "reference": reference, "correct": selected["prediction"] == reference})
    else:
        case.update({
            "passed": bool(selected.get("passed")), "passed_tests": int(selected.get("passed_tests", 0)),
            "total_tests": int(selected.get("total_tests", 0)),
        })
    return case


def aggregate(cases: list[dict[str, Any]], task_type: str, args: argparse.Namespace, elapsed: float) -> dict[str, Any]:
    """按任务类型汇总 Accuracy 或代码 Pass@1/部分测试通过率。"""
    base = {
        "dataset": args.dataset, "model_path": args.model_path, "method": "tree_of_thoughts",
        "total": len(cases), "tree_width": args.tree_width, "tree_depth": args.tree_depth,
        "branching_factor": args.branching_factor,
        "total_generated_new_tokens": sum(case["new_tokens"] for case in cases), "elapsed_seconds": elapsed,
    }
    if task_type == "answer_reasoning":
        correct = sum(case["correct"] for case in cases)
        return base | {"accuracy": correct / len(cases) if cases else 0.0, "correct": correct}
    total_tests = sum(case["total_tests"] for case in cases)
    passed_tests = sum(case["passed_tests"] for case in cases)
    result = base | {
        "pass_at_1": sum(case["passed"] for case in cases) / len(cases) if cases else 0.0,
        "avg_test_pass_rate": passed_tests / total_tests if total_tests else 0.0,
        "passed_tests": passed_tests, "total_tests": total_tests,
    }
    if task_type == "python_code_generation":
        result["syntax_pass_rate"] = sum(bool(case["selected"].get("syntax_ok")) for case in cases) / len(cases) if cases else 0.0
    else:
        result["compile_rate"] = sum(bool(case["selected"].get("compile_ok")) for case in cases) / len(cases) if cases else 0.0
    return result


def parse_args() -> argparse.Namespace:
    """解析 ToT 搜索预算、生成参数和任务评测参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--datasets_config", default="a5_module/configs/datasets.yaml")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--tree_width", type=int, default=3)
    parser.add_argument("--tree_depth", type=int, default=2)
    parser.add_argument("--branching_factor", type=int, default=2)
    parser.add_argument("--thought_tokens", type=int, default=256)
    parser.add_argument("--score_tokens", type=int, default=32)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--test_timeout", type=float, default=5.0)
    parser.add_argument("--compile_timeout", type=float, default=15.0)
    parser.add_argument("--java_classpath", default="")
    parser.add_argument("--javac_bin", default="javac")
    parser.add_argument("--java_bin", default="java")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    """加载数据与模型，运行显式树搜索并保存标准结果文件。"""
    args = parse_args()
    spec = dataset_spec(args.dataset, args.datasets_config)
    rows = limit_rows(load_rows(spec["resolved_path"]), args.limit or int(spec.get("size", 0)))
    task_type = spec["task_type"]
    if task_type == "python_code_generation":
        rows = [normalize_row(row, index) for index, row in enumerate(rows)]
    args.answer_type = spec.get("answer_type", "text")
    args.output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    print(f"[A5 ToT] dataset={args.dataset} task={task_type} rows={len(rows)} model={args.model_path}")
    if args.dry_run:
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = advanced.load_model_and_tokenizer(args.model_path)
    started = time.perf_counter()
    cases = [run_case(row, task_type, model, tokenizer, args) for row in tqdm(rows, desc="tree_of_thoughts")]
    metrics = aggregate(cases, task_type, args, time.perf_counter() - started)
    write_jsonl(args.output_dir / "predictions.jsonl", cases)
    write_jsonl(args.output_dir / "failed_cases.jsonl", (case for case in cases if not case.get("passed", case.get("correct", False))))
    write_json(args.output_dir / "metrics.json", metrics)
    serializable_args = vars(args) | {"output_dir": str(args.output_dir)}
    write_json(args.output_dir / "run_config.json", serializable_args)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
