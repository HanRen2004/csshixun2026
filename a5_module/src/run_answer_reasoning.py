"""在 GSM8K/CRUXEval-X 上运行答案推理 baseline 与 STAR-CG 变体。

所有方法共用一个答案归一化器和评测器，差异只发生在候选生成、反馈和选择，
从而使跨方法比较可审计。
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from tqdm import tqdm

from common import PROJECT_ROOT, dataset_spec, limit_rows, load_rows, write_json, write_jsonl

sys.path.insert(0, str(PROJECT_ROOT / "tts"))
from a5_advanced_reasoning import generate_batch, load_model_and_tokenizer  # noqa: E402


METHODS = (
    "direct", "cot", "reflexion", "best_of_n", "self_consistency", "tts_budgeted",
    "adaptive", "star_cg_v1", "star_cg_v2", "star_cg_v21",
)


def extract_marked_answer(text: str) -> str:
    """优先抽取约定的 Final answer/Answer/#### 标记，缺失时取最后一行。"""
    patterns = (
        r"(?is)final\s+answer\s*:\s*(.+)",
        r"(?is)answer\s*:\s*(.+)",
        r"(?is)####\s*(.+)",
    )
    for pattern in patterns:
        matches = re.findall(pattern, text)
        if matches:
            return matches[-1].strip().splitlines()[0].strip().strip("`")
    return text.strip().splitlines()[-1].strip().strip("`") if text.strip() else ""


def normalize_number(value: str) -> str:
    """去除货币符号和千位分隔符，并将数值规范为稳定字符串。"""
    value = extract_marked_answer(value).replace(",", "").replace("$", "").strip()
    matches = re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", value)
    if not matches:
        return value.lower()
    number = float(matches[-1])
    return str(int(number)) if number.is_integer() else format(number, ".12g")


def normalize_literal(value: str) -> str:
    """安全解析 Python literal；无法解析时退化为空白规范化文本。"""
    value = extract_marked_answer(value).strip().rstrip(".")
    try:
        return repr(ast.literal_eval(value))
    except (SyntaxError, ValueError):
        return re.sub(r"\s+", " ", value)


def normalize(value: str, answer_type: str) -> str:
    """根据数据集配置选择数值或 literal 归一化规则。"""
    return normalize_number(value) if answer_type == "number" else normalize_literal(value)


def base_messages(question: str, *, reason: bool) -> list[dict[str, str]]:
    """构造初始回答 Prompt，并统一最终答案输出协议。"""
    instruction = (
        "Solve the problem carefully. Show concise reasoning, then end with exactly "
        "`Final answer: <answer>`."
        if reason
        else "Return the answer directly and end with exactly `Final answer: <answer>`."
    )
    return [
        {"role": "system", "content": "You are a precise reasoning assistant. Follow the requested output contract."},
        {"role": "user", "content": f"{instruction}\n\nProblem:\n{question}"},
    ]


def feedback_messages(question: str, response: str, mode: str) -> list[dict[str, str]]:
    """按 Reflexion/STAR-CG 版本构造证据强度不同的复核 Prompt。"""
    if mode == "reflexion":
        request = "Reflect on the proposed solution, locate any arithmetic or execution error, and produce a corrected answer."
    elif mode == "v1":
        request = "Try to construct a counterexample or independent check. Revise the answer if the check fails."
    elif mode == "v2":
        request = (
            "Perform structured failure analysis: classify the likely error, cite the decisive calculation or execution step, "
            "then independently recompute and answer."
        )
    else:
        request = (
            "Act as a conservative verifier. Do not change a sound answer merely for style. Recompute independently, "
            "change it only when concrete evidence identifies an error, and return the final answer."
        )
    return [
        {"role": "system", "content": "You verify reasoning using evidence and must end with `Final answer: <answer>`."},
        {"role": "user", "content": f"Problem:\n{question}\n\nProposed solution:\n{response}\n\n{request}"},
    ]


def generate(model: Any, tokenizer: Any, messages: list[dict[str, str]], args: argparse.Namespace, *, sample: bool) -> dict[str, Any]:
    """调用共享批生成器生成单个候选，并保留新增 Token 成本。"""
    result = generate_batch(
        model, tokenizer, [messages], args.max_new_tokens, sample,
        args.temperature if sample else 0.0, args.top_p,
    )[0]
    return {"response": result.text, "new_tokens": result.new_tokens}


def select(candidates: list[dict[str, Any]], answer_type: str, *, conservative: bool) -> dict[str, Any]:
    """按归一化答案多数投票；保守模式下同票优先保留 initial。"""
    normalized = [normalize(item["response"], answer_type) for item in candidates]
    counts = Counter(normalized)
    winner, _ = counts.most_common(1)[0]
    # v2.1 在多数答案未否定 initial 时不做无收益替换，以控制可见集回退。
    if conservative and normalized[0] == winner:
        index = 0
    else:
        index = next(i for i, value in enumerate(normalized) if value == winner)
    selected = dict(candidates[index])
    selected["normalized_answer"] = normalized[index]
    selected["vote_count"] = counts[winner]
    selected["candidate_count"] = len(candidates)
    return selected


def run_case(row: dict[str, Any], model: Any, tokenizer: Any, args: argparse.Namespace, answer_type: str) -> dict[str, Any]:
    """执行单题的生成、可选扩展、候选选择和最终答案评分。"""
    question = str(row.get("question") or row.get("prompt") or row.get("instruction") or "")
    reference = str(row.get("final_answer") or row.get("answer") or "")
    initial = generate(model, tokenizer, base_messages(question, reason=args.method != "direct"), args, sample=False)
    initial["candidate_type"] = "initial"
    candidates = [initial]

    # 宽搜索方法通过随机采样扩大覆盖，TTS-Budgeted 再对暂定赢家做一次修复。
    if args.method in {"best_of_n", "self_consistency", "tts_budgeted"}:
        for _ in range(max(1, args.num_candidates) - 1):
            item = generate(model, tokenizer, base_messages(question, reason=True), args, sample=True)
            item["candidate_type"] = "sample"
            candidates.append(item)
        if args.method == "tts_budgeted":
            provisional = select(candidates, answer_type, conservative=False)
            item = generate(model, tokenizer, feedback_messages(question, provisional["response"], "reflexion"), args, sample=False)
            item["candidate_type"] = "budgeted_repair"
            candidates.append(item)
    # 反馈型方法围绕 initial 复核；v2/v2.1 额外加入独立重生成以避免局部最优。
    elif args.method in {"reflexion", "star_cg_v1", "star_cg_v2", "star_cg_v21"}:
        mode = {"reflexion": "reflexion", "star_cg_v1": "v1", "star_cg_v2": "v2", "star_cg_v21": "v21"}[args.method]
        item = generate(model, tokenizer, feedback_messages(question, initial["response"], mode), args, sample=False)
        item["candidate_type"] = "repair" if mode == "reflexion" else f"{mode}_verified"
        candidates.append(item)
        if args.method in {"star_cg_v2", "star_cg_v21"}:
            regen = generate(model, tokenizer, base_messages(question, reason=True), args, sample=True)
            regen["candidate_type"] = "independent_regen"
            candidates.append(regen)
    # Adaptive 仅在初始答案与验证答案冲突时增加第三个候选，节省无效预算。
    elif args.method == "adaptive":
        check = generate(model, tokenizer, feedback_messages(question, initial["response"], "v21"), args, sample=False)
        check["candidate_type"] = "adaptive_verify"
        candidates.append(check)
        if normalize(initial["response"], answer_type) != normalize(check["response"], answer_type):
            regen = generate(model, tokenizer, base_messages(question, reason=True), args, sample=True)
            regen["candidate_type"] = "adaptive_regen"
            candidates.append(regen)

    selected = select(candidates, answer_type, conservative=args.method == "star_cg_v21")
    gold = normalize(reference, answer_type)
    return {
        "id": row.get("id") or row.get("task_id"),
        "question": question,
        "reference_answer": reference,
        "normalized_reference": gold,
        "prediction": selected["normalized_answer"],
        "correct": selected["normalized_answer"] == gold,
        "selected_candidate_type": selected["candidate_type"],
        "consistent": len({normalize(c["response"], answer_type) for c in candidates}) == 1,
        "new_tokens": sum(int(c["new_tokens"]) for c in candidates),
        "candidates": candidates,
    }


def parse_args() -> argparse.Namespace:
    """解析答案推理实验参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--datasets_config", default="a5_module/configs/datasets.yaml")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num_candidates", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    """运行完整数据集并写出逐题预测、失败样本、指标和运行配置。"""
    args = parse_args()
    spec = dataset_spec(args.dataset, args.datasets_config)
    if spec["task_type"] != "answer_reasoning":
        raise SystemExit(f"Dataset {args.dataset} is not an answer-reasoning dataset.")
    rows = limit_rows(load_rows(spec["resolved_path"]), args.limit or int(spec.get("size", 0)))
    args.output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    print(f"[A5 Answer] dataset={args.dataset} method={args.method} rows={len(rows)} model={args.model_path}")
    if args.dry_run:
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    started = time.perf_counter()
    cases = [run_case(row, model, tokenizer, args, spec.get("answer_type", "text")) for row in tqdm(rows, desc=args.method)]
    elapsed = time.perf_counter() - started
    correct = sum(bool(case["correct"]) for case in cases)
    metrics = {
        "dataset": args.dataset, "model_path": args.model_path, "method": args.method,
        "total": len(cases), "accuracy": correct / len(cases) if cases else 0.0,
        "correct": correct, "consistency_rate": sum(c["consistent"] for c in cases) / len(cases) if cases else 0.0,
        "total_generated_new_tokens": sum(c["new_tokens"] for c in cases),
        "avg_generated_new_tokens": sum(c["new_tokens"] for c in cases) / len(cases) if cases else 0.0,
        "elapsed_seconds": elapsed, "avg_seconds_per_case": elapsed / len(cases) if cases else 0.0,
    }
    write_jsonl(args.output_dir / "predictions.jsonl", cases)
    write_jsonl(args.output_dir / "failed_cases.jsonl", (case for case in cases if not case["correct"]))
    write_json(args.output_dir / "metrics.json", metrics)
    write_json(args.output_dir / "run_config.json", vars(args) | {"output_dir": str(args.output_dir)})
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
