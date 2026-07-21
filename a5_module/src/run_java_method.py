"""使用真实 Java 编译与测试评估 MultiPL-E MBPP Java 上的 A5 方法。"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

from common import PROJECT_ROOT, dataset_spec, limit_rows, load_rows, write_json, write_jsonl

sys.path.insert(0, str(PROJECT_ROOT / "tts"))
from a5_advanced_reasoning import generate_batch, load_model_and_tokenizer  # noqa: E402


METHODS = (
    "direct", "reflexion", "best_of_n", "self_consistency", "tts_budgeted",
    "adaptive", "star_cg_v1", "star_cg_v2", "star_cg_v21",
)


def extract_completion(response: str, prompt: str, stop_tokens: list[str]) -> str:
    """从模型响应中提取数据集要求的 Java 方法体，而不是完整类。"""
    blocks = re.findall(r"```(?:java)?\s*(.*?)```", response, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[-1].strip() if blocks else response.strip()
    if prompt in code:
        code = code.split(prompt, 1)[1]
    # 模型偶尔返回完整 Problem 类；尽量从原始签名后截取方法体以恢复可评测输出。
    if "class Problem" in code:
        signature = prompt.rstrip().splitlines()[-1].strip()
        if signature in code:
            code = code.split(signature, 1)[1]
    for token in stop_tokens:
        if token and token in code:
            code = code.split(token, 1)[0]
    code = code.replace("```", "").strip()
    # 数据集会补齐方法右花括号和测试 harness，移除模型重复生成的多余闭合符号。
    while code.endswith("}") and code.count("{") < code.count("}"):
        code = code[:-1].rstrip()
    return code


def instrument_tests(test_suffix: str) -> tuple[str, int]:
    """把 Java assert 改写为逐测试点标记，保留部分通过率和错误类型。"""
    total = 0
    lines: list[str] = []
    for line in test_suffix.splitlines():
        stripped = line.strip()
        if stripped.startswith("assert(") and stripped.endswith(");"):
            expression = stripped[len("assert(") : -2]
            indent = line[: len(line) - len(line.lstrip())]
            lines.append(
                f'{indent}try {{ if ({expression}) {{ System.out.println("A5_PASS:{total}"); }} '
                f'else {{ System.out.println("A5_FAIL:{total}"); }} }} catch (Throwable t) '
                f'{{ System.out.println("A5_ERROR:{total}:" + t.getClass().getSimpleName()); }}'
            )
            total += 1
        else:
            lines.append(line)
    return "\n".join(lines) + "\n", total


def evaluate_java(row: dict[str, Any], completion: str, args: argparse.Namespace) -> dict[str, Any]:
    """在临时目录中编译并执行一个候选，返回结构化逐测试结果。"""
    tests = row.get("tests") or []
    suffix = "\n".join(str(item) for item in tests)
    instrumented, total = instrument_tests(suffix)
    source = str(row["prompt"]) + completion + "\n" + instrumented
    result = {
        "compile_ok": False, "passed": False, "passed_tests": 0,
        "total_tests": total, "test_vector": ["missing"] * total, "diagnostic": "",
    }
    # 每个候选使用独立临时目录，避免 class 文件和候选代码相互污染。
    with tempfile.TemporaryDirectory(prefix="a5_java_") as temp:
        temp_path = Path(temp)
        source_path = temp_path / "Problem.java"
        source_path.write_text(source, encoding="utf-8")
        classpath = os.pathsep.join(part for part in [str(temp_path), args.java_classpath] if part)
        # 编译和运行分别设置超时，防止异常候选阻塞整组实验。
        try:
            compiled = subprocess.run(
                [args.javac_bin, "-encoding", "UTF-8", "-cp", classpath, str(source_path)],
                capture_output=True, text=True, timeout=args.compile_timeout,
            )
        except subprocess.TimeoutExpired:
            result["diagnostic"] = "compile timeout"
            return result
        if compiled.returncode != 0:
            result["diagnostic"] = (compiled.stderr or compiled.stdout)[-4000:]
            return result
        result["compile_ok"] = True
        try:
            executed = subprocess.run(
                [args.java_bin, "-ea", "-cp", classpath, "Problem"],
                capture_output=True, text=True, timeout=args.test_timeout,
            )
            output = executed.stdout + "\n" + executed.stderr
            result["passed_tests"] = len(re.findall(r"(?m)^A5_PASS:\d+", output))
            vector = ["missing"] * total
            for status, index in re.findall(r"(?m)^A5_(PASS|FAIL|ERROR):(\d+)", output):
                if int(index) < total:
                    vector[int(index)] = status.lower()
            result["test_vector"] = vector
            result["passed"] = total > 0 and result["passed_tests"] == total and executed.returncode == 0
            result["diagnostic"] = "\n".join(line for line in output.splitlines() if "A5_FAIL:" in line or "A5_ERROR:" in line)[-4000:]
        except subprocess.TimeoutExpired:
            result["diagnostic"] = "test timeout"
    return result


def initial_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """构造只允许返回方法体语句的 Java 初始生成 Prompt。"""
    return [
        {"role": "system", "content": "You are a Java code-generation assistant. Return only compilable method-body code."},
        {"role": "user", "content": (
            "Complete the open Java method below. Return only statements inside the method: do not repeat imports, class, "
            "signature, or closing method brace.\n\n" + str(row["prompt"])
        )},
    ]


def repair_messages(row: dict[str, Any], completion: str, score: dict[str, Any], method: str) -> list[dict[str, str]]:
    """将编译/测试证据转换为不同方法强度的修复 Prompt。"""
    emphasis = {
        "reflexion": "Reflect on the compiler/test failure and repair the method body.",
        "star_cg_v1": "Use the failure as a counterexample, identify the violated condition, and repair the method body.",
        "star_cg_v2": "Classify the failure, identify the concrete root cause, and make the smallest evidence-based repair.",
        "star_cg_v21": "Conservatively repair only the demonstrated defect; preserve behavior already supported by tests.",
        "adaptive": "Use the observed failure to choose a targeted repair.",
    }[method]
    feedback = score.get("diagnostic") or f'{score["passed_tests"]}/{score["total_tests"]} visible tests passed.'
    return [
        {"role": "system", "content": "Return only the corrected Java method-body statements."},
        {"role": "user", "content": (
            f"{emphasis}\n\nOpen method:\n{row['prompt']}\n\nCurrent body:\n{completion}\n\nObserved feedback:\n{feedback}"
        )},
    ]


def generate(model: Any, tokenizer: Any, messages: list[dict[str, str]], args: argparse.Namespace, sample: bool) -> dict[str, Any]:
    """生成一个 Java 候选并记录新增 Token。"""
    item = generate_batch(model, tokenizer, [messages], args.max_new_tokens, sample, args.temperature if sample else 0.0, args.top_p)[0]
    return {"response": item.text, "new_tokens": item.new_tokens}


def make_candidate(row: dict[str, Any], generation: dict[str, Any], candidate_type: str, args: argparse.Namespace) -> dict[str, Any]:
    """完成“响应抽取—编译—测试”，形成可直接比较的候选记录。"""
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    completion = extract_completion(generation["response"], str(row["prompt"]), list(metadata.get("stop_tokens") or ["\n    }\n"]))
    return generation | {"candidate_type": candidate_type, "completion": completion} | evaluate_java(row, completion, args)


def quality(candidate: dict[str, Any]) -> tuple[int, int, int, int]:
    """按全通过、测试点、可编译和简洁性构造词典序质量键。"""
    return (
        int(candidate["passed"]), int(candidate["passed_tests"]), int(candidate["compile_ok"]), -len(candidate["completion"]),
    )


def select_java_candidate(candidates: list[dict[str, Any]], method: str) -> dict[str, Any]:
    """使用执行质量选择候选；Self-Consistency 先按测试向量多数表决。"""
    if method != "self_consistency":
        return max(candidates, key=quality)
    # Java 代码文本可能差异很大，测试行为向量比文本相似度更适合一致性分组。
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for candidate in candidates:
        groups.setdefault(tuple(candidate.get("test_vector") or []), []).append(candidate)
    majority = max(groups.values(), key=lambda group: (len(group), max(quality(item) for item in group)))
    return max(majority, key=quality)


def run_case(row: dict[str, Any], model: Any, tokenizer: Any, args: argparse.Namespace) -> dict[str, Any]:
    """按指定方法扩展单题候选，并使用同一 Java evaluator 选择最终结果。"""
    first = make_candidate(row, generate(model, tokenizer, initial_messages(row), args, False), "initial", args)
    candidates = [first]
    # 宽搜索、单轮反馈、自适应和 STAR-CG 分支只改变候选池，不改变评分器。
    if args.method in {"best_of_n", "self_consistency", "tts_budgeted"}:
        for _ in range(max(1, args.num_candidates) - 1):
            candidates.append(make_candidate(row, generate(model, tokenizer, initial_messages(row), args, True), "sample", args))
        if args.method == "tts_budgeted":
            provisional = max(candidates, key=quality)
            if not provisional["passed"]:
                generated = generate(model, tokenizer, repair_messages(row, provisional["completion"], provisional, "reflexion"), args, False)
                candidates.append(make_candidate(row, generated, "budgeted_repair", args))
    elif args.method in {"reflexion", "star_cg_v1"} and not first["passed"]:
        candidates.append(make_candidate(row, generate(model, tokenizer, repair_messages(row, first["completion"], first, args.method), args, False), "repair", args))
    elif args.method == "adaptive" and not first["passed"]:
        candidates.append(make_candidate(row, generate(model, tokenizer, repair_messages(row, first["completion"], first, "adaptive"), args, first["passed_tests"] == 0), "adaptive_repair", args))
    elif args.method in {"star_cg_v2", "star_cg_v21"} and not first["passed"]:
        repaired = make_candidate(row, generate(model, tokenizer, repair_messages(row, first["completion"], first, args.method), args, False), "structured_repair", args)
        candidates.append(repaired)
        if not repaired["passed"]:
            candidates.append(make_candidate(row, generate(model, tokenizer, initial_messages(row), args, True), "independent_regen", args))
    selected = select_java_candidate(candidates, args.method)
    return {
        "id": row.get("id"), "passed": selected["passed"], "compile_ok": selected["compile_ok"],
        "passed_tests": selected["passed_tests"], "total_tests": selected["total_tests"],
        "selected_candidate_type": selected["candidate_type"],
        "new_tokens": sum(int(item["new_tokens"]) for item in candidates), "candidates": candidates,
    }


def parse_args() -> argparse.Namespace:
    """解析 Java 生成、编译和执行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="multipl_e_java_100")
    parser.add_argument("--datasets_config", default="a5_module/configs/datasets.yaml")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num_candidates", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--compile_timeout", type=float, default=15.0)
    parser.add_argument("--test_timeout", type=float, default=5.0)
    parser.add_argument("--java_classpath", default=os.environ.get("JAVA_CLASSPATH", ""))
    parser.add_argument("--javac_bin", default="javac")
    parser.add_argument("--java_bin", default="java")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    """运行 Java 实验并写出逐题记录、失败案例和汇总指标。"""
    args = parse_args()
    spec = dataset_spec(args.dataset, args.datasets_config)
    if spec["task_type"] != "java_code_generation":
        raise SystemExit(f"Dataset {args.dataset} is not a Java code-generation dataset.")
    rows = limit_rows(load_rows(spec["resolved_path"]), args.limit or int(spec.get("size", 0)))
    args.output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    print(f"[A5 Java] dataset={args.dataset} method={args.method} rows={len(rows)} model={args.model_path}")
    if args.dry_run:
        return
    for binary in (args.javac_bin, args.java_bin):
        if shutil.which(binary) is None:
            raise SystemExit(f"Required Java executable not found: {binary}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    started = time.perf_counter()
    cases = [run_case(row, model, tokenizer, args) for row in tqdm(rows, desc=args.method)]
    elapsed = time.perf_counter() - started
    total_tests = sum(case["total_tests"] for case in cases)
    metrics = {
        "dataset": args.dataset, "model_path": args.model_path, "method": args.method, "total": len(cases),
        "pass_at_1": sum(case["passed"] for case in cases) / len(cases) if cases else 0.0,
        "compile_rate": sum(case["compile_ok"] for case in cases) / len(cases) if cases else 0.0,
        "avg_test_pass_rate": sum(case["passed_tests"] for case in cases) / total_tests if total_tests else 0.0,
        "passed_tests": sum(case["passed_tests"] for case in cases), "total_tests": total_tests,
        "total_generated_new_tokens": sum(case["new_tokens"] for case in cases), "elapsed_seconds": elapsed,
    }
    write_jsonl(args.output_dir / "predictions.jsonl", cases)
    write_jsonl(args.output_dir / "failed_cases.jsonl", (case for case in cases if not case["passed"]))
    write_json(args.output_dir / "metrics.json", metrics)
    write_json(args.output_dir / "run_config.json", vars(args) | {"output_dir": str(args.output_dir)})
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
