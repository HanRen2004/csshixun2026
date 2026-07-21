"""将一种 Python 代码生成方法分发到 A5 内置推理引擎。

适配器先把 MBPP/HumanEval+ 样本归一为统一可执行测试结构，再调用
``a5_module/src/engines`` 下的自包含实现，保证不同方法共用输入与评测口径。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from common import PROJECT_ROOT, dataset_spec, limit_rows, load_rows, shell_join, write_json, write_jsonl


METHODS = (
    "direct",
    "cot",
    "reflexion",
    "best_of_n",
    "self_consistency",
    "tts_budgeted",
    "adaptive",
    "star_cg_v1",
    "star_cg_v2",
    "star_cg_v21",
)

ENGINE_ROOT = Path(__file__).resolve().parent / "engines"


def as_list(value: Any) -> list[str]:
    """把标量、列表或 NumPy/Pandas 数组安全转换为非空字符串列表。"""
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)] if str(value).strip() else []


def normalize_row(row: dict[str, Any], index: int) -> dict[str, Any]:
    """兼容 MBPP/HumanEval+ 字段差异，生成旧引擎可直接读取的统一样本。"""
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    tests = as_list(row.get("test_list")) or as_list(row.get("tests"))
    challenge = as_list(row.get("challenge_test_list"))
    imports = as_list(row.get("test_imports"))
    setup = str(row.get("test_setup_code") or row.get("setup_code") or metadata.get("test_setup_code") or "")
    prompt = str(row.get("prompt") or row.get("instruction") or row.get("question") or row.get("task") or "")
    # reference 仅随归一化记录保存供离线分析，推理引擎不会把它写入 Prompt。
    reference = str(
        row.get("output")
        or row.get("reference_solution")
        or row.get("canonical_solution")
        or row.get("code")
        or ""
    )
    return {
        "task_id": row.get("task_id") or row.get("id") or index,
        "prompt": prompt,
        "instruction": prompt,
        "test_list": tests,
        "challenge_test_list": challenge,
        "test_imports": imports,
        "test_setup_code": setup,
        "entry_signature": row.get("entry_signature") or row.get("signature") or "",
        "output": reference,
    }


def build_command(args: argparse.Namespace, normalized: Path) -> list[str]:
    """把统一方法名映射到 advanced/adaptive/STAR-CG 对应引擎及参数。"""
    py = args.python_bin
    common = [
        "--input_file", str(normalized),
        "--model_path", args.model_path,
        "--output_dir", str(args.output_dir),
        "--limit", "0",
        "--batch_size", str(args.batch_size),
    ]
    # 课程 baseline 复用 advanced 引擎，仅通过 strategy 控制候选扩展方式。
    if args.method in {"direct", "cot", "reflexion", "best_of_n", "self_consistency", "tts_budgeted"}:
        strategy = {
            "direct": "single", "cot": "single", "reflexion": "repair", "best_of_n": "bon",
            "self_consistency": "self_consistency", "tts_budgeted": "bon_repair",
        }[args.method]
        return [
            py, str(ENGINE_ROOT / "a5_advanced_reasoning.py"), *common,
            "--strategies", strategy,
            "--num_candidates", str(args.num_candidates),
            "--max_new_tokens", str(args.max_new_tokens),
            "--repair_max_new_tokens", str(args.max_new_tokens),
            "--timeout", str(args.timeout),
        ]
    if args.method == "adaptive":
        return [
            py, str(ENGINE_ROOT / "a5_adaptive_reasoning.py"), *common,
            "--targeted_candidates", str(args.targeted_candidates),
            "--max_new_tokens", str(args.max_new_tokens),
            "--repair_max_new_tokens", str(args.max_new_tokens),
            "--regen_max_new_tokens", str(args.max_new_tokens),
            "--timeout", str(args.timeout),
        ]
    if args.method == "star_cg_v1":
        return [
            py, str(ENGINE_ROOT / "a5_star_cg_reasoning.py"), *common,
            "--targeted_candidates", str(args.targeted_candidates),
            "--max_new_tokens", str(args.max_new_tokens),
            "--repair_max_new_tokens", str(args.max_new_tokens),
            "--regen_max_new_tokens", str(args.max_new_tokens),
            "--timeout", str(args.timeout),
        ]
    # v2/v2.1 共享参数协议，便于在同一脚本矩阵中公平替换版本。
    script = "a5_star_cg_v2_reasoning.py" if args.method == "star_cg_v2" else "a5_star_cg_v21_reasoning.py"
    return [
        py, str(ENGINE_ROOT / script), *common,
        "--targeted_candidates", str(args.targeted_candidates),
        "--max_new_tokens", str(args.max_new_tokens),
        "--test_timeout", str(args.timeout),
        "--device_map", args.device_map,
        "--enable_templates", "true",
        "--enable_general_hints", "true",
        "--enable_task_specific_hints", "true",
        "--enable_holdout_split", "false",
        "--run_ablations", "false",
    ]


def standardize_metrics(args: argparse.Namespace) -> None:
    """Expose one predictable metrics.json regardless of the legacy runner used."""
    if args.method in {"direct", "cot", "reflexion", "best_of_n", "self_consistency", "tts_budgeted"}:
        strategy = {
            "direct": "single", "cot": "single", "reflexion": "repair", "best_of_n": "bon",
            "self_consistency": "self_consistency", "tts_budgeted": "bon_repair",
        }[args.method]
        source = args.output_dir / strategy / "metrics.json"
    elif args.method == "adaptive":
        source = args.output_dir / "adaptive_metrics.json"
    elif args.method == "star_cg_v1":
        source = args.output_dir / "star_cg_metrics.json"
    else:
        source = args.output_dir / "star_cg_v2_metrics.json"
    if not source.exists():
        raise FileNotFoundError(f"Runner completed but did not produce expected metrics: {source}")
    metrics = json.loads(source.read_text(encoding="utf-8"))
    metrics.update({"dataset": args.dataset, "model_path": args.model_path, "method": args.method})
    write_json(args.output_dir / "metrics.json", metrics)


def parse_args() -> argparse.Namespace:
    """解析 Python 代码生成统一入口参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--datasets_config", default="a5_module/configs/datasets.yaml")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_candidates", type=int, default=3)
    parser.add_argument("--targeted_candidates", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--python_bin", default=sys.executable)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    """归一化数据、调用指定引擎，并生成统一 ``metrics.json``。"""
    args = parse_args()
    spec = dataset_spec(args.dataset, args.datasets_config)
    if spec["task_type"] != "python_code_generation":
        raise SystemExit(f"Dataset {args.dataset} is not a Python code-generation dataset.")
    rows = limit_rows(load_rows(spec["resolved_path"]), args.limit)
    args.output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    normalized = args.output_dir / "normalized_input.jsonl"
    normalized_rows = [normalize_row(row, index) for index, row in enumerate(rows)]
    # 没有可执行测试就无法计算 Pass@1，正式运行前直接拒绝此类样本。
    if not all(row["test_list"] for row in normalized_rows):
        missing = sum(1 for row in normalized_rows if not row["test_list"])
        raise ValueError(f"{missing} rows have no executable tests; cannot run code metrics.")
    write_jsonl(normalized, normalized_rows)
    command = build_command(args, normalized)
    print(f"[A5 Python] dataset={args.dataset} method={args.method} rows={len(rows)}")
    print(shell_join(command))
    if args.dry_run:
        return
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    # 旧引擎使用不同指标文件名，执行成功后统一暴露给汇总脚本。
    standardize_metrics(args)


if __name__ == "__main__":
    main()
