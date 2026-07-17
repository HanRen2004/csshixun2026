"""Shared CLI adapter used by the independently runnable method modules."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

MODULE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = MODULE_ROOT.parent
sys.path.insert(0, str(MODULE_ROOT / "src"))

from common import dataset_spec, shell_join  # noqa: E402


def parser_for(title: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--datasets_config", default="a5_module/configs/datasets.yaml")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_candidates", type=int, default=3)
    parser.add_argument("--targeted_candidates", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--tree_width", type=int, default=3)
    parser.add_argument("--tree_depth", type=int, default=2)
    parser.add_argument("--branching_factor", type=int, default=2)
    parser.add_argument("--java_classpath", default="")
    parser.add_argument("--dry_run", action="store_true")
    return parser


def build_command(method: str, args: argparse.Namespace) -> list[str]:
    spec = dataset_spec(args.dataset, args.datasets_config)
    task_type = spec["task_type"]
    common = [
        "--dataset", args.dataset, "--datasets_config", args.datasets_config,
        "--model_path", args.model_path, "--output_dir", args.output_dir,
        "--limit", str(args.limit), "--max_new_tokens", str(args.max_new_tokens),
    ]
    if method == "tree_of_thoughts":
        command = [
            sys.executable, str(MODULE_ROOT / "src/run_tree_of_thoughts.py"), *common,
            "--batch_size", str(args.batch_size), "--tree_width", str(args.tree_width),
            "--tree_depth", str(args.tree_depth), "--branching_factor", str(args.branching_factor),
            "--test_timeout", str(args.timeout), "--java_classpath", args.java_classpath,
        ]
    elif task_type == "python_code_generation":
        command = [
            sys.executable, str(MODULE_ROOT / "src/run_python_method.py"), *common,
            "--method", method, "--batch_size", str(args.batch_size),
            "--num_candidates", str(args.num_candidates), "--targeted_candidates", str(args.targeted_candidates),
            "--timeout", str(args.timeout), "--device_map", args.device_map,
        ]
    elif task_type == "answer_reasoning":
        command = [
            sys.executable, str(MODULE_ROOT / "src/run_answer_reasoning.py"), *common,
            "--method", method, "--num_candidates", str(args.num_candidates),
        ]
    elif task_type == "java_code_generation":
        if method == "cot":
            raise SystemExit("CoT is reported on answer-reasoning tasks; use direct/best_of_n/ToT for Java.")
        command = [
            sys.executable, str(MODULE_ROOT / "src/run_java_method.py"), *common,
            "--method", method, "--num_candidates", str(args.num_candidates),
            "--test_timeout", str(args.timeout), "--java_classpath", args.java_classpath,
        ]
    else:
        raise SystemExit(f"Unsupported task type: {task_type}")
    if args.dry_run:
        command.append("--dry_run")
    return command


def run_method(method: str, title: str, algorithm: dict[str, Any]) -> None:
    args = parser_for(title).parse_args()
    command = build_command(method, args)
    print(f"[METHOD] {title}")
    print(f"[ALGORITHM] stages={' -> '.join(algorithm['stages'])}; selector={algorithm['selector']}")
    print(shell_join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
