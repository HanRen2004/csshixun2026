"""在正式实验前检查数据、模型、依赖和实验矩阵覆盖情况。"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from common import MODULE_ROOT, PROJECT_ROOT, dataset_spec, load_rows, load_yaml, resolve_project_path, write_json


MODEL_ORDER = ("base", "sft", "dpo", "kto", "simpo", "gspo", "grpo", "dapo", "qwen3")


def has_value(value: Any) -> bool:
    """Handle strings, lists and NumPy arrays without ambiguous truth checks."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    try:
        return len(value) > 0
    except TypeError:
        return True


def read_env_file(path: Path) -> dict[str, str]:
    """解析项目生成的简单 KEY=VALUE 文件，不执行其中的 Shell 表达式。"""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if value.startswith(("'", '"')) and value.endswith(value[0]):
            value = value[1:-1]
        # configure_models.py 会生成 ${VAR:-default}；这里只提取 default，不使用 eval/source。
        default_match = re.fullmatch(r"\$\{[A-Za-z_][A-Za-z0-9_]*:-(.*)\}", value)
        if default_match:
            value = default_match.group(1).replace("\\$", "$")
            value = value.replace('\\"', '"').replace("\\`", "`").replace("\\\\", "\\")
        if "${" not in value:
            values[key.strip()] = value
    return values


def check_dataset(alias: str, config_path: str) -> dict[str, Any]:
    """检查数据文件存在性、样本数量以及任务类型所需的最小字段。"""
    spec = dataset_spec(alias, config_path)
    report: dict[str, Any] = {
        "alias": alias, "task_type": spec["task_type"], "path": str(spec["resolved_path"]),
        "exists": spec["resolved_path"].exists(), "expected_rows": spec.get("size"),
    }
    if not report["exists"]:
        report.update({"valid": False, "error": "file missing"})
        return report
    try:
        rows = load_rows(spec["resolved_path"])
        task_type = spec["task_type"]
        missing = 0
        # 这里只做 schema 级预检，具体测试语义仍由各任务 evaluator 判断。
        for row in rows:
            if task_type == "python_code_generation":
                valid = (has_value(row.get("prompt")) or has_value(row.get("instruction"))) and (
                    has_value(row.get("test_list")) or has_value(row.get("tests"))
                )
            elif task_type == "java_code_generation":
                valid = has_value(row.get("prompt")) and has_value(row.get("tests"))
            else:
                valid = has_value(row.get("question")) and (
                    has_value(row.get("final_answer")) or has_value(row.get("answer"))
                )
            missing += int(not valid)
        report.update({"actual_rows": len(rows), "invalid_rows": missing, "valid": bool(rows) and missing == 0})
    except Exception as exc:
        report.update({"valid": False, "error": f"{type(exc).__name__}: {exc}"})
    return report


def checkpoint_files(path: Path) -> dict[str, bool]:
    """检查 HuggingFace checkpoint 的配置、分词器和权重文件是否齐全。"""
    return {
        "config": (path / "config.json").exists(),
        "tokenizer": any((path / name).exists() for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json")),
        "weights": any(path.glob("*.safetensors")) or any(path.glob("*.bin")) or any(path.glob("*.index.json")),
    }


def resolve_model(alias: str, spec: dict[str, Any], env_file: dict[str, str]) -> dict[str, Any]:
    """合并进程环境、models.env 和注册表默认路径，生成模型状态记录。"""
    env_name = spec["env"]
    configured = os.environ.get(env_name, "").strip() or env_file.get(env_name, "").strip() or str(spec.get("path") or "").strip()
    path = resolve_project_path(configured) if configured else None
    exists = bool(path and path.is_dir())
    files = checkpoint_files(path) if exists and path else {"config": False, "tokenizer": False, "weights": False}
    return {
        "alias": alias, "env": env_name, "configured": configured, "path": str(path) if path else "",
        "source": spec.get("source", ""), "exists": exists, "files": files,
        "valid": exists and all(files.values()), "tokenizer_load": "not_checked", "model_load": "not_checked",
    }


def load_check(models: list[dict[str, Any]], *, tokenizers: bool, weights: bool) -> None:
    """可选地执行真实 tokenizer/权重加载；默认预检不会占用大量内存。"""
    if not tokenizers and not weights:
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer
    for item in models:
        if not item["valid"]:
            continue
        try:
            AutoTokenizer.from_pretrained(item["path"], trust_remote_code=True, local_files_only=True)
            item["tokenizer_load"] = "ok"
        except Exception as exc:
            item["tokenizer_load"] = f"failed: {type(exc).__name__}: {exc}"
            continue
        if weights:
            # CPU 加载用于验证文件兼容性；逐个释放，避免多个 checkpoint 同时驻留。
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    item["path"], trust_remote_code=True, local_files_only=True,
                    torch_dtype="auto", device_map="cpu",
                )
                item["model_load"] = "ok"
                del model
                gc.collect()
            except Exception as exc:
                item["model_load"] = f"failed: {type(exc).__name__}: {exc}"


def dependency_report() -> dict[str, Any]:
    """收集 Python、CUDA、Java 与关键第三方库的可用状态。"""
    result: dict[str, Any] = {"python": sys.version.split()[0]}
    for package in ("torch", "transformers", "pandas", "pyarrow", "yaml", "tqdm"):
        try:
            module = importlib.import_module(package)
            result[package] = getattr(module, "__version__", "installed")
        except Exception as exc:
            result[package] = f"missing: {exc}"
    try:
        import torch
        result["cuda_available"] = torch.cuda.is_available()
        result["cuda_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    except Exception:
        result["cuda_available"] = False
        result["cuda_device"] = ""
    result["java"] = shutil.which("java") or ""
    result["javac"] = shutil.which("javac") or ""
    jar = resolve_project_path(os.environ.get("JAVA_CLASSPATH", "a5_module/vendor/javatuples-1.2.jar"))
    result["java_classpath"] = str(jar)
    result["java_classpath_exists"] = jar.exists()
    return result


def coverage_report(manifest: dict[str, Any], model_status: dict[str, bool]) -> dict[str, Any]:
    """统计实验清单中总组合数以及当前模型资产可运行的组合数。"""
    output: dict[str, Any] = {}
    total = runnable = 0
    for table_id, table in manifest["tables"].items():
        combinations = len(table["datasets"]) * len(table["methods"]) * len(table["models"])
        available_models = [alias for alias in table["models"] if model_status.get(alias, False)]
        ready = len(table["datasets"]) * len(table["methods"]) * len(available_models)
        output[table_id] = {
            "total_combinations": combinations, "runnable_combinations": ready,
            "available_models": available_models,
            "missing_models": [alias for alias in table["models"] if alias not in available_models],
        }
        total += combinations
        runnable += ready
    output["total"] = {"all": total, "runnable": runnable, "blocked": total - runnable}
    return output


def main() -> None:
    """执行完整预检、落盘 JSON 报告，并以非零退出码报告阻塞项。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets_config", default="a5_module/configs/datasets.yaml")
    parser.add_argument("--models_registry", default="a5_module/configs/models.yaml")
    parser.add_argument("--models_env", default="a5_module/configs/models.env")
    parser.add_argument("--manifest", default="a5_module/configs/experiment_manifest.yaml")
    parser.add_argument("--load_tokenizers", action="store_true")
    parser.add_argument("--load_models", action="store_true")
    parser.add_argument("--require_all_models", action="store_true")
    parser.add_argument("--output", default="a5_module/results/preflight/preflight_report.json")
    args = parser.parse_args()

    datasets_config = load_yaml(args.datasets_config)
    datasets = [check_dataset(alias, args.datasets_config) for alias in datasets_config["datasets"]]
    registry = load_yaml(args.models_registry)
    env_file = read_env_file(resolve_project_path(args.models_env))
    models = [resolve_model(alias, registry["models"][alias], env_file) for alias in MODEL_ORDER]
    load_check(models, tokenizers=args.load_tokenizers or args.load_models, weights=args.load_models)
    status = {item["alias"]: bool(item["valid"]) for item in models}
    report = {
        "project_root": str(PROJECT_ROOT), "dependencies": dependency_report(),
        "datasets": datasets, "models": models,
        "coverage": coverage_report(load_yaml(args.manifest), status),
    }
    write_json(resolve_project_path(args.output), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))

    # 将报告写出后再失败，便于 CI 或服务器日志保留完整诊断证据。
    failures = [item["alias"] for item in datasets if not item["valid"]]
    failures += [item["alias"] for item in models if item["valid"] and str(item["tokenizer_load"]).startswith("failed")]
    failures += [item["alias"] for item in models if item["valid"] and str(item["model_load"]).startswith("failed")]
    if args.require_all_models:
        failures += [item["alias"] for item in models if not item["valid"]]
    if failures:
        raise SystemExit(f"Preflight failures: {', '.join(sorted(set(failures)))}")


if __name__ == "__main__":
    main()
