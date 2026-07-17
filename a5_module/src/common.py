"""Shared configuration and I/O helpers for the formal A5 experiment suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODULE_ROOT = PROJECT_ROOT / "a5_module"


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(resolve_project_path(path).read_text(encoding="utf-8"))


def dataset_spec(alias: str, config_path: str | Path) -> dict[str, Any]:
    data = load_yaml(config_path)
    datasets = data.get("datasets", {})
    if alias not in datasets:
        raise KeyError(f"Unknown dataset `{alias}`. Available: {', '.join(sorted(datasets))}")
    spec = dict(datasets[alias])
    spec["alias"] = alias
    spec["resolved_path"] = resolve_project_path(spec["path"])
    return spec


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    path = resolve_project_path(path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, list):
            raise ValueError(f"Expected a JSON list: {path}")
        return [row for row in value if isinstance(row, dict)]
    if suffix == ".parquet":
        import pandas as pd

        return pd.read_parquet(path).to_dict("records")
    raise ValueError(f"Unsupported dataset file: {path}")


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def limit_rows(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    return rows[:limit] if limit and limit > 0 else rows


def shell_join(parts: list[str]) -> str:
    import shlex

    return " ".join(shlex.quote(str(part)) for part in parts)
