"""Download public model checkpoints declared in configs/models.yaml."""

from __future__ import annotations

import argparse

from common import load_yaml, resolve_project_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="qwen3,base", help="Comma-separated registry aliases.")
    parser.add_argument("--registry", default="a5_module/configs/models.yaml")
    args = parser.parse_args()
    registry = load_yaml(args.registry)["models"]
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first: python -m pip install huggingface_hub") from exc
    for alias in [item.strip() for item in args.models.split(",") if item.strip()]:
        if alias not in registry:
            raise SystemExit(f"Unknown model alias: {alias}")
        spec = registry[alias]
        source = str(spec.get("source") or "")
        target = str(spec.get("path") or "")
        if "/" not in source or not target:
            print(f"[skip] {alias}: {source} must be supplied by the training module")
            continue
        destination = resolve_project_path(target)
        print(f"[download] {alias}: {source} -> {destination}")
        snapshot_download(repo_id=source, local_dir=destination)


if __name__ == "__main__":
    main()
