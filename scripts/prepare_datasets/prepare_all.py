#!/usr/bin/env python3
"""Prepare selected datasets for the A5 extension experiments."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]

COMMANDS = {
    "mbpp_sanitized": [sys.executable, str(SCRIPT_DIR / "prepare_mbpp_sanitized.py")],
    "gsm8k": [sys.executable, str(SCRIPT_DIR / "prepare_gsm8k.py")],
    "extended_ood": [sys.executable, str(SCRIPT_DIR / "prepare_extended_datasets.py")],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", default="mbpp_sanitized", help="Comma-separated dataset names.")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    for name in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        if name not in COMMANDS:
            supported = ", ".join(sorted(COMMANDS))
            raise SystemExit(f"Unsupported dataset `{name}`. Supported: {supported}")
        if name == "extended_ood":
            cmd = COMMANDS[name] + ["--limit", str(args.limit or 100)]
        else:
            cmd = COMMANDS[name] + ["--split", args.split, "--limit", str(args.limit)]
        print("[prepare]", " ".join(cmd))
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
