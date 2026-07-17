"""Adaptive TTS baseline: route by failure state instead of scaling every task."""

from method_entry import run_method

ALGORITHM = {"stages": ["initial", "evaluate", "accept/repair/regenerate route", "candidate pool", "evaluate"], "selector": "visible-test quality with initial fallback"}

if __name__ == "__main__":
    run_method("adaptive", "Adaptive Test-Time Scaling", ALGORITHM)

