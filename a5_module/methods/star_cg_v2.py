"""STAR-CG v2: structured failure analysis, multi-action routing and robust selection."""

from method_entry import run_method

ALGORITHM = {"stages": ["initial", "failure JSON", "layered hints", "multi-action route", "repair/regen/pattern", "risk audit"], "selector": "robust executable score with regression fallback"}

if __name__ == "__main__":
    run_method("star_cg_v2", "STAR-CG v2", ALGORITHM)

