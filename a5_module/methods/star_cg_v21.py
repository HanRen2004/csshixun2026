"""STAR-CG v2.1: refined interface failures, minimal repair and selector audit."""

from method_entry import run_method

ALGORITHM = {"stages": ["initial", "refined failure classes", "minimal-change repair", "targeted regen", "selector audit", "stage costs"], "selector": "conservative robust selector"}

if __name__ == "__main__":
    run_method("star_cg_v21", "STAR-CG v2.1", ALGORITHM)
