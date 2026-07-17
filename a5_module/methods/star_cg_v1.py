"""STAR-CG v1: fair signature, counterexample hints and adaptive expansion."""

from method_entry import run_method

ALGORITHM = {"stages": ["fair signature", "initial", "visible tests", "counterexample hints", "template/repair/regen", "candidate pool"], "selector": "visible-test score with initial fallback"}

if __name__ == "__main__":
    run_method("star_cg_v1", "STAR-CG v1", ALGORITHM)

