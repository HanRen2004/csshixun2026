"""Reflexion baseline: generate, observe failure, reflect once, then re-evaluate."""

from method_entry import run_method

ALGORITHM = {"stages": ["initial generation", "external feedback", "reflection prompt", "repair", "re-evaluate"], "selector": "best of initial and repaired candidates"}

if __name__ == "__main__":
    run_method("reflexion", "Reflexion Repair", ALGORITHM)

