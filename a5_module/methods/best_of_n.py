"""Best-of-N baseline: sample N independent candidates and retain the best."""

from method_entry import run_method

ALGORITHM = {"stages": ["diversified prompts", "N sampled candidates", "external scoring", "rank"], "selector": "highest executable score or answer vote"}

if __name__ == "__main__":
    run_method("best_of_n", "Best-of-N", ALGORITHM)

