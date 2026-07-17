"""Direct generation baseline: one prompt, one candidate, external evaluation."""

from method_entry import run_method

ALGORITHM = {"stages": ["prompt", "single generation", "evaluate"], "selector": "the only candidate"}

if __name__ == "__main__":
    run_method("direct", "Direct Generation", ALGORITHM)

