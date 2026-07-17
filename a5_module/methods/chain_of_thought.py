"""Chain-of-Thought baseline: explicit reasoning followed by a contracted final answer."""

from method_entry import run_method

ALGORITHM = {"stages": ["reasoning prompt", "step-by-step inference", "final answer", "evaluate"], "selector": "the only candidate"}

if __name__ == "__main__":
    run_method("cot", "Chain of Thought", ALGORITHM)

