"""Tree of Thoughts: explicit plan expansion, value scoring and beam pruning."""

from method_entry import run_method

ALGORITHM = {"stages": ["root", "branch expansion", "model value scoring", "beam pruning", "final candidates", "external evaluation"], "selector": "best surviving executable candidate or consensus answer"}

if __name__ == "__main__":
    run_method("tree_of_thoughts", "Tree of Thoughts", ALGORITHM)

