"""Self-Consistency: sample independent reasoning paths and select consensus.

Answer tasks use normalized majority voting. Code tasks use behavioral evidence
from visible tests, avoiding fragile raw-text equality between equivalent code.
"""

from method_entry import run_method

ALGORITHM = {"stages": ["N reasoning paths", "normalize or execute", "group consistent behavior", "vote"], "selector": "majority answer / strongest executable behavior"}

if __name__ == "__main__":
    run_method("self_consistency", "Self-Consistency", ALGORITHM)

