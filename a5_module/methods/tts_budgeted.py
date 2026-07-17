"""Budgeted TTS baseline: Best-of-N followed by repair only when needed."""

from method_entry import run_method

ALGORITHM = {"stages": ["N candidates", "evaluate", "select provisional", "conditional repair", "re-evaluate"], "selector": "best candidate under the fixed budget"}

if __name__ == "__main__":
    run_method("tts_budgeted", "TTS-Budgeted Best-of-N + Repair", ALGORITHM)

