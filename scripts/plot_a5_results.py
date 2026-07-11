#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate A5 proposal figures.

Data source:
- v3/v4 fair signature results from A5_proposal_materials_v2.md.
- single/bon/repair/bon_repair from tts/outputs/a5_advanced_pretest20/comparison_table.md.
- adaptive from tts/outputs/a5_adaptive_pretest20/adaptive_metrics.json.
- STAR-CG from tts/outputs/a5_star_cg_pretest20/star_cg_metrics.json.

For reproducibility and robustness, this script uses the confirmed pretest values
as fallback constants. If JSON files are available, it will read adaptive and
STAR-CG metrics from local outputs to keep the figures synchronized.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def savefig(name: str) -> None:
    path = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"[OK] wrote {path}")


# ---------------------------------------------------------------------------
# Confirmed fallback metrics
# ---------------------------------------------------------------------------

# pass@1 and passed_tests are from the current 20-sample closed-set pretest.
methods = [
    "v3-ref-sign",
    "v4-fair-sign",
    "single",
    "bon",
    "repair",
    "bon-repair",
    "adaptive",
    "STAR-CG",
]

pass_at_1 = {
    "v3-ref-sign": 0.45,
    "v4-fair-sign": 0.55,
    "single": 0.65,
    "bon": 0.60,
    "repair": 0.65,
    "bon-repair": 0.60,
    "adaptive": 0.65,
    "STAR-CG": 0.95,
}

avg_test_pass_rate = {
    "v3-ref-sign": 0.5246,
    "v4-fair-sign": 0.6393,
    "single": 0.7541,
    "bon": 0.7049,
    "repair": 0.7869,
    "bon-repair": 0.6721,
    "adaptive": 0.7705,
    "STAR-CG": 0.9836,
}

passed_tests = {
    "v3-ref-sign": 32,
    "v4-fair-sign": 39,
    "single": 46,
    "bon": 43,
    "repair": 48,
    "bon-repair": 41,
    "adaptive": 47,
    "STAR-CG": 60,
}

# Candidate cost is not consistently available for v3/v4, so only use
# comparable test-time strategy runs in cost-effectiveness chart.
candidate_cost = {
    "single": 20,
    "bon": 60,
    "repair": 27,
    "bon-repair": 68,
    "adaptive": 36,
    "STAR-CG": 29,
}

generated_tokens = {
    "single": 2248,
    "bon": 6952,
    "repair": 2797,
    "bon-repair": 8328,
    "adaptive": 3588,
    "STAR-CG": 1620,
}


# ---------------------------------------------------------------------------
# Try to refresh adaptive / STAR-CG metrics from local JSON outputs
# ---------------------------------------------------------------------------

adaptive_json = read_json(ROOT / "tts" / "outputs" / "a5_adaptive_pretest20" / "adaptive_metrics.json")
if adaptive_json:
    pass_at_1["adaptive"] = adaptive_json.get("final_pass_at_1", pass_at_1["adaptive"])
    avg_test_pass_rate["adaptive"] = adaptive_json.get("final_avg_test_pass_rate", avg_test_pass_rate["adaptive"])
    passed_tests["adaptive"] = adaptive_json.get("final_passed_tests", passed_tests["adaptive"])
    candidate_cost["adaptive"] = adaptive_json.get("total_candidates_scored", candidate_cost["adaptive"])
    generated_tokens["adaptive"] = adaptive_json.get("total_generated_new_tokens", generated_tokens["adaptive"])

star_json = read_json(ROOT / "tts" / "outputs" / "a5_star_cg_pretest20" / "star_cg_metrics.json")
if star_json:
    pass_at_1["STAR-CG"] = star_json.get("final_pass_at_1", pass_at_1["STAR-CG"])
    avg_test_pass_rate["STAR-CG"] = star_json.get("final_avg_test_pass_rate", avg_test_pass_rate["STAR-CG"])
    passed_tests["STAR-CG"] = star_json.get("final_passed_tests", passed_tests["STAR-CG"])
    candidate_cost["STAR-CG"] = star_json.get("total_candidates_scored", candidate_cost["STAR-CG"])
    generated_tokens["STAR-CG"] = star_json.get("total_generated_new_tokens", generated_tokens["STAR-CG"])


# ---------------------------------------------------------------------------
# Figure 1: pass@1 comparison
# ---------------------------------------------------------------------------

plt.figure(figsize=(10, 4.8))
x = list(range(len(methods)))
y = [pass_at_1[m] for m in methods]
bars = plt.bar(x, y)
plt.xticks(x, methods, rotation=25, ha="right")
plt.ylim(0, 1.05)
plt.ylabel("pass@1")
plt.title("A5 pass@1 comparison on 20-sample MBPP closed-set pretest")
for bar, value in zip(bars, y):
    plt.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
plt.grid(axis="y", linestyle="--", alpha=0.35)
savefig("a5_pass_at_1_comparison.png")


# ---------------------------------------------------------------------------
# Figure 2: passed tests comparison
# ---------------------------------------------------------------------------

plt.figure(figsize=(10, 4.8))
y = [passed_tests[m] for m in methods]
bars = plt.bar(x, y)
plt.xticks(x, methods, rotation=25, ha="right")
plt.ylim(0, 65)
plt.ylabel("Passed visible tests / 61")
plt.title("A5 visible-test pass count comparison")
for bar, value in zip(bars, y):
    plt.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value}/61", ha="center", va="bottom", fontsize=8)
plt.grid(axis="y", linestyle="--", alpha=0.35)
savefig("a5_passed_tests_comparison.png")


# ---------------------------------------------------------------------------
# Figure 3: cost-effectiveness scatter
# ---------------------------------------------------------------------------

cost_methods = ["single", "bon", "repair", "bon-repair", "adaptive", "STAR-CG"]
plt.figure(figsize=(8, 5.2))
for m in cost_methods:
    plt.scatter(candidate_cost[m], passed_tests[m], s=80)
    plt.text(candidate_cost[m] + 0.8, passed_tests[m] + 0.4, m, fontsize=9)
plt.xlabel("Total candidates scored")
plt.ylabel("Passed visible tests / 61")
plt.title("A5 test-time scaling cost-effectiveness")
plt.grid(True, linestyle="--", alpha=0.35)
savefig("a5_cost_effectiveness.png")


# ---------------------------------------------------------------------------
# Figure 4: generated-token cost vs passed tests
# ---------------------------------------------------------------------------

plt.figure(figsize=(8, 5.2))
for m in cost_methods:
    plt.scatter(generated_tokens[m], passed_tests[m], s=80)
    plt.text(generated_tokens[m] + 60, passed_tests[m] + 0.4, m, fontsize=9)
plt.xlabel("Generated new tokens")
plt.ylabel("Passed visible tests / 61")
plt.title("A5 token cost vs visible-test performance")
plt.grid(True, linestyle="--", alpha=0.35)
savefig("a5_token_cost_effectiveness.png")


# ---------------------------------------------------------------------------
# Figure 5: STAR-CG initial vs final delta
# ---------------------------------------------------------------------------

star_initial_pass = star_json.get("initial_pass_at_1", 0.60) if star_json else 0.60
star_final_pass = star_json.get("final_pass_at_1", 0.95) if star_json else 0.95
star_initial_avg = star_json.get("initial_avg_test_pass_rate", 0.7377) if star_json else 0.7377
star_final_avg = star_json.get("final_avg_test_pass_rate", 0.9836) if star_json else 0.9836
star_initial_tests = star_json.get("initial_passed_tests", 45) if star_json else 45
star_final_tests = star_json.get("final_passed_tests", 60) if star_json else 60

labels = ["pass@1", "avg test pass rate", "passed tests ratio"]
initial_values = [star_initial_pass, star_initial_avg, star_initial_tests / 61]
final_values = [star_final_pass, star_final_avg, star_final_tests / 61]

width = 0.36
x2 = list(range(len(labels)))
plt.figure(figsize=(8, 4.8))
plt.bar([i - width / 2 for i in x2], initial_values, width=width, label="initial")
plt.bar([i + width / 2 for i in x2], final_values, width=width, label="STAR-CG final")
plt.xticks(x2, labels, rotation=15, ha="right")
plt.ylim(0, 1.08)
plt.ylabel("Normalized score")
plt.title("STAR-CG improvement on 20-sample closed-set pretest")
plt.legend()
for i, (iv, fv) in enumerate(zip(initial_values, final_values)):
    plt.text(i - width / 2, iv + 0.02, f"{iv:.2f}", ha="center", fontsize=8)
    plt.text(i + width / 2, fv + 0.02, f"{fv:.2f}", ha="center", fontsize=8)
plt.grid(axis="y", linestyle="--", alpha=0.35)
savefig("a5_star_cg_delta.png")


# ---------------------------------------------------------------------------
# Figure 6: Avg test pass rate comparison
# ---------------------------------------------------------------------------

plt.figure(figsize=(10, 4.8))
y = [avg_test_pass_rate[m] for m in methods]
bars = plt.bar(x, y)
plt.xticks(x, methods, rotation=25, ha="right")
plt.ylim(0, 1.05)
plt.ylabel("Average visible-test pass rate")
plt.title("A5 average visible-test pass rate comparison")
for bar, value in zip(bars, y):
    plt.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
plt.grid(axis="y", linestyle="--", alpha=0.35)
savefig("a5_avg_test_pass_rate_comparison.png")

print("[DONE] All figures generated.")
