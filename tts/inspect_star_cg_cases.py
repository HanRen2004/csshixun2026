#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inspect improved and failed cases for STAR-CG outputs."""

import json
from pathlib import Path

p = Path("tts/outputs/a5_star_cg_pretest20/star_cg_cases.jsonl")
rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

print("=== improved cases ===")
for r in rows:
    if r["final_passed_tests"] > r["initial_passed_tests"]:
        print("=" * 100)
        print(f"index={r['index']} task_id={r.get('task_id')}")
        print(f"initial: {r['initial_passed_tests']}/{r['initial_total_tests']} passed={r['initial_passed']}")
        print(f"final:   {r['final_passed_tests']}/{r['final_total_tests']} passed={r['final_passed']}")
        print(f"selected: id={r['final_selected_candidate_id']} type={r['final_selected_candidate_type']}")
        print("\nTASK:")
        print(r["task"].split("\n\n")[0])
        print("\nHINTS:")
        print(r.get("counterexample_hints", ""))
        print("\nACTIONS:")
        for a in r.get("actions", []):
            print(a)
        print("\nINITIAL CODE:")
        print(r["initial_code"])
        print("\nFINAL CODE:")
        print(r["final_code"])

print("\n=== final failed cases ===")
for r in rows:
    if not r["final_passed"]:
        print("=" * 100)
        print(f"index={r['index']} task_id={r.get('task_id')}")
        print(f"final: {r['final_passed_tests']}/{r['final_total_tests']}")
        print(f"selected: {r.get('final_selected_candidate_type')}")
        print("task:", r["task"].split("\n\n")[0])
        print("failed tests:")
        for tr in r["final_test_results"]:
            if not tr["passed"]:
                print(" ", tr["test"])
                if tr.get("diagnosis"):
                    d = tr["diagnosis"]
                    print(f"    actual: {d.get('left_expr')} = {d.get('left_value')}")
                    print(f"    expected: {d.get('right_expr')} = {d.get('right_value')}")
                else:
                    stderr = tr.get("stderr", "")
                    print("   ", stderr.splitlines()[-1] if stderr.splitlines() else stderr)
