#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze STAR-CG v2 case-level behavior.

The script reads one or more ``star_cg_v2_cases.jsonl`` files and writes compact
JSON/Markdown summaries for improved and non-improved cases.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def pct(n: int, d: int) -> float:
    return n / d if d else 0.0


def candidate_types(case: dict[str, Any]) -> set[str]:
    return {str(c.get("candidate_type")) for c in case.get("candidates", [])}


def selected_candidate(case: dict[str, Any]) -> dict[str, Any] | None:
    cid = case.get("final_selected_candidate_id")
    for cand in case.get("candidates", []):
        if cand.get("candidate_id") == cid:
            return cand
    return None


def summarize_cases(cases: list[dict[str, Any]], label: str) -> dict[str, Any]:
    total = len(cases)
    improved = [c for c in cases if c.get("improved")]
    worsened = [c for c in cases if c.get("worsened")]
    unchanged = [c for c in cases if not c.get("improved") and not c.get("worsened")]
    initially_failed = [c for c in cases if not c.get("initial_passed")]
    adaptive_success = [c for c in initially_failed if c.get("final_passed")]

    def count_failure(rows: list[dict[str, Any]]) -> Counter[str]:
        return Counter(str(c.get("failure_analysis", {}).get("primary_failure_class", "unknown")) for c in rows)

    def count_selected(rows: list[dict[str, Any]]) -> Counter[str]:
        return Counter(str(c.get("final_selected_candidate_type", "unknown")) for c in rows)

    def count_routes(rows: list[dict[str, Any]]) -> Counter[str]:
        out: Counter[str] = Counter()
        for c in rows:
            out.update(str(a) for a in c.get("route_actions", []))
        return out

    def contribution(rows: list[dict[str, Any]]) -> dict[str, int]:
        out = {
            "has_pattern_candidate": 0,
            "pattern_candidate_selected": 0,
            "has_repair": 0,
            "repair_selected": 0,
            "has_regen": 0,
            "regen_selected": 0,
            "initial_selected": 0,
        }
        for c in rows:
            types = candidate_types(c)
            selected = str(c.get("final_selected_candidate_type", "unknown"))
            out["has_pattern_candidate"] += int("pattern_candidate" in types)
            out["pattern_candidate_selected"] += int(selected == "pattern_candidate")
            out["has_repair"] += int(bool(types & {"minimal_repair", "hint_guided_repair"}))
            out["repair_selected"] += int(selected in {"minimal_repair", "hint_guided_repair"})
            out["has_regen"] += int("targeted_regeneration" in types)
            out["regen_selected"] += int(selected == "targeted_regeneration")
            out["initial_selected"] += int(selected == "initial")
        return out

    selected_delta = Counter()
    selected_score_delta = defaultdict(list)
    for c in cases:
        cand = selected_candidate(c)
        if not cand:
            continue
        key = str(c.get("final_selected_candidate_type", "unknown"))
        selected_delta[key] += int(c.get("final_passed_tests", 0)) - int(c.get("initial_passed_tests", 0))
        selected_score_delta[key].append(float(c.get("final_score", 0.0)) - float(c.get("initial_score", 0.0)))

    return {
        "label": label,
        "total": total,
        "initial_passed": sum(1 for c in cases if c.get("initial_passed")),
        "final_passed": sum(1 for c in cases if c.get("final_passed")),
        "initial_pass_at_1": pct(sum(1 for c in cases if c.get("initial_passed")), total),
        "final_pass_at_1": pct(sum(1 for c in cases if c.get("final_passed")), total),
        "improved_count": len(improved),
        "unchanged_count": len(unchanged),
        "worsened_count": len(worsened),
        "regression_count": sum(1 for c in cases if c.get("initial_passed") and not c.get("final_passed")),
        "initially_failed_count": len(initially_failed),
        "adaptive_success_count": len(adaptive_success),
        "failure_class_all": dict(count_failure(cases).most_common()),
        "failure_class_improved": dict(count_failure(improved).most_common()),
        "failure_class_not_improved": dict(count_failure([c for c in cases if not c.get("improved")]).most_common()),
        "selected_type_all": dict(count_selected(cases).most_common()),
        "selected_type_improved": dict(count_selected(improved).most_common()),
        "selected_type_not_improved": dict(count_selected([c for c in cases if not c.get("improved")]).most_common()),
        "route_actions_all": dict(count_routes(cases).most_common()),
        "route_actions_improved": dict(count_routes(improved).most_common()),
        "contribution_all": contribution(cases),
        "contribution_improved": contribution(improved),
        "selected_delta_passed_tests": dict(selected_delta.most_common()),
        "selected_avg_score_delta": {
            k: sum(v) / len(v) if v else 0.0 for k, v in sorted(selected_score_delta.items())
        },
    }


def md_counter(title: str, data: dict[str, Any], limit: int) -> list[str]:
    lines = [f"### {title}", "", "| key | count |", "| --- | ---: |"]
    for k, v in list(data.items())[:limit]:
        lines.append(f"| {k} | {v} |")
    lines.append("")
    return lines


def write_markdown(path: Path, summaries: list[dict[str, Any]], limit: int) -> None:
    lines = ["# A5 STAR-CG v2 Case Analysis", ""]
    lines += [
        "| run | initial pass@1 | final pass@1 | improved | unchanged | worsened | adaptive success | regression |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            "| {label} | {ini:.4f} | {fin:.4f} | {imp} | {unch} | {wor} | {succ} | {reg} |".format(
                label=s["label"],
                ini=s["initial_pass_at_1"],
                fin=s["final_pass_at_1"],
                imp=s["improved_count"],
                unch=s["unchanged_count"],
                wor=s["worsened_count"],
                succ=s["adaptive_success_count"],
                reg=s["regression_count"],
            )
        )
    lines.append("")

    for s in summaries:
        lines.append(f"## {s['label']}")
        lines.append("")
        lines += md_counter("Failure classes among improved cases", s["failure_class_improved"], limit)
        lines += md_counter("Failure classes among not-improved cases", s["failure_class_not_improved"], limit)
        lines += md_counter("Final selected type among improved cases", s["selected_type_improved"], limit)
        lines += md_counter("Final selected type among all cases", s["selected_type_all"], limit)
        lines += md_counter("Route actions among improved cases", s["route_actions_improved"], limit)
        lines += md_counter("Contribution counts among improved cases", s["contribution_improved"], limit)
        lines += md_counter("Passed-test delta by selected type", s["selected_delta_passed_tests"], limit)

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", type=Path, required=True, help="Input star_cg_v2_cases.jsonl files.")
    parser.add_argument("--labels", nargs="*", help="Optional labels matching --cases.")
    parser.add_argument("--output_dir", type=Path, default=Path("tts/outputs/a5_v2_case_analysis"))
    parser.add_argument("--top_k", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    labels = args.labels or [p.parent.name for p in args.cases]
    if len(labels) != len(args.cases):
        raise ValueError("--labels must match --cases length")

    summaries = []
    for label, path in zip(labels, args.cases):
        summaries.append(summarize_cases(load_cases(path), label))

    (args.output_dir / "a5_v2_case_analysis.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_markdown(args.output_dir / "a5_v2_case_analysis.md", summaries, args.top_k)
    print(f"Wrote {args.output_dir / 'a5_v2_case_analysis.json'}")
    print(f"Wrote {args.output_dir / 'a5_v2_case_analysis.md'}")


if __name__ == "__main__":
    main()
