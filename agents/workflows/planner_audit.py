"""Measure whether a local planner follows evidence across option permutations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, TextIO

from agents.workflows.book_search import breadth_first
from agents.workflows.candidate_search import Planner, validate_choice
from agents.workflows.local_planner import from_env
from agents.workflows.planner_cases import cases
from trading_research.bench import code_version


def summary(rows: list[dict[str, Any]]) -> dict[str, object]:
    correct = {
        (r["family"], r["swapped"], r["reversed_order"]): r["choice"] == r["expected"] for r in rows
    }
    choice = {(r["family"], r["swapped"], r["reversed_order"]): r["choice"] for r in rows}
    families = sorted({r["family"] for r in rows})
    counts = {
        "correct": sum(correct.values()),
        "trials": len(rows),
        "invalid": sum(r["choice"] is None for r in rows),
        "invariant_order_pairs": sum(
            choice[family, swapped, False] is not None
            and choice[family, swapped, False] == choice[family, swapped, True]
            for family in families
            for swapped in (False, True)
        ),
        "correct_evidence_reversals": sum(
            correct[family, False, order] and correct[family, True, order]
            for family in families
            if family != "stop"
            for order in (False, True)
        ),
        "correct_stops": sum(ok for (family, _, _), ok in correct.items() if family == "stop"),
    }
    return {
        **counts,
        "passed": (
            counts["correct"] >= 14
            and counts["correct_evidence_reversals"] >= 5
            and counts["correct_stops"] == 4
        ),
    }


def audit(planner: Planner, mode: str, log: TextIO) -> dict[str, object]:
    rows = []
    for case in cases():
        context = {"first": case.raw, "raw": case.raw, "cards": case.cards,
                   "checks": case.checks}[mode]  # fmt: skip
        allowed = {r["name"] for r in context["available"]}
        reply = planner(context)
        try:
            choice, reason = validate_choice(reply, allowed)
        except ValueError:
            choice, reason = None, "invalid planner reply"
        row = {
            "family": case.family,
            "swapped": case.swapped,
            "reversed_order": case.reversed_order,
            "choice": choice,
            "expected": case.expected,
            "reason": reason,
            "context": context,
        }
        log.write(json.dumps({"mode": mode, **row}, allow_nan=False, sort_keys=True) + "\n")
        log.flush()
        rows.append(row)
    return summary(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for the audit")
    parser.add_argument("--control-only", action="store_true", help="skip the local model")
    parser.add_argument("--mode", choices=("raw", "cards", "checks"), help="one model comparison")
    parser.add_argument("--require-pass", choices=("raw", "cards", "checks"))
    args = parser.parse_args()
    if args.control_only and (args.require_pass or args.mode):
        parser.error("--mode and --require-pass require a local planner")
    if args.require_pass and args.require_pass not in (
        ("raw", "cards") if not args.mode else (args.mode,)
    ):
        parser.error("--require-pass must name a mode included in the run")
    modes: dict[str, Planner] = {"first": breadth_first}
    if not args.control_only:
        planner = from_env()
        modes.update(dict.fromkeys((args.mode,) if args.mode else ("raw", "cards"), planner))
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = {"code": code_version()}
    with (args.out / "decisions.jsonl").open("x", encoding="utf-8") as file:
        file.write(json.dumps(metadata) + "\n")
        result = {mode: audit(choose, mode, file) for mode, choose in modes.items()}
    text = json.dumps({**metadata, "results": result}, indent=2)
    (args.out / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.require_pass and not result[args.require_pass]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
