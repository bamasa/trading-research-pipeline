"""Explore pre-registered book recipes on generated development tapes."""

from __future__ import annotations

import argparse
import json
from functools import cache
from math import isfinite
from pathlib import Path
from statistics import mean
from typing import Any

from agents.workflows.candidate_search import Evaluator, Recipe, search
from agents.workflows.local_planner import from_env
from experiments.book_event_history import evaluate, tape
from trading_research.bench import code_version

SEEDS = (61031, 62141, 63251)
RECIPES = (
    Recipe("book_5", "touch", "Do five seconds of queue history stabilise the touch score?"),
    Recipe("book_15", "touch", "Does a slower queue window improve the touch score?"),
    Recipe("prints_5", "book_5", "Do recent signed prints add to the matched fast book control?"),
    Recipe("prints_15", "book_15", "Do recent signed prints add to the matched slow book control?"),
)


def make_evaluator() -> Evaluator:
    markets = cache(tape)

    def evaluate_recipe(recipe: str) -> dict[str, Any]:
        evidence = {}
        for track, strength in (("plant", 0.15), ("null", 0.0)):
            rows = [evaluate(markets(seed, strength), recipe) for seed in SEEDS]
            ics = [float(ic) for row in rows if (ic := row["ic"]) is not None]
            fills = sum(int(row["trades"] or 0) for row in rows)
            evidence[track] = {
                "ic_by_seed": [row["ic"] for row in rows],
                "mean_ic": mean(ics) if len(ics) == len(SEEDS) else None,
                "fills": fills,
                "net_bp_per_fill": (
                    sum((row["trades"] or 0) * (row["net_bp"] or 0) for row in rows) / fills
                    if fills
                    else None
                ),
            }
        return evidence

    return evaluate_recipe


def hurdle_checks(ic_gain: float, net_gain: float, absolute_null_ic: float) -> dict[str, bool]:
    return {
        "plant_ic_gain_passed": ic_gain >= 0.020,
        "plant_net_gain_passed": net_gain >= 0.25,
        "null_ic_limit_passed": absolute_null_ic < 0.05,
    }


def admit_measured_parent(recipe: Recipe, evidence: dict[str, dict[str, Any]]) -> bool:
    if recipe.parent == "touch":
        return True
    baseline = evidence["touch"]["plant"]
    parent = evidence[recipe.parent]
    plant = parent["plant"]
    null_ics = parent["null"]["ic_by_seed"]
    values = (plant["mean_ic"], plant["net_bp_per_fill"], baseline["mean_ic"],
              baseline["net_bp_per_fill"], *null_ics)  # fmt: skip
    if len(null_ics) != len(SEEDS) or not all(v is not None and isfinite(v) for v in values):
        return False
    return all(
        hurdle_checks(
            plant["mean_ic"] - baseline["mean_ic"],
            plant["net_bp_per_fill"] - baseline["net_bp_per_fill"],
            mean(map(abs, null_ics)),
        ).values()
    )


def breadth_first(context: dict[str, Any]) -> dict[str, str]:
    return {"next": context["available"][0]["name"], "reason": "Registered breadth-first control."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for the trace")
    parser.add_argument("--budget", type=int, choices=range(1, len(RECIPES) + 1), default=3)
    parser.add_argument("--planner", choices=("local", "breadth-first"), default="local")
    parser.add_argument("--require-parent-evidence", action="store_true")
    args = parser.parse_args()
    summary = search(
        args.out,
        baseline="touch",
        recipes=RECIPES,
        budget=args.budget,
        planner=from_env() if args.planner == "local" else breadth_first,
        evaluate=make_evaluator(),
        admit=admit_measured_parent if args.require_parent_evidence else None,
        metadata={
            "code": code_version(),
            "seeds": SEEDS,
            "track": "generated development only",
            "planner": args.planner,
            "require_parent_evidence": args.require_parent_evidence,
        },
    )
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
