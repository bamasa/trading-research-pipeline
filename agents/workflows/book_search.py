"""Explore pre-registered book recipes on generated development tapes."""

from __future__ import annotations

import argparse
import json
from functools import cache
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


def breadth_first(context: dict[str, Any]) -> dict[str, str]:
    return {"next": context["available"][0]["name"], "reason": "Registered breadth-first control."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for the trace")
    parser.add_argument("--budget", type=int, choices=range(1, len(RECIPES) + 1), default=3)
    parser.add_argument("--planner", choices=("local", "breadth-first"), default="local")
    args = parser.parse_args()
    summary = search(
        args.out,
        baseline="touch",
        recipes=RECIPES,
        budget=args.budget,
        planner=from_env() if args.planner == "local" else breadth_first,
        evaluate=make_evaluator(),
        metadata={
            "code": code_version(),
            "seeds": SEEDS,
            "track": "generated development only",
            "planner": args.planner,
        },
    )
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
