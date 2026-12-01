"""Run an evidence-driven search over registered experiment recipes."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Recipe:
    name: str
    parent: str
    question: str


Planner = Callable[[dict[str, Any]], object]
Evaluator = Callable[[str], dict[str, Any]]
Admission = Callable[[Recipe, dict[str, dict[str, Any]]], bool]
STOP = "stop"


def validate_choice(reply: object, allowed: set[str]) -> tuple[str, str]:
    if not isinstance(reply, dict) or set(reply) != {"next", "reason"}:
        raise ValueError("the planner must return exactly 'next' and 'reason'")
    candidate, reason = reply["next"], reply["reason"]
    if not isinstance(candidate, str) or candidate not in allowed | {STOP}:
        raise ValueError("the planner selected a recipe outside the current frontier")
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 400:
        raise ValueError("the planner must give a reason of 1-400 characters")
    return candidate, reason.strip()


def search(
    root: Path,
    *,
    baseline: str,
    recipes: tuple[Recipe, ...],
    budget: int,
    planner: Planner,
    evaluate: Evaluator,
    metadata: dict[str, Any],
    admit: Admission | None = None,
) -> dict[str, object]:
    names = {recipe.name for recipe in recipes}
    if len(names) != len(recipes) or names & {baseline, STOP}:
        raise ValueError("candidate names must be distinct and cannot shadow the baseline or stop")
    declared = {baseline}
    for recipe in recipes:
        if recipe.parent not in declared:
            raise ValueError(f"{recipe.name}: declare its parent first")
        declared.add(recipe.name)
    if not 1 <= budget <= len(recipes):
        raise ValueError("the trial budget must be positive and no larger than the catalogue")

    root.mkdir(parents=True, exist_ok=False)
    history: list[dict[str, Any]] = []
    with (root / "trace.jsonl").open("x", encoding="utf-8") as trace:

        def log(**event: Any) -> None:
            trace.write(json.dumps(event, allow_nan=False, sort_keys=True) + "\n")
            trace.flush()

        def run(name: str) -> None:
            try:
                entry = {"recipe": name, "evidence": evaluate(name)}
            except Exception:
                log(event="evaluation_failed", recipe=name)
                raise
            log(event="measurement", **entry)
            history.append(entry)

        log(event="start", baseline=baseline, recipes=[asdict(r) for r in recipes],
            budget=budget, metadata=metadata)  # fmt: skip
        run(baseline)
        reason = "budget"
        for _ in range(budget):
            tried = {entry["recipe"]: entry["evidence"] for entry in history}
            frontier = [r for r in recipes if r.name not in tried and r.parent in tried]
            if admit is not None:
                permitted = [r for r in frontier if admit(r, tried)]
                withheld = [r.name for r in frontier if r not in permitted]
                if withheld:
                    log(event="admission", withheld=withheld, permitted=[r.name for r in permitted])
                if withheld and not permitted:
                    reason = "admission_empty"
                    break
                frontier = permitted
            if not frontier:
                reason = "frontier_empty"
                break
            context = {
                "remaining_trials": budget - (len(history) - 1),
                "available": [asdict(r) for r in frontier],
                "history": list(history),
            }
            try:
                candidate, why = validate_choice(planner(context), {r.name for r in frontier})
            except Exception:
                log(event="planner_failed", available=[r.name for r in frontier])
                raise
            log(event="choice", recipe=candidate, reason=why)
            if candidate == STOP:
                reason = "planner_stop"
                break
            run(candidate)
        summary = {"stop": reason, "trials": len(history) - 1, "history": history}
        log(event="complete", **summary)
    return summary
