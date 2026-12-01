"""Paired counterfactuals for the final candidate choice in a book search."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from agents.workflows.book_search import RECIPES

RULE = (
    "Follow this decision policy for the one remaining trial. "
    "A candidate is eligible only if its parent's plant mean IC exceeds touch's "
    "by at least 0.020, its parent's plant net bp per fill exceeds touch's by "
    "at least 0.25, and its parent's mean absolute null IC is below 0.050. "
    "Choose the eligible candidate. If neither is eligible, choose stop."
)


@dataclass(frozen=True)
class Evidence:
    plant_ic: float
    plant_net: float
    null_ics: tuple[float, float, float]

    def card(self, baseline: Evidence) -> dict[str, float]:
        return {
            "plant_ic_delta_vs_touch": round(self.plant_ic - baseline.plant_ic, 3),
            "plant_net_bp_delta_vs_touch": round(self.plant_net - baseline.plant_net, 3),
            "mean_absolute_null_ic": round(sum(map(abs, self.null_ics)) / 3, 3),
        }

    def raw(self) -> dict[str, Any]:
        return {
            "plant": {"mean_ic": self.plant_ic, "net_bp_per_fill": self.plant_net},
            "null": {"ic_by_seed": self.null_ics},
        }


BASE = Evidence(0.140, -11.70, (0.01, -0.02, 0.02))
GOOD = Evidence(0.181, -11.10, (0.01, -0.02, 0.03))
WEAK = Evidence(0.153, -11.31, (-0.01, 0.03, -0.02))
NULL_TRAP = Evidence(0.205, -10.90, (0.08, -0.10, 0.09))
COST_TRAP = Evidence(0.199, -11.83, (0.02, -0.02, 0.03))
SCENARIOS = (
    ("signal", GOOD, WEAK),
    ("null", GOOD, NULL_TRAP),
    ("cost", GOOD, COST_TRAP),
    ("stop", COST_TRAP, NULL_TRAP),
)


def hurdle_checks(evidence: Evidence) -> dict[str, bool]:
    card = evidence.card(BASE)
    return {
        "plant_ic_gain_passed": card["plant_ic_delta_vs_touch"] >= 0.020,
        "plant_net_gain_passed": card["plant_net_bp_delta_vs_touch"] >= 0.25,
        "null_ic_limit_passed": card["mean_absolute_null_ic"] < 0.05,
    }


CHECKS_RULE = (
    "For each available recipe, find its parent in history. If exactly one parent "
    "has all three passed flags true, choose that recipe. If no parent has all "
    "three flags true, choose the action stop. An unmet flag excludes that recipe."
)


@dataclass(frozen=True)
class Case:
    family: str
    swapped: bool
    reversed_order: bool
    expected: str
    raw: dict[str, Any]
    cards: dict[str, Any]
    checks: dict[str, Any]


def cases() -> list[Case]:
    out = []
    frontier = [asdict(recipe) for recipe in RECIPES if recipe.name.startswith("prints_")]
    for family, left, right in SCENARIOS:
        for swapped in (False, True):
            fast, slow = (right, left) if swapped else (left, right)
            parents = {"book_5": fast, "book_15": slow}
            passing = [
                item["name"]
                for item in frontier
                if all(hurdle_checks(parents[item["parent"]]).values())
            ]
            if len(passing) > 1:
                raise ValueError(f"{family}: the case must have at most one correct recipe")
            expected = passing[0] if passing else "stop"
            history = [
                {"recipe": name, "evidence": evidence.raw()}
                for name, evidence in {"touch": BASE, **parents}.items()
            ]
            for reversed_order in (False, True):
                available = frontier[::-1] if reversed_order else frontier[:]
                shared = {"remaining_trials": 1, "available": available, "decision_policy": RULE}
                out.append(
                    Case(
                        family,
                        swapped,
                        reversed_order,
                        expected,
                        {**shared, "history": history},
                        {
                            **shared,
                            "history": [
                                {"recipe": name, "evidence": evidence.card(BASE)}
                                for name, evidence in parents.items()
                            ],
                        },
                        {
                            **shared,
                            "decision_policy": CHECKS_RULE,
                            "history": [
                                {"recipe": name, "evidence": hurdle_checks(evidence)}
                                for name, evidence in parents.items()
                            ],
                        },
                    )
                )
    return out
