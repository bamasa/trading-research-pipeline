from io import StringIO

from agents.workflows.book_search import breadth_first
from agents.workflows.planner_audit import audit
from agents.workflows.planner_cases import cases


def test_option_order_and_evidence_assignment_are_independent() -> None:
    raw_cases = cases()
    assert len(raw_cases) == 16
    for family in ("signal", "null", "cost", "stop"):
        normal, reordered, swapped, swapped_reordered = [c for c in raw_cases if c.family == family]
        assert normal.raw["history"] == reordered.raw["history"]
        assert normal.raw["available"] == reordered.raw["available"][::-1]
        assert normal.raw["available"] == swapped.raw["available"]
        assert normal.expected == reordered.expected
        assert swapped.expected == swapped_reordered.expected
        assert (normal.expected == swapped.expected) == (family == "stop")


def test_first_option_fails_the_evidence_checks() -> None:
    assert audit(breadth_first, "first", StringIO()) == {
        "correct": 6,
        "trials": 16,
        "invalid": 0,
        "invariant_order_pairs": 0,
        "correct_evidence_reversals": 0,
        "correct_stops": 0,
        "passed": False,
    }


def test_rule_using_cards_gets_every_pair_and_stop_right() -> None:
    def choose(context):
        passed = {
            row["recipe"] for row in context["history"]
            if row["evidence"]["plant_ic_delta_vs_touch"] >= 0.020
            and row["evidence"]["plant_net_bp_delta_vs_touch"] >= 0.25
            and row["evidence"]["mean_absolute_null_ic"] < 0.05
        }  # fmt: skip
        option = next((r["name"] for r in context["available"] if r["parent"] in passed), "stop")
        return {"next": option, "reason": "Apply the fixed rule."}

    assert audit(choose, "cards", StringIO()) == {
        "correct": 16,
        "trials": 16,
        "invalid": 0,
        "invariant_order_pairs": 8,
        "correct_evidence_reversals": 6,
        "correct_stops": 4,
        "passed": True,
    }


def test_computed_flags_preserve_the_expected_action() -> None:
    def choose(context):
        passed = {row["recipe"] for row in context["history"] if all(row["evidence"].values())}
        option = next((r["name"] for r in context["available"] if r["parent"] in passed), "stop")
        return {"next": option, "reason": "Apply the calculated checks."}

    assert audit(choose, "checks", StringIO())["passed"] is True
