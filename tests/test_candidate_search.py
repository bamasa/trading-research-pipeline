import json

import pytest

from agents.workflows.candidate_search import Recipe, search
from agents.workflows.local_planner import from_env

RECIPES = (Recipe("history", "touch", "test history"), Recipe("prints", "history", "test prints"))


def test_search_carries_evidence_and_respects_the_budget(tmp_path) -> None:
    evaluated = []

    def measure(name):
        evaluated.append(name)
        return {"net_bp": -2.0}

    def choose(context):
        assert context["history"][-1]["evidence"]["net_bp"] == -2.0
        assert context["remaining_trials"] == 2 - (len(context["history"]) - 1)
        (available,) = context["available"]
        return {"next": available["name"], "reason": "Run the matched ablation."}

    root = tmp_path / "run"
    result = search(root, baseline="touch", recipes=RECIPES, budget=2, planner=choose,
                    evaluate=measure, metadata={})  # fmt: skip
    assert evaluated == ["touch", "history", "prints"]
    assert result["trials"] == 2
    assert result["stop"] == "budget"
    trace = [json.loads(line) for line in (root / "trace.jsonl").read_text().splitlines()]
    assert [row["event"] for row in trace] == [
        "start",
        "measurement",
        "choice",
        "measurement",
        "choice",
        "measurement",
        "complete",
    ]


def test_unknown_or_locked_recipe_fails_closed(tmp_path) -> None:
    root = tmp_path / "blocked"
    with pytest.raises(ValueError, match="outside the current frontier"):
        search(
            root,
            baseline="touch",
            recipes=RECIPES,
            budget=1,
            planner=lambda _: {"next": "prints", "reason": "Skip over the control."},
            evaluate=lambda _: {},
            metadata={},
        )
    trace = [json.loads(line) for line in (root / "trace.jsonl").read_text().splitlines()]
    assert [row["event"] for row in trace] == ["start", "measurement", "planner_failed"]


def test_remote_planner_endpoint_is_rejected(monkeypatch) -> None:
    monkeypatch.setenv("TRP_RESEARCH_ENDPOINT", "http://example.test/chat")
    monkeypatch.setenv("TRP_RESEARCH_MODEL", "unit-test")
    with pytest.raises(ValueError, match="loopback"):
        from_env()


def test_admission_blocks_a_descendant_before_the_planner_sees_it(tmp_path) -> None:
    seen = []

    def choose(context):
        (available,) = context["available"]
        seen.append(available["name"])
        return {"next": available["name"], "reason": "Run its comparison."}

    root = tmp_path / "admission"
    result = search(
        root,
        baseline="touch",
        recipes=RECIPES,
        budget=2,
        planner=choose,
        evaluate=lambda name: {"passed": name == "touch"},
        admit=lambda recipe, evidence: evidence[recipe.parent]["passed"],
        metadata={},
    )
    assert seen == ["history"]
    assert result["trials"] == 1
    assert result["stop"] == "admission_empty"
    trace = [json.loads(line) for line in (root / "trace.jsonl").read_text().splitlines()]
    assert trace[-2] == {"event": "admission", "withheld": ["prints"], "permitted": []}
