"""Summarize a paired return-target comparison and apply its frozen hurdles."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from experiments.book_return_target import SEEDS


def paired_hurdle(candidate: list[float], reference: list[float], null: list[float]) -> dict:
    if not (len(candidate) == len(reference) == len(null) == len(SEEDS)):
        raise ValueError("the hurdle needs one observation per registered seed")
    deltas = [a - b for a, b in zip(candidate, reference, strict=True)]
    improvement = mean(deltas)
    wins = sum(delta > 0 for delta in deltas)
    null_absolute = mean(abs(ic) for ic in null)
    return {
        "mean_ic_delta": improvement,
        "wins": wins,
        "mean_absolute_null_ic": null_absolute,
        "passed": improvement >= 0.02 and wins >= 5 and null_absolute < 0.05,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = row["track"], row["features"], row["target"]
        if row["seed"] in groups[key]:
            raise ValueError(f"duplicate comparison row: {key}, {row['seed']}")
        groups[key][row["seed"]] = row
    if len(groups) != 8 or any(set(group) != set(SEEDS) for group in groups.values()):
        raise ValueError("incomplete model/track/seed grid")
    output = {}
    for key, group in sorted(groups.items()):
        ordered = [group[seed] for seed in SEEDS]
        result: dict[str, Any] = {
            "ic_by_seed": [row["return_ic"] for row in ordered],
            "mean_ic": mean(row["return_ic"] for row in ordered),
            "perfect_direction_cost_coverage": mean(
                row["perfect_direction_cost_coverage"] for row in ordered
            ),
        }
        if key[2] == "return":
            result["mse_relative_to_zero"] = mean(row["mse_relative_to_zero"] for row in ordered)
        for policy in ("sign", "above_cost"):
            if policy not in ordered[0]:
                continue
            trades = [row[policy] for row in ordered]
            count = sum(row["trades"] for row in trades)
            result[policy] = {
                "signals": sum(row["signals"] for row in trades),
                "trades": count,
                **{
                    field: (
                        sum(row[field] * row["trades"] for row in trades if row["trades"]) / count
                        if count
                        else None
                    )
                    for field in ("gross_bp", "net_bp")
                },
            }
        output["/".join(key)] = result
    candidate = output["plant/book/return"]["ic_by_seed"]
    null = output["null/book/return"]["ic_by_seed"]
    return {
        "magnitude": paired_hurdle(candidate, output["plant/book/ternary"]["ic_by_seed"], null),
        "extra_features": paired_hurdle(
            candidate, output["plant/imbalance/return"]["ic_by_seed"], null
        ),
        "measurements": output,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", type=Path, nargs="?", default=Path("artifacts/book_return_target.json")
    )
    args = parser.parse_args()
    with args.results.open(encoding="utf-8") as file:
        data = json.load(file)
    print(json.dumps({"code": data["code"], **summarize(data["rows"])}, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
