"""Measure horizon and fee sensitivity for the fixed touch-imbalance rule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import TypedDict

import numpy as np

from experiments.book_return_target import COSTS, FIT_SHARE, SEEDS, STEPS
from experiments.tlob_attribution import correlation
from trading_research.bench import code_version
from trading_research.bench.score import BASE_TAKER_BP, FEE_LADDER
from trading_research.plugins import resolve
from trading_research.plugins.common import forward_bp
from trading_research.plugins.market import MarketData, demo_market
from trading_research.plugins.model_strategy import model_features

HORIZONS = (5, 15, 30, 60, 120, 300)


class HorizonScore(TypedDict):
    horizon: int
    ic: float
    coverage: float
    trades: int
    gross_bp: float | None
    net_at: dict[str, float | None]


class SeedScore(HorizonScore):
    seed: int


def screen(market: MarketData) -> list[HorizonScore]:
    frame = market.frame
    start = int(len(frame) * FIT_SHARE)
    end = len(frame) - max(HORIZONS)
    if start >= end:
        raise ValueError("the common replay block is empty")
    features, _ = model_features(frame)
    imbalance = features["queue_imbalance"].to_numpy()
    costs = np.asarray(COSTS.round_trip_bp(frame["spread_bp"]), dtype=float)
    replay = np.isfinite(imbalance) & np.isfinite(costs)
    replay[:start] = False
    replay[end:] = False
    decisions = np.zeros(len(frame), dtype=int)
    decisions[replay] = np.sign(imbalance[replay]).astype(int)
    taker = resolve("execution", "taker", fees="base")
    rows: list[HorizonScore] = []
    for horizon in HORIZONS:
        move = forward_bp(frame, horizon)[replay]
        ic = correlation(imbalance[replay], move)
        if ic is None:
            raise ValueError(f"undefined imbalance correlation at {horizon} seconds")
        attempts = taker.execute(decisions, market, hold=horizon).attempts
        fills = attempts.loc[attempts["filled"].astype(bool)]
        gross = float(fills["gross_bp"].mean()) if len(fills) else None
        net = float(fills["net_bp"].mean()) if len(fills) else None
        rows.append(
            {
                "horizon": horizon,
                "ic": ic,
                "coverage": float(np.mean(np.abs(move) > costs[replay])),
                "trades": len(fills),
                "gross_bp": gross,
                "net_at": {
                    name: net + 2 * (BASE_TAKER_BP - fee) if net is not None else None
                    for name, fee in FEE_LADDER
                },
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/book_cost_frontier.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    rows: list[dict[str, object]] = []
    summary: dict[str, list[dict[str, object]]] = {}
    for track, strength in (("plant", 0.15), ("null", 0.0)):
        track_rows: list[SeedScore] = [
            {"seed": seed, **row}
            for seed in SEEDS
            for row in screen(
                demo_market(steps=STEPS, seed=seed, peers=0, signal_strength=strength)
            )
        ]
        rows.extend({"track": track, **row} for row in track_rows)
        summary[track] = []
        for horizon in HORIZONS:
            pair = [row for row in track_rows if row["horizon"] == horizon]
            count = sum(row["trades"] for row in pair)
            summary[track].append(
                {
                    "horizon": horizon,
                    "mean_ic": mean(row["ic"] for row in pair),
                    "mean_coverage": mean(row["coverage"] for row in pair),
                    "trades": count,
                    "positive_base_seeds": sum((row["net_at"]["base"] or 0) > 0 for row in pair),
                    "net_at": {
                        name: (
                            sum(
                                row["trades"] * (row["net_at"][name] or 0)
                                for row in pair
                                if row["trades"]
                            )
                            / count
                            if count
                            else None
                        )
                        for name, _ in FEE_LADDER
                    },
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump({"code": code_version(), "rows": rows, "summary": summary}, file, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
