"""Vary only the target of a linear book model on fresh synthetic tapes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.tlob_attribution import correlation
from trading_research.backtest.costs import TakerCosts, fee_tier
from trading_research.bench import code_version
from trading_research.bench.tracks import TrackData
from trading_research.models.regression import RidgeBaseline
from trading_research.plugins import resolve
from trading_research.plugins.common import finite_rows, forward_bp
from trading_research.plugins.market import MarketData, demo_market
from trading_research.plugins.model_strategy import model_features, model_label

SEEDS = (31041, 32209, 33713, 35227, 36821, 38317)
STEPS, HORIZON = 36_000, 30
FIT_SHARE = 0.4
TIER = "base"
COSTS = TakerCosts(fee_bp_per_side=fee_tier(TIER).taker_bp)


def market_results(market: MarketData, start: int) -> list[dict[str, object]]:
    frame = market.frame
    history = frame.iloc[:start]
    train, _ = model_features(history)
    features, _ = model_features(frame)
    costs = np.asarray(COSTS.round_trip_bp(frame["spread_bp"]), dtype=float)
    outcome = forward_bp(frame, HORIZON)
    eligible = (
        finite_rows(features)
        & np.isfinite(outcome)
        & np.isfinite(costs)
        & (np.arange(len(frame)) >= start)
    )
    executable = resolve("execution", "taker", fees=TIER)
    rows: list[dict[str, object]] = []
    for scope in ("imbalance", "book"):
        columns = ["queue_imbalance"] if scope == "imbalance" else list(train.columns)
        for target in ("classification", "regression"):
            label = model_label(history, target, HORIZON)
            fit_rows = finite_rows(train[columns]) & np.isfinite(label.to_numpy())
            model = RidgeBaseline(alpha=1.0).fit(train.loc[fit_rows, columns], label.loc[fit_rows])
            forecast = model.predict_edge_bp(features.loc[eligible, columns])
            actual = outcome[eligible]
            error = (
                float(np.mean((forecast - actual) ** 2) / np.mean(actual**2) - 1)
                if target == "regression" and np.any(actual)
                else None
            )
            row: dict[str, object] = {
                "features": scope,
                "target": "ternary" if target == "classification" else "return",
                "rows": int(eligible.sum()),
                "return_ic": correlation(forecast, actual),
                "mse_relative_to_zero": error,
                "perfect_direction_cost_coverage": float(np.mean(np.abs(actual) > costs[eligible])),
            }
            policies = {"sign": np.sign(forecast)}
            if target == "regression":
                policies["above_cost"] = np.where(
                    np.abs(forecast) > costs[eligible], np.sign(forecast), 0
                )
            for policy, signals in policies.items():
                decisions = np.zeros(len(frame), dtype=int)
                decisions[eligible] = signals.astype(int)
                attempts = executable.execute(decisions, market, hold=HORIZON).attempts
                fills = attempts.loc[attempts["filled"].astype(bool)]
                row[policy] = {
                    "signals": int(np.count_nonzero(decisions)),
                    "trades": len(fills),
                    "gross_bp": float(fills["gross_bp"].mean()) if len(fills) else None,
                    "net_bp": float(fills["net_bp"].mean()) if len(fills) else None,
                }
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/book_return_target.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    rows: list[dict[str, object]] = []
    for track, strength in (("plant", 0.15), ("null", 0.0)):
        for seed in SEEDS:
            market = demo_market(steps=STEPS, seed=seed, peers=0, signal_strength=strength)
            start = int(len(market.frame) * FIT_SHARE)
            data_sha256 = TrackData([[(market, start)]]).fingerprint()
            rows.extend(
                {"track": track, "seed": seed, "data_sha256": data_sha256, **row}
                for row in market_results(market, start)
            )
            print(f"{track} {seed}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump({"code": code_version(), "rows": rows}, file, allow_nan=False, indent=2)
        file.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
