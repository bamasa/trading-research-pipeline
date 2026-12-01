"""Isolate the predictive increment from pre-decision execution prints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from experiments.tlob_attribution import correlation
from trading_research.bench import code_version
from trading_research.bench.tracks import TrackData
from trading_research.features.book import queue_imbalance
from trading_research.models.regression import RidgeBaseline
from trading_research.plugins import resolve
from trading_research.plugins.common import finite_rows, forward_bp
from trading_research.plugins.market import MarketData, demo_market

SEEDS = (47111, 48221, 49331, 50441, 51551, 52661)
RECIPES = ("touch", "book_15", "prints_15")
HORIZON = 30


def features(frame: pd.DataFrame, recipe: str) -> pd.DataFrame:
    """All windows end at the decision timestamp."""
    imbalance = queue_imbalance(frame)
    out = imbalance.rename("touch").to_frame()
    if recipe == "touch":
        return out
    kind, length = recipe.split("_")
    if kind not in {"book", "prints"} or length not in {"5", "15"}:
        raise ValueError(f"unknown history recipe: {recipe}")
    window = int(length)
    out["mean_touch"] = imbalance.rolling(window).mean()
    out["touch_change"] = imbalance.diff(window - 1)
    if kind == "prints":
        signed = frame["signed_notional"].rolling(window).sum()
        total = frame["traded_notional"].rolling(window).sum()
        out["signed_share"] = signed / total.mask(total == 0, 1)
        out["print_rate"] = frame["trade_count"].rolling(window).mean()
    return out


def evaluate(market: MarketData, recipe: str) -> dict[str, float | int | None]:
    frame = market.frame
    start = int(len(frame) * 0.4)
    train = features(frame.iloc[:start], recipe)
    x = features(frame, recipe)
    y = pd.Series(forward_bp(frame.iloc[:start], HORIZON), index=train.index)
    keep = finite_rows(train) & np.isfinite(y)
    model = RidgeBaseline().fit(train.loc[keep], y.loc[keep])
    move = forward_bp(frame, HORIZON)
    eligible = finite_rows(x) & np.isfinite(move) & (np.arange(len(frame)) >= start)
    forecast = model.predict_edge_bp(x.loc[eligible])
    decisions = np.zeros(len(frame), dtype=int)
    decisions[eligible] = np.sign(forecast).astype(int)
    taker = resolve("execution", "taker", fees="base")
    attempts = taker.execute(decisions, market, hold=HORIZON).attempts
    fills = attempts.loc[attempts["filled"].astype(bool)]
    return {
        "ic": correlation(forecast, move[eligible]),
        "trades": len(fills),
        "gross_bp": float(fills["gross_bp"].mean()) if len(fills) else None,
        "net_bp": float(fills["net_bp"].mean()) if len(fills) else None,
    }


def tape(seed: int, strength: float) -> MarketData:
    return demo_market(steps=36_000, seed=seed, peers=0, signal_strength=strength)


def fingerprint(market: MarketData) -> str:
    frame = market.frame
    book = TrackData([[(market, int(len(frame) * 0.4))]]).fingerprint()
    prints = frame[["signed_notional", "traded_notional", "trade_count"]]
    digest = hashlib.sha256(book.encode("ascii"))
    digest.update(prints.to_numpy(dtype="<f8").tobytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/book_event_history.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    rows: list[dict] = []
    for track, strength in (("plant", 0.15), ("null", 0.0)):
        for seed in SEEDS:
            market = tape(seed, strength)
            digest = fingerprint(market)
            rows.extend(
                {
                    "track": track,
                    "seed": seed,
                    "fingerprint": digest,
                    "recipe": recipe,
                    **evaluate(market, recipe),
                }
                for recipe in RECIPES
            )
            print(track, seed, flush=True)
    by_recipe = {
        recipe: [row["ic"] for row in rows if row["track"] == "plant" and row["recipe"] == recipe]
        for recipe in RECIPES
    }
    deltas = [a - b for a, b in zip(by_recipe["prints_15"], by_recipe["book_15"], strict=True)]
    null = [
        abs(row["ic"]) for row in rows if row["track"] == "null" and row["recipe"] == "prints_15"
    ]
    hurdle = {
        "mean_ic_delta": mean(deltas),
        "paired_wins": sum(delta > 0 for delta in deltas),
        "mean_absolute_null_ic": mean(null),
    }
    passed = mean(deltas) >= 0.02 and sum(delta > 0 for delta in deltas) >= 5 and mean(null) < 0.05
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump({"code": code_version(), "rows": rows, "hurdle": hurdle, "passed": passed},
                  file, allow_nan=False, indent=2)  # fmt: skip
        file.write("\n")


if __name__ == "__main__":
    main()
