"""Locate a synthetic signal before and after the confidence gate."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from experiments.tlob_synthetic import BOOK_SEEDS, MODELS, build_book
from trading_research.backtest.evaluate import decide
from trading_research.bench import builder, code_version
from trading_research.models.base import CLASSES
from trading_research.models.tcn import rank_ic
from trading_research.plugins import get, resolve
from trading_research.plugins.common import forward_bp, predict_rows
from trading_research.plugins.market import MarketData
from trading_research.plugins.model_strategy import ModelStrategy

SELL, BUY = CLASSES.index(-1), CLASSES.index(1)
NAMES = ("logistic", "transformer", "tlob")


def correlation(score: np.ndarray, outcome: np.ndarray) -> float | None:
    value = rank_ic(score, outcome)
    return value if math.isfinite(value) else None


def replay(
    market: MarketData, proba: np.ndarray, start: int, horizon: int, threshold: float
) -> dict[str, float | int | None]:
    sides = np.zeros(len(proba), dtype=int)
    valid = np.isfinite(proba).all(axis=1) & (np.arange(len(proba)) >= start)
    sides[valid] = decide(proba[valid], min_confidence=threshold)
    engine = resolve("execution", "taker", fees="base")
    attempts = engine.execute(sides, market, hold=horizon).attempts
    filled = attempts.loc[attempts["filled"].astype(bool)]
    return {
        "signals": int(np.count_nonzero(sides)),
        "trades": len(filled),
        **{
            f"{name}_bp": float(filled[f"{name}_bp"].mean()) if len(filled) else None
            for name in ("gross", "net")
        },
    }


def measure(strategy: ModelStrategy, market: MarketData, start: int) -> dict[str, object]:
    frame = market.frame
    strategy.fit(frame.iloc[:start])
    features = strategy.features(frame)
    proba = predict_rows(strategy.model, features)
    score = proba[start:, BUY] - proba[start:, SELL]
    move = forward_bp(frame, strategy.horizon)[start:]
    imbalance = features["queue_imbalance"].to_numpy()[start:]
    valid = np.isfinite(score) & np.isfinite(move) & np.isfinite(imbalance)
    return {
        "rows": int(valid.sum()),
        "confidence": float(strategy.confidence),
        "return_ic": correlation(score[valid], move[valid]),
        "imbalance_ic": correlation(score[valid], imbalance[valid]),
        "imbalance_return_ic": correlation(imbalance[valid], move[valid]),
        "ungated": replay(market, proba, start, strategy.horizon, 0.0),
        "fitted": replay(market, proba, start, strategy.horizon, strategy.confidence),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/tlob_attribution.json"))
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    rows = []
    for track, strength in (("plant", 0.15), ("null", 0.0)):
        books = build_book(args.output.parent, strength=strength)
        data_sha256 = books.fingerprint()
        for name in NAMES:
            build = builder(get(name, "model"), MODELS[name])
            for market, start, group in books:
                row = measure(build(), market, start)
                rows.append(
                    {
                        "track": track,
                        "data_sha256": data_sha256,
                        "model": name,
                        "seed": BOOK_SEEDS[group],
                        **row,
                    }
                )
                print(f"{track} {name} {BOOK_SEEDS[group]}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump({"code": code_version(), "rows": rows}, file, allow_nan=False, indent=2)
        file.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
