"""Compare the dual-axis model with simpler controls on generated book data."""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from functools import partial
from pathlib import Path

from trading_research.bench import MarketCache, run, write_card
from trading_research.bench.tracks import BOOK_SEEDS, BOOK_TRAIN_SHARE, TRACKS, Panel, TrackData
from trading_research.plugins import get
from trading_research.plugins.market import MarketData, demo_market

STEPS = 18_000
SEQUENCE = {
    "window": 16,
    "channels": 16,
    "heads": 4,
    "levels": 2,
    "max_epochs": 3,
    "batch_size": 256,
    "seed": 42,
    "device": "cpu",
}
MODELS = {
    "logistic": {},
    "order_flow": {},
    "transformer": SEQUENCE.copy(),
    "tlob": SEQUENCE.copy(),
}


def build_book(_root: Path, *, strength: float) -> TrackData:
    markets: list[Panel | list[tuple[MarketData, int]]] = []
    for seed in BOOK_SEEDS:
        market = demo_market(steps=STEPS, seed=seed, signal_strength=strength)
        start = int(len(market.frame) * BOOK_TRAIN_SHARE)
        markets.append([(market, start)])
    return TrackData(markets)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/tlob_synthetic"))
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    tracks = [
        replace(
            TRACKS[name],
            name=f"mini-{name}",
            source=f"generated {STEPS} snapshots per seed; {BOOK_SEEDS}; strength {strength}",
            build=partial(build_book, strength=strength),
        )
        for name, strength in (("planted-book", 0.15), ("null-book", 0.0))
    ]
    cache = MarketCache(args.output)
    for name, params in MODELS.items():
        card = run(get(name, "model"), params, tracks, cache)
        print(write_card(card, args.output), flush=True)
        if any(score.status != "scored" for score in card.scores):
            raise RuntimeError(f"{name} was not scored: {[score.reason for score in card.scores]}")


if __name__ == "__main__":
    main()
