# Does a longer hold offset trading costs?

Diagnostic fixed on 30 November 2026. Reuse the six generated tapes and
six matched controls in [the return-target comparison](book_return_target.md).
These tapes have already been inspected at 30 seconds.

Replay the fixed sign of current touch imbalance at holds of 5, 15, 30,
60, 120 and 300 seconds. Each hold uses the same decision rows: after
the 40% split and before the last 300 seconds. Use the existing taker
executor, one position at a time, and reprice its exact fills with the
benchmark fee ladder. Spread, slippage and fills stay fixed in repricing.
For each hold report correlation with the forward mid return, the fraction
of realised absolute moves that exceed the entry-spread round-trip cost
proxy, and fill-weighted net bp per trade. That fraction is a descriptive
measure, not the return of a strategy with foresight.

The question is whether increasing hold time gives the rule more room to
pay costs while the imbalance signal persists. Expect higher cost coverage
and lower IC at longer holds. Treat a positive base-fee point as a lead
only if the planted tape is net positive on at least five of the six seeds
and the matched null has non-positive pooled net at that same hold. Show
every point and make no strategy selection from this reused fixture.

Run `python -m experiments.book_cost_frontier`.

## Run log

**30 November 2026, code `f62de9d`.** All 72 seed/track/horizon cells scored.

| Hold (s) | Plant IC | Moves above cost proxy | Fills | Net bp/trade at base | Net at zero fee | Null net at base |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | +0.311 | 0.0% | 4,824 | −11.70 | −0.70 | −12.11 |
| 15 | +0.281 | 1.1% | 1,608 | −11.41 | −0.41 | −12.06 |
| 30 | +0.207 | 2.8% | 804 | −11.35 | −0.35 | −12.02 |
| 60 | +0.152 | 8.4% | 402 | −11.18 | −0.18 | −11.98 |
| 120 | +0.087 | 20.7% | 204 | −11.07 | −0.07 | −12.10 |
| 300 | +0.033 | 43.7% | 84 | −12.74 | −1.74 | −13.00 |

Longer holds expanded the share of realised moves large enough to pay
the cost proxy while sharply reducing the rule's IC. No plant seed and
horizon covered the base tier. The pooled fixed-fill replay lost at every
horizon even with zero taker fees, with spread and slippage still charged.
The smallest loss at zero fee was 0.07 bp/trade at 120 seconds. These
are measurements on the generated tapes.

Output: `artifacts/book_cost_frontier.json`.
SHA256: `24e0eec23f04767dd23c3f33207917d2665084d18bfa6c682de32ad6a4d01db9`.
