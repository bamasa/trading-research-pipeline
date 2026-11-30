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
