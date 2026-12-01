# Where synthetic order-book predictability is lost

Diagnostic protocol, 30 November 2026. It revisits the same three synthetic
seeds and frozen models from [the initial comparison](tlob_synthetic.md). The
initial trade results are already known. The score-level decomposition is
exploratory and uses no historical market data.

The signed score is P(buy) minus P(sell). Measure its Spearman correlation
with the same 30-row forward return used in the original benchmark, and with
touch imbalance, separately by seed. Use the current imbalance's correlation
with forward return as a positive control. Compare the existing fitted gate
with the same directional rule at a zero confidence floor. Apart from that
floor, both use identical probabilities, fills, hold and base costs. All
predictions and replay decisions are evaluated after the original split.
Every fit and threshold choice uses only the original pre-replay block.

- Evidence of score recovery requires positive return IC on all three plant
  seeds and mean plant IC at least 0.02 above mean null IC. Strong alignment
  with imbalance alone does not suffice.
- Evidence that the gate discards useful predictions requires score recovery
  and positive ungated gross bp/trade, with the fitted gate lowering gross
  bp/trade on at least two seeds. Gross and net are reported separately.
- Net below zero under both policies means neither policy pays the base fee
  on that track. Neither policy is selected for deployment by this diagnostic.

Expected outcome: the simple imbalance shows clearer plant/null separation
than the neural scores. Either threshold policy is expected to lose after
costs. Report every model, market condition and seed without choosing a
different threshold or seed after the run.

Run `python -m experiments.tlob_attribution`. The JSON contains the commit,
market fingerprints, per-seed correlations and both replay results.

## Run log

**30 November 2026, code `81f46f5`.** All 18 model/seed/track cells ran.
The fitted policy matched the first comparison's data fingerprints, trade
counts and weighted gross/net per trade in every model and track. Correlations
in the table are averaged across seeds. Trade returns are weighted by fills.

| Score | Plant return IC by seed | Mean plant IC | Mean null IC | Mean plant IC with imbalance |
|---|---|---:|---:|---:|
| Raw imbalance | +.228, +.209, +.193 | +.210 | +.008 | — |
| Logistic | +.075, +.176, −.042 | +.070 | +.030 | +.313 |
| Temporal transformer | +.003, +.095, +.121 | +.073 | +.016 | +.488 |
| TLOB | −.045, +.216, −.023 | +.049 | +.002 | +.082 |

| Plant policy | Ungated trades | Ungated gross / net bp | Fitted trades | Fitted gross / net bp |
|---|---:|---:|---:|---:|
| Logistic | 213 | +0.54 / −11.56 | 94 | +0.60 / −11.55 |
| Temporal transformer | 213 | +0.36 / −11.74 | 136 | +1.19 / −10.89 |
| TLOB | 213 | +0.59 / −11.51 | 121 | −0.21 / −12.30 |

TLOB's score failed the three-seed recovery criterion. Removing the confidence
floor lifted its pooled gross by 0.80 bp/trade and gross on two of three
seeds. That is a sensitivity to the gate, with score recovery still unproven.
The temporal transformer cleared the score criterion and its fitted gate
improved gross on two seeds. No model paid base costs under either policy
on either track.

A useful next control is a direct regression on the execution-horizon return,
with a fitted imbalance-only regression as its reference, on fresh synthetic
seeds. This can test whether the three-class objective is the bottleneck
before another architecture search.

Output: `artifacts/tlob_attribution.json`.
SHA256: `809fc443468f980f0e5d904d8273c62bc5111577d024bf2773f3871a8781ffe9`.
