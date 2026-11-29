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
