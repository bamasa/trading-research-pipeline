# Does magnitude help at the execution horizon?

Diagnostic protocol, 30 November 2026. Motivated by the [unstable TLOB
scores](tlob_attribution.md). Six fresh generated seeds, each run with a
planted queue signal (strength 0.15) and a matched null (strength 0).
Each seed has 36,000 snapshots gridded to one second. Fit on the first
40% and score the remaining 60% at a 30-row horizon. All target values and
the ternary cut are computed inside the fit slice. The last 30 fit rows
have no in-slice outcome and are excluded.

Use the same standardized ridge estimator (alpha 1) for both targets:
the signed forward mid return in bp or the existing −1/0/+1 code.
The latter estimates conditional mean class code with squared loss. The
comparison isolates the effect of discretizing the target under that
same linear estimator. It does not compare cross-entropy to squared loss
or retest the TLOB architecture. Repeat the pair with only queue imbalance
and with the full book feature set. Report every model and seed.

- **Magnitude hypothesis.** On the full book, continuous-target rank IC must
  improve by at least 0.02 over the ternary target on the plant on average
  and win at least five of six paired seeds. Its mean absolute null IC
  must stay below 0.05. Expect a small improvement from preserving magnitude.
- **Extra-feature hurdle.** Require the same paired margin and consistency
  for full-book versus imbalance-only continuous regression, with the same
  null limit. Expect a single feature to be competitive on this simple plant.
- **Execution hurdle.** Compare pure sign replay under the same taker
  executor and published base configuration. Separately log a fixed
  magnitude gate for the return regressions: trade only when the absolute
  forecast exceeds the round-trip cost proxy from the entry spread, base fee
  and slippage. Report zero trades as zero trades with per-trade averages
  unavailable. Show the share of realised moves that could clear that same
  proxy under perfect direction. Expect the feasible share to be small and
  the sign policy to lose after fees. No test outcomes tune a gate or model.

Report IC by seed, the return models' MSE relative to a zero forecast, and
fill-weighted gross and net bp per trade. This is a generated-data harness
comparison. Run with `python -m experiments.book_return_target`.

## Run log

**30 November 2026, code `d2168b0`.** All 48 seed/track/model cells scored.
Run `python -m experiments.book_return_target_report` to reproduce the
aggregation and apply the fixed thresholds to the raw output.

| Plant features / target | Mean return IC | MSE vs zero | Sign gross / net bp per trade | Cost-gated trades / net bp per trade |
|---|---:|---:|---:|---:|
| Book / ternary | +0.149 | — | +0.68 / −11.41 | — |
| Book / return | +0.130 | +20.4% | +0.51 / −11.58 | 31 / −12.51 |
| Imbalance / ternary | +0.206 | — | +0.51 / −11.58 | — |
| Imbalance / return | +0.206 | −0.6% | +0.49 / −11.61 | 0 / — |

The magnitude hypothesis failed. Full-book return regression lost 0.019
IC on average against the matched ternary target and won two of six pairs.
It missed the extra-feature hurdle by 0.075 IC versus imbalance-only
regression and won zero of six pairs. Its mean absolute null IC was 0.0535,
above the fixed 0.05 limit. The imbalance score ranked returns best on the
plant. The book/ternary sign policy earned the highest gross per fill of
the four; their ranking and trading metrics order them differently.

Perfect direction would clear the entry-spread cost proxy on 2.80% of
plant rows and 0.92% of null rows. All sign policies lost at base costs.
The cost gate chose 31 filled trades on the plant and 18 on the null from
the full-book regression, with negative gross and net on both. The
imbalance regression never triggered its cost gate. These measurements
support retaining imbalance as a baseline and checking cost feasibility
before spending more on architecture for this fixture.

Raw: `artifacts/book_return_target.json`.
SHA256: `f3ffc218a9fb284d75c7e9d2af4ac666aba5d7ca46067e0723c6c1a56a9e8c93`.

Summary: `artifacts/book_return_target_summary.json`.
SHA256: `54d7b44b9b9b7e6608a0f42309e82b248637edd30dbfa500a5470db300fad769`.
