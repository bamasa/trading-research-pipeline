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
