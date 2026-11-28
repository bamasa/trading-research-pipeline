# Dual-axis order-book attention on generated markets

Frozen engineering comparison, 28 November 2026. Synthetic fixtures only.

A TLOB-inspired classifier attends separately to steps within a trailing window
and to the history of each feature. It trains from scratch with the repository's
sequence loop. The two branches are fused only at classification. This is an
adaptation of [TLOB](https://arxiv.org/abs/2502.15757) to the pipeline's existing
book features and labels.

## Comparison fixed before the run

Run `python -m experiments.tlob_synthetic`. The script is the machine-readable
specification for the miniature benchmark. It uses three existing benchmark
seeds, 18,000 snapshots each, with imbalance strength 0.15 and a matched
strength-0 control. The first 40% goes to fit and threshold selection, the rest
to replay. The original benchmark's executor, base fees, 19 time-shift
placebos, break-even taker fee and fee ladder are reused. The tracks have new
names and fingerprints because their length differs from the existing board.

There are four models, one configuration each: logistic regression, the
imbalance rule, the temporal transformer and the dual-axis model. Both networks
get the same feature frame, lookback, hidden width, optimiser budget and seed.

- **Signal recovery.** Require positive gross bp per trade, gross t at least
  3, and a gross return ahead of at least 95% of the shifted controls. The
  imbalance rule is expected to recover the planted effect. The classifier
  may do so through the supplied imbalance feature.
- **Null control.** Require a pass on the harness's null rule. A null failure
  invalidates comparison of the classifier's planted result.
- **Incremental value.** Require signal recovery and a clean null before
  comparing net bp per trade. Record the gap versus the temporal transformer
  and the strongest simpler control. Negative net kills the claim that the
  model pays even in this fixture. The generator plants a simple signal, so
  extra attention is expected to add little.

These are engineering checks. A real-market study requires a separate frozen
registration and prospective evaluation before any strategy claim.

## Run log

**28 November 2026, code `cc073b7`.** The first conformance check found
batch-shape-dependent floating-point differences in the exact look-back check.
A fixed inference batch shape removed them. The regression test compares a
single-window prediction with the batch prediction. The corrected plugin passed
protocol, fit and prediction causality, declared look-back, and all four
execution paths on CPU and on Apple MPS. The generic planted check skips window
models; the miniature benchmark below covers that case on contiguous windows.

| Plant, base fee | Trades | Gross bp/trade | Gross t | Net bp/trade | Placebos beaten |
|---|---:|---:|---:|---:|---:|
| Order flow | 179 | +1.67 | 3.63 | −10.44 | 19/19 |
| Temporal transformer | 136 | +1.19 | 2.41 | −10.89 | 19/19 |
| Logistic | 94 | +0.60 | 1.25 | −11.55 | 11/19 |
| Dual attention | 121 | −0.21 | −0.36 | −12.30 | 7/19 |

The imbalance rule recovered the planted edge. The dual-axis model missed
it and lost more than every control at the base fee. All four passed the null.
At a hypothetical zero taker fee, the dual-axis model still lost 1.30 bp/trade.
Its incremental-value condition was not met. Numbers are from the corrected
run, which reproduced the first run's trades and scores. No market data entered
either run.

Reproduce with `python -m experiments.tlob_synthetic --output artifacts/tlob_synthetic_verified`.
The corrected cards are under that directory, at `<model>/card.json`.

| Model | Card SHA256 |
|---|---|
| logistic | `e6075220d889b8aad0a92029807f5791dddb9e9f6ff2f159ebee947dfcab4f53` |
| order_flow | `b4d11a5321f5cf6b3164f26d60e1d39d732b87c9d34d5c95fea0c080e5cbb7c9` |
| transformer | `9518fba2e1d5a3805c9de6e3e204f0b0af4948e5be9d7ab6df37d076a46d0364` |
| tlob | `c6d93e5531c8816e74ecf1305a5740edbe8d4ed3f6f56e733e4df30a052f5536` |
