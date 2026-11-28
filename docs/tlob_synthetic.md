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
