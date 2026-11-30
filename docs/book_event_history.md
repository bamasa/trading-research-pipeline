# Does recent trade history improve on queue history?

Diagnostic fixed on 30 November 2026. [Event History Over
Scale](https://arxiv.org/abs/2610.02917) reports that actual order-message
histories improved price-trend classification compared with snapshots. Here
the available increment is public execution prints. This is a smaller L2 plus
prints analogue, with no order identities, cancellation attribution or claim
of replication.

Use six new generated seeds per track, paired between strength 0.15 and
strength 0. Fit a ridge model on the first 40% of each 1-second tape for
30-second forward mid returns. No label crosses the fit boundary. Compare
touch imbalance, touch with a trailing 15-second mean and change, and that
same book history with trailing signed share of traded notional and print
rate. Prints at the row timestamp are included. Those after it are excluded.
The three variants share the scoring rows and existing taker executor.

The primary effect is the last variant's improvement in Spearman return IC
over queue history: mean paired delta at least +0.02, at least five of six
positive pairs and mean absolute null IC below 0.05. Expect small gains at
most because the generator gives both observations the same latent driver.
Report gross and base-tier net per fill for every variant. Positive IC
does not clear the execution hurdle. Cost-adjusted engineering results on
these generated tapes cannot establish historical or live performance.

Run `python -m experiments.book_event_history`. This fixed comparison is
separate from the agent's development search, which uses other seeds.

## Run log

**30 November 2026, code `f31e7e9`.** All 36 model/seed/track cells completed.

| Plant features | Mean return IC | Gross bp per fill | Net bp per fill |
|---|---:|---:|---:|
| Touch | +0.172 | +0.77 | −11.32 |
| Touch and queue history | +0.175 | +0.57 | −11.52 |
| Queue history and prints | +0.161 | +0.40 | −11.69 |

Adding prints lost 0.0143 mean IC against queue history and won three of six
paired seeds. Mean absolute null IC was 0.0573. The registered increment
failed all three conditions. The execution comparison also favoured the
simple touch model on these tapes, with negative net for all variants.

Output: `artifacts/book_event_history.json`.
SHA256: `39ee3950323f776c8670b462a84820fb26f957ac4f345b22426db42bb9a2483e`.
