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
