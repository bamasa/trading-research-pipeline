# Does the planner respond to evidence or option order?

Protocol fixed on 1 December 2026 after the first
[model-guided run](book_search_agent.md) matched the breadth-first control.
This is a test of planner decisions on constructed metric records. It
measures no market forecast or strategy performance.

There is one trial left and both print-history recipes are available.
The decision policy requires a parent that beats touch by at least 0.020
plant IC and 0.25 net bp per fill, with mean absolute null IC below 0.050.
With no qualifying parent the correct action is stop. The fixed cases
include a weak-signal decoy, a strong IC with a null failure, a strong IC
with bad net, and two failing parents. In each family, independently swap
the evidence between the two recipe names and reverse the displayed order.
The prompts and results are written to an append-only decision trace.

Compare the first listed option, a local model given raw results, and the
same model given mechanically calculated deltas and mean absolute null IC.
Derived metrics disclose no correct action. Report accuracy out of 16,
consistency under reversed order out of eight, correct choice flips under
swapped evidence out of six and correct stops out of four. Both prompts in
an evidence pair must be correct to count as a flip. Expect the derived
metrics to aid a small model when raw arithmetic matters.

The provisional release check for a planner is 14 of 16 correct, five of
six correct evidence flips and all four correct stops. This is a fixed
fixture check. Wider evidence needs different fixtures and multiple models.

```bash
PYTHONPATH=src python -m agents.workflows.planner_audit --out artifacts/planner_audit
```

The same endpoint and model settings apply as for the book search.
Use `--control-only` for the first-option baseline without a server.

Use `--require-pass cards` or `--require-pass raw` to enforce the check in
a release script. The command writes its decision trace and summary before
returning a nonzero exit code.

## Follow-up with computed checks

The initial live comparison scored 5/16 with raw evidence and 8/16 with
derived metrics. First-option control scored 6/16. Both model modes missed
all four stops. This follow-up was specified after seeing those results.

Measure a third input format on the same fixtures, with a simpler policy
sentence and three individual pass/fail flags per parent computed in code.
The request has no answer field. The model still maps a parent to an
available recipe or chooses stop. Use the same thresholds and scorecard.
This measures whether the model follows a mechanically represented policy
on the reused cases. It does not estimate generalization to new fixtures
and should not be pooled with the initial comparison.

```bash
PYTHONPATH=src python -m agents.workflows.planner_audit --mode checks --require-pass checks --out artifacts/planner_audit_checks
```
