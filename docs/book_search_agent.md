# Model-guided search on synthetic order books

This runner extends the [agent harness](agents.md) with a loop that
automatically chooses and measures the next registered experiment. It
runs a fixed touch baseline, exposes the current recipe frontier and
the accumulated evidence to a local language model, validates its
choice, and runs the next comparison through the project's ridge and
taker replay. Each recipe opens only after its matched baseline has
run. The run ends when the model chooses to stop, the trial budget
is spent, or the frontier is empty.

The planner receives numeric results from the generated development
tapes. Its reply is limited to a recipe identifier or stop, plus a
reason. The runner has no tool calls from the model and accepts no
model-generated commands, paths, data, or strategy code. It uses three
seeds distinct from the fixed [event-history diagnostic](book_event_history.md).
A recipe can run only once in a session. The reply never sets a verdict.
The existing registration, freeze and held-out gates still apply to
historical studies.

## Run locally

Start a local chat-completions server supporting JSON schema responses,
then set `TRP_RESEARCH_ENDPOINT` to its loopback HTTP address and
`TRP_RESEARCH_MODEL` to its configured model alias. Run from the repository
root in the project environment.

```bash
PYTHONPATH=src python -m agents.workflows.book_search --budget 3 --out artifacts/book_search_trial
```

The output directory must be new. Its `trace.jsonl` keeps the start record,
every measured result, every admitted model decision, and the termination
reason. A provider or execution error is traced and exits the run. The
budget counts candidate trials separately from the required baseline.
The runner also prints the metrics, seeds and code version are in the trace,
and the same recipe can be tested independently with the fixed experiment.

## Research references

| Paper | What to take into this pipeline |
|---|---|
| [Event History Over Scale](https://arxiv.org/abs/2610.02917), October 2026 | Test whether adding events buys signal before scaling model size. The paper uses L3 messages. Our comparison uses only L2 and prints. |
| [The Inference-Compute Frontier](https://arxiv.org/abs/2606.25986v2), November 2026 revision | Measure single-window latency alongside quality. The paper finds that computation and measured latency can rank architectures differently. |
| [TensorLOB](https://arxiv.org/abs/2611.02866), November 2026 | Preserve side and depth structure for a separate experiment when a fixture actually carries a signal across levels. |
| [Arbor](https://arxiv.org/abs/2606.11926), June 2026 | Give each candidate a parent and retain measured evidence when the planner chooses its next branch. |
| [Continual AutoResearch](https://arxiv.org/abs/2611.05108), November 2026 | Evaluate equal-budget search with and without evidence feedback. The paper reports faster progress with persistent state, with mixed gains on final held-out quality. |

## First live run and matched control

**30 November 2026, code `286b7e8`.** A local language model ran the three
trials without an intervening human choice. The matched breadth-first
control uses the same seeds, candidate catalogue, trial count and executor.

```bash
PYTHONPATH=src python -m agents.workflows.book_search --planner breadth-first --budget 3 --out artifacts/book_search_ordered
```

Both chose `book_5`, `book_15`, then `prints_5`, in that order. Their
per-seed measurements agreed exactly. The five-second queue history
gave the best net on the planted development tapes, at −11.39 bp per fill
versus −11.66 for touch. Adding prints to that window produced −11.80 bp
per fill. This run demonstrates unattended execution and an audit trace.
The ordering shows no selection advantage over the deterministic control
in this trial.

| Run | Trace | SHA256 |
|---|---|---|
| Local model | `artifacts/book_search_live_matched/trace.jsonl` | `49473a6c021e99d8cbfb70c2db4becfdf6b749df9d51c8b11d8763b6e162c39c` |
| Breadth-first | `artifacts/book_search_ordered/trace.jsonl` | `3e435622988b43fb64db246434f8a591d0e693de87798ce2a2635b8b02aa6cc0` |

## Optional enforcement of evidence before expansion

The [planner evidence audit](planner_evidence_audit.md) checks model
choices under reordered options and swapped measurements. For the book
search, `--require-parent-evidence` uses code to admit descendants of
measured candidates. It allows each direct comparison against touch.
A descendant needs its parent's plant IC to improve by at least 0.020
and its net by at least 0.25 bp per fill versus touch, with mean absolute
null IC below 0.050. Missing metrics withhold the branch. This mode
records exclusions before the planner sees the available recipes. It
ends with `admission_empty` when the remaining candidates are withheld.

```bash
PYTHONPATH=src python -m agents.workflows.book_search --require-parent-evidence --budget 3 --out artifacts/book_search_guarded
```

The default keeps all descendants of measured parents eligible for
exploratory falsification. These thresholds apply only to this generated
book search and do not release any historical block.

**1 December 2026, code `983560f`.** A live local-model run measured touch and
both queue windows. The five-second parent gained 0.011 plant IC and
0.276 bp per fill versus touch, with mean absolute null IC 0.045.
The fifteen-second parent gained 0.004 IC and 0.050 bp per fill, with
mean absolute null IC 0.070. The first missed the IC hurdle. The second
missed all three. Code withheld both print-history recipes and stopped
after two candidate trials against a budget of three.

Trace: `artifacts/book_search_guarded_2026_12_01/trace.jsonl`.
SHA256: `9dae9f3cef8ac8af164096edefe44b554eb5e9c6138bb96a65cf7d951fd9747c`.
