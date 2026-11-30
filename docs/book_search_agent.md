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
