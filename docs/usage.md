# Search and evaluation


[Corpus-guided discovery](corpus.md) · [Case measurements](cases.md)
Use a new output directory per development experiment. A study fixes a reference, an ordered source of challengers, metric directions, case inventory and evaluator identity. Only the first budgeted distinct challengers are tested. Failed arms occupy slots. The baseline is free.

```python
from llvm_irbridge import MLIR, Pass
from stoneburner import provenance
from stoneburner_mlir import Study, pipelines

study = Study(
    project="lift",
    metrics={"bytes": "min", "covered": "max"},
    cases={"story": ["opening", "save"]},
    context={"files": provenance(["story.bin", "scripts.json", "evaluate.py"]),
             "compiler": compiler_digest, "seed": 42, "timeout_s": 30},
    budget=12,
)
options = pipelines(
    [Pass("canonicalize"), MLIR.function("cse"), "inline"], depth=3,
    allowed=lambda prefix, name: name != "inline" or "canonicalize" in prefix,
)
report = study.run("out/lift", ("canonicalize",), options, evaluate)
print(report["recommended"])
```

Steps may mix strings, `Pass` objects and nested MLIR managers. Search, callbacks and saved studies use the rendered strings, so equivalent spellings share one identity.

Supply the actual compiler digest and evaluator. Pass each rendered string as one argument to `mlir-opt` using `--pass-pipeline=`. Use pass-manager syntax without CLI dashes. Nested managers and option blocks can each be one step. For fixed phases or conditional configurations, supply your own iterable of tuples and resolve project-specific step names in the evaluator. A prefix predicate must permit every intermediate prefix. Filter final candidates separately for mandatory phases.

## Native contract

Run the same frozen inputs, settings and resource limits on every arm. The callback receives the complete pipeline string. It must enforce timeouts and check semantics before returning exact integers for every declared unit, metric and case.

```python
{"story": {"bytes": {"opening": 260, "save": 96},
           "covered": {"opening": 88, "save": 37}}}
```

Raise `stoneburner_mlir.Rejected` with the failing case and counterexample or artifact path. Subprocess errors and timeouts also exclude challengers. Baseline failure, malformed measurements and unexpected exceptions abort the study. Use a deterministic measurement protocol and include all evaluator, toolchain, input and environment changes in context.

The registered plan binds a SHA-256 digest of the pipeline inventory. See `pipelines.json` for exact strings and `result.json` for failures, decisions, nominations and the Pareto frontier. The Stoneburner ledger stores paired evidence. Gains and losses aggregate separately per metric, so one case cannot compensate for a loss on another. Recommendations intersect nominations with the frontier, retain ties and can be empty. Confirm independently on fresh cases before adopting a change.

Reuse the same trusted directory with one writer to resume. Successful measurements are cached by pipeline under the frozen plan. Failures are retried. Use a new directory for fresh measurements. The ledger's spent count covers imported comparisons only.

## Choosing a search

- **PySayMe** can initialize a training projection with its empty pipeline and feed `paths(initial, passes, depth, advance, key=digest)` the lab's single-pass runner. Each step returns the new immutable projection. Use `(steps for steps, state in paths(...))` as challengers. Replay whole pipelines to check unsafe observations and measure matches. Keep held-out projections separate.
- **Dezorkify** can vary the canonicalization, CSE and promotion stages around fixed recovery passes. Freeze story, scripts and seeds. Reject transcript, object-state and fault mismatches before scoring coverage and runtime.
- **Deity Informant** can supply grouped inlining, scalar promotion and CFG stages. Keep reinlining policy and lowering settings in context. Compile emitted C and compare ordered volatile accesses and sensitive reads with interpreter traces before measuring size and complexity.

State search assumes deterministic transitions and a key that captures everything affecting subsequent steps and observations. Each state/pass edge runs once. Breadth-first search discards a path only when another reaches the same state with a subset of its distinct capabilities in no more steps. This preserves optima for state-based objectives and monotone capability and length costs. A history-dependent prefix predicate disables pruning. For timing, ordering evidence or other path-dependent objectives use `pipelines` to retain distinct histories. Depth bounds discovery separately from the whole-pipeline replay budget. Both searches can grow exponentially.
