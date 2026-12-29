# Per-case pipeline studies

Use `Study.run_cases(output, reference, candidates, evaluate)` when a compiler or replay harness evaluates one case at a time. It uses the same pipeline inventory, budget and paired ledger as [Study.run](usage.md).

```python
from stoneburner_mlir import Study, Rejected

study = Study(
    "lift",
    {"bytes": "min", "matches": "max"},
    {"story": ["opening", "save"]},
    {"compiler": compiler_digest, "fixtures": fixture_digest, "driver": driver_digest},
    budget=2,
)

def evaluate(text, unit, case):
    result = compile_and_replay(text, unit, case)
    if result.mismatch:
        raise Rejected(result.mismatch)
    return {"bytes": result.size, "matches": result.matches, "trace": result.trace_path}

view = study.run_cases("out/story", (), [("cse",), ("inline", "cse")], evaluate)
```

Supply a driver and identities for every input, evaluator, tool and setting affecting the results. The callback receives a rendered pipeline such as `builtin.module(cse)`, then the unit and case IDs. It must return a dictionary with an integer for every declared objective. Extra JSON values are diagnostics and have no effect on selection. Units run in sorted order and cases in the supplied list order.

The returned view and `result.json` include the usual decisions plus two mappings.

- `measurements[text][unit][case]` holds the complete callback result.
- `regressions[text][unit][case]` lists the metrics worse than the reference, in declaration order. Only losing cases appear. A challenger with no losses has an empty mapping.

A challenger stops on `Rejected`, a subprocess exception or a timeout. Its `failures` entry uses the pipeline digest as in `Study.run` and identifies the unit and case. Completed measurements remain visible, and the failed case contains an `error` string. Reference failures, invalid measurements and unexpected exceptions abort the study.

Use one writer per trusted output directory. Resume reuses complete successful pipelines including diagnostics and retries failed pipelines from the first case. Changing the frozen plan or switching between batch and per-case evaluation requires a new directory.
