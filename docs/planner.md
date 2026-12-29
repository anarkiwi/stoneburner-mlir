# Fact discovery and emission planning

Use `discover_facts({case_id: (predicates, label)})` on development cases. Supply categorical values with identical keys across observations and labels justified by a semantic oracle. The solver selects a minimum number of predicates preserving all observed sets of labels. Each witness adds a necessary separating clause. Identical inputs with inconsistent labels are reported in `ambiguous` and produce no rule. Rules apply only to observed projections. Validate on independent programs before using any generalization.

```python
from stoneburner_mlir import Alternative, extract, refine

options = {
    "call": {
        "inline": Alternative((0, 2), requires=("pure",)),
        "bind": Alternative((1, 0), children=("slot",)),
    },
    "slot": {"temporary": Alternative((0, 1))},
}
plan = extract(options, facts={"pure"})
assert plan["selected"] == {"call": "inline"}
```

Cost vectors have uniform length and are minimized lexicographically after adding each active site's cost once. All unreferenced sites are roots. Every selected alternative activates its children and requires all named facts. Acyclic forests use bottom-up dynamic programming. Shared sites and excluded conjunctions use exact integer optimization with Z3. Cycles are invalid. Unsatisfiable plans raise `Infeasible`. Inspect `missing` and `excluded` for unavailable choices.

Use `refine(options, evaluate, budget=10, facts={"pure"}, checkpoint=path, context=identity)` to validate candidates. Include the evaluator, inputs and settings in identity. Return None for a valid assignment or a dictionary with `choices` and a counterexample. Return the full assignment unless a smaller conjunction alone is sufficient to prove failure. The first accepted plan minimizes the declared costs subject to those exclusions. The budget counts all attempted plans including prior attempts. Exhausting it without success leaves no plan in the checkpoint. The evaluator enforces timeouts. Use one writer.

For a completed batch Study, construct a second Study with the same protocol and disjoint cases and call `held.confirm(development_directory, arm_digest, primary_metric, evaluate)`. The ledger locks the nomination before any evaluation on held-out data. Confirmation does not install a policy.
