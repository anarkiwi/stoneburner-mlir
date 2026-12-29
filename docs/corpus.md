# Discovering pipelines from a corpus

Supply a deterministic observation of a complete pipeline on one immutable
case. Train on small, diverse cases first. Reserve independent families for
validation and remove duplicate inputs before assigning IDs.

```python
from stoneburner_mlir import Corpus

groups = {
    "promote": ("canonicalize", "mem2reg"),
    "inline": ("inline", "symbol-dce"),
    "simplify": ("canonicalize", "cse"),
    "propagate": ("sccp", "canonicalize", "cse"),
}
reference = sum(groups.values(), ())
experiment = Corpus(reference, training_ids, observe, budget=500, holdout=unseen_ids)
result = experiment.search(groups=groups, depth=3, explain=True)
```

Implement `observe(case_id, steps)` with your optimizer and return a hashable
state such as a digest of its entire output. Reject invalid pipelines with
`Rejected`. Enforce a timeout in the runner. The reference must succeed. Each
distinct case and pipeline pair costs one evaluation, including failed calls,
reference checks and holdouts. Results are memoized within one invocation.

## How to read a result

- Breadth-first search tries the fewest steps or groups first. Names may repeat.
  It considers the first training case and adds the first counterexample until
  a proposal matches the training set. Each restart reuses measurements.
  `witnesses` gives the active cases. `counterexamples` links proposals to cases.
- The frozen choice is evaluated on holdouts once. A `rejected` result retains
  the proposal and failing IDs. Changing the search using those failures turns
  those cases into development data. Reserve new cases for confirmation.
- With no explicit depth, groups or constraints, the search checks shorter
  sequences of the reference passes and falls back to the reference itself.
  A bounded space can yield `no_match`. A budget interruption before validation
  returns `budget_exhausted`. A completed result with `exhausted` has incomplete
  optional diagnostics.
- `explain=True` checks individual removals and adjacent swaps of the expanded
  candidate on training cases. Each probe records its zero-based index and the
  first failing case, or null if all observations agree. These are local
  dependencies. Removing two steps together can behave differently.
- `search(reduce=True)` repeatedly removes one pass while preserving training
  observations. It stops when every remaining pass has a witness. This is a
  deletion minimum in the reference order. It need not be globally shortest.

## Exploring improvements

Use `proposals` when the goal permits different output. It yields one representative
per distinct training observation vector and excludes the reference sequence.
Freeze this inventory before evaluating expensive semantic checks. Use a
separate execution budget for the paired study.

```python
options = experiment.proposals(groups=groups, depth=3)
view = study.run_cases(output, reference, options, measure)
```

The search budget bounds observations. The [case study](cases.md) budget
bounds whole challengers. A graph layer can exhaust the search budget before
producing a candidate. Use a smaller depth or coarser groups to control growth.
Use `allowed(prefix, name)` for legal group transitions.

Equal observations must permit equivalent continuations for state merging.
Invalid prefixes are terminal by default. Set `merge_states=False` for a
projection that hides relevant state or when later passes can repair invalid
prefixes. This explores more prefixes. Proposals still deduplicate final
observations. Use `pipelines` for path-dependent costs. A match establishes
agreement on the measured inputs under the supplied observation only.
