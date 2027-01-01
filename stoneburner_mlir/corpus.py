"""Counterexample-guided pipeline discovery over deterministic project observations."""

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from itertools import chain
from subprocess import SubprocessError

from tqdm import tqdm

from .search import Pipeline, Step, pass_names, paths
from .study import Rejected


class _Spent(Exception):
    """No evaluator calls remain."""


_INVALID = object()


def _groups(reference, groups, depth):
    if groups is None:
        groups = {name: (name,) for name in reference}
        if depth is None:
            depth = max(0, len(reference) - 1)
    elif depth is None:
        raise ValueError("supply a depth in groups")
    return {name: pass_names(steps) for name, steps in groups.items()}, depth


@dataclass(frozen=True)
class Corpus:
    """A reference pipeline, ordered case IDs, and a deterministic observation function."""

    reference: tuple[Step, ...]
    training: Sequence[str]
    evaluate: Callable[[str, Pipeline], Hashable]
    budget: int
    holdout: Sequence[str] = ()
    merge_states: bool = True

    def __post_init__(self):
        object.__setattr__(self, "reference", pass_names(self.reference))
        for key in ("training", "holdout"):
            cases = getattr(self, key)
            if isinstance(cases, str):
                raise ValueError("expected a sequence of case IDs")
            object.__setattr__(self, key, tuple(cases))
        cases = self.training + self.holdout
        if not self.training or not all(
            isinstance(x, str) and x.strip() for x in cases
        ):
            raise ValueError("expected nonempty training cases and case IDs")
        if len(set(cases)) != len(cases):
            raise ValueError("duplicate training or holdout case")
        if (
            not isinstance(self.budget, int)
            or isinstance(self.budget, bool)
            or self.budget < 1
        ):
            raise ValueError("expected a positive execution budget")

    def search(
        self, *, reduce=False, groups=None, depth=None, allowed=None, explain=False
    ):
        """Find an observation-preserving pipeline and validate the frozen result."""
        if reduce and (groups is not None or depth is not None or allowed is not None):
            raise ValueError("reduction only takes the reference order")
        with tqdm(total=self.budget, unit="evaluation") as progress:
            run = _Run(self, progress)
            try:
                run.baseline()
                if reduce:
                    chosen = run.reduce()
                else:
                    chosen = run.refine(
                        *_groups(self.reference, groups, depth), allowed
                    )
                    if (
                        chosen is None
                        and groups is None
                        and depth is None
                        and allowed is None
                    ):
                        chosen = self.reference
                if chosen is None:
                    run.report["status"] = "no_match"
                else:
                    run.validate(chosen)
                    if explain:
                        run.explain(chosen)
            except _Spent:
                run.report.setdefault("status", "budget_exhausted")
                run.report["exhausted"] = True
            return run.report

    def proposals(self, *, depth, groups=None, allowed=None):
        """Yield distinct training observations for paired evaluation, without a match filter."""
        with tqdm(total=self.budget, unit="evaluation") as progress:
            run = _Run(self, progress)
            run.witnesses.extend(self.training[1:])
            try:
                for trial, _ in run.states(
                    *_groups(self.reference, groups, depth), allowed
                ):
                    if trial != self.reference:
                        yield trial
            except _Spent:
                return


class _Run:
    """One search, sharing per-case results across refinement and validation."""

    def __init__(self, corpus, progress):
        self.corpus = corpus
        self.progress = progress
        self.memo = {}
        self.witnesses = [corpus.training[0]]
        self.report = {
            "production": corpus.reference,
            "training": list(corpus.training),
            "holdout": list(corpus.holdout),
            "witnesses": self.witnesses,
            "counterexamples": [],
            "invalid": [],
            "executions": 0,
            "cache_hits": 0,
        }

    def observe(self, case, trial):
        """Charge for each distinct execution including rejected prefixes."""
        key = case, trial
        if key in self.memo:
            self.report["cache_hits"] += 1
            return self.memo[key]
        if self.report["executions"] >= self.corpus.budget:
            raise _Spent()
        try:
            result = self.corpus.evaluate(case, trial)
            hash(result)
        except (Rejected, SubprocessError, TimeoutError) as error:
            if trial == self.corpus.reference:
                raise
            self.report["invalid"].append(
                {"case": case, "passes": trial, "error": str(error)}
            )
            result = _INVALID
        self.progress.update()
        self.report["executions"] += 1
        self.memo[key] = result
        return result

    def baseline(self):
        """Verify the reference on every case before searching."""
        for case in chain(self.corpus.training, self.corpus.holdout):
            self.observe(case, self.corpus.reference)

    def differs(self, case, trial):
        """Compare one observation with the reference."""
        return self.observe(case, trial) != self.observe(case, self.corpus.reference)

    def mismatch(self, trial):
        """Find the first training witness against a proposal."""
        return next((c for c in self.corpus.training if self.differs(c, trial)), None)

    def reject(self, trial, case):
        """Retain a counterexample and expand the active witness set."""
        self.report["counterexamples"].append({"passes": trial, "case": case})
        if case not in self.witnesses:
            self.witnesses.append(case)

    def reduce(self):
        """Restart after each deletion so earlier dependencies are checked again."""
        trial = self.corpus.reference
        while trial:
            for index in range(len(trial)):
                shorter = trial[:index] + trial[index + 1 :]
                case = self.mismatch(shorter)
                if case is None:
                    trial = shorter
                    break
                self.reject(shorter, case)
            else:
                break
        return trial

    def states(self, groups, depth, allowed):
        """Search group transitions by the vector of active observations."""

        def state(trial):
            values = tuple(self.observe(case, trial) for case in self.witnesses)
            return trial, _INVALID if _INVALID in values else values

        def advance(current, group):
            return (
                current
                if self.corpus.merge_states and current[1] is _INVALID
                else state(current[0] + groups[group])
            )

        seen = set()
        for labels, (_, values) in paths(
            state(()),
            groups,
            depth,
            advance,
            key=lambda x: x[1] if self.corpus.merge_states else x[0],
            allowed=allowed,
        ):
            if values is not _INVALID and values not in seen:
                seen.add(values)
                yield tuple(
                    chain.from_iterable(groups[label] for label in labels)
                ), values

    def refine(self, groups, depth, allowed):
        """Restart the state graph when another example separates two prefixes."""
        while True:
            target = tuple(
                self.observe(case, self.corpus.reference) for case in self.witnesses
            )
            trial = next(
                (p for p, v in self.states(groups, depth, allowed) if v == target), None
            )
            if trial is None:
                return None
            case = self.mismatch(trial)
            if case is None:
                return trial
            self.reject(trial, case)

    def validate(self, trial):
        """Evaluate the fixed choice on held-out cases once."""
        failed = [c for c in self.corpus.holdout if self.differs(c, trial)]
        self.report.update(
            candidate=trial,
            failed_holdout=failed,
            status="rejected" if failed else "matched",
        )

    def explain(self, trial):
        """Find training witnesses for individual deletions and adjacent swaps."""
        evidence = self.report["probes"] = []
        for index, name in enumerate(trial):
            left, right = trial[:index], trial[index + 1 :]
            probes = {"remove": left + right}
            if right and name != right[0]:
                probes["swap"] = left + right[:1] + (name,) + right[1:]
            for operation, passes in probes.items():
                evidence.append(
                    {
                        "operation": operation,
                        "index": index,
                        "passes": passes,
                        "case": self.mismatch(passes),
                    }
                )
