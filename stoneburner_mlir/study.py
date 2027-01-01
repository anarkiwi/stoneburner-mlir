"""Register and replay an inventory of whole MLIR pipelines."""

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import islice
from operator import gt, lt
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory

from llvm_irbridge import pass_pipeline
from stoneburner import (
    Ledger,
    decode,
    digest,
    encode,
    protected_bundle,
    protected_coordinates,
)
from stoneburner.exact import PROTECTED
from stoneburner.protected import effects
from tqdm import tqdm

from .search import pass_names


class Rejected(Exception):
    """The evaluator found a semantic counterexample."""


def pipeline(steps, anchor="builtin.module"):
    """Render pass-manager syntax, preserving nested managers and pass options."""
    return pass_pipeline(pass_names(steps), anchor)


def _inventory(reference, candidates, budget):
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError("expected a positive challenger budget")
    unique = dict.fromkeys([pipeline(reference)])
    for text in map(pipeline, candidates):
        unique[text] = None
        if len(unique) > budget:
            break
    return {digest(text.encode()): text for text in unique}


def _write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(encode(value))
    temporary.replace(path)


_FAILURES = (Rejected, SubprocessError, TimeoutError)


@dataclass
class _Cases:
    study: "Study"
    evaluate: Callable[[str, str, str], dict]
    measurements: dict = field(default_factory=dict)

    def __call__(self, text):
        reference = not self.measurements
        records = self.measurements[text] = {}
        cases = self.study.cases
        pairs = ((u, c) for u in sorted(cases) for c in cases[u])
        for unit, case in tqdm(
            pairs, total=sum(map(len, cases.values())), unit="case", leave=False
        ):
            try:
                values = self.evaluate(text, unit, case)
            except _FAILURES as error:
                if reference:
                    raise
                reason = f"{type(error).__name__}: {error}"
                records.setdefault(unit, {})[case] = {"error": reason}
                raise Rejected(f"{unit}/{case}: {reason}") from error
            if not isinstance(values, dict) or any(
                not isinstance(values.get(key), int) or isinstance(values[key], bool)
                for key in self.study.metrics
            ):
                raise ValueError(f"{unit}/{case}: expected integer measurements")
            records.setdefault(unit, {})[case] = decode(encode(values))
        return records

    def scores(self, text, records):
        """Project the protected integer measurements, retaining diagnostics on resume."""
        self.measurements[text] = records
        return {
            unit: {
                metric: {case: values[metric] for case, values in cases.items()}
                for metric in self.study.metrics
            }
            for unit, cases in records.items()
        }

    def report(self):
        """Compare completed cases with the same cases in the reference."""
        reference, *others = self.measurements
        before = self.measurements[reference]
        regressions = {}
        worse = {k: gt if d == "min" else lt for k, d in self.study.metrics.items()}
        for text in others:
            losses = regressions[text] = {}
            for unit, cases in self.measurements[text].items():
                for case, values in cases.items():
                    old = before[unit][case]
                    if isinstance(values.get("error"), str) and len(values) == 1:
                        continue
                    lost = [
                        k for k, compare in worse.items() if compare(values[k], old[k])
                    ]
                    if lost:
                        losses.setdefault(unit, {})[case] = lost
        return {"measurements": self.measurements, "regressions": regressions}


def _measure(root, plan, arm, text, evaluate):
    path = root / f"{arm}.json"
    cached = path.exists()
    raw = decode(path.read_bytes()) if cached else evaluate(text)
    result = evaluate.scores(text, raw) if isinstance(evaluate, _Cases) else raw
    effects(plan, result, result)
    if not cached:
        _write(path, raw)
    return result


@dataclass(frozen=True)
class Study:
    """A development corpus with frozen evaluator identity and exact objectives."""

    project: str
    metrics: dict[str, str]
    cases: dict[str, list[str]]
    context: dict
    budget: int

    def _plan(self, arms):
        if not self.context:
            raise ValueError("supply evaluator, toolchain and corpus identity")
        return {
            "project": self.project,
            "budget": self.budget,
            "scope": "development",
            "protocol": {
                PROTECTED: self.metrics,
                "context": self.context,
                "inventory": digest(encode(arms)),
                "reference": next(iter(arms)),
            },
            "coordinates": protected_coordinates(self.metrics),
            "units": sorted(self.cases),
            "gates": [],
            "protected_cases": {
                unit: dict.fromkeys(self.metrics, cases)
                for unit, cases in self.cases.items()
            },
        }

    def confirm(self, output, arm, primary, evaluate):
        """Lock one recommended batch pipeline before measuring independent cases."""
        root = Path(output)
        result = decode((root / "result.json").read_bytes())
        arms = result["pipelines"]
        if arms[arm] not in result["recommended"]:
            raise ValueError("confirmation requires a recommended pipeline")
        dev = decode((root / "plan.json").read_bytes())
        plan = self._plan(arms)
        plan["protocol"]["reference"] = dev["protocol"]["reference"]
        if plan["protocol"] != dev["protocol"]:
            raise ValueError("incompatible confirmation protocol")
        plan["scope"] = "confirmation"
        reference = plan["protocol"]["reference"]
        path = root / "confirmation" / "plan.json"
        path.parent.mkdir(exist_ok=True)
        with Ledger(root / "ledger.sqlite") as ledger:
            study = ledger.register(root / "plan.json", reference)
            _write(path, plan)
            ledger.lock(study, arm, primary + ".gain", path)
            pair = path.parent / "pair"
            protected_bundle(
                pair,
                plan,
                reference,
                arm,
                evaluate(arms[reference]),
                evaluate(arms[arm]),
                [],
                case_witnesses=True,
            )
            return ledger.confirm(pair)

    def run_cases(self, output, reference, candidates, evaluate):
        """Evaluate (pipeline text, unit, case) for a flat metrics and diagnostics dict."""
        return self.run(output, reference, candidates, _Cases(self, evaluate))

    def run(self, output, reference, candidates, evaluate):
        """Compare distinct challengers, resuming matching successful measurements."""
        arms = _inventory(reference, candidates, self.budget)
        plan = self._plan(arms)
        if isinstance(evaluate, _Cases):
            plan["protocol"]["measurement"] = "cases-v1"
        root = Path(output)
        root.mkdir(parents=True, exist_ok=True)
        path = root / "plan.json"
        if path.exists() and path.read_bytes() != encode(plan):
            raise ValueError("output belongs to a different study")
        _write(path, plan)
        _write(root / "pipelines.json", arms)
        with Ledger(root / "ledger.sqlite") as ledger:
            result = _compare(ledger, root, plan, arms, evaluate)
        if isinstance(evaluate, _Cases):
            result.update(evaluate.report())
        _write(root / "result.json", result)
        return result


def _compare(ledger, root, plan, arms, evaluate):
    baseline = plan["protocol"]["reference"]
    study = ledger.register(root / "plan.json", baseline)
    before = _measure(root, plan, baseline, arms[baseline], evaluate)
    failures = {}
    for arm in tqdm(islice(arms, 1, None), total=len(arms) - 1, unit="pipeline"):
        try:
            after = _measure(root, plan, arm, arms[arm], evaluate)
        except _FAILURES as error:
            failures[arm] = f"{type(error).__name__}: {error}"
            continue
        with TemporaryDirectory(dir=root) as directory:
            protected_bundle(
                directory, plan, baseline, arm, before, after, [], case_witnesses=True
            )
            ledger.ingest(directory)
    view = ledger.show(study)
    eligible = set(view["frontier"]).intersection(view["nominations"])
    return {
        **view,
        "failures": failures,
        "pipelines": arms,
        "recommended": sorted(arms[key] for key in eligible),
    }
