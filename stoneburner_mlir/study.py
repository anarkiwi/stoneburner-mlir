"""Register and replay an inventory of whole MLIR pipelines."""

from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory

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
    return f"{anchor}({','.join(pass_names(steps))})"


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


def _measure(root, plan, arm, text, evaluate):
    path = root / f"{arm}.json"
    if path.exists():
        result = decode(path.read_bytes())
    else:
        result = evaluate(text)
    effects(plan, result, result)
    if not path.exists():
        _write(path, result)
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

    def run(self, output, reference, candidates, evaluate):
        """Compare distinct challengers, resuming matching successful measurements."""
        arms = _inventory(reference, candidates, self.budget)
        plan = self._plan(arms)
        root = Path(output)
        root.mkdir(parents=True, exist_ok=True)
        path = root / "plan.json"
        if path.exists() and path.read_bytes() != encode(plan):
            raise ValueError("output belongs to a different study")
        _write(path, plan)
        _write(root / "pipelines.json", arms)
        with Ledger(root / "ledger.sqlite") as ledger:
            result = _compare(ledger, root, plan, arms, evaluate)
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
        except (Rejected, SubprocessError, TimeoutError) as error:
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
