"""Paired case measurements, semantic failures and cache identity."""

import json
from dataclasses import replace
from subprocess import CalledProcessError

import pytest

from stoneburner_mlir import Rejected, Study, pipeline

STUDY = Study(
    "lift",
    {"size": "min", "coverage": "max"},
    {"story": ["start", "finish"], "script": ["start"]},
    {"build": "v1"},
    3,
)
ARMS = [("cse",), ("inline",)]
BASE, CSE, INLINE = map(pipeline, [(), *ARMS])


def test_case_losses_and_resume(tmp_path):
    """A gain elsewhere cannot offset losses on one case. Extra diagnostics survive."""
    calls = []

    def evaluate(text, unit, case):
        calls.append((text, unit, case))
        lost = text == INLINE and unit == "story" and case == "finish"
        return {
            "size": 11 if lost else 10 if text == BASE else 5,
            "coverage": 3 if lost else 4,
            "diagnostic": {"trace": [unit, case], "seconds": 0.5},
        }

    result = STUDY.run_cases(tmp_path, (), ARMS, evaluate)
    assert len(calls) == 9
    assert result["recommended"] == [CSE]
    assert result["regressions"] == {
        CSE: {},
        INLINE: {"story": {"finish": ["size", "coverage"]}},
    }
    assert result["measurements"][CSE]["script"]["start"]["diagnostic"] == {
        "trace": ["script", "start"],
        "seconds": 0.5,
    }
    calls.clear()
    resumed = STUDY.run_cases(tmp_path, (), ARMS, evaluate)
    assert not calls and resumed["spent"] == 2
    saved = json.loads((tmp_path / "result.json").read_text())
    for key in ("measurements", "regressions"):
        assert saved[key] == resumed[key] == result[key]


@pytest.mark.parametrize(
    "failure", [Rejected("mismatch"), TimeoutError(), CalledProcessError(1, "cc")]
)
def test_failed_case_retries_pipeline(tmp_path, failure):
    """Failing cases exclude the challenger and do not poison a later retry."""
    calls = []

    def evaluate(text, unit, case):
        calls.append(text)
        if (
            text == CSE
            and (unit, case) == ("story", "finish")
            and calls.count(CSE) == 3
        ):
            raise failure
        return {"size": 1, "coverage": 5 if text == CSE else 4}

    first = STUDY.run_cases(tmp_path, (), ARMS, evaluate)
    (arm,) = first["failures"]
    assert first["pipelines"][arm] == CSE
    assert "story/finish" in first["failures"][arm]
    failed = first["measurements"][CSE]["story"]
    assert type(failure).__name__ in failed["finish"]["error"]
    assert failed["start"]["coverage"] == 5
    assert first["spent"] == 1
    second = STUDY.run_cases(tmp_path, (), ARMS, evaluate)
    assert not second["failures"] and second["recommended"] == [CSE]
    assert calls.count(BASE) == calls.count(INLINE) == 3 and calls.count(CSE) == 6


def test_cache_bound_to_case_contract(tmp_path):
    """Batch and per-case evidence are distinct, even with identical plans otherwise."""

    def evaluate(*_):
        return {"size": 5, "coverage": 1}

    STUDY.run_cases(tmp_path, (), ARMS, evaluate)
    with pytest.raises(ValueError, match="different study"):
        STUDY.run(tmp_path, (), ARMS, None)
    for changed in ({"context": {"build": "v2"}}, {"cases": {"story": ["start"]}}):
        with pytest.raises(ValueError, match="different study"):
            replace(STUDY, **changed).run_cases(tmp_path, (), ARMS, None)
    with pytest.raises(ValueError, match="identity"):
        replace(STUDY, context={}).run_cases(tmp_path, (), ARMS, None)


def test_invalid_reference(tmp_path):
    """A failing baseline or invalid scores abort before caching evidence."""

    def reject(*_):
        raise TimeoutError("reference timeout")

    with pytest.raises(TimeoutError, match="reference timeout"):
        STUDY.run_cases(tmp_path, (), ARMS, reject)
    with pytest.raises(ValueError, match="integer"):
        STUDY.run_cases(tmp_path, (), ARMS, lambda *_: {"size": False, "coverage": 5})
