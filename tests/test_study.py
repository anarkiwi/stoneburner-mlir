"""Exercise actual Stoneburner comparisons and cache boundaries."""

from dataclasses import replace
import json

import pytest
from llvm_irbridge import MLIR, Pass

from stoneburner_mlir import Study, Rejected, pipeline

STUDY = Study("lift", {"size": "min"}, {"story": ["a", "b"]}, {"build": "v1"}, 4)


def scores(first, second):
    """Sizes from two protected replays."""
    return {"story": {"size": {"a": first, "b": second}}}


def test_paired(tmp_path):
    """A larger aggregate gain cannot cancel a single regression."""
    values = {
        "builtin.module()": scores(10, 10),
        "builtin.module(cse)": scores(9, 10),
        "builtin.module(inline)": scores(1, 11),
        "builtin.module(cse,cse)": scores(8, 10),
    }
    calls = []

    def evaluate(text):
        assert (tmp_path / "plan.json").exists()
        calls.append(text)
        if text.endswith("(sccp)"):
            raise Rejected("trace mismatch at read 2")
        return values[text]

    arms = [(), ("cse",), ("cse",), ("sccp",), ("inline",), ("cse", "cse"), ("skip",)]
    result = STUDY.run(tmp_path, (), arms, evaluate)
    assert result["recommended"] == ["builtin.module(cse,cse)"]
    assert len(result["nominations"]) == 2
    assert result["spent"] == 3
    assert list(result["failures"].values()) == ["Rejected: trace mismatch at read 2"]
    assert len(calls) == 5
    calls.clear()
    STUDY.run(tmp_path, (), arms, evaluate)
    assert calls == ["builtin.module(sccp)"]
    saved = json.loads((tmp_path / "result.json").read_text())
    assert saved["study"] == result["study"]
    with pytest.raises(ValueError, match="different study"):
        replace(STUDY, context={"build": "v2"}).run(tmp_path, (), arms, evaluate)


def test_validation(tmp_path):
    """Abort on malformed evidence or an invalid baseline."""
    with pytest.raises(ValueError, match="planned cases"):
        STUDY.run(tmp_path, (), [], lambda _: {"story": {"size": {"a": 1}}})
    with pytest.raises(ValueError, match="integer"):
        STUDY.run(tmp_path, (), [], lambda _: scores(True, 1))
    with pytest.raises(ValueError, match="budget"):
        replace(STUDY, budget=0).run(tmp_path, (), [], None)
    with pytest.raises(ValueError, match="identity"):
        replace(STUDY, context={}).run(tmp_path, (), [], None)
    with pytest.raises(TypeError):
        pipeline("cse")
    with pytest.raises(ValueError):
        pipeline([" "])
    assert pipeline(["func.func(cse)"]) == "builtin.module(func.func(cse))"


def test_confirm(tmp_path):
    """Freeze the nominated pipeline before accessing unseen cases."""
    result = STUDY.run(
        tmp_path, (), [("cse",)], lambda text: scores(1 if "cse" in text else 2, 2)
    )
    (arm,) = result["nominations"]
    held = replace(STUDY, cases={"test": ["a"]})

    def evaluate(text):
        return {"test": {"size": {"a": 1 if "cse" in text else 2}}}

    assert held.confirm(tmp_path, arm, "size", evaluate)["outcome"] == "recommend"


def test_structured_resume(tmp_path):
    """Equivalent structured and verbatim steps share the cached observation."""
    steps = (MLIR.function("cse", "cse"), Pass("z-analyze", globals=True))
    names = ("func.func(cse,cse)", "z-analyze{globals=true}")
    text = "builtin.module(func.func(cse,cse),z-analyze{globals=true})"
    values = {"builtin.module()": scores(2, 2), text: scores(1, 2)}
    first = STUDY.run(tmp_path, (), [steps, names], values.pop)
    assert not values
    resumed = STUDY.run(tmp_path, (), [names], pytest.fail)
    assert resumed["study"] == first["study"]
    assert resumed["recommended"] == [text]
