"""Compare exact plans against small independently enumerable problems."""

from itertools import product, combinations
from graphlib import CycleError

import pytest

from stoneburner_mlir import (
    Alternative as Alt,
    Infeasible,
    discover_facts,
    extract,
    refine,
)


def test_discovery():
    """Compare all two-input truth tables with the powerset oracle."""
    keys = ("a", "b", "alias")
    for labels in product(range(2), repeat=4):
        data = {
            str(i): ({"a": i // 2, "b": i % 2, "alias": i // 2}, label)
            for i, label in enumerate(labels)
        }
        report = discover_facts(data)

        def valid(cols, rows=data):
            pairs = {(tuple(f[k] for k in cols), label) for f, label in rows.values()}
            return len(pairs) == len({key for key, _ in pairs})

        assert valid(report["predicates"])
        assert len(report["predicates"]) == next(
            n for n in range(4) if any(map(valid, combinations(keys, n)))
        )
    assert report["rules"] == [{"when": {}, "then": 1}]


def test_ambiguity():
    """Identical observations cannot justify choosing one of two labels."""
    result = discover_facts(
        {"a": ({"x": 0}, 1), "b": ({"x": 0}, 2), "c": ({"x": 1}, 1)}
    )
    assert result["ambiguous"] == [["a", "b"]]
    assert result["rules"] == [{"when": {"x": 1}, "then": 1}]
    with pytest.raises(ValueError):
        discover_facts({})
    with pytest.raises(ValueError):
        discover_facts({"a": ({}, 1), "b": ({"q": 1}, 2)})


def test_tree():
    """An absent fact rules out the cheap child and its only parent."""
    options = {
        "root": {"call": Alt((0, 1), ("signature",)), "raw": Alt((1, 0))},
        "signature": {"known": Alt((0, 3), requires=("arity",))},
    }
    plan = extract(options)
    assert plan["selected"] == {"root": "raw"}
    assert plan["missing"]["signature"]["known"] == ["arity"]
    assert extract(options, facts=["arity"])["cost"] == (0, 4)
    with pytest.raises(Infeasible):
        extract({"x": options["signature"]})


def test_shared():
    """A common subexpression costs once even with two uses."""
    uses = {"fold": Alt((3,)), "ref": Alt((1,), ("shared",))}
    options = {"a": uses, "b": uses, "shared": {"emit": Alt((3,))}}
    assert extract(options)["cost"] == (5,)
    assert extract(options, blocked=[{"a": "ref", "b": "ref"}])["cost"] == (6,)
    with pytest.raises(Infeasible):
        extract(options, blocked=[{"a": "ref"}, {"a": "fold"}])
    with pytest.raises(ValueError):
        extract(options, blocked=[{"a": "invalid"}])


def test_coupled():
    """Compare all assignments of two linked binary choices."""
    for prices in product(range(2), repeat=4):
        opts = {
            k: {str(j): Alt((prices[2 * i + j], j)) for j in range(2)}
            for i, k in enumerate("xy")
        }
        plan = extract(opts, blocked=[{"x": "0", "y": "0"}])
        assert plan["cost"] == min(
            (prices[x] + prices[2 + y], x + y)
            for x, y in product(range(2), repeat=2)
            if x + y
        )


def test_validation():
    """Reject cyclic, incomplete, or unpriced problems."""
    with pytest.raises(CycleError):
        extract({"x": {"a": Alt((1,), ("x",))}})
    for value in [Alt((1,), ("y",)), Alt((True,)), Alt((1, 2))]:
        with pytest.raises(ValueError):
            extract({"x": {"a": value, "b": Alt((1,))}})


def test_refinement(tmp_path):
    """A counterexample eliminates one assignment and survives a restart."""
    opts = {"x": {"a": Alt((1,)), "b": Alt((2,))}}
    args = {"checkpoint": tmp_path / "state", "context": "compiler"}

    def check(choices):
        return {"choices": choices, "witness": "case"} if choices["x"] == "a" else None

    first = refine(opts, check, budget=1, **args)
    assert first["rejections"][0]["witness"] == "case" and "plan" not in first
    result = refine(opts, check, budget=2, **args)
    assert result["plan"]["selected"] == {"x": "b"}
    assert refine(opts, pytest.fail, budget=2, **args) == result
    with pytest.raises(ValueError):
        refine(opts, lambda _: {"choices": {"x": "b"}}, budget=1)
    with pytest.raises(ValueError):
        refine(opts, check, budget=0)
    args["context"] = "different"
    with pytest.raises(ValueError):
        refine(opts, check, budget=3, **args)
