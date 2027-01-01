"""Exercise bounded enumeration and state dominance."""

from collections import Counter

import pytest
from llvm_irbridge import LLVM, MLIR, Pass

from stoneburner_mlir.search import paths, pipelines


def test_enumeration():
    """Names are unique and sorted, and repetitions are legal."""
    assert list(pipelines(["b", "a", "a"], 2)) == [
        (),
        ("a",),
        ("b",),
        ("a", "a"),
        ("a", "b"),
        ("b", "a"),
        ("b", "b"),
    ]
    assert list(pipelines([], 2)) == [()]
    assert list(pipelines(["x"], 0)) == [()]


@pytest.mark.parametrize("depth", [-1, 2.5, True])
def test_invalid_depth(depth):
    """Reject ambiguous bounds."""
    with pytest.raises(ValueError, match="depth"):
        list(pipelines([], depth))


def test_invalid_names():
    """Reject bare strings and empty names."""
    with pytest.raises(TypeError):
        list(pipelines("cse", 1))
    with pytest.raises(ValueError):
        list(pipelines([" "], 1))


def test_pruning():
    """A later same-depth subset supersedes a mixed path to the same state."""
    edges = {
        0: {"a": 1, "b": 2},
        1: {"a": 1, "b": 3},
        2: {"a": 2, "b": 3},
        3: {"a": 3, "b": 3},
    }
    found = paths(0, ["a", "b"], 5, lambda state, name: edges[state][name])
    assert list(found) == [((), 0), (("a",), 1), (("b",), 2), (("b", "b"), 3)]


def test_incomparable_labels_share_edges():
    """Both ways to reach a state survive, with one evaluation per edge."""
    calls = Counter()

    def advance(state, name):
        calls[state[0], name] += 1
        return [state[0] + 1]

    found = paths([0], ["cse", "fold"], 3, advance, key=tuple)
    assert [path for path, state in found if state == [3]] == [
        ("cse",) * 3,
        ("fold",) * 3,
    ]
    assert calls == {(level, name): 1 for level in range(3) for name in ("cse", "fold")}


def test_history_constraint():
    """A no-op prefix can unlock future transitions."""

    def allowed(prefix, name):
        return prefix + (name,) in {("a",), ("a", "b")}

    expected = [(), ("a",), ("a", "b")]
    assert list(pipelines(["a", "b"], 4, allowed=allowed)) == expected
    found = paths(
        0, ["a", "b"], 4, lambda state, name: state + (name == "b"), allowed=allowed
    )
    assert list(found) == list(zip(expected, [0, 0, 1]))


def test_structured_alphabet():
    """Render before deduplication, ordering and prefix filtering."""
    steps = ["func.func(cse)", MLIR.function("cse"), Pass("canonicalize")]
    assert list(
        pipelines(steps, 1, allowed=lambda _, step: step.startswith("func"))
    ) == [
        (),
        ("func.func(cse)",),
    ]
    with pytest.raises(ValueError):
        list(pipelines([LLVM.function("instcombine")], 1))
