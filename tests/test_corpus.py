"""Bounded pipeline search against training and held-out observations."""

import pytest

from stoneburner_mlir import Corpus, Rejected


def test_counterexample_refines_the_candidate():
    """Only the second case distinguishes a one-pass schedule from the target."""
    calls = []

    def evaluate(case, passes):
        calls.append((case, passes))
        return case in passes

    result = Corpus(("a", "b", "a"), ("a", "b"), evaluate, 30).search()
    assert result["status"] == "matched"
    assert result["candidate"] in {("a", "b"), ("b", "a")}
    assert any(
        row["case"] == "b" and row["passes"] == ("a",)
        for row in result["counterexamples"]
    )
    assert result["cache_hits"] > 0
    assert result["executions"] == len(calls) == len(set(calls))


@pytest.mark.parametrize("reduce", [False, True])
def test_holdout_cannot_rescue_or_steer_search(reduce):
    """The shortest training match fails validation even though a longer one works."""
    held = []
    reference = ("a", "b")

    def evaluate(case, passes):
        if case == "validation":
            held.append(passes)
            return "b" in passes
        return True

    corpus = Corpus(reference, ("train",), evaluate, 30, holdout=("validation",))
    result = corpus.search(reduce=reduce)
    assert result["status"] == "rejected"
    assert result["candidate"] == ()
    assert result["failed_holdout"] == ["validation"]
    assert set(held) == {reference, ()}


def test_group_cost_and_expansion():
    """One long group costs less than two individual passes."""
    reference = ("a", "b")
    bundle = ("x", "y", "z")
    groups = {"left": ("a",), "right": ("b",), "bundle": bundle}

    def evaluate(_, passes):
        assert isinstance(passes, tuple)
        assert set(passes) <= set(reference + bundle)
        return passes in (reference, bundle)

    corpus = Corpus(reference, ("train",), evaluate, 30)
    with pytest.raises(ValueError):
        corpus.search(groups=groups)
    result = corpus.search(groups=groups, depth=2)
    assert result["status"] == "matched"
    assert result["candidate"] == bundle


def test_group_depth_limits_the_search():
    """The reference need not be reachable using the selected groups."""
    reference = ("a", "b")
    corpus = Corpus(reference, ("train",), lambda _, passes: passes, 20)
    result = corpus.search(groups={"left": ("a",), "right": ("b",)}, depth=1)
    assert result["status"] == "no_match"


def test_reduction_revisits_earlier_deletions():
    """Removing b makes a removable, while c must remain."""
    reference = ("a", "b", "c")
    valid = {reference, ("a", "c"), ("c",)}
    corpus = Corpus(reference, ("train",), lambda _, passes: passes in valid, 20)
    result = corpus.search(reduce=True)
    assert result["status"] == "matched"
    assert result["candidate"] == ("c",)


def test_invalid_candidate_and_reference_fallback():
    """A rejected empty pipeline still costs an execution."""
    calls = []

    def evaluate(_, passes):
        calls.append(passes)
        if not passes:
            raise Rejected("missing lowering")
        return passes

    result = Corpus(("lower",), ("train",), evaluate, 2).search()
    assert result["status"] == "matched"
    assert result["candidate"] == ("lower",)
    assert result["executions"] == len(calls) == 2
    assert result["invalid"][0]["passes"] == ()


@pytest.mark.parametrize("budget", [1, 2, 3, 4])
def test_budget_includes_baselines_and_validation(budget):
    """A match needs two baselines and two checks of the frozen candidate."""
    calls = []

    def evaluate(case, passes):
        calls.append((case, passes))
        return case

    corpus = Corpus(("cse",), ("train",), evaluate, budget, holdout=("test",))
    result = corpus.search()
    assert result["executions"] == len(calls) == budget
    assert result["status"] == ("matched" if budget == 4 else "budget_exhausted")


def test_proposals_use_the_whole_training_vector():
    """Equivalent groups collapse, but differences on later training cases survive."""
    groups = {
        "first": ("x", "x"),
        "alias": ("x",),
        "second": ("y",),
        "both": ("x", "y"),
        "invalid": ("fail",),
        "blocked": ("blocked",),
    }
    reference = groups["both"]

    def evaluate(case, passes):
        assert case in {"x", "y"} and "blocked" not in passes
        if passes == ("fail",):
            raise Rejected("invalid pipeline")
        return case in passes

    corpus = Corpus(reference, ("x", "y"), evaluate, 20, holdout=("validation",))
    proposals = list(
        corpus.proposals(
            depth=1, groups=groups, allowed=lambda _, name: name != "blocked"
        )
    )
    assert all(isinstance(p, tuple) for p in proposals)
    assert reference not in proposals and ("fail",) not in proposals
    assert len(proposals) == 3
    assert {frozenset(p) for p in proposals} == {
        frozenset(),
        frozenset("x"),
        frozenset("y"),
    }


def test_explain_probes_the_frozen_candidate():
    """Removing a required pass has a first witness, exchanging the two has none."""
    reference = ("a", "b")
    corpus = Corpus(reference, ("b", "a"), lambda case, passes: case in passes, 20)
    result = corpus.search(explain=True)
    assert result["candidate"] == reference
    assert {
        (row["operation"], row["index"], row["passes"], row["case"])
        for row in result["probes"]
    } == {
        ("remove", 0, ("b",), "a"),
        ("remove", 1, ("a",), "b"),
        ("swap", 0, ("b", "a"), None),
    }


@pytest.mark.parametrize(
    "training,holdout,budget",
    [
        ((), (), 3),
        ((" ",), (), 3),
        (("x",), ("x",), 3),
        (("x",), (), 0),
    ],
)
def test_invalid_plan(training, holdout, budget):
    """The evaluator needs a nonempty, independent training set and positive budget."""
    with pytest.raises(ValueError):
        Corpus(("cse",), training, lambda _, passes: passes, budget, holdout=holdout)


def test_proposals_stop_at_the_execution_budget():
    """A partial observation on one of two cases cannot become a proposal."""
    calls = []

    def evaluate(case, passes):
        calls.append((case, passes))
        return passes

    corpus = Corpus(("a", "b"), ("first", "second"), evaluate, 3)
    assert list(corpus.proposals(depth=2)) == [()]
    assert len(calls) == 3


def test_unmerged_search_can_repair_an_invalid_prefix():
    """The final pass verifies the module even though the prefix alone fails."""
    reference = ("lower", "repair", "cleanup")

    def evaluate(_, passes):
        if passes == ("lower",):
            raise Rejected("needs repair")
        return passes[:2] == ("lower", "repair")

    corpus = Corpus(reference, ("train",), evaluate, 30, merge_states=False)
    result = corpus.search()
    assert result["status"] == "matched"
    assert result["candidate"] == ("lower", "repair")
