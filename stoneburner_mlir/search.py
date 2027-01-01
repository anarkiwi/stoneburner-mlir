"""Bounded MLIR pipeline enumeration and deterministic state graph search."""

from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator

from itertools import product
from typing import TypeVar

from llvm_irbridge import MLIR, Pass, Pipeline as PassManager
from tqdm import tqdm

State = TypeVar("State")

type Step = str | Pass | PassManager
type Pipeline = tuple[str, ...]
type Constraint = Callable[[Pipeline, str], bool]


def _alphabet(passes, depth):
    if not isinstance(depth, int) or isinstance(depth, bool) or depth < 0:
        raise ValueError("depth must be a nonnegative integer")
    return sorted(set(pass_names(passes)))


def pass_names(passes):
    """Render a sequence without changing order or repetition."""
    if isinstance(passes, str):
        raise TypeError("expected an iterable of pass names")
    names = tuple(
        MLIR.nest("", step).render() if isinstance(step, (Pass, PassManager)) else step
        for step in passes
    )
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("expected nonempty pass names")
    return names


def pipelines(
    passes: Iterable[Step], depth: int, *, allowed: Constraint | None = None
) -> Iterator[Pipeline]:
    """Enumerate legal prefixes by length and name, including the empty pipeline.

    allowed(prefix, name) decides whether name may be appended. Passes may repeat.
    """
    names = _alphabet(passes, depth)
    if allowed is None:
        for size in range(depth + 1):
            yield from tqdm(
                product(names, repeat=size), total=len(names) ** size, unit="pipeline"
            )
            if not names:
                break
        return
    frontier = [()]
    yield ()
    with tqdm(unit="pipeline") as progress:
        for level in range(depth):
            pending = []
            for prefix in frontier:
                for name in names:
                    if allowed(prefix, name):
                        path = prefix + (name,)
                        progress.update()
                        yield path
                        if level + 1 < depth:
                            pending.append(path)
            if not pending:
                break
            frontier = pending


def _identity(value):
    return value


class _Graph:
    """Intern immutable states and memoize each deterministic transition."""

    def __init__(self, initial, key, advance):
        self.key = key
        self.advance = advance
        self.root = key(initial)
        self.states = {self.root: initial}
        self.edges = {}
        self.labels = defaultdict(list)
        self.labels[self.root].append(frozenset())

    def step(self, source, name):
        """Compute an edge on first traversal."""
        edge = source, name
        if edge not in self.edges:
            state = self.advance(self.states[source], name)
            dest = self.key(state)
            self.states.setdefault(dest, state)
            self.edges[edge] = dest
        return self.edges[edge]

    def prune(self, layer):
        """Consider smaller sets first within a depth, then restore path order."""
        kept = set()
        for path in sorted(layer, key=lambda p: len(set(p))):
            dest = layer[path]
            used = frozenset(path)
            if not any(old <= used for old in self.labels[dest]):
                self.labels[dest].append(used)
                kept.add(path)
        return {path: layer[path] for path in layer if path in kept}


def paths(
    initial: State,
    passes: Iterable[Step],
    depth: int,
    advance: Callable[[State, str], State],
    *,
    key: Callable[[State], Hashable] = _identity,
    allowed: Constraint | None = None,
) -> Iterator[tuple[Pipeline, State]]:
    """Yield nondominated (pipeline, state) pairs in breadth-first order.

    Equal keys must imply equivalent observations and future transitions.
    advance must be deterministic and leave its input unchanged. At each state
    discard paths if an equal or shorter path uses a subset of their passes.
    Ties prefer lexical order. A history-dependent allowed predicate disables
    this pruning because equal states may admit different suffixes.
    """
    passes = _alphabet(passes, depth)
    graph = _Graph(initial, key, advance)
    frontier = {(): graph.root}
    yield (), initial
    with tqdm(unit="edge") as progress:
        for _ in range(depth):
            layer = {}
            for prefix, source in frontier.items():
                for name in passes:
                    if allowed is None or allowed(prefix, name):
                        layer[prefix + (name,)] = graph.step(source, name)
                        progress.update()
            frontier = graph.prune(layer) if allowed is None else layer
            if not frontier:
                break
            for path, dest in frontier.items():
                yield path, graph.states[dest]
