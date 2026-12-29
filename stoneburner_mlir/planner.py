"""Exact fact selection and constrained extraction over acyclic alternatives."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path

from stoneburner import decode, digest, encode
from tqdm import tqdm
import z3

from .study import _write


def _minimum(solver, flags):
    for flag in flags:
        solver.minimize(z3.If(flag, 0, 1))
    status = solver.check()
    if status == z3.unknown:
        raise RuntimeError(solver.reason_unknown())
    return solver.model() if status == z3.sat else None


def _split(rows, selected):
    groups = {}
    for name, (facts, labels) in rows.items():
        values = tuple(facts[k] for k in selected)
        other = groups.setdefault(values, name)
        if labels != rows[other][1]:
            return groups, (other, name)
    return groups, None


def _projection(rows, keys):
    flags = {key: z3.Bool(f"feature_{i}") for i, key in enumerate(keys)}
    solver = z3.Optimize()
    if keys:
        solver.minimize(z3.Sum([z3.If(v, 1, 0) for v in flags.values()]))
        for flag in flags.values():
            solver.minimize(z3.If(flag, 0, 1))
    selected = []
    witnesses = []
    while True:
        groups, pair = _split(rows, selected)
        if not pair:
            return selected, groups, witnesses
        left, right = pair
        delta = [k for k in keys if rows[left][0][k] != rows[right][0][k]]
        witnesses.append({"cases": pair, "distinguishing": delta})
        solver.add(z3.Or([flags[k] for k in delta]))
        model = _minimum(solver, [])
        selected = [k for k in keys if z3.is_true(model.eval(flags[k]))]


def discover_facts(observations):
    """Find minimum categorical columns preserving the observed label sets.

    Map each case ID to (facts, oracle label). Never synthesize a rule for
    a full fact vector with contradictory observations.
    """
    if not observations:
        raise ValueError("empty observations")
    keys = sorted(next(iter(observations.values()))[0])
    full = defaultdict(dict)
    for name, (facts, label) in sorted(observations.items()):
        if sorted(facts) != keys:
            raise ValueError("inconsistent predicates")
        full[tuple(facts[k] for k in keys)].setdefault(label, name)
    rows = {}
    for labels in full.values():
        name = next(iter(labels.values()))
        rows[name] = observations[name][0], frozenset(labels)
    selected, groups, witnesses = _projection(rows, keys)
    return {
        "predicates": selected,
        "witnesses": witnesses,
        "ambiguous": [
            list(group.values()) for group in full.values() if len(group) > 1
        ],
        "rules": [
            {
                "when": dict(zip(selected, values, strict=True)),
                "then": next(iter(rows[name][1])),
            }
            for values, name in groups.items()
            if len(rows[name][1]) == 1
        ],
    }


@dataclass(frozen=True)
class Alternative:
    """A lexicographic cost, activated child sites and required facts."""

    cost: tuple[int, ...]
    children: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()


class Infeasible(ValueError):
    """No complete legal selection exists."""


def _sum(costs):
    return tuple(map(sum, zip(*costs, strict=True)))


def _graph(options):
    graph = TopologicalSorter()
    parents = Counter()
    widths = set()
    for site, choices in options.items():
        graph.add(site)
        for choice in choices.values():
            if not choice.cost or any(
                not isinstance(x, int) or isinstance(x, bool) for x in choice.cost
            ):
                raise ValueError("expected integer cost vector")
            widths.add(len(choice.cost))
            if (
                len(set(choice.children)) != len(choice.children)
                or not set(choice.children) <= options.keys()
            ):
                raise ValueError("unknown or repeated child")
            graph.add(site, *choice.children)
            parents.update(choice.children)
    if len(widths) != 1:
        raise ValueError("expected uniform cost vectors")
    return list(graph.static_order()), parents


def _tree(options, order, roots):
    best = {}
    for site in order:
        choices = [
            (_sum([choice.cost] + [best[c][0] for c in choice.children]), key)
            for key, choice in options[site].items()
            if all(c in best for c in choice.children)
        ]
        if choices:
            best[site] = min(choices)
    work = list(roots)
    chosen = {}
    while work:
        site = work.pop()
        if site not in best:
            raise Infeasible(f"no legal derivation for {site}")
        key = chosen[site] = best[site][1]
        work.extend(options[site][key].children)
    return chosen


def _variables(options):
    variables = {
        (s, k): z3.Bool(f"choice_{i}")
        for i, (s, k) in enumerate(
            (s, k) for s in sorted(options) for k in sorted(options[s])
        )
    }
    return variables


def _activate(options, roots, variables, solver):
    incoming = defaultdict(list)
    costs = []
    for (site, key), var in variables.items():
        choice = options[site][key]
        for child in choice.children:
            incoming[child].append(var)
        costs.append([z3.If(var, n, 0) for n in choice.cost])
    for site, choices in options.items():
        active = z3.Or(site in roots, *incoming[site])
        count = z3.Sum([z3.If(variables[site, k], 1, 0) for k in choices])
        solver.add(count == z3.If(active, 1, 0))
    return _sum(costs)


def _coupled(options, roots, blocked):
    solver = z3.Optimize()
    variables = _variables(options)
    objectives = _activate(options, roots, variables, solver)
    for combination in blocked:
        solver.add(z3.Or([z3.Not(variables[p]) for p in combination.items()]))
    for objective in objectives:
        solver.minimize(objective)
    model = _minimum(solver, variables.values())
    if model is None:
        raise Infeasible("inconsistent requirements or exclusions")
    return {s: k for (s, k), v in variables.items() if z3.is_true(model.eval(v))}


def extract(options, *, facts=(), blocked=()):
    """Minimize the sum of active costs. Each shared site is charged once."""
    order, parents = _graph(options)
    roots = sorted(options.keys() - parents.keys())
    evidence = set(facts)
    missing = {
        s: {k: sorted(set(c.requires) - evidence) for k, c in choices.items()}
        for s, choices in options.items()
    }
    legal = {
        s: {k: c for k, c in choices.items() if not missing[s][k]}
        for s, choices in options.items()
    }
    exclusions = []
    for group in blocked:
        if not group or any(k not in options.get(s, {}) for s, k in group.items()):
            raise ValueError("invalid exclusion")
        if all(k in legal[s] for s, k in group.items()):
            exclusions.append(group)
    if exclusions or any(n > 1 for n in parents.values()):
        selected = _coupled(legal, roots, exclusions)
    else:
        selected = _tree(legal, order, roots)
    return {
        "selected": selected,
        "cost": _sum([legal[s][k].cost for s, k in selected.items()]),
        "missing": missing,
        "excluded": exclusions,
    }


def refine(options, evaluate, *, budget, facts=(), checkpoint=None, context=None):
    """Replan after rejected assignments. Return None from evaluate on success."""
    path = Path(checkpoint) if checkpoint else None
    if budget < 1 or (path and not context):
        raise ValueError("positive budget and checkpoint context required")
    facts = sorted(facts)
    identity = digest(
        encode(
            [
                context,
                facts,
                {
                    s: {k: vars(v) for k, v in opts.items()}
                    for s, opts in options.items()
                },
            ]
        )
    )
    state = (
        decode(path.read_bytes())
        if path and path.exists()
        else {"id": identity, "rejections": []}
    )
    if state["id"] != identity:
        raise ValueError("changed planning problem")
    rejected = state["rejections"]
    if "plan" not in state:
        for _ in tqdm(range(len(rejected), budget), unit="plan"):
            plan = extract(
                options, facts=facts, blocked=[r["choices"] for r in rejected]
            )
            answer = evaluate(dict(plan["selected"]))
            if answer is None:
                state["plan"] = decode(encode(plan))
            else:
                if (
                    not answer["choices"]
                    or not answer["choices"].items() <= plan["selected"].items()
                ):
                    raise ValueError("invalid counterexample")
                rejected.append(answer)
            if path:
                _write(path, state)
            if answer is None:
                break
    return state
