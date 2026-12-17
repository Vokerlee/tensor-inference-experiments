"""Exact finite command/error frontiers for additive receiving blocks."""

from dataclasses import dataclass
from itertools import product
from random import Random

from ltx_receiver_omission import FULL, admits, kept_sites
from spatial_receiver_issue_floor import ceil_ratio, dependencies


@dataclass(frozen=True)
class Decision:
    route: int
    keep: int
    issues: int
    error: int


def exact_lattice(compiled):
    """Treat the stored binary64 energies as exact dyadic weights."""
    terms = [reference.as_integer_ratio() for reference, _ in compiled]
    alternatives = [[[error.as_integer_ratio() for error in row] for row in tables]
                    for _, tables in compiled]
    denominator = max([d for _, d in terms] + [d for tile in alternatives for row in tile for _, d in row])
    references = tuple(n * (denominator // d) for n, d in terms)
    errors = tuple(tuple(tuple(n * (denominator // d) for n, d in row) for row in table)
                   for table in alternatives)
    return references, errors, denominator


def issue_cost(channels, route, mask, width=256):
    sites = kept_sites(mask)
    if route == 0:
        return len(sites) * ceil_ratio(27 * channels, width)
    return len(dependencies(sites)) * ceil_ratio(3 * channels, width)


def possibilities(channels, tables, allow_omission=True):
    candidates = []
    masks = range(FULL + 1) if allow_omission else (FULL,)
    for route, table in enumerate(tables):
        candidates.extend(Decision(route, mask, issue_cost(channels, route, mask), table[mask])
                          for mask in masks if mask != 0 or route == 0)
    return tuple(candidates)


def pareto(labels):
    """Minimize a nonnegative receiving error and an integer issue count."""
    frontier = {}
    bound = float("inf")
    for cost in sorted(labels):
        label = labels[cost]
        if label[0] < bound:
            frontier[cost] = label
            bound = label[0]
    return frontier


def choices_by_issues(choices):
    best = {}
    for choice in choices:
        previous = best.get(choice.issues)
        if previous is None or choice.error < previous[0]:
            best[choice.issues] = (choice.error, (choice,))
    return pareto(best)


def region_frontier(choices_per_tile, prefix_budgets=None):
    """Convolve the receiving blocks, pruning dominated partial labels."""
    frontier = {0: (0, ())}
    for index, choices in enumerate(choices_per_tile):
        ceiling = float("inf") if prefix_budgets is None else prefix_budgets[index]
        tile = choices_by_issues(choices)
        combined = {}
        for (used, (prior, selected)), (extra, (error, choice)) in product(frontier.items(), tile.items()):
            issues = used + extra
            current = prior + error
            if current <= ceiling and (issues not in combined or current < combined[issues][0]):
                combined[issues] = (current, selected + choice)
        frontier = pareto(combined)
    return frontier


def best_region(frontier, reference_energy, divisor):
    for issues, (score, selected) in frontier.items():
        if admits(score, reference_energy, divisor):
            return issues, score, selected
    return None


def independent_tiles(options, references, divisor):
    selected = []
    for choices, energy in zip(options, references, strict=True):
        allowed = [x for x in choices if admits(x.error, energy, divisor)]
        if not allowed:
            return None
        selected.append(min(allowed, key=lambda x: (x.issues, x.error, x.route, x.keep)))
    return sum(option.issues for option in selected), sum(option.error for option in selected), tuple(selected)


def checkpoint_budgets(prefix_budgets, step):
    """Only enforce receiving error at complete group boundaries."""
    return tuple(value if (i + 1) % step == 0 or i + 1 == len(prefix_budgets) else float("inf")
                 for i, value in enumerate(prefix_budgets))


def greedy_prefix(options, prefix_budgets):
    selected, issues, spent = [], 0, 0
    for choices, ceiling in zip(options, prefix_budgets, strict=True):
        allowed = [x for x in choices if spent + x.error <= ceiling]
        if not allowed:
            return None
        chosen = min(allowed, key=lambda x: (x.issues, x.error, x.route, x.keep))
        issues += chosen.issues
        spent += chosen.error
        selected.append(chosen)
    return issues, spent, tuple(selected)


def controls():
    checked = 0
    generator = Random(57218)
    for _ in range(144):
        tiny = [tuple(Decision(i % 2, i, generator.randrange(16), generator.randrange(40))
                      for i in range(generator.randrange(2, 7))) for _ in range(generator.randrange(2, 5))]
        paths = list(product(*tiny))
        frontier = region_frontier(tiny)
        for rhs in (0, 5, 10, 20, 30, 60, 120, 200):
            exact = [(sum(row.issues for row in choices), sum(row.error for row in choices))
                     for choices in paths if sum(row.error for row in choices) <= rhs]
            actual = best_region(frontier, rhs, 1)
            assert (None if actual is None else actual[:2]) == min(exact, default=None)
            checked += 1
        bounds = sorted(generator.randrange(121) for _ in tiny)
        legal = [(sum(row.issues for row in choices), sum(row.error for row in choices))
                 for choices in paths if all(sum(row.error for row in choices[:i + 1]) <= bound
                                            for i, bound in enumerate(bounds))]
        constrained = best_region(region_frontier(tiny, bounds), bounds[-1], 1)
        assert (None if constrained is None else constrained[:2]) == min(legal, default=None)
        checked += 1
    # The second cheap tile spends unused error budget from the first.
    tiny = ((Decision(0, 15, 3, 0), Decision(0, 0, 0, 200)),
            (Decision(0, 15, 3, 0), Decision(0, 0, 0, 1)))
    refs = (200, 1)
    local = independent_tiles(tiny, refs, 8)
    shared = best_region(region_frontier(tiny), sum(refs), 8)
    assert local[0] == 6 and shared[:2] == (3, 1)
    priority = ((Decision(0, 15, 3, 0), Decision(0, 1, 1, 2)),
                (Decision(0, 15, 7, 2),))
    assert greedy_prefix(priority, (2, 3)) is None
    reserved = best_region(region_frontier(priority, (2, 3)), 3, 1)
    assert reserved[:2] == (10, 2)
    assert 1.0 + 2.0**-54 == 1.0
    references, errors, scale = exact_lattice(((1.0, ((1.0,),)), (0.0, ((2.0**-54,),))))
    assert scale == 2**54 and sum(row[0][0] for row in errors) == sum(references) + 1
    assert not admits(sum(row[0][0] for row in errors), sum(references), 1)
    assert checkpoint_budgets((3, 5, 6, 8), 2) == (float("inf"), 5, float("inf"), 8)
    assert checkpoint_budgets((3, 5, 6), 2) == (float("inf"), 5, 6)
    return checked + 3
