"""Exact finite command/error frontiers for additive receiving blocks."""

from dataclasses import dataclass
from itertools import product
from math import fsum, isclose
from random import Random

from ltx_receiver_omission import FULL, admits, kept_sites
from spatial_receiver_issue_floor import ceil_ratio, dependencies


@dataclass(frozen=True)
class Decision:
    route: int
    keep: int
    issues: int
    error: float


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


def region_frontier(choices_per_tile):
    """Convolve the receiving blocks, pruning dominated partial labels."""
    frontier = {0: (0.0, ())}
    for choices in choices_per_tile:
        tile = choices_by_issues(choices)
        combined = {}
        for (used, (prior, selected)), (extra, (error, choice)) in product(frontier.items(), tile.items()):
            issues = used + extra
            current = prior + error
            if issues not in combined or current < combined[issues][0]:
                combined[issues] = (current, selected + choice)
        frontier = pareto(combined)
    return frontier


def best_region(frontier, reference_energy, divisor):
    for issues, (_, selected) in frontier.items():
        score = fsum(option.error for option in selected)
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
    return sum(option.issues for option in selected), fsum(option.error for option in selected), tuple(selected)


def controls():
    checked = 0
    generator = Random(57218)
    for _ in range(144):
        tiny = [tuple(Decision(i % 2, i, generator.randrange(16), float(generator.randrange(40)))
                      for i in range(generator.randrange(2, 7))) for _ in range(generator.randrange(2, 5))]
        paths = list(product(*tiny))
        frontier = region_frontier(tiny)
        for rhs in (0, 5, 10, 20, 30, 60, 120, 200):
            exact = [(sum(row.issues for row in choices), fsum(row.error for row in choices))
                     for choices in paths if fsum(row.error for row in choices) <= rhs]
            actual = best_region(frontier, rhs, 1)
            assert (None if actual is None else actual[:2]) == min(exact, default=None)
            checked += 1
    # The second cheap tile spends error budget owned by the first
    # receiver block. Neither is separately over budget in the reference.
    tiny = ((Decision(0, 15, 3, 0.0), Decision(0, 0, 0, 100.0)),
            (Decision(0, 15, 3, 0.0), Decision(0, 0, 0, 0.5)))
    refs = (100.0, 0.5)
    local = independent_tiles(tiny, refs, 8)
    shared = best_region(region_frontier(tiny), fsum(refs), 8)
    assert local[0] == 6 and shared[0] == 3 and isclose(shared[1], 0.5)
    return checked
