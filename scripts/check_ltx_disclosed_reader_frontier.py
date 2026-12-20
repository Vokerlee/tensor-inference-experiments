"""Compare guarded LTX placement with a fixed time-and-capacity frontier."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from ltx_producer_lease import BANDWIDTH, SOURCE, leases
from ltx_reversible_format_layers import PRIORITIES, RAW, ROOT, SCRATCH, Sizes, calendar, ledger


PRIOR = ROOT / "reports/statistics/2026-12-20-ltx-producer-lease/result.json.gz"
FULL = frozenset(range(6))
SINGLE = frozenset((5,))
BUDGET = 40
CUT = 3
CAPACITY = 1792
FIXED = (("raw", False), ("exponent", False), ("exponent", True), ("split_rank", True))


def replay(row, recipe, possible, readers, disclosure=None, *, audit=False,
           dispatch=None, dropped=()):
    model = ledger(row, possible, "raw", False, BANDWIDTH, trace=True, placement=recipe)
    granted = leases(model, BUDGET, BANDWIDTH)
    granted = {i: ticks for i, ticks in granted.items() if i not in dropped}
    victims = sum(panel["capture"] and i not in granted for i, panel in enumerate(model["stages"]))
    area = model["local"] + SCRATCH + (RAW if victims else 0)
    if area > CAPACITY:
        return None
    result = calendar(model, BANDWIDTH, leased_panels=granted, measure_lease=audit,
                      late_indices=tuple(sorted(readers)), disclose_after=disclosure, dispatch=dispatch)
    if audit:
        assert all(t <= granted[i] <= BUDGET for i, t in result["dwell"].items())
    return dict(area=area, **result)


def resources(short, full):
    return max(short["area"], full["area"]), short["early"], full["early"], short["finish"], full["finish"]


def frontier(rows):
    ordered = sorted(rows.items(), key=lambda item: (item[1], item[0]))
    kept = {}
    for recipe, extent in ordered:
        if not any(all(a <= b for a, b in zip(other, extent, strict=True))
                   for other in kept.values()):
            kept[recipe] = extent
    return kept


def compare(ceiling, recipes, disclosure):
    static = {}
    guarded = {}
    required = SINGLE | frozenset(range(disclosure))
    optional = sorted(FULL - required)
    short_sets = [required | {i for i, retain in zip(optional, mask, strict=True) if retain}
                  for mask in product((False, True), repeat=len(optional))]
    for recipe in recipes:
        full = replay(ceiling, recipe, FULL, FULL)
        if full is None:
            continue
        short = replay(ceiling, recipe, FULL, SINGLE)
        assert short["prefix_sha256"] == full["prefix_sha256"]
        static[recipe, 0, tuple(sorted(FULL))] = resources(short, full)
        known_full = replay(ceiling, recipe, FULL, FULL, disclosure)
        # Compare with the same scheduling fence even if no information
        # is delivered. A remote exact record can have less local state
        # than a narrow record, so enumerate optional suffix retention.
        for possible in short_sets:
            known_short = replay(ceiling, recipe, possible, SINGLE, disclosure)
            if known_short is None:
                continue
            assert known_short["disclosed"] == known_full["disclosed"]
            assert known_short["prefix_sha256"] == known_full["prefix_sha256"]
            key = recipe, disclosure, tuple(sorted(possible))
            costs = resources(known_short, known_full)
            if possible == FULL:
                static[key] = costs
            else:
                guarded[key] = costs
    return static, guarded


def best_against_deadlines(rows, deadlines):
    return min(((extent, recipe) for recipe, extent in rows.items()
                if all(value <= limit for value, limit in zip(extent[1:], deadlines, strict=True))),
               default=None)


def verify(rows, key):
    recipe, boundary, possible = key
    disclosure = boundary or None
    results = []
    for row in rows:
        short = replay(row, recipe, frozenset(possible), SINGLE, disclosure, audit=True)
        full = replay(row, recipe, FULL, FULL, disclosure, audit=True)
        assert short is not None and full is not None
        assert short["prefix_sha256"] == full["prefix_sha256"]
        results.append(resources(short, full))
    return results


def challenge_fixed(ceiling, recipes, witness):
    # A second search strengthens the control at one concrete four-deadline
    # target. A shared phase has to issue identically under both reader sets,
    # including when the ranker uses more than FIFO.
    limits = witness["guarded"][1:]
    incumbent, recipe = witness["fixed"]
    best = incumbent, recipe, "fifo", ()
    checked = 0
    prefix_conflicts = 0
    for recipe in recipes:
        model = ledger(ceiling, FULL, "raw", False, BANDWIDTH, trace=True, placement=recipe)
        granted = leases(model, BUDGET, BANDWIDTH)
        base = model["local"] + SCRATCH
        options = [()]
        if base + RAW <= best[0][0]:
            # Also account for the original zero-grant and leave-one-out
            # comparisons when a local capture can fit.
            options.extend((i,) for i in granted)
            if len(granted) > 1:
                options.append(tuple(granted))
        if base > best[0][0]:
            continue
        for dropped, boundary, dispatch in product(options, (None, CUT), PRIORITIES):
            full = replay(ceiling, recipe, FULL, FULL, boundary, dispatch=dispatch, dropped=dropped)
            if full is None or full["area"] > best[0][0]:
                continue
            checked += 1
            if (full["early"] > min(limits[:2])) or full["finish"] > limits[3]:
                continue
            short = replay(ceiling, recipe, FULL, SINGLE, boundary, dispatch=dispatch, dropped=dropped)
            if short["prefix_sha256"] != full["prefix_sha256"]:
                prefix_conflicts += 1
                continue
            extent = resources(short, full)
            if all(a <= b for a, b in zip(extent[1:], limits, strict=True)) and extent < best[0]:
                best = extent, (recipe, boundary or 0, tuple(sorted(FULL))), dispatch, dropped
    return dict(witness=witness, best=best, checked=checked, prefix_conflicts=prefix_conflicts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = PRIOR.read_bytes()
    source = SOURCE.read_bytes()
    cells = [Sizes(**record) for record in json.loads(gzip.decompress(source))["codecs"]]
    rows = [cells[i:i+6] for i in range(0, len(cells), 6)]
    assert len(rows) == 320 and all(len(row) == 6 for row in rows)
    # The maxima are a declared whole-capture resource envelope.
    # No current row size or future reader set enters compilation.
    ceiling = [Sizes(max(row[i].exponent for row in rows), max(row[i].rank for row in rows),
                     max(row[i].delta for row in rows)) for i in range(6)]
    archived = next(row for row in json.loads(gzip.decompress(prior))["results"] if row["contract"] == "all")
    anchors = {tuple(tuple(option) for option in recipe) for recipe in
               [archived["common"], archived["hidden_readers"][str(BUDGET)]["recipe"],
                *(case["oracle"] for case in archived["cases"].values())]}
    recipes = sorted(set(product(FIXED, repeat=6)) | anchors)
    static, guarded = compare(ceiling, recipes, CUT)
    fixed_frontier, guarded_frontier = frontier(static), frontier(guarded)
    matched = []
    for recipe, extent in guarded_frontier.items():
        fixed = best_against_deadlines(fixed_frontier, extent[1:])
        if fixed is not None and fixed[0][0] <= extent[0]:
            continue
        # Compare minimum capacity under all four deadlines. Preserve a
        # second static witness with no deadline relaxation in the record.
        matched.append(dict(recipe=recipe, guarded=extent, fixed=fixed))
    # Validate selected controls on all original rows, independently
    # of which of the common static or guarded families wins.
    selected = min(guarded_frontier, key=lambda recipe: (guarded_frontier[recipe][4], guarded_frontier[recipe]))
    static_selected = min(fixed_frontier, key=lambda recipe: (fixed_frontier[recipe][4], fixed_frontier[recipe]))
    checks = {}
    # Recheck the whole tested frontier, not only its fastest full-reader
    # member, on the captured input row sizes.
    for title, table in (("fixed", fixed_frontier), ("guarded", guarded_frontier)):
        checks[title] = []
        for recipe, extent in table.items():
            runs = verify(rows, recipe)
            largest = tuple(max(row[i] for row in runs) for i in range(len(extent)))
            assert all(value <= limit for value, limit in zip(largest, extent, strict=True))
            checks[title].append(dict(recipe=recipe, bound=extent, maximum=largest))
    # Award a robust win only when the guard meets a fixed policy's best
    # full-reader finish at equal or lower capacity and improves at least
    # one exact reader deadline without worsening any other endpoint.
    dominators = [
        recipe for recipe, extent in guarded_frontier.items()
        if all(a <= b for a, b in zip(extent, fixed_frontier[static_selected], strict=True))
        and extent != fixed_frontier[static_selected]
    ]
    witness = max((item for item in matched if item["fixed"] is not None),
                  key=lambda item: item["fixed"][0][0] - item["guarded"][0])
    strong_fixed = challenge_fixed(ceiling, recipes, witness)
    args.output.write_text(json.dumps(dict(
        source_sha256=sha256(source).hexdigest(), predecessor_sha256=sha256(prior).hexdigest(),
        metrics=("capacity", "early_short", "early_full", "finish_short", "finish_full"),
        recipes=len(recipes), feasible=len(static), guarded_new=matched, checks=checks, strong_fixed=strong_fixed,
        dominant_against_fastest_full=dominators,
        fastest_full=dict(fixed=fixed_frontier[static_selected], guarded=guarded_frontier[selected]),
    ), separators=(",", ":"), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
