"""Audit schedule synthesis on exact quantized matrix and convolution partials."""

import argparse
import gzip
from itertools import product
import json
from pathlib import Path

from audit_bucket_receiver import encoded_inputs
from audit_dyadic_reduction_exactness import required_width_slow
from audit_receiver_partitions import fixtures, positions
from contrast_operand_lowering import quantize
from dyadic_reduction_exactness import ExtremalSubsets, significand_width
from dyadic_reduction_partition import (
    accepts, build_groups, farthest, observed_greedy, summarize, synthesize,
)
from dyadic_signed_observer import prepare
from dyadic_suffix_congruence import admissible_totals, has_admissible_total
from packet_residual_envelope import partition


ROOT = Path(__file__).resolve().parents[1]
# Local precision, return precision, maximum group size, issue spacing,
# source lifetime, add duration, return duration, optional drain budget.
PROFILES = {
    "tight-outer": (28, 16, 4, 1, 8, 1, 2, None),
    "fp32-return": (32, 24, 4, 1, 8, 1, 2, None),
    "short-lease": (32, 24, 4, 1, 2, 1, 2, None),
    "slow-return": (32, 24, 4, 1, 8, 1, 4, None),
    "paced": (32, 24, 4, 3, 5, 1, 2, None),
    "shared-deadline": (32, 24, 4, 1, 8, 1, 2, 4),
    "static-label": (32, 24, 2, 1, 8, 1, 2, None),
}
FORMATS = ("int8", "e4m3-pot", "e2m1-pot")


def exhaustive(vectors, releases, expirations, barriers, length, local_bits,
               outer_bits, add_ticks, link, deadline):
    found = set()
    for cutting in product((False, True), repeat=len(vectors) - 1):
        stops = [i for i, cut in enumerate(cutting, 1) if cut] + [len(vectors)]
        if not barriers.issubset(stops):
            continue
        subtotals = []
        start = commit = returned = 0
        for stop in stops:
            block = vectors[start:stop]
            available = max(commit, max(releases[start:stop]))
            if len(block) > length or available >= min(expirations[start:stop]):
                break
            if any(required_width_slow(lane) > local_bits for lane in zip(*block, strict=True)):
                break
            subtotals.append(tuple(sum(lane) for lane in zip(*block, strict=True)))
            commit = max(available + 1 + add_ticks * (len(block) - 1), returned)
            returned = commit + link
            start = stop
        else:
            if (deadline is None or returned <= deadline) and all(
                required_width_slow(lane) <= outer_bits for lane in zip(*subtotals, strict=True)
            ):
                found.add((returned, len(stops)))
    return {v for v in found if all(u == v or u[0] > v[0] or u[1] > v[1] for u in found)}


def brute_trace(values, releases, expirations, barriers, length, local_bits, outer_bits, deadline):
    groups = build_groups(values, releases, expirations, barriers, length, local_bits, 1)
    target = exhaustive(values, releases, expirations, barriers, length, local_bits, outer_bits, 1, 2, deadline)
    for pruning in (False, True):
        got, _ = synthesize(values, groups, outer_bits, 2, deadline, prune_suffix=pruning)
        assert {(g.returned, len(g.stops)) for g in got} == target
        for result in got:
            assert accepts(summarize(subtotals(values, result.stops)), outer_bits)
    return 2


def indistinguishable_prefix():
    """Both futures are feasible but require opposite launch decisions before either arrives."""
    release = (0, 0, 3, 3)
    expiry = (2, 4, 8, 8)
    deadline = 9
    cases = (((-12,), (-12,), (-17,), (-7,)), ((-12,), (-12,), (12,), (7,)))
    expected = ((2, 4), (1, 3, 4))
    checked = 0
    assert cases[0][:2] == cases[1][:2] and expiry[0] <= release[2]
    for values, expected_stops in zip(cases, expected, strict=True):
        groups = build_groups(values, release, expiry, set(), 2, 6, 1)
        for choice in (1, 2):
            constrained = list(groups)
            constrained[0] = tuple(g for g in groups[0] if g.stop == choice)
            feasible, _ = synthesize(values, constrained, 3, 2, deadline)
            assert bool(feasible) == (expected_stops[0] == choice)
            if feasible:
                assert feasible[0].stops == expected_stops
            checked += 1
        checked += brute_trace(values, release, expiry, set(), 2, 6, 3, deadline)
    return checked


def suffix_controls():
    checked = 0
    for terms in product((-12, -8, -3, 0, 1, 4, 8), repeat=3):
        prefix = ExtremalSubsets.observe(terms)
        for p, lo, hi, exponent, residue in (
            (3, -23, 45, 0, 0),
            (3, -18, 30, 2, 1),
            (4, -10, 10, 4, 0),
            (6, -63, 63, 0, 0),
        ):
            bands = admissible_totals(prefix, p, lo, hi, exponent, residue)
            emitted = {value for band in bands for value in range(band.first(), band.high+1, 1 << band.exponent)}
            wanted = {value for value in range(lo, hi+1)
                      if (value-residue) % (1 << exponent) == 0 and required_width_slow((*terms, value)) <= p}
            assert emitted == wanted
            assert has_admissible_total(prefix, p, lo, hi, exponent, residue) == bool(wanted)
            checked += 2
    assert not admissible_totals(ExtremalSubsets.observe((8,)), 3, 1, 1)
    return checked + 1


def controls():
    checked = 0
    alphabet = (-9, -4, -1, 0, 1, 3, 8)
    for atoms in product(alphabet, repeat=4):
        vectors = tuple((value, -atoms[-i-1]) for i, value in enumerate(atoms))
        for lease, length, p, q, barriers, deadline in (
            (8, 2, 5, 3, set(), None),
            (3, 3, 4, 4, {2}, 10),
            (2, 3, 4, 3, set(), 8),
            (7, 4, 3, 5, {1}, 9),
        ):
            releases = (0, 1, 2, 4)
            expirations = tuple(r + lease for r in releases)
            checked += brute_trace(vectors, releases, expirations, barriers, length, p, q, deadline)
    lists = ((8,), (1,), (-1,))
    groups = build_groups(lists, (0, 0, 0), (12, 12, 12), set(), 2, 4, 1)
    best, trace = synthesize(lists, groups, 3, 2)
    assert best[0].stops == (1, 3)
    assert farthest(groups, 2).stops == (2, 3)
    assert not accepts(summarize(subtotals(lists, (2, 3))), 3)
    assert trace["outer_prefix"] + trace["closed_relaxation"] > 0
    # In the non-greedy path, both emitted values fit even though neither
    # unrestricted reassociation nor the longest locally exact first group does.
    assert accepts(summarize(subtotals(lists, (1, 3))), 3)
    return checked + 4 + indistinguishable_prefix() + suffix_controls()


def subtotals(vectors, stops):
    return tuple(tuple(sum(lane) for lane in zip(*vectors[a:b], strict=True))
                 for a, b in zip((0, *stops[:-1]), stops, strict=True))


def replay(atoms, enclosures, phases, config, max_entries):
    p, q, length, spacing, lease, adds, link, drain = config
    n = len(atoms)
    releases = tuple(i * spacing for i in range(n))
    expirations = tuple(r + lease for r in releases)
    deadline = None if drain is None else releases[-1] + drain
    groups = build_groups(atoms, releases, expirations, set(), length, p, adds)
    exact, counts = synthesize(atoms, groups, q, link, deadline, max_entries=max_entries)
    static = farthest(groups, link, deadline)
    exact_static = static is not None and accepts(summarize(subtotals(atoms, static.stops)), q)
    baselines = {}
    guarded = {}
    with_phase = {}
    for hold in (0, 1, 2):
        causal, issued, _ = observed_greedy(groups, releases, expirations, len(atoms[0]), q, link, hold, deadline)
        if causal is not None:
            assert accepts(summarize(subtotals(atoms, causal.stops)), q)
            if not counts.get("incomplete", 0):
                assert any(o.returned <= causal.returned and len(o.stops) <= len(causal.stops) for o in exact)
        baselines[str(hold)] = (None if causal is None else (causal.returned, causal.stops), issued)
        for name, metadata in ((guarded, enclosures), (with_phase, phases)):
            candidate, attempted, rejects = observed_greedy(
                groups, releases, expirations, len(atoms[0]), q, link, hold, deadline, metadata
            )
            if candidate is not None:
                assert accepts(summarize(subtotals(atoms, candidate.stops)), q)
                if not counts.get("incomplete", 0):
                    assert any(o.returned <= candidate.returned and len(o.stops) <= len(candidate.stops) for o in exact)
            name[str(hold)] = (None if candidate is None else (candidate.returned, candidate.stops), attempted, rejects)
    return dict(frontier=[(s.returned, s.stops) for s in exact],
                farthest=None if static is None else (static.returned, static.stops, exact_static),
                causal=baselines, guarded=guarded, phase=with_phase, trace=counts,
                subset_exact=accepts(summarize(atoms), q))


def bitplane(values, unit):
    if unit is None:
        return 0
    return sum(((value >> unit) & 1) << index for index, value in enumerate(values))


def fixed_metadata(weights):
    geometry = ExtremalSubsets.observe(weights)
    unit = min(geometry.minima) if geometry.minima else None
    return geometry, unit, bitplane(weights, unit)


def observed_operand_bounds(values, weight_stats, spans):
    """Use activation extrema and a packed low-bit dot on each scale grid."""
    enclosures = []
    for (lo, hi), weights in zip(spans, weight_stats, strict=True):
        observed = values[lo:hi]
        moment = ExtremalSubsets.observe(observed)
        low, high = min(observed), max(observed)
        unit = min(moment.minima) if moment.minima else None
        activation_mask = bitplane(observed, unit)
        metadata = []
        for weight, weight_unit, mask in weights:
            floor = low*weight.positive-high*weight.negative
            cap = high*weight.positive-low*weight.negative
            if weight_unit is None or unit is None:
                metadata.append((floor, cap, None, 0))
            else:
                power = weight_unit + unit
                parity = (activation_mask & mask).bit_count() & 1
                metadata.append((floor, cap, power, parity << power))
        enclosures.append(tuple(metadata))
    return enclosures


def tail_enclosures(bounds):
    future = [tuple((0, 0, None, 0) for _ in bounds[0])]
    for window in reversed(bounds):
        cells = []
        for (low, high, unit, phase), tail in zip(window, future[-1], strict=True):
            more_low, more_high, more_unit, more_phase = tail
            powers = (u for u in (unit, more_unit) if u is not None)
            power = min(powers, default=None)
            residue = (phase + more_phase) % (1 << (power+1)) if power is not None else 0
            cells.append((low+more_low, high+more_high, power, residue))
        future.append(tuple(cells))
    ordinary = tuple(tuple((a, b, unit or 0, 0) for a, b, unit, _ in row) for row in reversed(future))
    detailed = tuple(tuple((a, b, unit+1 if unit is not None else 0, residue)
                           for a, b, unit, residue in row) for row in reversed(future))
    return ordinary, detailed


def captured_vectors(values, weights, spans, selected, stats):
    result = []
    bounds = []
    widths = []
    checks = 0
    for (lo, hi), enclosure in zip(spans, observed_operand_bounds(values, stats, spans), strict=True):
        rows = [weights[i][lo:hi] for i in selected]
        if any(any(row) for row in rows):
            vector = tuple(sum(w * x for w, x in zip(row, values[lo:hi], strict=True)) for row in rows)
            for (low, high, unit, residue), actual in zip(enclosure, vector, strict=True):
                assert low <= actual <= high
                assert (actual-residue) % (1 << (unit+1 if unit is not None else 0)) == 0
                if unit is not None:
                    checks += (int(hi - lo) + 63) // 64
            bounds.append(enclosure)
            widths.append(int(hi - lo))
            result.append(vector)
    conservative, parity = tail_enclosures(bounds)
    suffix = [0] * len(result[0])
    for atom, row in zip(reversed(result), reversed(parity[:-1]), strict=True):
        suffix = [a + b for a, b in zip(suffix, atom, strict=True)]
        for actual, (low, high, exponent, residue) in zip(suffix, row, strict=True):
            assert low <= actual <= high and (actual-residue) % (1 << exponent) == 0
    return tuple(result), conservative, parity, checks, tuple(bounds), tuple(widths)


def captured_reductions(case):
    weights = case.exact_weights if case.exact_weights is not None else case.weights
    matrix, _, _ = prepare(weights, allow_wide=weights.shape[0] <= 4)
    spans = positions(partition(case.scale_groups, matrix.shape[1], 256))
    rows = matrix.tolist()
    if case.domain == "sana":
        rows = [tuple(code for lo, hi in spans for code in quantize(row[lo:hi], 8)) for row in rows]
        receivers = [(i,) for i in range(len(rows))]
    else:
        receivers = [tuple(range(len(rows)))]
    captured = encoded_inputs(case, spans)
    statistics = {
        group: tuple(tuple(fixed_metadata(rows[i][lo:hi]) for i in group) for lo, hi in spans)
        for group in receivers
    }
    for fmt in FORMATS:
        for index, (_, values, _) in enumerate(captured[fmt]):
            for selected in receivers:
                yield fmt, index, selected, captured_vectors(values, rows, spans, selected, statistics[selected])


def assess(case):
    outcome = []
    limit = 256 if case.domain == "wan" else None
    for fmt, index, selected, captured in captured_reductions(case):
        vectors, enclosures, phases, probes, _, _ = captured
        profile = {k: replay(vectors, enclosures, phases, parameters, limit) for k, parameters in PROFILES.items()}
        output = tuple(sum(lane) for lane in zip(*vectors, strict=True))
        outcome.append(dict(format=fmt, row=index, lanes=selected, atoms=len(vectors),
                            exact_output_bits=max(map(significand_width, output)), phase_word_checks=probes, profiles=profile))
    return dict(domain=case.domain, identity=case.identity, route=case.route, receiver=case.receiver, records=outcome)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    checked = controls()
    cases = []
    for case in fixtures():
        cases.append(assess(case))
        if case.domain == "wan" or len(cases) % 25 == 0:
            print(f"{len(cases)} geometries checked", flush=True)
    assert len(cases) == 199
    report = dict(controls=checked, profiles=PROFILES, cases=cases)
    serialized = json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":"))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(serialized.encode(), mtime=0))
    print(f"{checked} exact partition controls and {len(cases)} geometry fixtures", flush=True)


if __name__ == "__main__":
    main()
