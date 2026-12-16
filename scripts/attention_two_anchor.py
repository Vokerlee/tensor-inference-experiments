"""Use one observed value direction to certify and steer attention corrections."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from itertools import combinations_with_replacement, product
import json
from pathlib import Path

from attention_mass_preserving import (
    covering_step, prefix_codes, round_ratio, shift_group, significand,
)
from attention_suffix_certificate import (
    CAPTURE_PROTOCOL, ROOT, certifies, exact_suffix_check, heads, interval, keep, make_group,
    nearest, received, total,
)


PROTOCOL = ROOT / "data/attention-two-anchor-20261216/protocol.json"
OBSERVED = {"one_probe", "fixed_grid", "search_grid", "search_finite", "damped_grid"}


def extrema(z):
    return min(range(len(z)), key=z.__getitem__), max(range(len(z)), key=z.__getitem__)


def reachable_pairs(z, q, delta, extrema_pair):
    """Find three pairs covering the union of attainable projected corrections."""
    low, high = extrema_pair
    floor = max(0, -delta)
    donors = [i for i, weight in enumerate(q) if weight >= floor]
    assert donors and all(weight == 0 or weight >= floor for weight in q)
    left = max(donors, key=lambda i: q[i] * (z[i] - z[low]))
    right = max(donors, key=lambda i: q[i] * (z[high] - z[i]))
    bridge = (left, right) if delta < 0 else extrema_pair
    return tuple(dict.fromkeys(((low, left), (right, high), bridge)))


def span(z, q, delta, pair):
    a, b = sorted(pair, key=z.__getitem__)
    if a == b:
        return (delta * z[a], delta * z[a]) if delta >= -q[a] else None
    if delta < -q[a] - q[b]:
        return None
    dz = z[b] - z[a]
    return delta * z[a] - dz * q[b], delta * z[b] + dz * q[a]


def projection_choice(z, q, delta, target, pairs):
    """Select the closest attainable projection, with a least-change tie break."""
    options = []
    for pair in pairs:
        bounds = span(z, q, delta, pair)
        if bounds is None:
            continue
        a, b = sorted(pair, key=z.__getitem__)
        lo, hi = bounds
        projected = min(max(target, lo), hi)
        dz = z[b] - z[a]
        if not dz:
            # With equal observations, any feasible split is equivalent.
            x = max(delta, -q[a])
            y = delta - x
            if a == b:
                x, y = delta, 0
        else:
            x = Fraction(delta * z[b] - projected, dz)
            y = delta - x
        assert x >= -q[a] and y >= -q[b]
        options.append((abs(projected - target), abs(x) + abs(y), a, b, Fraction(x), Fraction(y)))
    if not options:
        return None
    error, _, a, b, x, y = min(options)
    return error, (a, b), (x, y)


def on_grid(choice, q, delta, grid):
    _, (a, b), (x, _) = choice
    if a == b:
        return ((a, delta),)
    lower, upper = -(q[a] // grid), (delta + q[b]) // grid
    assert lower <= upper
    integer = nearest(x.numerator, x.denominator * grid)
    first = min(max(integer, lower), upper) * grid
    return (a, first), (b, delta - first)


def in_format(choice, bits):
    _, (a, b), terms = choice
    updates = []
    for index, value in zip((a, b), terms, strict=True):
        rounded = round_ratio(abs(value.numerator), value.denominator, bits)
        if value < 0:
            rounded = -rounded
        if rounded:
            updates.append((index, rounded))
    return tuple(updates)


def apply(p, q, values, group, numerator, updates):
    for index, delta in updates:
        assert q[index] + delta >= 0
        group = shift_group(group, p[index], q[index] - p[index], delta)
        numerator = total(numerator, (delta * value for value in values[index]))
    return group, numerator


def damp(p, q, z, target, original, proposed):
    """Reduce the energy of the coefficient error along the correction segment."""
    baseline, candidate = dict(original), dict(proposed)
    keys = sorted(baseline.keys() | candidate.keys())
    difference = {i: candidate.get(i, 0) - baseline.get(i, 0) for i in keys}
    error = {i: q[i] - p[i] + baseline.get(i, 0) for i in keys}
    slope = sum(error[i] * difference[i] for i in keys)
    curvature = sum(x * x for x in difference.values())
    if slope >= 0:
        return original
    phase = min(Fraction(1), Fraction(-slope, curvature))
    complement = max(keys, key=lambda i: q[i] + baseline.get(i, 0))
    updates = {}
    for i in keys:
        if i != complement:
            point = baseline.get(i, 0) + phase * difference[i]
            updates[i] = nearest(point.numerator, point.denominator)
    updates[complement] = sum(baseline.values()) - sum(updates.values())
    before_direction = sum(z[i] * x for i, x in original) - target
    after_direction = sum(z[i] * x for i, x in updates.items()) - target
    before_energy = sum(x * x for x in error.values())
    after_energy = sum((q[i] - p[i] + updates[i]) ** 2 for i in keys)
    if (any(q[i] + updates[i] < 0 for i in keys) or after_energy > before_energy
            or abs(after_direction) > abs(before_direction)):
        return original
    return tuple((i, updates[i]) for i in keys if updates[i])


def prepare(p, values, z, endpoints, cap, spec):
    size = len(p)
    peak = max(p)
    anchor = p.index(peak)
    step = covering_step(peak, cap)
    q = [step * c for c in prefix_codes(p, step, cap)]
    delta = sum(p) - sum(q)
    target = sum((p_i - q_i) * z_i for p_i, q_i, z_i in zip(p, q, z, strict=True))
    original = received(p, values, 0, size)
    wide = make_group(p, p, values, 0, size, False)
    group = make_group(p, q, values, 0, size, True)
    low = received(q, values, 0, size)
    nearest_q = [nearest(x, step) * step for x in p]
    nearest_mode = make_group(p, nearest_q, values, 0, size, True), received(
        nearest_q, values, 0, size)
    nearest_updates = ()
    anchor_updates = ((anchor, delta),) if delta else ()
    one = apply(p, q, values, group, low, anchor_updates)
    candidates = reachable_pairs(z, q, delta, endpoints)
    fixed = projection_choice(z, q, delta, target, [endpoints])
    search = projection_choice(z, q, delta, target, candidates)
    assert search is not None
    assert fixed is None or search[0] <= fixed[0]
    grid = max(1, step >> spec["correction_grid_fraction_bits"])
    fixed_updates = on_grid(fixed, q, delta, grid) if fixed is not None else anchor_updates
    search_updates = on_grid(search, q, delta, grid)
    finite_updates = in_format(search, spec["finite_significand_bits"])
    damped_updates = damp(p, q, z, target, anchor_updates, search_updates)
    options = {"nearest": (*nearest_mode, None, nearest_updates)}
    for mode, updates in (("one", anchor_updates), ("one_probe", anchor_updates),
                          ("fixed_grid", fixed_updates), ("search_grid", search_updates),
                          ("search_finite", finite_updates), ("damped_grid", damped_updates)):
        grouped, output = (one if mode.startswith("one") else
                           apply(p, q, values, group, low, updates))
        observed = -target + sum(adjustment * z[key] for key, adjustment in updates)
        options[mode] = grouped, output, observed, tuple((i, x) for i, x in updates if x)
    ledger = dict(fixed_feasible=fixed is not None, fixed_exact=fixed is not None and not fixed[0],
                  search_exact=not search[0], exact_grid=options["search_grid"][2] == 0,
                  exact_finite=options["search_finite"][2] == 0,
                  finite_equal_mass=options["search_finite"][0][2] == 0)
    if wide[1]:
        one_error = max(abs(a - b) for a, b in zip(original, one[1], strict=True))
        one_projection = abs(options["one"][2])
        ledger["damped_energy_reduces"] = options["damped_grid"][0][4] < one[0][4]
        assert options["damped_grid"][0][4] <= one[0][4]
        for name in ("fixed_grid", "search_grid", "damped_grid"):
            option, output, observed, _ = options[name]
            assert option[2] == 0
            error = max(abs(a - b) for a, b in zip(original, output, strict=True))
            ledger[f"{name}_projection_improves"] = abs(observed) < one_projection
            ledger[f"{name}_full_error_improves"] = error < one_error
            ledger[f"{name}_full_error_worsens"] = error > one_error
            ledger[f"{name}_projection_better_full_error_worse"] = (
                abs(observed) < one_projection and error > one_error)
    return wide, original, options, size, ledger


def admit_row(tiles, coordinate, bounds, cap, k, limit):
    results = {}
    for policy in tiles[0][2]:
        a = b = (0,) * len(bounds)
        d = e = measured = 0
        groups = ()
        selected = Counter()
        for wide, original, options, size, _ in tiles:
            group, received_low, coordinate_error, updates = options[policy]
            if policy == "damped_grid":
                one_group, one_output, one_error, one_updates = options["one"]
                if abs(measured + coordinate_error) > abs(measured + one_error):
                    group, received_low, coordinate_error, updates = (
                        one_group, one_output, one_error, one_updates)
                    selected["prefix_projection_fallback"] += 1
            d += wide[1]
            a = total(a, original)
            trial_mass = e + group[1] + group[2]
            candidate = keep(groups, group, limit)
            if trial_mass == d:
                boxes = list(interval(candidate, 0, 1, shifts=True))
                if policy == "damped_grid":
                    baseline = keep(groups, one_group, limit)
                    baseline_boxes = interval(baseline, 0, 1, shifts=True)
                    boxes = [(max(lo, other_lo), min(hi, other_hi))
                             for (lo, hi), (other_lo, other_hi) in
                             zip(boxes, baseline_boxes, strict=True)]
                if policy in OBSERVED:
                    error = measured + coordinate_error
                    assert boxes[coordinate][0] <= error <= boxes[coordinate][1]
                    boxes[coordinate] = (error, error)
                good = all(k * max(abs(lo), abs(hi)) <= cap * d for lo, hi in boxes)
                if policy == "damped_grid":
                    reference_boxes = list(baseline_boxes)
                    reference_error = measured + one_error
                    reference_boxes[coordinate] = (reference_error, reference_error)
                    base_good = all(k * max(abs(lo), abs(hi)) <= cap * d
                                    for lo, hi in reference_boxes)
                    assert good or not base_good
            else:
                good = certifies(candidate, d, trial_mass, bounds, cap, k, "fused_shift")
            if good:
                groups = candidate
                b = total(b, received_low)
                e = trial_mass
                if policy in OBSERVED:
                    measured += coordinate_error
                    assert measured == b[coordinate] - a[coordinate]
                selected.update(keys=size, tiles=1, corrections=len(updates),
                                equal_mass=int(d == e),
                                correction_bits=sum(significand(x) for _, x in updates))
            else:
                groups = keep(groups, wide, limit)
                b = total(b, original)
                e += wide[1]
            assert exact_suffix_check(a, b, d, e, bounds, cap, k, False)
        selected["extent"] = sum(tile[3] for tile in tiles)
        if policy in OBSERVED:
            selected["projection_products"] = selected["extent"]
        if policy.startswith("search") or policy == "damped_grid":
            selected["pair_score_products"] = 2 * selected["extent"]
        error = max(abs(d * y - e * x) for x, y in zip(a, b, strict=True))
        assert min(d, e) > 0 and k * error <= cap * d * e
        results[policy] = dict(counts=selected, final_error=[error, cap * d * e],
                               final_coordinate_error=[abs(d * b[coordinate] - e * a[coordinate]),
                                                       cap * d * e])
    return results


def controls():
    cases = 0
    for z, q, delta in product(product(range(-1, 2), repeat=3),
                               product(range(3), repeat=3), (-1, 0, 1, 2)):
        if delta < 0 and max(q) < -delta:
            continue
        end = extrema(z)
        pairs = reachable_pairs(z, q, delta, end)
        brute = [pair for pair in combinations_with_replacement(range(len(z)), 2)
                 if span(z, q, delta, pair) is not None]
        brute_spans = [span(z, q, delta, pair) for pair in brute]
        lo = min(begin for begin, _ in brute_spans)
        hi = max(end for _, end in brute_spans)
        selected = sorted(bounds for pair in pairs if (bounds := span(z, q, delta, pair)) is not None)
        assert selected[0][0] == lo
        covered = lo
        for begin, end in selected:
            assert begin <= covered
            covered = max(covered, end)
        assert covered == hi
        for target in range(lo - 1, hi + 2):
            optimal = min(max(a - target, 0, target - b) for a, b in brute_spans)
            result = projection_choice(z, q, delta, target, pairs)
            assert result[0] == optimal
            _, (a, b), (x, y) = result
            assert x + y == delta and abs(x * z[a] + y * z[b] - target) == optimal
            updates = on_grid(result, q, delta, 1)
            assert sum(x for _, x in updates) == delta
            assert all(q[i] + x >= 0 for i, x in updates)
            donor = next(i for i, x in enumerate(q) if x >= max(0, -delta))
            p = list(q)
            p[donor] += delta
            target_probe = sum((p_i - q_i) * z_i for p_i, q_i, z_i in zip(p, q, z, strict=True))
            baseline = ((donor, delta),) if delta else ()
            damped = damp(p, q, z, target_probe, baseline, updates)
            assert sum(x for _, x in damped) == delta
            assert all(q[i] + x >= 0 for i, x in damped)
            cases += 1
    return dict(paired_projections=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    spec = json.loads(PROTOCOL.read_bytes())
    counts, tiles_seen = {}, {}
    rows = []
    for head, probabilities, values, _, _ in heads(json.loads(CAPTURE_PROTOCOL.read_bytes())):
        bounds = tuple((min(col), max(col)) for col in zip(*values, strict=True))
        coordinate = max(range(len(bounds)), key=lambda j: bounds[j][1] - bounds[j][0])
        cap = max(max(abs(lo), abs(hi)) for lo, hi in bounds)
        for index, row in enumerate(probabilities):
            p = [value << spec["probability_lattice_padding_bits"] for value in row]
            for width, bits in product(spec["key_tiles"], spec["probability_bits"]):
                tiles = []
                ledger = tiles_seen.setdefault(f"{width}/{bits}", Counter())
                for start in range(0, len(p), width):
                    end = min(start + width, len(p))
                    v = values[start:end]
                    z = tuple(value[coordinate] for value in v)
                    tile = prepare(p[start:end], v, z, extrema(z), (1 << bits) - 1, spec)
                    tiles.append(tile)
                    ledger.update(tiles=1, positive_mass=int(tile[0][1] > 0))
                    if tile[0][1]:
                        ledger.update(tile[4])
                for k in spec["tolerance_denominators"]:
                    results = admit_row(tiles, coordinate, bounds, cap, k, spec["group_limit"])
                    for mode, result in results.items():
                        totals = counts.setdefault(f"{width}/{bits}/{k}/{mode}", Counter())
                        totals.update(result["counts"])
                        totals["rows"] += 1
                    rows.append(dict(head=head, query=index, tile=width, bits=bits,
                                     tolerance=k, coordinate=coordinate, results=results))
    output.mkdir(parents=True, exist_ok=False)
    report = dict(controls=controls(), records=rows, counts=counts, representation=tiles_seen)
    payload = json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
    (output / "cases.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(json.dumps(dict(rows=len(rows), controls=report["controls"])), flush=True)


if __name__ == "__main__":
    main()
