"""Verify arithmetic-domain bounds and exact small convolution realizations."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path


def nonempty_subsets(values):
    for size in range(1, len(values) + 1):
        yield from combinations(values, size)


def shift(left, right):
    return tuple(a + b for a, b in zip(left, right, strict=True))


def source_footprint(outputs, taps):
    return sorted({shift(site, tap) for site in outputs for tap in taps})


def field_rank(rows, prime):
    basis = {}
    for row in rows:
        residual = [value % prime for value in row]
        for column, value in enumerate(residual):
            if not value:
                continue
            previous = basis.get(column)
            if previous is None:
                inverse = pow(value, -1, prime)
                basis[column] = [(x * inverse) % prime for x in residual]
                break
            residual[column:] = [
                (x - value * y) % prime
                for x, y in zip(residual[column:], previous[column:], strict=True)
            ]
    return len(basis)


def projective_weights(size, prime):
    for pivot in range(size):
        for suffix in product(range(prime), repeat=size - pivot - 1):
            yield (0,) * pivot + (1,) + suffix


def specialize(outputs, taps, weights, footprint):
    offsets = {site: index for index, site in enumerate(footprint)}
    rows = []
    for site in outputs:
        row = [0] * len(footprint)
        for tap, weight in zip(taps, weights, strict=True):
            row[offsets[shift(site, tap)]] = weight
        rows.append(row)
    return rows


def ceil_ratio(numerator, denominator):
    return (numerator + denominator - 1) // denominator


def rank_bounds(outputs, taps, prime):
    footprint = len(source_footprint(outputs, taps))
    active = prime ** (len(taps) - 1)
    directions = (prime ** len(taps) - 1) // (prime - 1)
    return max(footprint, ceil_ratio(len(outputs) * directions, active))


def verify_specializations(outputs, taps, prime):
    footprint = source_footprint(outputs, taps)
    count = 0
    for weights in projective_weights(len(taps), prime):
        rows = specialize(outputs, taps, weights, footprint)
        assert field_rank(rows, prime) == len(outputs)
        count += 1
    for coefficients in projective_weights(len(taps), prime):
        nonzero = sum(
            sum(a * b for a, b in zip(coefficients, w, strict=True)) % prime != 0
            for w in projective_weights(len(taps), prime)
        )
        assert nonzero == prime ** (len(taps) - 1)
    return count


def short_chain(inputs, left, right):
    if len(inputs) == 2:
        first, last = inputs
        return (left * first + right * last,), 2
    if len(inputs) == 3:
        first, middle, last = inputs
        shared = middle * (left + right)
        return (left * (first - middle) + shared, right * (last - middle) + shared), 3
    assert len(inputs) == 4
    first, inner_left, inner_right, last = inputs
    plus = Fraction(inner_right + inner_left, 2) * (left + right)
    minus = Fraction(inner_right - inner_left, 2) * (left - right)
    return (
        left * (first - inner_right) + plus + minus,
        plus - minus,
        right * (last - inner_left) + plus + minus,
    ), 4


def blocked_chain(inputs, left, right, block):
    result = []
    products = 0
    for start in range(0, len(inputs) - 1, block):
        values, count = short_chain(inputs[start : start + block + 1], left, right)
        result.extend(values)
        products += count
    return result, products


def verify_chains():
    identities = 0
    for length, block in product(range(1, 25), (2, 3)):
        for impulse, tap in product(range(length + 1), range(2)):
            inputs = [int(index == impulse) for index in range(length + 1)]
            actual, products = blocked_chain(inputs, int(tap == 0), int(tap == 1), block)
            assert actual == inputs[tap : tap + length]
            assert products == length + ceil_ratio(length, block)
            identities += 1
    return identities


def two_tap_chains(outputs, taps):
    edges = {shift(site, taps[0]): shift(site, taps[1]) for site in outputs}
    destinations = set(edges.values())
    chains = []
    for start in sorted(edges.keys() - destinations):
        chain = [start]
        while chain[-1] in edges:
            chain.append(edges[chain[-1]])
        chains.append(chain)
    assert sum(len(chain) - 1 for chain in chains) == len(outputs)
    return chains


def verify_two_tap_tiles(sites, taps):
    counts = Counter()
    checks = Counter()
    for pair, outputs in product(combinations(taps, 2), nonempty_subsets(sites)):
        chains = two_tap_chains(outputs, pair)
        footprint = source_footprint(outputs, pair)
        assert sorted(site for chain in chains for site in chain) == footprint
        optimal = sum(len(chain) for chain in chains)
        assert max(map(len, chains)) <= 3
        assert optimal == rank_bounds(outputs, pair, 2)
        ordered_outputs = sorted([site for chain in chains for site in chain[:-1]])
        assert ordered_outputs == sorted(shift(site, pair[0]) for site in outputs)
        for active_site, active_tap in product(footprint, range(2)):
            predictions = {}
            actual_products = 0
            for chain in chains:
                values = [int(site == active_site) for site in chain]
                result, count = short_chain(values, int(active_tap == 0), int(active_tap == 1))
                predictions.update(zip(chain[:-1], result, strict=True))
                actual_products += count
            expected = {
                shift(site, pair[0]): int(shift(site, pair[active_tap]) == active_site)
                for site in outputs
            }
            assert predictions == expected and actual_products == optimal
            checks["coefficient_identities"] += 1
        counts[(len(outputs), optimal)] += 1
        checks["geometries"] += 1
    return dict(checks), [
        dict(sites=size, optimal_products=rank, cases=cases)
        for (size, rank), cases in sorted(counts.items())
    ]


def verify_int4_headroom():
    # Each source form has all pairwise sums or differences with equal probability.
    pairs = list(product(range(-7, 8), repeat=2))
    differences = [left - right for left, right in pairs]
    parity_counts = Counter(value % 2 for value in differences)
    clipped = sum(abs(value) <= 7 for value in differences)
    fitted_evens = sum(value % 2 == 0 and abs(value) <= 7 for value in differences)
    assert (len(pairs), clipped, parity_counts[0], fitted_evens) == (225, 169, 113, 81)
    # Exact shared integer codes exist at scale 1, or at scale 2 when all
    # entries are even. A larger scale cannot enable any further packet.
    packet_cases = 0
    for packet in product(range(-14, 15), repeat=3):
        predicted = max(map(abs, packet)) <= 7 or all(value % 2 == 0 for value in packet)
        brute = any(
            all(value % scale == 0 and abs(value) <= 7 * scale for value in packet)
            for scale in (1, 2, 4, 8, 16)
        )
        assert predicted == brute
        packet_cases += 1
    return dict(pair_count=len(pairs), unit_scale_count=clipped, even_count=parity_counts[0],
                overlap_count=fitted_evens, verified_three_lane_packets=packet_cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sites = list(product(range(2), repeat=2))
    taps = list(product(range(3), repeat=2))
    # Verify all 511 nonempty masks, with an independent projective incidence
    # count only once per support size rather than once per spatial realization.
    specializations = 0
    for mask in nonempty_subsets(taps):
        footprint = source_footprint(sites, mask)
        for weights in projective_weights(len(mask), 2):
            assert field_rank(specialize(sites, mask, weights, footprint), 2) == len(sites)
            specializations += 1
    incidence_checks = sum(
        verify_specializations(sites, taps[:size], 2) for size in range(1, 10)
    )
    incidence_checks += sum(verify_specializations(sites, taps[:size], 3) for size in range(1, 5))
    tile_checks, tile_counts = verify_two_tap_tiles(sites, taps)
    chain_checks = verify_chains()
    headroom = verify_int4_headroom()
    wide_outputs = list(product(range(12), repeat=2))
    wide_bounds = [rank_bounds(wide_outputs, taps, prime) for prime in (2, 3)]
    assert len(source_footprint(wide_outputs, taps)) == 196 and wide_bounds == [288, 216]
    report = dict(
        binary_mask_specializations=specializations,
        projective_incidence_and_specializations=incidence_checks,
        chain_coefficient_identities=chain_checks,
        two_tap_tile_checks=tile_checks,
        two_tap_tile_counts=tile_counts,
        int4_headroom=headroom,
        output_12x12_3x3_rank_lower_bounds=dict(real=196, integer=288, dyadic=216),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {specializations} binary specializations and {chain_checks} chain coefficients.")


if __name__ == "__main__":
    main()
