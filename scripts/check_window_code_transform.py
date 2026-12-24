"""Audit labeled window transforms against direct integer statements."""
from argparse import ArgumentParser
from collections import Counter
from itertools import product
import json
from pathlib import Path

from bf16_common_lattice import grouped
from conv_budgeted_issues import LANES, PROTOCOL, weights
from conv_lattice_promotion import UNIT, raw_integer, source_arrays
from window_code_transform import (
    OUTPUTS, PLANES, WINDOW, direct, observe, rounded, schedule, transform, weight_grid,
)


def rank_lower_bound(matrix):
    """Integer independence follows from independence after reduction mod 257."""
    basis = {}
    for row in matrix:
        row = list(row)
        for i in range(len(row)):
            value = row[i] % 257
            if value:
                if i not in basis:
                    inv = pow(value, -1, 257)
                    basis[i] = [x * inv % 257 for x in row]
                    break
                row = [(x - value * y) % 257 for x, y in zip(row, basis[i], strict=True)]
    return len(basis)


def fixed_labels(width, labels, filters, banks):
    """Legal scalar probes, varying one position while preserving the observer."""
    limit = (1 << (width - 1)) - 1
    corners = {(3 * i, 3 * j): e for (i, j), e in labels.items()}
    center = {p: [limit << corners[p] if p in corners else 0] for p in PLANES}
    assert observe(center, width) == labels
    assembled = {p: row.copy() for p, row in center.items()}
    responses = []
    for p in PLANES:
        users = [o for o in OUTPUTS if p in WINDOW[o]]
        minimum = min(labels[o] for o in users)
        probes = ([(limit - 1) << minimum] if p in corners else
                  [3 << (e - 2) for e in sorted(set(labels[o] for o in users))
                   if 3 << (e - 2) <= limit << minimum])
        for value in probes:
            probe = dict(center)
            probe[p] = [value]
            assert observe(probe, width) == labels
            response = [rounded(probe[t][0], labels[o]) - rounded(center[t][0], labels[o])
                        for o in OUTPUTS for t in WINDOW[o]]
            responses.append(response)
        if p not in corners:
            assembled[p] = [(-1 if sum(p) % 2 else 1) * (limit << minimum)]
    assert observe(assembled, width) == labels
    expected, _ = direct(assembled, filters, labels)
    actual, costs = transform(assembled, banks, labels, width)
    assert expected == actual
    assert rank_lower_bound(responses) == costs["products"]
    return costs["products"]


def synthetic():
    # A basis of nine filters checks all spatial output coefficients.
    filters = [[tuple(int(i == j) for i in range(9))] for j in range(9)]
    banks = list(map(weight_grid, filters))
    counts = Counter()
    for width in (4, 8):
        for exponents in product((2, 3, 5, 6, 10), repeat=4):
            labels = dict(zip(OUTPUTS, exponents, strict=True))
            count = fixed_labels(width, labels, filters, banks)
            counts[count] += 1
            if max(exponents) - min(exponents) < width:
                assert count == len({(p, labels[o]) for o in OUTPUTS for p in WINDOW[o]})
    for labels, count in [((2, 2, 2, 2), 16), ((2, 2, 2, 3), 24),
                          ((2, 2, 3, 3), 24), ((2, 3, 3, 2), 28),
                          ((2, 3, 4, 5), 36)]:
        assert len(schedule(dict(zip(OUTPUTS, labels)), 4)) == count
    return dict(sorted(counts.items()))


def restore(output, labels):
    return [v << labels[o] for o in OUTPUTS for v in output[o]]


def squared_error(left, right):
    return sum((x - y) ** 2 for x, y in zip(left, right, strict=True))


def measure(key, source, filters, banks, width):
    labels = observe(source, width)
    assert min(labels.values()) > 0
    direct_result, nonzero = direct(source, filters, labels)
    transformed, costs = transform(source, banks, labels, width)
    assert direct_result == transformed
    assert max(map(abs, (x for p in source.values() for x in p))) > 0
    equal = {o: max(labels.values()) for o in OUTPUTS}
    zero = {o: 0 for o in OUTPUTS}
    expected = restore(direct(source, filters, zero)[0], zero)
    common = restore(direct(source, filters, equal)[0], equal)
    target = restore(direct_result, labels)
    energy = sum(x * x for x in expected)
    local_error = squared_error(expected, target)
    common_error = squared_error(expected, common)
    return dict(group=key, width=width,
                exponents=[v + UNIT for v in labels.values()],
                labels=len(set(labels.values())), direct_nonzero=nonzero,
                common_exact=target == common,
                local_relative=(local_error / energy) ** 0.5,
                common_relative=(common_error / energy) ** 0.5,
                local_sse=local_error, common_sse=common_error, energy=energy,
                **costs)


def summary(rows):
    total = sum(row["energy"] for row in rows)
    return dict(groups=len(rows), mixed=sum(row["labels"] > 1 for row in rows),
                changed=sum(not row["common_exact"] for row in rows),
                local_better=sum(row["local_sse"] < row["common_sse"] for row in rows),
                local_relative=(sum(row["local_sse"] for row in rows) / total) ** 0.5,
                common_relative=(sum(row["common_sse"] for row in rows) / total) ** 0.5,
                direct_live=sum(row["direct_live"] for row in rows),
                direct_nonzero=sum(row["direct_nonzero"] for row in rows),
                full_grids=sum(16 * row["labels"] for row in rows),
                planned=sum(row["products"] for row in rows),
                int8_issues=sum(row["int8_issues"] for row in rows),
                above_direct=sum(row["int8_issues"] > row["direct_nonzero"] for row in rows),
                largest_inverse=max(row["max_inverse"] for row in rows),
                plan_histogram=dict(sorted(Counter(row["products"] for row in rows).items())),
                additions=sum(row["input_adds"] for row in rows))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    basis = synthetic()
    spec = json.loads(PROTOCOL.read_text())
    w = weights(LANES, 4, "signed")
    filters = [w[start:start + LANES] for start in range(0, len(w), LANES)]
    banks = list(map(weight_grid, filters))
    assert all(-128 <= x <= 127 for bank in banks for row in bank.values() for x in row)
    records = []
    for archive in spec["archives"]:
        for key, raw in grouped(archive, spec):
            assert all((a | b) & 65535 == 0 for a, b in raw)
            pairs = [(a >> 16, b >> 16) for a, b in raw]
            tiles = source_arrays(pairs)
            assert len(tiles) == LANES
            source = {p: [raw_integer(row[i]) for row in tiles] for i, p in enumerate(PLANES)}
            for width in (4, 8):
                records.append(measure(key, source, filters, banks, width))
    assert len(records) == 64
    overview = {width: summary([row for row in records if row["width"] == width])
                for width in (4, 8)}
    print(overview)
    result = dict(summary=overview, synthetic=basis, rows=records)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
