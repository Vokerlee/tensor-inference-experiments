"""Price reference conditioning in both hardware convolution bases."""

from itertools import product

from learned_projected_receiver_floor import PARENT, floors, gate_table
from ltx_resident_context_replay import parent
from paired_convolution_lowering import (
    INPUT, KERNEL_X2, OUTPUT, flatten, im2col, round_grid, transformed, two_axes,
)
from paired_prefix_bound import add, pair_energy, scaled, subtract
from projected_receiver_floor import loewner_upper


def elementwise(left, right, operation):
    return tuple(tuple(operation(a, b) for a, b in zip(row, other, strict=True))
                 for row, other in zip(left, right, strict=True))


def halves(patch, split):
    front = tuple(tuple(value if y < split else 0 for value in row) for y, row in enumerate(patch))
    return front, elementwise(patch, front, lambda a, b: a - b)


def inverse(weight, tile):
    product_ = elementwise(weight, tile, lambda left, right: left * right)
    return flatten(two_axes(OUTPUT, product_))


def transformed_terms(weight, tail, step):
    source = two_axes(INPUT, tail)
    quantized = round_grid(source, step)
    reference = inverse(weight, source)
    return reference, subtract(inverse(weight, quantized), reference), flatten(source), subtract(
        flatten(quantized), flatten(source))


def direct_terms(kernel, tail, step):
    quantized = round_grid(tail, step)
    reference = im2col(tail, kernel)
    return reference, subtract(im2col(quantized, kernel), reference), flatten(tail), subtract(
        flatten(quantized), flatten(tail))


def energy_cut(row, split, mode):
    kernel = row["kernel"]
    step = row["step"]
    data = []
    if mode == "direct":
        operator = kernel
        compute = direct_terms
        cap = 64 * sum(value * value for value in flatten(kernel))
    else:
        assert mode == "spatial-f2"
        operator = two_axes(KERNEL_X2, kernel)
        compute = transformed_terms
        cap = sum((OUTPUT[y][i] * OUTPUT[x][j] * operator[i][j])**2
                  for x, y, i, j in product(range(2), range(2), range(4), range(4)))
    for patch in row["patches"]:
        front, back = halves(patch, split)
        full = im2col(patch, kernel)
        anchor = im2col(front, kernel)
        exact, error, source, residual = compute(operator, back, step)
        assert full == transformed(patch, kernel) and full == add(anchor, exact)
        data.append(dict(anchor=anchor, reference=full, tail=exact, errors=error, source=source, residual=residual))
    raw = {name: pair_energy(*(item[name] for item in data)) for name in ("anchor", "reference", "tail", "errors")}
    probe = {count: {name: pair_energy(*(item[name][:count] for item in data)) for name in raw} for count in (1, 2)}
    tail = scaled(pair_energy(*(item["source"] for item in data)), cap)
    errors = scaled(pair_energy(*(item["residual"] for item in data)), cap)
    assert loewner_upper(raw["tail"], tail) and loewner_upper(raw["errors"], errors)
    return dict(raw=raw, probes=probe, tail=tail, error=errors)


def study():
    captured, digest = parent(PARENT, "report.json.gz")
    records = []
    for (index, row), split in product(enumerate(captured["lowering"]["rows"]), (1, 2, 3)):
        alternatives = {}
        for mode in ("direct", "spatial-f2"):
            data = energy_cut(row, split, mode)
            options = floors(data)
            results = [dict(sector=sector, divisor=divisor,
                            methods=gate_table(options, data["error"], data["raw"]["errors"], divisor, sector))
                       for sector, divisor in product(((-1, 0), (0, 1), (-1, -1)), (2, 4, 8))]
            alternatives[mode] = dict(reference=data["raw"]["reference"], choices=results)
        assert alternatives["direct"]["reference"] == alternatives["spatial-f2"]["reference"]
        records.append(dict(row=index, spatial_rows_in_anchor=split, modes=alternatives))
    assert len(records) == 288
    return dict(source=digest, records=records)
