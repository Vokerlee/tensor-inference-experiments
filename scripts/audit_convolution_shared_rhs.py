"""Check when one prepared RHS can absorb mixed activation packet scales."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from random import Random

from audit_convolution_packet_exactness import (
    DENSE, OUTPUTS, SITES, TWO_TAPS, add_projection, error_ledger, layout, linear, source_codes,
)
from bf16_common_lattice import grouped, minimum_header
from conv_budgeted_issues import LANES, PROTOCOL, weights
from conv_lattice_promotion import raw_integer, source_arrays


def exact_interval(values, limit):
    peak = common = 0
    for value in values:
        peak = max(peak, abs(value))
        common |= abs(value)
    if not common:
        return None
    trailing = (common & -common).bit_length() - 1
    return minimum_header(peak, 0, limit), trailing


def chunks(values, size):
    return tuple(values[i:i + size] for i in range(0, len(values), size))


def is_legal(interval, exponent):
    return interval is None or interval[0] <= exponent <= interval[1]


def row_exponent(row, shifts):
    intervals = [(bounds[0] - shift, bounds[1] - shift)
                 for bounds, shift in zip(row, shifts, strict=True) if bounds is not None]
    lower = max((lo for lo, _ in intervals), default=0)
    upper = min((hi for _, hi in intervals), default=0)
    return lower if lower <= upper else None


def common_template(rows, boxes):
    """Use group variables -RHS shift; eliminate the independent row headers."""
    groups = len(boxes)
    root = groups
    edges = {}
    for group, bounds in enumerate(boxes):
        if bounds is not None:
            low, high = bounds
            edges[root, group] = -low
            edges[group, root] = high

    for row in rows:
        active = [(group, bounds) for group, bounds in enumerate(row) if bounds is not None]
        for (i, (low, _)), (j, (_, high)) in product(active, repeat=2):
            bound = high - low
            if i == j and bound < 0:
                return None
            if i != j:
                edges[j, i] = min(edges.get((j, i), bound), bound)

    distances = [0] * (groups + 1)
    for _ in range(groups + 1):
        changed = False
        for (source, destination), weight in edges.items():
            candidate = distances[source] + weight
            if candidate < distances[destination]:
                distances[destination] = candidate
                changed = True
        if not changed:
            shifts = tuple(distances[root] - value for value in distances[:groups])
            assert all(is_legal(box, shift) for box, shift in zip(boxes, shifts, strict=True))
            assert all(row_exponent(row, shifts) is not None for row in rows)
            return shifts
    return None


def template_segments(rows, boxes):
    """Maximal feasible prefixes with individually infeasible rows skipped."""
    segments = []
    start = 0
    while start < len(rows):
        shifts = common_template(rows[start:start + 1], boxes)
        if shifts is None:
            start += 1
            continue
        end = start + 1
        while end < len(rows):
            extended = common_template(rows[start:end + 1], boxes)
            if extended is None:
                break
            shifts = extended
            end += 1
        segments.append((start, end, shifts))
        start = end
    return segments


def scaled_integer(value, exponent):
    if exponent >= 0:
        quotient, remainder = divmod(value, 1 << exponent)
        assert remainder == 0
        return quotient
    return value << -exponent


def rhs_groups(kernels, group_size):
    grouped_weights = tuple(chunks(kernel, group_size) for kernel in kernels)
    boxes = []
    skip = []
    for blocks in zip(*grouped_weights, strict=True):
        bounds = exact_interval((value for block in blocks for value in block), 127)
        boxes.append((0, 0) if bounds is None else (-bounds[1], -bounds[0]))
        skip.append(bounds is None)
    return grouped_weights, tuple(boxes), tuple(skip)


def verify_dot(original, grouped_weights, skip, row, shifts, limit):
    header = row_exponent(row, shifts)
    assert header is not None
    codes = tuple(tuple(0 if inactive else scaled_integer(value, header + shift) for value in block)
                  for inactive, block, shift in zip(skip, original, shifts, strict=True))
    assert all(abs(code) <= limit for block in codes for code in block)
    for weights_by_group in grouped_weights:
        integer = reference = 0
        for block, narrowed, stored, shift in zip(original, codes, weights_by_group, shifts, strict=True):
            updated = [scaled_integer(value, -shift) for value in stored]
            assert all(abs(code) <= 127 for code in updated)
            integer += sum(a * b for a, b in zip(narrowed, updated, strict=True))
            reference += sum(a * b for a, b in zip(block, stored, strict=True))
        assert scaled_integer(integer, -header) == reference
    return len(grouped_weights)


def evaluate_cohort(values, kernels, group_size, bits):
    # Remove the fixed common RHS factor used to compare spatial outputs.
    # Its exponent can live after the dot and consumes no per-group headroom.
    bounds = exact_interval((value for kernel in kernels for value in kernel), 127)
    common = bounds[1] if bounds is not None else 0
    primitive = tuple(tuple(scaled_integer(value, common) for value in kernel) for kernel in kernels)
    grouped_weights, shifts, skip = rhs_groups(primitive, group_size)
    limit = (1 << (bits - 1)) - 1
    blocks = [chunks(row, group_size) for row in values]
    intervals = [tuple(None if inactive else exact_interval(chunk, limit)
                       for inactive, chunk in zip(skip, row, strict=True)) for row in blocks]
    per_row = [common_template((row,), shifts) for row in intervals]
    free = (None,) * len(shifts)
    shared = common_template(intervals, shifts)
    best_no_limits = common_template(intervals, free)
    segments = template_segments(intervals, shifts)
    counts = Counter(rows=len(intervals), cohorts=1,
                     no_recode=sum(row_exponent(row, (0,) * len(shifts)) is not None for row in intervals),
                     per_row=sum(item is not None for item in per_row),
                     all_rows_individually=sum(item is not None for item in per_row) == len(intervals),
                     shared=int(shared is not None),
                     shared_free_rhs=int(best_no_limits is not None),
                     templates=len(segments),
                     distinct_templates=len({template for _, _, template in segments}),
                     subgroup_scaling_rows=sum(
                         all(bounds is None or bounds[0] <= bounds[1] for bounds in row)
                         for row in intervals))
    for start, end, template in segments:
        for row in range(start, end):
            counts["verified_output_dots"] += verify_dot(blocks[row], grouped_weights, skip, intervals[row], template, limit)
    assert sum(end - start for start, end, _ in segments) == counts["per_row"]
    return dict(counts)


def structure_controls():
    rng = Random(1977)
    count = 0
    boxes = ((-1, 2),) * 3
    allowed = tuple(product(range(-1, 3), repeat=len(boxes)))
    for _ in range(400):
        rows = [tuple(None if rng.randrange(5) == 0 else (rng.randrange(-2, 4), rng.randrange(-2, 4))
                      for _ in boxes) for _ in range(rng.randrange(1, 6))]
        valid = lambda candidate: any(all(row_exponent(row, selection) is not None for row in candidate)
                                      for selection in allowed)
        assert (common_template(rows, boxes) is not None) == valid(rows)
        best = [0]
        for end in range(1, len(rows) + 1):
            if not valid(rows[end - 1:end]):
                best.append(best[-1])
                continue
            best.append(min(best[start] + 1 for start in range(end) if valid(rows[start:end])))
        assert len(template_segments(rows, boxes)) == best[-1]
        count += 1

    rows = [tuple((1, 1) if group == i else (0, 0) if group == (i + 1) % 3 else None
                  for group in range(3)) for i in range(3)]
    cycle_box = ((0, 2),) * 3
    assert all(common_template([rows[i], rows[j]], cycle_box) is not None for i, j in ((0, 1), (0, 2), (1, 2)))
    assert common_template(rows, cycle_box) is None
    assert common_template(rows, (None,) * 3) is None
    return count + 1


def prepare_kernels(specs):
    kernels = weights(LANES, OUTPUTS, "signed")
    return {key: tuple(tuple(tuple(linear(kernel, packet.weight) for kernel in kernels[o * LANES:(o + 1) * LANES])
                             for o in range(OUTPUTS)) for packet in packets)
            for key, packets in specs.items()}


def project(values, packets, kernels):
    result = [0] * (OUTPUTS * len(SITES))
    for value, packet, group in zip(values, packets, kernels, strict=True):
        for panel, weight in enumerate(group):
            dot = sum(a * b for a, b in zip(value, weight, strict=True))
            add_projection(result, dot, packet.output, panel)
    return result


def evaluate(spec):
    sizes = (256, 128, 64, 32, 16)
    masks = {"dense": DENSE, "two_taps": TWO_TAPS}
    layouts = {(mask, route): layout(taps, route)
               for mask, taps in masks.items()
               for route in (("im2col", "winograd") if mask == "dense" else ("im2col", "winograd", "pair"))}
    kernels = prepare_kernels(layouts)
    right_operands = {((mask, route), packet.weight): prepared
                      for (mask, route), packets in layouts.items()
                      for packet, prepared in zip(packets, kernels[mask, route], strict=True)}
    cohorts = defaultdict(list)
    errors = defaultdict(Counter)
    tiles = 0
    for archive in spec["archives"]:
        for key, words in grouped(archive, spec):
            assert all(not word & 65535 for pair in words for word in pair)
            raw = [tuple(raw_integer(word) for word in tile)
                   for tile in source_arrays([(a >> 16, b >> 16) for a, b in words])]
            name, _, _, _, _, base, _ = key
            family = name.split("/", 1)[0].split("-", 1)[0]
            references = {mask: project([tuple(linear(channel, packet.source) for channel in raw)
                                         for packet in layouts[mask, "im2col"]],
                                        layouts[mask, "im2col"], kernels[mask, "im2col"]) for mask in masks}
            for size in sizes:
                encoded = []
                for block in chunks(raw, size):
                    codes, step = source_codes(block)
                    encoded.extend(tuple(value * step for value in channel) for channel in codes)
                direct = {}
                for (mask, route), packets in layouts.items():
                    prepared = [tuple(linear(channel, packet.source) for channel in encoded) for packet in packets]
                    outputs = project(prepared, packets, kernels[mask, route])
                    if route == "im2col":
                        direct[mask] = outputs
                        for receiver, (power, squared) in error_ledger(references[mask], outputs).items():
                            for label in ("all", family):
                                errors[f"{label}/{mask}/source{size}"][receiver + "/reference"] += power
                                errors[f"{label}/{mask}/source{size}"][receiver + "/squared"] += squared
                    assert outputs == direct[mask]
                    for packet, values in zip(packets, prepared, strict=True):
                        cohorts[name, base, size, mask, route, packet.weight].append(values)
            tiles += 1
    assert tiles == 32
    summary = defaultdict(Counter)
    records = []
    for (name, base, size, mask, route, weight_form), values in cohorts.items():
        family = name.split("/", 1)[0].split("-", 1)[0]
        for bits in (4, 8):
            counts = evaluate_cohort(values, right_operands[(mask, route), weight_form], size, bits)
            records.append(dict(name=name, base=base, size=size, mask=mask,
                                route=route, weight_form=weight_form, bits=bits, counts=counts))
            for label in ("all", family):
                summary[f"{label}/{mask}/{route}/source{size}/int{bits}"].update(counts)
    return dict(tiles=tiles, source_quality=errors, summary=summary, records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controls = structure_controls()
    result = evaluate(json.loads(PROTOCOL.read_bytes()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(controls=controls, **result)) + "\n")
    print(f"Verified {controls} control calendars, {result['tiles']} tiles and {len(result['records'])} cohort profiles.")


if __name__ == "__main__":
    main()
