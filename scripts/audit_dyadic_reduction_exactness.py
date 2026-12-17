"""Verify order-independent exact reductions inside and across matrix issues."""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path
import struct

from audit_bucket_receiver import encoded_inputs
from audit_receiver_partitions import fixtures, positions
from contrast_operand_lowering import quantize, rnd_div
from dyadic_reduction_exactness import ExtremalSubsets, significand_width
from dyadic_signed_observer import prepare, square_norm
from packet_residual_envelope import partition


ROOT = Path(__file__).resolve().parents[1]
PRECISIONS = (8, 11, 16, 24)


def subset_totals(values):
    totals = [0]
    for value in values:
        totals += [total + value for total in totals]
    return totals


def required_width_slow(values):
    return max(map(significand_width, subset_totals(values)))


def fp32_exact(value, lattice):
    try:
        x = float(value) * 2.0**lattice
        received, = struct.unpack("<f", struct.pack("<f", x))
    except OverflowError:
        return False
    return received == x


def controls():
    checked = 0
    alphabet = (-23, -8, -5, -2, 0, 1, 4, 10, 32)
    for values in product(alphabet, repeat=4):
        whole = ExtremalSubsets.observe(values)
        width, witness = whole.required_precision()
        totals = subset_totals(values)
        assert width == max(map(significand_width, totals))
        assert witness in totals and significand_width(witness) == width
        for split in range(len(values) + 1):
            left = ExtremalSubsets.observe(values[:split])
            right = ExtremalSubsets.observe(values[split:])
            assert left.merge(right) == whole and right.merge(left) == whole
            checked += 2
        for lattice in (-151, -149, -148, -127, 0, 121, 123, 126):
            assert whole.fits(lattice, 24, -149, 127) == all(fp32_exact(total, lattice) for total in totals)
            checked += 1
    for p in PRECISIONS:
        extreme = 1 << (p + 1)
        example = (extreme, 1, -extreme)
        assert ordered_sum(example, p) == 0
        assert ordered_sum((extreme, -extreme, 1), p) == 1
        assert ExtremalSubsets.observe(example).required_precision()[0] == p + 2
        # The mixed valuation control needs only p bits, even though its
        # positive mass has p+1 bits on the finest lattice.
        assert ExtremalSubsets.observe((extreme >> 1, -3)).required_precision()[0] == p
        checked += 4
    return checked


def round_significand(value, precision):
    extra = abs(value).bit_length() - precision
    if extra <= 0:
        return value
    step = 1 << extra
    return rnd_div(value, step) * step


def ordered_sum(values, precision):
    total = 0
    for value in values:
        total = round_significand(total + value, precision)
    return total


def classify(terms, counts, boundary, summary=None):
    if summary is None:
        summary = ExtremalSubsets.observe(terms)
    width, witness = summary.required_precision()
    unit = min(summary.minima, default=0)
    gross = max(0, (summary.positive + summary.negative).bit_length() - unit)
    signed = max(0, max(summary.positive, summary.negative).bit_length() - unit)
    assert width <= signed <= gross
    counts[f"{boundary}:width:{width}"] += 1
    if terms is not None:
        counts[f"{boundary}:terms"] += len(terms)
    counts[f"{boundary}:precision checks"] += len(summary.minima)
    for p in PRECISIONS:
        counts[f"{boundary}:certified:{p}"] += width <= p
        counts[f"{boundary}:signed sufficient:{p}"] += signed <= p
        counts[f"{boundary}:gross sufficient:{p}"] += gross <= p
        if width <= p:
            assert significand_width(witness) <= p
    if boundary not in ("packet", "flat"):
        exact = sum(terms)
        for p in PRECISIONS:
            original = ordered_sum(terms, p)
            small = ordered_sum(sorted(terms, key=abs), p)
            largest = ordered_sum(sorted(terms, key=abs, reverse=True), p)
            counts[f"{boundary}:ordered disagreement:{p}"] += len({original, small, largest}) > 1
            counts[f"{boundary}:ordered inexact:{p}"] += original != exact
            if width <= p:
                assert original == small == largest == exact
            if p == 24:
                maximum_error = max(abs(value - exact) for value in (original, small, largest))
                for divisor in (16, 1024, 1 << 20):
                    counts[f"{boundary}:relative over:{divisor}"] += maximum_error * divisor > abs(exact)
                # Compare ordinary FP32 adds after each exact subtotal
                # has been rounded to the return format on its own.
                wire = [round_significand(term, 24) for term in terms]
                wire_order = (
                    ordered_sum(wire, 24),
                    ordered_sum(sorted(wire, key=abs), 24),
                    ordered_sum(sorted(wire, key=abs, reverse=True), 24),
                )
                counts[f"{boundary}:wire lost leaf"] += wire != terms
                counts[f"{boundary}:wire order disagrees"] += len(set(wire_order)) > 1
                counts[f"{boundary}:wire order inexact"] += wire_order[0] != exact
                if width <= 24:
                    assert wire == terms and wire_order == (exact, exact, exact)
                worst = max(abs(value - exact) for value in wire_order)
                for divisor in (16, 1024, 1 << 20):
                    counts[f"{boundary}:wire relative over:{divisor}"] += worst * divisor > abs(exact)
    return width


def profiles(rows, spans, encodings):
    result = {}
    for fmt, records in encodings.items():
        counts = Counter()
        for raw, values, _ in records:
            residual = tuple(value - code for value, code in zip(raw, values, strict=True))
            magnitudes = [square_norm(residual[start:stop]) for start, stop in spans]
            packet = max(range(len(spans)), key=magnitudes.__getitem__)
            start, stop = spans[packet]
            correction = quantize(residual[start:stop], 8)
            for row in rows:
                partial = []
                combined = ExtremalSubsets.observe(())
                inside_width = 0
                correction_dot = sum(w * v for w, v in zip(row[start:stop], correction, strict=True))
                for lo, hi in spans:
                    products = [int(w) * int(x) for w, x in zip(row[lo:hi], values[lo:hi], strict=True)]
                    if not any(products):
                        partial.append(0)
                        continue
                    state = ExtremalSubsets.observe(products)
                    combined = combined.merge(state)
                    inside_width = max(inside_width, classify(products, counts, "packet", state))
                    partial.append(sum(products))
                outer_width = classify(partial, counts, "returned")
                classify([*partial, correction_dot], counts, "corrected")
                merged = partial.copy()
                merged[packet] += correction_dot
                classify(merged, counts, "local correction")
                flat_width = classify(None, counts, "flat", combined)
                fixed_width = max(inside_width, outer_width)
                assert fixed_width <= flat_width
                for p in PRECISIONS:
                    counts[f"fixed tree boundary:certified:{p}"] += fixed_width <= p
        result[fmt] = counts
    return result


def assess(case):
    weights = case.exact_weights if case.exact_weights is not None else case.weights
    matrix, _, _ = prepare(weights, allow_wide=weights.shape[0] <= 4)
    spans = positions(partition(case.scale_groups, matrix.shape[1], 256))
    rows = matrix.tolist()
    encodings = encoded_inputs(case, spans)
    results = profiles(rows, spans, encodings)
    w8 = None
    if case.domain == "sana":
        rounded = [tuple(code for lo, hi in spans for code in quantize(row[lo:hi], 8)) for row in rows]
        w8 = profiles(rounded, spans, encodings)
    return dict(domain=case.domain, identity=case.identity, route=case.route, receiver=case.receiver,
                packet_count=len(spans), results=results, w8=w8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    tested = controls()
    cases = []
    for case in fixtures():
        cases.append(assess(case))
        if len(cases) % 25 == 0:
            print(f"{len(cases)} geometries checked", flush=True)
    assert len(cases) == 199
    report = dict(controls=tested, cases=cases)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(
        gzip.compress(json.dumps(report, allow_nan=False, sort_keys=True, separators=(",", ":")).encode(), mtime=0)
    )
    print(f"{tested} exact controls and {len(cases)} geometry fixtures", flush=True)


if __name__ == "__main__":
    main()
