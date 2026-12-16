"""Compare finite convolution paths under a common output-error and resource contract."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from banked_compact_observer import AXES, exact_format, while_live
from bf16_common_lattice import grouped
from compact_observer_feeder import peak
from conv_budgeted_issues import AT, BT, UNIT, blocks, round_group, weights
from conv_lattice_promotion import source_arrays, raw_integer
from conv_receiver_energy import dot


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-finite-format-20261216/protocol.json"
# Weight integers in blocks() have a common denominator of four.
PRODUCT_UNIT = UNIT - 2
MODES = {
    "im2col": (("bf16", "native", 16, 2), ("int8", "native", 8, 1), ("int4", "native", 4, 1)),
    "winograd": (("fused-bf16", "fused-bf16", 16, 2), ("axis-bf16", "axis-bf16", 16, 2),
                 ("fp32-three-limb", "axis-fp32", 48, 6),
                 ("int8-bf16", "fused-bf16", 8, 1), ("int4-bf16", "fused-bf16", 4, 1),
                 ("int8-fp32", "axis-fp32", 8, 1), ("int4-fp32", "axis-fp32", 4, 1)),
}


def rn(value, precision, smallest, unit):
    """Nearest even to a finite binary format, on an exact integer lattice."""
    magnitude = abs(value)
    drop = max(0, magnitude.bit_length() - precision, smallest - unit)
    step = 1 << drop
    high, low = divmod(magnitude, step)
    high += 2 * low > step or (2 * low == step and high % 2 == 1)
    result = high * step
    assert not result or result.bit_length() - 1 + unit <= 127
    return -result if value < 0 else result


def three_limbs(value):
    """Use at most three exact, disjoint BF16 significand slices."""
    remainder = abs(value)
    limbs = []
    for _ in range(3):
        drop = max(0, remainder.bit_length() - 8)
        high = (remainder >> drop) << drop
        if not exact_format(high, 8, -133):
            return None
        limbs.append(-high if value < 0 else high)
        remainder -= high
    return None if remainder else limbs


def transform(tile, basis, mid, out):
    rows = len(basis[0])
    grid = [tile[i:i + rows] for i in range(0, len(tile), rows)]
    cols = list(zip(*grid, strict=True))
    stage = [[mid(dot(row, col)) for col in cols] for row in basis]
    return [out(dot(row, col)) for row in stage for col in basis]


def exact_receive(path, terms):
    if path == "im2col":
        return [sum(terms[9 * i:9 * i + 9]) for i in range(4)]
    return transform(terms, AT, lambda x: x, lambda x: x)


def add(left, right):
    return [a + b for a, b in zip(left, right, strict=True)]


def difference(left, right):
    return [a - b for a, b in zip(left, right, strict=True)]


def signed_bounds(weights_row, delta):
    positive = sum(x for x in delta if x > 0)
    negative = sum(x for x in delta if x < 0)
    small, large = min(weights_row), max(weights_row)
    return small * positive + large * negative, large * positive + small * negative


def receive_boxes(path, bounds):
    if path == "im2col":
        return [(sum(a for a, _ in bounds[9 * i:9 * i + 9]),
                 sum(b for _, b in bounds[9 * i:9 * i + 9])) for i in range(4)]
    output = []
    for ay, ax in product(AT, repeat=2):
        terms = [(min(g * lo, g * hi), max(g * lo, g * hi))
                 for g, (lo, hi) in zip((a * b for a, b in product(ay, ax)), bounds, strict=True)]
        output.append((sum(x for x, _ in terms), sum(y for _, y in terms)))
    return output


def rounded_receive(path, terms):
    rounding = lambda x: rn(x, 24, -149, PRODUCT_UNIT)
    if path == "im2col":
        output = []
        for start in range(0, len(terms), 9):
            value = 0
            for term in terms[start:start + 9]:
                value = rounding(value + term)
            output.append(value)
        return output
    return transform(terms, AT, rounding, rounding)



def rounding_radius(magnitude):
    drop = max(0, magnitude.bit_length() - 24, -149 - PRODUCT_UNIT)
    return (1 << drop) // 2


def accumulation_bounds(terms):
    magnitude = radius = 0
    for term in terms:
        magnitude += term
        local = rounding_radius(magnitude + radius)
        radius += local
    return magnitude + radius, radius


def receiving_radii(path, bounds):
    """Propagate only arithmetic roundoff, independent of realized dot products."""
    if path == "im2col":
        return [accumulation_bounds(term for packet in bounds[i:i + 9] for term in packet)[1]
                for i in range(0, len(bounds), 9)]
    coefficient_bounds = [accumulation_bounds(terms) for terms in bounds]
    magnitude, local = zip(*coefficient_bounds, strict=True)
    absolute_at = tuple(tuple(abs(x) for x in row) for row in AT)
    columns = list(zip(*(magnitude[i:i + 4] for i in range(0, 16, 4)), strict=True))
    first = [[dot(row, column) for column in columns] for row in absolute_at]
    first_error = [[rounding_radius(value) for value in row] for row in first]
    first_magnitude = [add(row, error) for row, error in zip(first, first_error, strict=True)]
    second_error = [rounding_radius(dot(row, col)) for row in first_magnitude for col in absolute_at]
    transported = transform(local, absolute_at, lambda x: x, lambda x: x)
    first_transported = [dot(row, col) for row in first_error for col in absolute_at]
    return add(add(transported, first_transported), second_error)

def tile_numeric(words, filters, outputs, path):
    native = [(row, w) for row, w, _ in blocks(words, filters, outputs, path)]
    ideal_dots = [[dot(row, weight) for weight in w] for row, w in native]
    reference = [exact_receive(path, dots) for dots in zip(*ideal_dots, strict=True)]
    native_rows = [row for row, _ in native]
    vectors = {"native": native_rows}
    if path == "winograd":
        pixels = [[raw_integer(value) << 15 for value in channel] for channel in source_arrays(words)]
        bf16 = lambda x: rn(x, 8, -133, UNIT)
        fp32 = lambda x: rn(x, 24, -149, UNIT)
        vectors["fused-bf16"] = [[bf16(x) for x in row] for row in native_rows]
        for stage, rounding in (("axis-bf16", bf16), ("axis-fp32", fp32)):
            vectors[stage] = list(zip(*(transform(tile, BT, rounding, rounding) for tile in pixels), strict=True))
    result = {}
    for name, stage, storage_bits, issues in MODES[path]:
        bitwidth = storage_bits if storage_bits in (4, 8) else None
        values = vectors[stage]
        constituents = []
        for index, ((raw, kernel), front) in enumerate(zip(native, values, strict=True)):
            taken = add(front, round_group(front, bitwidth)[1]) if bitwidth else front
            if storage_bits == 48:
                entries = [three_limbs(x) for x in taken]
                if any(entry is None for entry in entries):
                    break
                assert all(sum(entry) == x for x, entry in zip(taken, entries, strict=True))
                slices = list(zip(*entries, strict=True))
                width = 128
            else:
                slices = [taken]
                width = 128 if storage_bits == 16 else 256
            subissues = [([dot(row[start:start + width], w[start:start + width]) for w in kernel])
                         for row in slices for start in range(0, len(row), width)]
            assert len(subissues) == issues
            input_l1 = [sum(map(abs, row[start:start + width]))
                        for row in slices for start in range(0, len(row), width)]
            weight_caps = [[max(map(abs, w[start:start + width])) for w in kernel]
                           for start in range(0, len(raw), width)]
            magnitude_bounds = [[scale * cap for cap in caps] for scale, caps in
                                zip(input_l1, weight_caps * len(slices), strict=True)]
            front_error = [dot(difference(front, raw), w) for w in kernel]
            packing_error = [dot(difference(taken, front), w) for w in kernel]
            boxes = [signed_bounds(w, difference(taken, raw)) for w in kernel]
            for i, subterms in enumerate(zip(*subissues, strict=True)):
                assert sum(subterms) == ideal_dots[index][i] + front_error[i] + packing_error[i]
            constituents.append((front_error, packing_error, boxes, subissues, magnitude_bounds))
        if len(constituents) != len(native):
            result[name] = None
            continue
        result[name] = assess(reference, ideal_dots, constituents, path)
    return reference, result


def assess(reference, ideal_dots, packets, path):
    front, packing, array, inverse, actual_flat, audited, relu_error, contrast_error = [], [], [], [], [], [], [], []
    pre_gemm = []
    magnitude = max(max(map(abs, row)) for row in reference)
    for lane, ref in enumerate(reference):
        f = exact_receive(path, [one[lane] for one, _, _, _, _ in packets])
        p = exact_receive(path, [two[lane] for _, two, _, _, _ in packets])
        boxes = receive_boxes(path, [box[lane] for _, _, box, _, _ in packets])
        exact_terms = [dot[lane] + one[lane] + two[lane]
                       for dot, (one, two, _, _, _) in zip(ideal_dots, packets, strict=True)]
        partials = [[issue[lane] for issue in block] for _, _, _, block, _ in packets]
        magnitude_bounds = [[issue[lane] for issue in block] for _, _, _, _, block in packets]
        roundoff_radii = receiving_radii(path, magnitude_bounds)
        rounding = lambda x: rn(x, 24, -149, PRODUCT_UNIT)
        if path == "winograd":
            rounded = [ordered_sum(block, rounding) for block in partials]
            a = exact_receive(path, difference(rounded, exact_terms))
            measured = rounded_receive(path, rounded)
            z = difference(measured, exact_receive(path, rounded))
        else:
            measured = [ordered_sum([term for block in partials[i:i + 9] for term in block], rounding)
                        for i in range(0, len(partials), 9)]
            a = difference(measured, exact_receive(path, exact_terms))
            z = [0] * len(a)
        actual = difference(measured, ref)
        relu_error.extend(max(0, y) - max(0, x) for x, y in zip(ref, measured, strict=True))
        contrast_error.extend(a - b for a, b in zip(actual[::2], actual[1::2], strict=True))
        assert actual == add(add(f, p), add(a, z))
        for idx, (lo, hi) in enumerate(boxes):
            assert lo <= f[idx] + p[idx] <= hi
            assert abs(a[idx] + z[idx]) <= roundoff_radii[idx]
            audited.append(max(abs(lo), abs(hi)) + abs(a[idx]) + abs(z[idx]))
            pre_gemm.append(max(abs(lo), abs(hi)) + roundoff_radii[idx])
        for target, row in ((front, f), (packing, p), (array, a), (inverse, z), (actual_flat, actual)):
            target.extend(row)
    parts = [front, packing, array, inverse]
    return dict(amplitude=magnitude, actual=max(map(abs, actual_flat)), signed_bounds_with_realized_rounding=max(audited),
                pre_gemm_bound=max(pre_gemm),
                relu_error=max(map(abs, relu_error)), contrast_error=max(map(abs, contrast_error)),
                stages=[max(map(abs, row)) for row in parts],
                coordinate_triangle=max(sum(map(abs, row)) for row in zip(*parts, strict=True)),
                signed_max_witness=max(zip(actual_flat, *parts, strict=True), key=lambda row: abs(row[0])))


def ordered_sum(terms, rounding):
    result = 0
    for term in terms:
        result = rounding(result + term)
    return result


def numeric(source):
    source.update(position_starts=[[0, 0], [0, 2]], patch_limit=1)
    for archive in source["archives"]:
        pairs = [[(a >> 16, b >> 16) for a, b in words]
                 for key, words in grouped(archive, source) if key[5] == 0]
        assert len(pairs) == 2
        left, right = map(source_arrays, pairs)
        assert all(a[4*y+2:4*y+4] == b[4*y:4*y+2]
                   for a, b in zip(left, right, strict=True) for y in range(4))
        for family in source["weight_families"]:
            outputs = source["active_outputs"]
            filters = weights(len(left), outputs, family)
            paths = {path: [tile_numeric(words, filters, outputs, path) for words in pairs] for path in MODES}
            assert [r for r, _ in paths["im2col"]] == [r for r, _ in paths["winograd"]]
            yield dict(label=[archive[0], family], modes={m: [r[m] for _, r in tiles]
                       for path, tiles in paths.items() for m, *_ in MODES[path]})


def calendar(profile, path, bits, issues, latency, rules):
    count = profile["per_tile"]
    transform_delay = 1 if path == "im2col" else latency
    scale_delay = int(bits in (4, 8))
    matrix = returns = result = 0
    epochs = [(tick + 1, profile["last"][word], rules["word_bytes"])
              for word, tick in profile["cache_reads"].items()]
    ready_times = []
    prepared_bytes = 32 * bits + (rules["word_bytes"] if scale_delay else 0)
    for i, ready in enumerate(profile["ready"]):
        ready += transform_delay + scale_delay - (1 if path == "im2col" else 4)
        start = max(matrix, ready)
        matrix = start + issues
        epochs.append((ready, matrix, prepared_bytes))
        for beat in range(issues):
            returns = max(returns, start + beat + 1) + 1
        if (i + 1) % count == 0:
            # Output epilogue for the four spatial sites; Winograd also uses inverse.
            result = max(result, returns) + (16 if path == "winograd" else 4)
            ready_times.append(result)
    assert 2 * (10240 if path == "winograd" else 2048) <= rules["result_budget"]
    return dict(finish=ready_times[-1], first=ready_times[0], peak=peak(epochs),
                issues=2 * count * issues, ingress_bytes=2 * count * prepared_bytes,
                return_bytes=2 * count * issues * 512)


def ok(tiles, denominator, field):
    return all(tile is not None and tile[field] * denominator <= max(tile["amplitude"], 1 << -PRODUCT_UNIT)
               for tile in tiles)


def comparison(spec, bank, cohorts):
    bank.update({key: spec[key] for key in AXES})
    settings, matches = [], []
    labels = {row[0]: path for path, modes in MODES.items() for row in modes}
    for setting in product(*(bank[key] for key in AXES[:-1])):
        profiles = {gap: {path: while_live(bank, (*setting, gap), path) for path in MODES}
                    for gap in spec["preparation_gaps"]}
        for latency in spec["winograd_preparation_latencies"]:
            views = {gap: {name: calendar(paths[path], path, bits, issues, latency, bank)
                           for path, modes in MODES.items() if paths[path] is not None
                           for name, _, bits, issues in modes} for gap, paths in profiles.items()}
            index = len(settings)
            settings.append(dict(setting=setting, latency=latency, by_gap=views))
            for case, denominator, cap in product(cohorts, spec["tolerance_denominators"], spec["cache_budgets"]):
                eligible = {}
                certified = {}
                for name, tiles in case["modes"].items():
                    exact_fit = ok(tiles, denominator, "actual")
                    proven_fit = ok(tiles, denominator, "pre_gemm_bound")
                    assert not proven_fit or exact_fit
                    if not exact_fit:
                        continue
                    candidates = [(modes[name]["finish"], gap) for gap, modes in views.items()
                                  if name in modes and modes[name]["peak"] <= cap]
                    if candidates:
                        eligible[name] = min(candidates)
                        if proven_fit:
                            certified[name] = eligible[name]
                fastest = {path: min((finish for mode, (finish, _) in eligible.items()
                                      if labels[mode] == path), default=None) for path in MODES}
                earliest = min((finish for finish, _ in eligible.values()), default=None)
                wins = [name for name, (finish, _) in eligible.items() if finish == earliest]
                matches.append(dict(profile=index, label=case["label"], cap=cap, denominator=denominator,
                                    fastest=fastest, modes=wins, eligible=eligible, certified=certified))
    return settings, matches


def controls():
    calls = 0
    # Enumerate a bounded format directly, independent of the bit-length rule.
    candidates = {0, *[sign * mantissa * (1 << shift)
                       for sign in (-1, 1) for mantissa in range(1, 8) for shift in range(8)]}
    for value in range(-255, 256):
        picked = rn(value, 3, 0, 0)
        distance = min(abs(value - candidate) for candidate in candidates)
        assert picked in candidates and abs(value - picked) == distance
        calls += 1
    assert [rn(v, 3, 0, 0) for v in (9, 11, -9, -11)] == [8, 12, -8, -12]
    assert [rn(v, 3, 2, 0) for v in (1, 2, 3, 6)] == [0, 0, 4, 8]
    for sample in ((1 << 23) + (1 << 10) + 1, (1 << 24) - 1, 0, -65539):
        x = sample << 25
        parts = three_limbs(x)
        assert sum(parts) == x and all(exact_format(t, 8, -133) for t in parts)
    assert three_limbs(1) is None
    # Every fine coordinate improves, but their downstream contrast worsens.
    source = [85, 83]
    coarse, fine = ([rn(x, precision, -6, -6) for x in source] for precision in (2, 4))
    coarse_error, fine_error = difference(coarse, source), difference(fine, source)
    assert all(abs(a) < abs(b) for a, b in zip(fine_error, coarse_error, strict=True))
    assert abs(fine_error[0] - fine_error[1]) > abs(coarse_error[0] - coarse_error[1])
    return calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    calls = controls()
    source, bank = (json.loads((ROOT / spec[key]).read_bytes()) for key in ("source_protocol", "bank_protocol"))
    cohorts = list(numeric(source))
    settings, matches = comparison(spec, bank, cohorts)
    summary = Counter()
    for m in matches:
        i, w = m["fastest"].values()
        outcome = ("neither" if i is None and w is None else "winograd_only" if i is None
                   else "im2col_only" if w is None else "tie" if i == w else "winograd" if w < i else "im2col")
        summary[f"{m['cap']}/{m['denominator']}/{outcome}"] += 1
    output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), controls=calls, cohorts=cohorts,
                  profiles=settings, matched=matches, summary=summary)
    (output / "cases.json.gz").write_bytes(gzip.compress(json.dumps(report, separators=(",", ":")).encode(), mtime=0))
    print(dict(controls=calls, cohorts=len(cohorts), profiles=len(settings), matches=len(matches), counts=summary))


if __name__ == "__main__":
    main()
