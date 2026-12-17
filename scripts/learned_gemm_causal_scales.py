"""Readiness and accuracy of lane-aware integer scales on a learned GEMM."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from math import fsum, sqrt
from pathlib import Path

from conv_receiver_exponent_graph import minimal_fan_floor
from learned_column_observer_inputs import PROTOCOL, captured
from shared_shift_precision_gate import round_div


K = 256
BLOCKS = 3
LANES = 128
WORD = 16
BANKS = 8
MAX_SHIFT = 63
DOMAIN_MAX = 127 << MAX_SHIFT
WIDTHS = (22, 23, 24)
DIVISORS = (16, 32, 64)
MODES = ("block", "lane")
HINTS = ("none", "exponent", "exact")
FAN = tuple(range(BLOCKS))


def chunks(row, size):
    return [row[i:i + size] for i in range(0, len(row), size)]


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def header(peak):
    return (max(0, peak - 1) // 127).bit_length()


def encode(row, exponent):
    return [round_div(value, 1 << exponent) for value in row]


@dataclass(frozen=True)
class Kernel:
    codes: tuple
    shifts: tuple
    bounds: tuple
    matrix: list[list[int]]


def compile_kernel(matrix, mode):
    source = [chunks(row, K) for row in matrix]
    shifts = [[header(max(map(abs, part))) for part in row] for row in source]
    if mode == "block":
        maxima = list(map(max, zip(*shifts, strict=True)))
        shifts = [maxima] * len(source)
    codes = [[encode(part, shift) for part, shift in zip(row, exponents, strict=True)]
             for row, exponents in zip(source, shifts, strict=True)]
    assert all(abs(q) <= 127 for row in codes for block in row for q in block)
    reconstructed = [[v << exponent for block, exponent in zip(row, exponents, strict=True) for v in block]
                     for row, exponents in zip(codes, shifts, strict=True)]
    bounds = [[127 * sum(map(abs, block)) for block in row] for row in codes]
    return Kernel(tuple(codes), tuple(shifts), tuple(bounds), reconstructed)


def solve(lower, weight_shifts, weights_bound, bits, upper=MAX_SHIFT):
    """Least activation exponents with one shared physical floor per output lane."""
    capacity = (1 << (bits - 1)) - 1
    current = list(lower)
    if max(current) > upper:
        return None, 0
    rounds = 0
    while True:
        previous = current.copy()
        for shifts, bound in zip(weight_shifts, weights_bound, strict=True):
            physical = [a + w for a, w in zip(current, shifts, strict=True)]
            floor = minimal_fan_floor(physical, FAN, (bound,), capacity)
            if floor is None:
                return None, rounds
            current = [max(a, floor - w) for a, w in zip(current, shifts, strict=True)]
            if max(current) > upper:
                return None, rounds
        rounds += 1
        if current == previous:
            return tuple(current), rounds


def width_bound(exponents, kernel):
    maximum = 0
    for shifts, coefficients in zip(kernel.shifts, kernel.bounds, strict=True):
        physical = [a + w for a, w in zip(exponents, shifts, strict=True)]
        floor = min(physical)
        magnitude = sum(w << (e - floor) for w, e in zip(coefficients, physical, strict=True))
        maximum = max(maximum, magnitude)
    return maximum.bit_length() + 1


def exact_norm_accept(original, received, epsilon, divisor):
    """Compare normalized squared difference with 1/divisor² by a radical sign test."""
    a = epsilon + dot(original, original)
    b = epsilon + dot(received, received)
    d2 = divisor**2
    left = (2*d2 - 1)*a*b - d2*epsilon*(a + b)
    right = 2*d2*dot(original, received)
    if left < 0 and right < 0:
        return left**2 >= right**2 * a * b
    if left >= 0 and right >= 0:
        return left**2 <= right**2 * a * b
    return left < 0


def visible(original, received, epsilon):
    a, b = [sqrt(epsilon + dot(row, row)) for row in (original, received)]
    return float(sqrt(fsum((x / a - y / b)**2 for x, y in zip(original, received, strict=True))))


def output(kernel, activation, exponents, offset):
    groups = chunks(activation, K)
    q = [encode(row, shift) for row, shift in zip(groups, exponents, strict=True)]
    assert all(abs(v) <= 127 for block in q for v in block)
    result = []
    for codes, weights, bias in zip(kernel.codes, kernel.shifts, offset, strict=True):
        result.append(bias + sum(dot(a, w) << (e + s) for a, w, e, s in zip(q, codes, exponents, weights, strict=True)))
    return result


def bank_reads(shared):
    words = BLOCKS * K // WORD
    write_end = words // BANKS
    read_slots = [0] * BANKS
    releases, reads = [], []
    for i in range(words):
        bank = i % BANKS
        produced = i // BANKS + 1
        slot = max(produced, read_slots[bank], write_end if shared else 0)
        releases.append(produced)
        reads.append(slot + 1)
        read_slots[bank] = slot + 1
    return releases, reads


def hints(peaks, release, kind):
    if kind == "none":
        return [None] * len(peaks)
    rate = 8 if kind == "exponent" else 4
    hints = []
    for peak, produced in zip(peaks, release, strict=True):
        stamp = max(produced + 1, hints[-rate][0] + 1 if len(hints) >= rate else 0)
        exponent = peak.bit_length()
        lo, hi = ((1 << (exponent - 1), (1 << exponent) - 1)
                  if kind == "exponent" and peak else (peak, peak))
        hints.append((stamp, lo, min(DOMAIN_MAX, hi)))
    return hints


def bounds_at(stamp, peaks, read_ready, metadata, full_ready, headers):
    lows, highs = [], []
    words_per_block = K // WORD
    for j in range(BLOCKS):
        if full_ready[j] <= stamp:
            lo = hi = headers[j]
        else:
            edges = []
            for i in range(j * words_per_block, (j + 1) * words_per_block):
                if read_ready[i] + 1 <= stamp:
                    edges.append((peaks[i], peaks[i]))
                elif metadata[i] is not None and metadata[i][0] <= stamp:
                    edges.append(metadata[i][1:])
                else:
                    edges.append((0, DOMAIN_MAX))
            lo, hi = (header(max(v)) for v in zip(*edges, strict=True))
        lows.append(lo)
        highs.append(hi)
    return tuple(lows), tuple(highs)


def calendar(data, scales):
    events = defaultdict(int)
    converter = 0
    last = -1
    starts = []
    for ready, scale in zip(data, scales, strict=True):
        begin = max(ready, scale, converter)
        converter = begin + 1
        packed = begin + 2
        last = max(last + 1, packed)
        starts.append(last)
        events[ready] += 512
        events[packed] -= 256
        events[last] -= 256
    live = peak = 0
    for when in sorted(events):
        live += events[when]
        assert live >= 0
        peak = max(peak, live)
    assert live == 0
    return dict(first=starts[0], last=last, peak=peak)


def commit_times(peaks, solve_cached, full, shared, kind, service):
    ready = [max(part) for part in chunks(bank_reads(shared)[1], K // WORD)]
    release, reads = bank_reads(shared)
    cover = [r + 1 for r in ready]
    labels = tuple(header(max(p)) for p in chunks(peaks, K // WORD))
    metadata = hints(peaks, release, kind)
    agenda = sorted(set(cover + [h[0] for h in metadata if h is not None]))
    chosen = [None] * BLOCKS
    reserve = max(cover)
    free = scans = consumed = 0
    while consumed < len(agenda):
        stamp = max(free, agenda[consumed])
        if stamp >= reserve or stamp + service > reserve:
            break
        while consumed < len(agenda) and agenda[consumed] <= stamp:
            consumed += 1
        lo, hi = bounds_at(stamp, peaks, reads, metadata, cover, labels)
        assert all(a <= b <= c for a, b, c in zip(lo, labels, hi, strict=True))
        left, right = solve_cached(lo), solve_cached(hi)
        free = stamp + service
        scans += 1
        if right is None:
            continue
        assert left is not None and all(x <= y <= z for x, y, z in zip(left, full, right, strict=True))
        for j, (a, b) in enumerate(zip(left, right, strict=True)):
            if a == b and chosen[j] is None:
                chosen[j] = free
        if all(t is not None for t in chosen):
            break
    fallback = reserve + service
    times = [fallback if t is None else t for t in chosen]
    exact = calendar(ready, [fallback] * BLOCKS)
    causal = calendar(ready, times)
    assert causal["last"] <= exact["last"] and causal["first"] <= exact["first"]
    return dict(shared=shared, hint=kind, service=service, exact=exact, causal=causal, chosen=times,
                raw_ready=ready, scans=scans, before_peak=sum(t < r for t, r in zip(times, cover, strict=True)),
                metadata=0 if kind == "none" else len(peaks) * (1 if kind == "exponent" else 2))


def run(weights, rows, bias, epsilon):
    result = []
    for mode in MODES:
        kernel = compile_kernel(weights, mode)
        for width in WIDTHS:
            @lru_cache(maxsize=256)
            def choose(lower):
                return solve(lower, kernel.shifts, kernel.bounds, width)[0]

            for index, row in enumerate(rows):
                mags = tuple(max(map(abs, word)) for word in chunks(row, WORD))
                assert max(mags) <= DOMAIN_MAX
                minimum = tuple(header(max(p)) for p in chunks(mags, K // WORD))
                selected = choose(minimum)
                if selected is None:
                    result.append(dict(mode=mode, width=width, row=index, solution=None))
                    continue
                assert width_bound(selected, kernel) <= width
                reference = [dot(w, row) + b for w, b in zip(kernel.matrix, bias, strict=True)]
                learned = [dot(w, row) + b for w, b in zip(weights, bias, strict=True)]
                actual = output(kernel, row, selected, bias)
                records = [commit_times(mags, choose, selected, *case)
                           for case in product((False, True), HINTS, (0, 2))]
                result.append(dict(mode=mode, width=width, row=index, solution=selected, minimum=minimum,
                                   bound=width_bound(selected, kernel), visible=visible(reference, actual, epsilon),
                                   original=visible(learned, actual, epsilon),
                                   passes=[exact_norm_accept(reference, actual, epsilon, d) for d in DIVISORS],
                                   passes_original=[exact_norm_accept(learned, actual, epsilon, d) for d in DIVISORS],
                                   schedules=records))
    return result


def controls():
    tested = 0
    for lower in product(range(3), repeat=3):
        for weight_shifts, bounds in (
            (((0, 1, 0), (1, 0, 1)), ((1, 2, 1), (2, 1, 3))),
            (((0, 1, 2), (2, 0, 1)), ((2, 3, 1), (1, 1, 2))),
        ):
            for bits in (3, 4, 5):
                cap = (1 << (bits - 1)) - 1
                legal = []
                for levels in product(range(4), repeat=3):
                    if any(a < b for a, b in zip(levels, lower, strict=True)):
                        continue
                    for lane, weights in zip(weight_shifts, bounds, strict=True):
                        physical = [a + w for a, w in zip(levels, lane, strict=True)]
                        floor = min(physical)
                        if sum(w << (p - floor) for w, p in zip(weights, physical, strict=True)) > cap:
                            break
                    else:
                        legal.append(levels)
                expected = tuple(min(v[i] for v in legal) for i in FAN) if legal else None
                assert solve(lower, weight_shifts, bounds, bits, upper=3)[0] == expected
                tested += 1
    return tested


def summarize(results):
    summary = defaultdict(lambda: {"solved": 0, "missing": 0, "pass": [0] * len(DIVISORS),
                                   "original_pass": [0] * len(DIVISORS), "exact_headers": 0, "timing": {}})
    for row in results:
        item = summary[f'{row["mode"]}/{row["width"]}']
        if row["solution"] is None:
            item["missing"] += 1
            continue
        item["solved"] += 1
        item["exact_headers"] += sum(a == b for a, b in zip(row["solution"], row["minimum"], strict=True))
        for target, field in (("pass", "passes"), ("original_pass", "passes_original")):
            item[target] = [a + b for a, b in zip(item[target], row[field], strict=True)]
        for case in row["schedules"]:
            tag = f'{case["shared"]}/{case["hint"]}/{case["service"]}'
            stats = item["timing"].setdefault(tag, dict(mean_saved_numerator=0, earlier=0, before_peak=0, scans=0))
            change = case["exact"]["last"] - case["causal"]["last"]
            stats["mean_saved_numerator"] += change
            stats["earlier"] += change > 0
            stats["before_peak"] += case["before_peak"]
            stats["scans"] += case["scans"]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    specification = PROTOCOL.read_bytes()
    weights, rows, bias, epsilon, keys = captured(json.loads(specification))
    checks = controls()
    result = run(weights, rows, bias, epsilon)
    report = dict(sha=sha256(specification).hexdigest(), control_checks=checks, source=keys,
                  rows=result, summary=summarize(result))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "learned-gemm-causal-scales.json.gz").write_bytes(
        gzip.compress(json.dumps(report, separators=(",", ":")).encode(), mtime=0))
    print(checks, len(result), flush=True)


if __name__ == "__main__":
    main()
