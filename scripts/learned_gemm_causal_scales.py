"""Readiness and accuracy of lane-aware integer scales on a learned GEMM."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from math import fsum, isqrt, sqrt
from pathlib import Path

from conv_receiver_exponent_graph import minimal_fan_floor
from learned_column_observer_inputs import PROTOCOL, captured
from shared_shift_precision_gate import round_div
from whole_receiver_bounds import gram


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
PROBE_COUNTS = (8, 16)
PROBE_RATES = (128, 512, 2048)


def chunks(row, size):
    return [row[i:i + size] for i in range(0, len(row), size)]


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def header(peak, capacity=127):
    return (max(0, peak - 1) // capacity).bit_length()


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
    support = tuple(range(len(lower)))
    if max(current) > upper:
        return None, 0
    rounds = 0
    while True:
        previous = current.copy()
        for shifts, bound in zip(weight_shifts, weights_bound, strict=True):
            physical = [a + w for a, w in zip(current, shifts, strict=True)]
            floor = minimal_fan_floor(physical, support, (bound,), capacity)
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


def output(kernel, activation, exponents, offset, capacities=(127,) * BLOCKS):
    groups = chunks(activation, K)
    q = [encode(row, shift) for row, shift in zip(groups, exponents, strict=True)]
    assert all(abs(v) <= cap for block, cap in zip(q, capacities, strict=True) for v in block)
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


def calendar(data, scales, gate=0):
    events = defaultdict(int)
    converter = 0
    last = -1
    starts = []
    packed_ready = []
    for ready, scale in zip(data, scales, strict=True):
        begin = max(ready, scale, converter)
        converter = begin + 1
        packed = begin + 2
        packed_ready.append(packed)
        last = max(last + 1, packed, gate)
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
    return dict(first=starts[0], last=last, peak=peak, packed_ready=packed_ready)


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


def spectral_cap(matrix):
    actual = max(sum(map(abs, row)) for row in matrix)
    square = [[dot(row, other) for other in matrix[:i+1]] for i, row in enumerate(matrix)]
    rows = [row + [square[j][i] for j in range(i + 1, len(square))] for i, row in enumerate(square)]
    squared = max(sum(map(abs, row)) for row in rows)
    root = isqrt(squared)
    return min(actual, root + (root * root < squared))


def compile_probes(kernel):
    covariance = gram(list(zip(*kernel.matrix, strict=True)))
    compiled = {}
    for count in PROBE_COUNTS:
        group = LANES // count
        picked = [max(range(i, i + group), key=lambda lane: covariance[lane][lane])
                  for i in range(0, LANES, group)]
        remaining = [i for i in range(LANES) if i not in picked]
        compiled[count] = (picked, spectral_cap([[covariance[i][j] for j in remaining] for i in remaining]))
    return spectral_cap(covariance), compiled


def certified(upper, lower, divisor):
    square = divisor**2
    return 4 * square**2 * upper <= (4 * square - 1) * lower


def probe_service(releases, operations, rate, credits=0):
    """Use a product-rate server with fill across word boundaries."""
    for ready in releases:
        credits = max(credits, ready * rate) + operations
    return credits


def quality_gate(row, exponents, kernel, compiled, bias, epsilon, reference, actual, schedules):
    uniform, probes = compiled
    gaps = [((q << e) - v) for block, e in zip(chunks(row, K), exponents, strict=True)
            for v, q in zip(block, encode(block, e), strict=True)]
    residual2 = dot(gaps, gaps)
    wide2 = epsilon + dot(reference, reference)
    truth2 = sum((x - y)**2 for x, y in zip(reference, actual, strict=True))
    # A finite covering step bounds error by half its grid spacing. Zero
    # is also a legal code; a word maximum further caps the error.
    # Every error on the integer lattice has magnitude at most floor(s/2).
    half_step = sum(K * ((1 << e) // 2)**2 for e in exponents)
    word_step = sum(WORD * min((1 << max(map(abs, word)).bit_length()) - 1, (1 << e) // 2)**2
                    for block, e in zip(chunks(row, K), exponents, strict=True)
                    for word in chunks(block, WORD))
    assert residual2 <= word_step <= half_step
    truth = [exact_norm_accept(reference, actual, epsilon, k) for k in DIVISORS]
    results = []
    for count, (lanes, rest) in probes.items():
        ref_signals = [dot(kernel.matrix[i], row) + bias[i] for i in lanes]
        err_signals = [dot(kernel.matrix[i], gaps) for i in lanes]
        assert ref_signals == [reference[i] for i in lanes]
        assert err_signals == [actual[i] - reference[i] for i in lanes]
        lower = epsilon + dot(ref_signals, ref_signals)
        projected = dot(err_signals, err_signals)
        uppers = dict(half_step=uniform * half_step, word_step=uniform * word_step, sampled_energy=uniform * residual2,
                      projected=min(uniform * residual2, rest * residual2 + projected))
        assert all(truth2 <= bound for bound in uppers.values()) and lower <= wide2
        admitted = {method: [certified(bound, lower, k) for k in DIVISORS] for method, bound in uppers.items()}
        for decisions in admitted.values():
            assert all(not yes or passed for yes, passed in zip(decisions, truth, strict=True))
        # Distinguish reference information loss from error-envelope loss.
        ideal_anchor = [certified(uppers["projected"], wide2, k) for k in DIVISORS]
        ideal_error = [certified(truth2, lower, k) for k in DIVISORS]
        timings = {}
        resources = product((False, True), PROBE_RATES) if schedules else ()
        for shared, rate in resources:
            selected, = (c for c in schedules if (c["shared"], c["hint"], c["service"]) == (shared, "exponent", 2))
            _, reads = bank_reads(shared)
            ref_credits = probe_service(reads, count * WORD, rate)
            ref_time = -(-ref_credits // rate)
            packed = selected["causal"]["packed_ready"]
            encoded = max(packed)
            residual_credits = probe_service(packed, count * K, rate, ref_credits)
            ready = max(ref_time, encoded) + 1
            peak_only = max(ref_time, max(selected["chosen"])) + 1
            projected_time = max(encoded, -(-residual_credits // rate)) + 1
            # The separate wide fallback has two ordered K128 issues per
            # source block. Both follow the same captured BF16 arrivals.
            wide_last = -1
            for data in selected["raw_ready"]:
                wide_last = max(wide_last + 1, data) + 1
            times = dict(half_step=peak_only, word_step=peak_only, sampled_energy=ready,
                         projected=projected_time)
            final_issue = {method: calendar(selected["raw_ready"], selected["chosen"], gate=start)["last"]
                           for method, start in times.items()}
            timings[f"{shared}/{rate}"] = dict(quality_ready=times, qualified_last=final_issue,
                                               width_only_last=selected["causal"]["last"], wide_last=wide_last)
        results.append(dict(probes=count, admits=admitted, lower=lower, uppers=uppers,
                            ideal_anchor=ideal_anchor, ideal_error=ideal_error, timing=timings))
    return results


def capped_activation_study(weights, rows, bias, epsilon):
    """Change the code-bound contract at fixed signed width and 8-bit storage."""
    prototype = compile_kernel(weights, "lane")
    quality = compile_probes(prototype)
    lane_caps = [sum(row) for row in prototype.bounds]
    limit = (1 << 21) - 1
    programs = {}
    for caps in product((63, 127), repeat=BLOCKS):
        bounds = tuple(tuple((v // 127) * q for v, q in zip(row, caps, strict=True))
                       for row in prototype.bounds)
        if all(sum(terms) <= limit for terms in bounds):
            programs[caps] = bounds
    cases = []
    for index, row in enumerate(rows):
        peaks = [max(map(abs, part)) for part in chunks(row, K)]
        options = {}
        for caps, bounds in programs.items():
            lower = tuple(header(p, q) for p, q in zip(peaks, caps, strict=True))
            selected, _ = solve(lower, prototype.shifts, bounds, 22)
            if selected is not None:
                # Rank without measuring receiver residuals or evaluating
                # any candidate dense output.
                bound = sum(((1 << e) // 2)**2 for e in selected)
                options[caps] = bound, selected
        if not options:
            cases.append(dict(row=index, found=False))
            continue
        reference = [dot(w, row) + b for w, b in zip(prototype.matrix, bias, strict=True)]
        native = [dot(w, row) + b for w, b in zip(weights, bias, strict=True)]
        winner = min(options, key=lambda caps: (options[caps][0], -sum(caps), options[caps][1], caps))
        candidates = {}
        for policy, caps in (("uniform", (63,) * BLOCKS), ("mixed", winner)):
            _, exponents = options[caps]
            proxy = Kernel(prototype.codes, prototype.shifts, programs[caps], prototype.matrix)
            exact = output(proxy, row, exponents, bias, caps)
            w = width_bound(exponents, proxy)
            assert w <= 22
            candidates[policy] = dict(caps=caps, solution=exponents, width=w,
                                      visible=visible(reference, exact, epsilon), original=visible(native, exact, epsilon),
                                      passes=[exact_norm_accept(reference, exact, epsilon, d) for d in DIVISORS],
                                      passes_original=[exact_norm_accept(native, exact, epsilon, d) for d in DIVISORS],
                                      gates=quality_gate(row, exponents, proxy, quality, bias, epsilon,
                                                         reference, exact, ()))
        cases.append(dict(row=index, found=True, choices=candidates))
    return dict(width=22, full_code_blocked_lanes=sum(value > limit for value in lane_caps),
                max_full_code_bound=max(lane_caps), limit=limit, viable_cap_descriptors=list(programs), rows=cases)


def run(weights, rows, bias, epsilon):
    result = []
    for mode in MODES:
        kernel = compile_kernel(weights, mode)
        quality = compile_probes(kernel)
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
                gates = quality_gate(row, selected, kernel, quality, bias, epsilon, reference, actual, records)
                result.append(dict(mode=mode, width=width, row=index, solution=selected, minimum=minimum,
                                   bound=width_bound(selected, kernel), visible=visible(reference, actual, epsilon),
                                   original=visible(learned, actual, epsilon),
                                   passes=[exact_norm_accept(reference, actual, epsilon, d) for d in DIVISORS],
                                   passes_original=[exact_norm_accept(learned, actual, epsilon, d) for d in DIVISORS],
                                   schedules=records, gates=gates))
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


def summarize_quality(rows):
    result = {}
    for row in rows:
        if row["solution"] is None:
            continue
        for gate in row["gates"]:
            key = f'{row["mode"]}/{row["width"]}/{gate["probes"]}'
            counts = result.setdefault(key, dict(accepted={}, ideal_anchor=[0] * len(DIVISORS),
                                                 ideal_error=[0] * len(DIVISORS), timing={}))
            for field in ("ideal_anchor", "ideal_error"):
                counts[field] = [a + b for a, b in zip(counts[field], gate[field], strict=True)]
            for method, admissions in gate["admits"].items():
                tally = counts["accepted"].setdefault(method, [0] * len(DIVISORS))
                counts["accepted"][method] = [a + b for a, b in zip(tally, admissions, strict=True)]
                for resource, times in gate["timing"].items():
                    key2 = f"{method}/{resource}"
                    events = counts["timing"].setdefault(key2, dict(before_wide=[0] * len(DIVISORS),
                                                                    count=0, delay=0, delay_max=0))
                    last = times["qualified_last"][method]
                    delay = last - times["width_only_last"]
                    assert delay >= 0
                    events["delay"] += delay
                    events["delay_max"] = max(events["delay_max"], delay)
                    events["count"] += 1
                    for index, admission in enumerate(admissions):
                        events["before_wide"][index] += admission and last < times["wide_last"]
    return result


def tail_kernel(kernel, prefix):
    return Kernel(tuple(row[prefix:] for row in kernel.codes), tuple(row[prefix:] for row in kernel.shifts),
                  tuple(row[prefix:] for row in kernel.bounds), [row[prefix*K:] for row in kernel.matrix])


def prefix_reference_floor(anchor, suffix, weights, epsilon, width):
    sums = [(sum(max(0, v) for v in group), sum(max(0, -v) for v in group)) for group in chunks(suffix, width)]
    result = epsilon
    for bias, ranges in zip(anchor, weights, strict=True):
        lo = hi = bias
        for (minimum, maximum), (pos, neg) in zip(ranges, sums, strict=True):
            lo += minimum * pos - maximum * neg
            hi += maximum * pos - minimum * neg
        result += max(lo, -hi, 0)**2
    return result


def prefix_timing(ready, prefix, check):
    prior = -1
    all_wide = []
    for word in ready:
        prior = max(prior + 1, word) + 1
        all_wide.append(prior)
    packed = calendar(ready[prefix:], [max(ready) + 3] * (BLOCKS - prefix))["packed_ready"]
    gate = max(max(packed), all_wide[prefix - 1] + 1) + check
    finish = max(gate, max(packed)) + len(packed) - 1
    return finish, all_wide[-1]


def pair_delta_domain(kernel, width):
    """Integer intervals for e[1]-e[0] before applying any exponent ceiling."""
    limit = (1 << (width - 1)) - 1
    overloaded, lowers, uppers = [], [], []
    for lane, ((first, second), (wa, wb)) in enumerate(zip(kernel.bounds, kernel.shifts, strict=True)):
        if first + second > limit:
            overloaded.append(lane)
            continue
        assert first > 0 and second > 0
        lowers.append((1 - ((limit - second) // first).bit_length() - (wb - wa), lane))
        uppers.append((((limit - first) // second).bit_length() - 1 - (wb - wa), lane))
    return dict(overloaded=overloaded, least_difference=max(lowers), greatest_difference=min(uppers))


def prefix_record(ordinal, prefix, suffix, anchor, reference, kernel, exponents, caps,
                  spectral_bound, ranges, epsilon, ready):
    actual = output(kernel, suffix, exponents, anchor, caps)
    residual = [(q << e) - x for block, e in zip(chunks(suffix, K), exponents, strict=True)
                for x, q in zip(block, encode(block, e), strict=True)]
    energy_bound = spectral_bound * dot(residual, residual)
    actual_error = sum((x - y)**2 for x, y in zip(actual, reference, strict=True))
    remainder = spectral_bound * dot(suffix, suffix)
    root = isqrt(remainder)
    triangle = max(0, isqrt(dot(anchor, anchor)) - root - (root * root < remainder))**2 + epsilon
    anchors = {"triangle": triangle, **{
        f"box_{size}": prefix_reference_floor(anchor, suffix, terms, epsilon, size)
        for size, terms in ranges.items()
    }}
    assert actual_error <= energy_bound and all(a <= dot(reference, reference) + epsilon for a in anchors.values())
    verdict = {name: [certified(energy_bound, a, d) for d in DIVISORS] for name, a in anchors.items()}
    truth = [exact_norm_accept(reference, actual, epsilon, d) for d in DIVISORS]
    assert all(not yes or passed for decisions in verdict.values() for yes, passed in zip(decisions, truth, strict=True))
    return dict(row=ordinal, solved=True, passes=truth, certified=verdict,
                anchors=anchors, bounds=energy_bound,
                ideal=[certified(energy_bound, dot(reference, reference) + epsilon, d) for d in DIVISORS],
                timing={str(t): prefix_timing(ready, prefix, t) for t in (0, 1, 3)})


def prefix_reuse_study(weights, rows, bias, epsilon):
    """Use useful wide-block dots as a lower anchor, without duplicate probes."""
    full = compile_kernel(weights, "lane")
    width = 22
    _, reads = bank_reads(True)
    data_ready = [max(p) for p in chunks(reads, K // WORD)]
    cases = {}
    capped = []
    domain = pair_delta_domain(tail_kernel(full, 1), width)
    for prefix in (1, 2):
        tail_kernel_ = tail_kernel(full, prefix)
        gramian = gram(list(zip(*tail_kernel_.matrix, strict=True)))
        bound = spectral_cap(gramian)
        ranges = {size: [[(min(group), max(group)) for group in chunks(row, size)] for row in tail_kernel_.matrix]
                  for size in (32, K)}
        records = []
        for ordinal, source in enumerate(rows):
            prefix_raw, suffix = source[:prefix*K], source[prefix*K:]
            anchor = [dot(row[:prefix*K], prefix_raw) + b for row, b in zip(full.matrix, bias, strict=True)]
            reference = [p + dot(x, suffix) for p, x in zip(anchor, tail_kernel_.matrix, strict=True)]
            lower = tuple(header(max(map(abs, block))) for block in chunks(suffix, K))
            exponents, _ = solve(lower, tail_kernel_.shifts, tail_kernel_.bounds, width)
            if exponents is None:
                records.append(dict(row=ordinal, solved=False))
            else:
                records.append(prefix_record(ordinal, prefix, suffix, anchor, reference, tail_kernel_,
                                             exponents, (127,) * len(exponents), bound, ranges, epsilon, data_ready))
            if prefix == 1:
                options = []
                for caps in product((63, 127), repeat=2):
                    lower = tuple(header(max(map(abs, block)), q) for block, q in zip(chunks(suffix, K), caps, strict=True))
                    capped_bounds = tuple(tuple((v // 127) * q for v, q in zip(lane, caps, strict=True))
                                          for lane in tail_kernel_.bounds)
                    chosen, _ = solve(lower, tail_kernel_.shifts, capped_bounds, width)
                    if chosen is not None:
                        options.append((sum(((1 << e) // 2)**2 for e in chosen), -sum(caps),
                                        caps, chosen, capped_bounds))
                if options:
                    _, _, caps, chosen, capped_bounds = min(options)
                    candidate = Kernel(tail_kernel_.codes, tail_kernel_.shifts, capped_bounds, tail_kernel_.matrix)
                    certified_row = prefix_record(ordinal, prefix, suffix, anchor, reference, candidate,
                                                  chosen, caps, bound, ranges, epsilon, data_ready)
                    capped.append(dict(**certified_row, caps=caps))
                else:
                    capped.append(dict(row=ordinal, solved=False))
        cases[str(prefix)] = records
    return cases, capped, domain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    specification = PROTOCOL.read_bytes()
    weights, rows, bias, epsilon, keys = captured(json.loads(specification))
    checks = controls()
    result = run(weights, rows, bias, epsilon)
    prefix_reuse, prefix_caps, pair_domain = prefix_reuse_study(weights, rows, bias, epsilon)
    report = dict(sha=sha256(specification).hexdigest(), control_checks=checks, source=keys,
                  rows=result, summary=summarize(result), quality=summarize_quality(result),
                  capped=capped_activation_study(weights, rows, bias, epsilon),
                  prefix_reuse=prefix_reuse, prefix_caps=prefix_caps, pair_domain=pair_domain)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "learned-gemm-causal-scales.json.gz").write_bytes(
        gzip.compress(json.dumps(report, separators=(",", ":")).encode(), mtime=0))
    print(checks, len(result), flush=True)


if __name__ == "__main__":
    main()
