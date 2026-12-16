"""Use causal operand moments for a shared GEMM suffix at a ReLU contrast."""

import argparse
import gzip
import itertools
import json
from math import isqrt
from pathlib import Path

from learned_column_observer_inputs import PROTOCOL, captured


SIZES = (32, 16, 8)
K = 256
HEAD = 512
DIVISORS = (32, 64, 128, 256)
BITS = (8, 4)
METHODS = ("range", "centered", "shift_add")


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def expand(pair, radius):
    return pair[0] - radius, pair[1] + radius


def negate(pair):
    return -pair[1], -pair[0]


def maxabs(pair):
    return max(abs(pair[0]), abs(pair[1]))


def clip(value, width):
    return max(0, min(value, width))


def shifted_receiver(value, bias, shift):
    return clip(value + bias + max(shift, 0), abs(shift))


def upward(left, right, error, width):
    """Maximum positive clipped rise over a feasible intersection."""
    lo = max(left[0], right[0] - error[1])
    hi = min(left[1], right[1] - error[0])
    assert lo <= hi
    cap = min(width, right[1])
    return max(0, min(error[1], cap, hi + error[1], cap - lo))


def bound_receiver(left, right, error, width):
    return max(upward(left, right, error, width),
               upward(right, left, negate(error), width))


def round_div(value, scale):
    q, remainder = divmod(abs(value), scale)
    if 2 * remainder > scale or (2 * remainder == scale and q % 2):
        q += 1
    return q if value >= 0 else -q


def covering_quantize(values, bits):
    limit = (1 << (bits - 1)) - 1
    peak = max(map(abs, values))
    step = 1 << ((max(peak - 1, 0) // limit).bit_length())
    return [round_div(value, step) * step for value in values]


def rounding_shift(magnitude, exponent):
    assert magnitude == 0 or magnitude.bit_length() + exponent <= 127
    return max(0, magnitude.bit_length() - 24, -149 - exponent)


def fp32(value, exponent):
    step = 1 << rounding_shift(abs(value), exponent)
    return round_div(value, step) * step


def rounding_radius(magnitude, exponent):
    shift = rounding_shift(magnitude, exponent)
    return 0 if not shift else 1 << (shift - 1)


def groups(row, size):
    return [row[i:i + size] for i in range(0, len(row), size)]


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def profile(row):
    total = sum(row)
    return min(row), max(row), total, len(row) * dot(row, row) - total**2, len(row)


def moments(values):
    p = sum(x for x in values if x >= 0)
    n = -sum(x for x in values if x < 0)
    return p, n, len(values) * dot(values, values) - (p - n)**2


def shift_add_radius(a, b):
    if not a or not b:
        return 0
    exponent = (a.bit_length() - b.bit_length()) // 2
    values = []
    for k in range(exponent - 1, exponent + 2):
        if k >= 0:
            values.append(-(-(a + (b << (2 * k))) // (1 << (k + 1))))
        else:
            values.append(-(-((a << (-2 * k)) + b) // (1 << (1 - k))))
    return min(values)


def support(moment, attributes, method):
    p, n, source_spread = moment
    low, high, weight_sum, weight_spread, size = attributes
    a, b = p * low - n * high, p * high - n * low
    if method != "range":
        if method == "shift_add":
            radius = shift_add_radius(source_spread, weight_spread)
        else:
            product = source_spread * weight_spread
            root = isqrt(product)
            radius = root + (root * root < product)
        center = (p - n) * weight_sum
        a = max(a, (center - radius) // size)
        b = min(b, -((-center - radius) // size))
    return a, b


def suffix_enclosure(metrics, weights, method):
    bounds = [support(m, w, method) for m, w in zip(metrics, weights, strict=True)]
    half = len(bounds) // 2
    return (sum(x[0] for x in bounds), sum(x[1] for x in bounds)), (
        sum(x[0] for x in bounds[:half]), sum(x[1] for x in bounds[:half])
    )


def channel(prefix, shift, native_tail, trial_tail, operands, descriptors, exponent):
    wide_a, wide_b = native_tail
    wide = fp32(fp32(prefix + wide_a, exponent) + wide_b, exponent) - prefix
    trial = fp32(prefix + trial_tail, exponent) - prefix
    error_true = trial - wide
    wide_recv = shifted_receiver(wide, prefix, shift)
    trial_recv = shifted_receiver(trial, prefix, shift)
    true = abs(trial_recv - wide_recv)
    origin = prefix + max(shift, 0)
    width = abs(shift)
    results = {}
    reference_upper = {}
    for method in METHODS:
        land, half = suffix_enclosure(operands[0], descriptors, method)
        rland, _ = suffix_enclosure(operands[1], descriptors, method)
        eland, _ = suffix_enclosure(operands[2], descriptors, method)
        allowance = rounding_radius(maxabs(add((prefix, prefix), half)), exponent)
        allowance += rounding_radius(maxabs(add((prefix, prefix), land)) + allowance, exponent)
        trial_allowance = rounding_radius(maxabs(add((prefix, prefix), rland)), exponent)
        land = expand(land, allowance)
        rland = expand(rland, trial_allowance)
        eland = expand(eland, allowance + trial_allowance)
        assert land[0] <= wide <= land[1]
        assert rland[0] <= trial <= rland[1]
        assert eland[0] <= error_true <= eland[1]
        left = add(land, (origin, origin))
        right = add(rland, (origin, origin))
        joint = bound_receiver(left, right, eland, width)
        box = bound_receiver(left, add(left, eland), eland, width)
        # All policies share the lower peak inferred from the wide enclosure.
        anchor = clip(left[0], width)
        assert true <= joint <= box <= maxabs(eland)
        assert anchor <= wide_recv
        results[method] = (maxabs(eland), box, joint, anchor)
        reference_upper[method] = clip(left[1], width)
        assert wide_recv <= reference_upper[method]
    return dict(observed=[abs(error_true), true, wide_recv], bounds=results,
                reference_upper=reference_upper)


def replay_row(source, weights, offsets, descriptors, exponent):
    tail = source[HEAD:]
    native = [tuple(dot(w[start:start+128], source[start:start+128])
                    for start in range(HEAD, HEAD + K, 128)) for w in weights]
    head = []
    for weights_row, bias in zip(weights, offsets, strict=True):
        prefix = fp32(bias, exponent)
        for start in range(0, HEAD, 128):
            prefix = fp32(prefix + dot(source[start:start+128], weights_row[start:start+128]), exponent)
        head.append(prefix)
    output = {}
    for bits in BITS:
        approximated = covering_quantize(tail, bits)
        error = [q - x for x, q in zip(tail, approximated, strict=True)]
        realized = [dot(w[HEAD:], approximated) for w in weights]
        layouts = {}
        for size in SIZES:
            operands = [list(map(moments, groups(vector, size))) for vector in (tail, approximated, error)]
            stats = [channel(prefix, shift, ab, c, operands, fixed, exponent)
                     for prefix, shift, ab, c, fixed in zip(
                         head, offsets, native, realized, descriptors[size], strict=True)]
            layouts[size] = {method: [max(lane["bounds"][method][j] for lane in stats) for j in range(4)]
                             for method in METHODS}
        output[bits] = dict(true=[max(lane["observed"][j] for lane in stats) for j in range(3)],
                            layouts=layouts)
    return dict(prefix_peak=max(map(abs, head)), modes=output)


def controls():
    axis = range(-2, 3)
    intervals = [(a, b) for a, b in itertools.product(axis, repeat=2) if a <= b]
    checks = strict = 0
    for x, y, e in itertools.product(intervals, repeat=3):
        feasible = [(a, b) for a, b in itertools.product(
            range(x[0], x[1] + 1), range(y[0], y[1] + 1)) if e[0] <= b - a <= e[1]]
        if not feasible:
            continue
        for width, origin in itertools.product(range(4), axis):
            l, r = add(x, (origin, origin)), add(y, (origin, origin))
            exact = max(abs(clip(b + origin, width) - clip(a + origin, width)) for a, b in feasible)
            bound = bound_receiver(l, r, e, width)
            assert exact == bound
            strict += bound < bound_receiver(l, add(l, e), e, width)
            checks += 1
    assert strict > 0
    for bits in BITS:
        for peak in range(1, 257):
            q = covering_quantize([-peak, -1, 0, 1, peak], bits)
            assert q == [-v for v in reversed(q)]
    assert fp32(2**24 + 1, 0) == 2**24
    assert fp32(2**24 + 3, 0) == 2**24 + 4
    assert fp32(1, -150) == 0 and fp32(3, -150) == 4
    for a, b in itertools.product(range(1, 41), repeat=2):
        assert shift_add_radius(a, b)**2 >= a * b
    return dict(clip_checks=checks, strict_joint=strict, format_checks=515,
                shift_add_checks=1600)


def modeled_calendars():
    """Conditional independent input/observer service. All times are slots."""
    scenarios = []
    for size, n_vectors, raw, tap, throughput, test in itertools.product(
            SIZES, (2, 3), (0, 2, 4), (0, 1, 2), (1024, 4096, 16384), (0, 1)):
        count = K // size
        # One slot to finish source statistics after complete block arrival.
        # A term updates one group for one output/observed vector.
        terms = n_vectors * count * 128
        update = (terms + throughput - 1) // throughput
        observer = raw + 1 + update
        commit = max(raw, 4)
        gate = max(observer, 4 + tap, commit) + test
        wide_finish = commit + 2
        narrow_finish = gate + 1
        scenarios.append(dict(group=size, vectors=n_vectors, raw_ready=raw, tap=tap,
                              throughput=throughput, test=test, gate=gate, term_updates=terms,
                              wide=wide_finish, narrow=narrow_finish, admitted=narrow_finish <= wide_finish,
                              summary_bytes=3 * n_vectors * count * 4))
    return scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(PROTOCOL.read_bytes())
    weights, inputs, offsets, _, info = captured(spec)
    assert len(weights) == 128 and all(len(w) == HEAD + K for w in weights)
    exponent = info["common_exponent"]
    descriptors = {size: [list(map(profile, groups(w[HEAD:], size))) for w in weights]
                   for size in SIZES}
    verification = controls()
    records = [dict(row_id=row, **replay_row(values, weights, offsets, descriptors, exponent))
               for row, values in zip(info["selected"], inputs, strict=True)]
    report = dict(verification=verification, capture=info,
                  divisors=DIVISORS, groups=SIZES, records=records, calendars=modeled_calendars())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "records.json.gz").write_bytes(
        gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0)
    )
    print(verification, "captured rows", len(records), flush=True)


if __name__ == "__main__":
    main()
