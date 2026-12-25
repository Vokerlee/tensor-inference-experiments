"""Certify a one-visit storage obstruction for a pinned W8A4 convolution.

No inference run. Only two trained parameter arrays and an existing graph
trace enter this check. Scalar probes are constructed at the SiLU interface.
"""

import argparse
import gzip
import json
import math
import struct
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path

from check_trained_rgb import PIN, TRACE, read_range, rounded


KEY = "decoder.up_blocks.3.resnets.2.conv2"
SIDE = 1024
CHANNELS = 128
TAPS = 9
PRIME = 65537
STEPS = tuple(Q(1, 32 >> t) for t in range(4))


def require(ok, *data):
    if not ok:
        raise ValueError(data)


def inputs(local):
    """Reuse the pinned, length-checked range reader. Never load a model."""
    raw = TRACE.read_bytes()
    trace = json.loads(gzip.decompress(raw))
    require(trace["checkpoint"]["revision"] == PIN, "revision")
    nodes = trace["events"]
    activation, conv = nodes[156], nodes[158]
    require("silu" in activation["operation"], activation["operation"])
    require("conv2d" in conv["operation"], conv["operation"])
    require(activation["outputs"][0]["storage"] == conv["inputs"][0]["storage"], "edge")
    image = [1, CHANNELS, SIDE, SIDE]
    kernel = [CHANNELS, CHANNELS, 3, 3]
    for tensor in (activation["inputs"][0], conv["inputs"][0], conv["outputs"][0]):
        require(tensor["shape"] == image and tensor["dtype"] == "torch.bfloat16", tensor)
    require(conv["inputs"][1]["shape"] == kernel, "filter")
    opts = conv["operator_options"]
    for field in ("stride", "padding"):
        require(opts[field] in (1, [1, 1]), field, opts)
    # The trace records only explicitly supplied ATen arguments.
    require(opts.get("dilation", 1) in (1, [1, 1]), "dilation", opts)
    require(opts.get("groups", 1) == 1, "groups", opts)
    require(conv["convolution_call"] == 34, "convolution identity")
    size, = struct.unpack("<Q", read_range(0, 8, local))
    header = read_range(8, size, local)
    entries = json.loads(header)
    digests = dict(trace=sha256(raw).hexdigest(), header=sha256(header).hexdigest())
    arrays = []
    for name, shape in (("weight", kernel), ("bias", [CHANNELS])):
        spec = entries[f"{KEY}.{name}"]
        start, stop = spec["data_offsets"]
        require(spec["dtype"] == "F32" and spec["shape"] == shape, spec)
        require(stop - start == 4 * math.prod(shape), spec)
        pieces = []
        for pos in range(start, stop, 1 << 19):
            pieces.append(read_range(8 + size + pos, min(1 << 19, stop - pos), local))
        buf = b"".join(pieces)
        digests[name] = sha256(buf).hexdigest()
        arrays.append([v for v, in struct.iter_unpack("<f", buf)])
    return arrays, dict(revision=PIN, key=KEY, sha256=digests, options=opts, events=[156, 158])


def binary32(value):
    """Nearest even for the normal positive weight scales in this test."""
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    exponent -= value < Q(2) ** exponent
    require(-126 <= exponent < 127, value)
    unit = Q(2) ** (exponent - 23)
    return unit * round(value / unit)


def quantize(weights):
    scales, rows = [], []
    width = CHANNELS * TAPS
    for start in range(0, len(weights), width):
        row = weights[start:start + width]
        peak = max(map(abs, row))
        require(peak > 0 and math.isfinite(peak), "invalid filter magnitude", start)
        scale = binary32(Q(peak) / 127)
        scales.append(scale)
        rows.append([max(-127, min(127, round(Q(w) / scale))) for w in row])
    return rows, scales


def rank(rows, tap):
    """Rank over the prime field supplies a lower bound over the integers."""
    mat = [row[tap::TAPS] for row in rows]
    r = 0
    for j in range(CHANNELS):
        pivot = next((i for i in range(r, CHANNELS) if mat[i][j] % PRIME), None)
        if pivot is None:
            continue
        mat[pivot], mat[r] = mat[r], mat[pivot]
        inverse = pow(mat[r][j], -1, PRIME)
        for i in range(r + 1, CHANNELS):
            factor = mat[i][j] * inverse % PRIME
            for k in range(j, CHANNELS):
                mat[i][k] = (mat[i][k] - factor * mat[r][k]) % PRIME
        r += 1
    return r


def interval(weights):
    """Channel zero fixes the scale. Other codes range from zero to seven."""
    first = 7 * (weights[0] + sum(min(w, 0) for w in weights[1:]))
    reachable = 1
    for w in weights[1:]:
        for bit in (1, 2, 4):
            reachable |= reachable << (bit * abs(w))
    # A shift by b' certifies two adjacent runs of length b'.
    length = 1
    while reachable & (reachable >> length):
        reachable &= reachable >> length
        length *= 2
    # Return a certified interval, not necessarily the longest one.
    low = first + (reachable & -reachable).bit_length() - 1
    return low, low + length - 1


def output_test(rows, scales, biases):
    """Certify that no legal background shift hides every output change."""
    failures = []
    tested = 0
    worst = None
    least_span = None
    for o, (row, scale, bias) in enumerate(zip(rows, scales, biases, strict=True)):
        bound = 7 * sum(map(abs, row))
        require(bound < 2**24, "integer dot", o)
        for tap in range(TAPS):
            left, right = interval(row[tap::TAPS])
            span = right - left
            least_span = span if least_span is None else min(least_span, span)
            for level, step in enumerate(STEPS):
                unit = scale * step
                peak = unit * bound + abs(Q(bias))
                require(peak < 2**126, "possible overflow", o)
                # Outward error envelope for RN32 followed by RNE BF16.
                # A constant interval cannot span more than twice that error.
                flat_span = int(2 * (peak / 250 + Q(1, 2**132)) / unit)
                item = (span - flat_span, o, tap, level, left, right, flat_span)
                worst = item if worst is None else min(worst, item)
                if span <= flat_span:
                    failures.append(item)
                tested += 1
    fields = ("margin", "output", "tap", "level", "left", "right", "flat_span")
    return dict(cases=tested, failed=len(failures), examples=failures[:8],
                shortest_certified_span=least_span, tightest=dict(zip(fields, worst)))


def silu_bounds(x):
    """Exact enclosure of x/(1+exp(-x)) on our small BF16 probe inputs."""
    term = total = Q(1)
    for i in range(1, 41):
        term *= -x / i
        total += term
    ratio = abs(x) / 41
    require(ratio < 1, x)
    tail = abs(term) * ratio / (1 - ratio)
    require(total - tail > 0, x)
    return sorted((x / (1 + total - tail), x / (1 + total + tail)))


def preimage(target):
    """Select a BF16 source by bisection. Certify the result separately."""
    lo, hi = -1.0, 4.0
    for _ in range(48):
        m = (lo + hi) / 2
        if m / (1 + math.exp(-m)) < float(target):
            lo = m
        else:
            hi = m
    x = rounded(Q(hi)) if target else Q(0)
    a, b = map(rounded, silu_bounds(x))
    require(a == b, "ambiguous activation", x)
    return x, a


def activation_test():
    words = []
    for i in range(-6, 7):
        for d in ((-1, 1) if i else (0,)):
            x, value = preimage((i + Q(d, 4)) * STEPS[0])
            require(abs(value) <= 7 * STEPS[0], x, value)
            words.append([str(x), str(value), [round(value / s) for s in STEPS]])
    profiles = {tuple(p) for _, _, p in words}
    require(len(profiles) == 25, profiles)
    future = []
    for step in STEPS:
        witnesses = []
        for digit in range(8):
            x, value = preimage(step * (Q(27, 4) if digit == 7 else digit))
            require(0 <= value <= 7 * step and round(value / step) == digit, x, value)
            if digit == 7:
                require(value > 7 * step / 2, "scale not forced")
            witnesses.append(str(x))
        future.append(witnesses)
    return dict(early=words, later=future, profiles=len(profiles))


def check(local):
    (weights, bias), source = inputs(local)
    rows, scales = quantize(weights)
    ranks = {str(tap): rank(rows, tap) for tap in (0, 2, 6, 8)}
    output = output_test(rows, scales, bias)
    activation = activation_test()
    sites = 2 * SIDE - 13
    # ceil(log2) via exact integer arithmetic, even at byte boundaries.
    bits = (pow(activation["profiles"], sites * CHANNELS) - 1).bit_length()
    passed = min(ranks.values()) == CHANNELS and output["failed"] == 0
    digest = sha256(bytes(w & 255 for row in rows for w in row)).hexdigest()
    return dict(source=source, w8_sha256=digest, modulus=PRIME, corner_ranks=ranks,
                rounding=output, activation=activation, conditions_met=passed,
                conditional_bits=bits, sites=sites, reference_bits=128 * 1024 * 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Local copy of the exact pinned file")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.weights)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result["corner_ranks"], result["rounding"]["tightest"], result["conditions_met"])


if __name__ == "__main__":
    main()
