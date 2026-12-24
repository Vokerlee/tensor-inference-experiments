"""Verify a sequential four-bit envelope with delayed, causal scale prediction."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from check_e2m1_record import PARENT, blocks, layouts
from e2m1_record import RANGES, decode, encode, rank, unrank


ROOT = RANGES[-1]
BODY = 3 * 480 + 61
BUDGET = 1536 - BODY
assert ROOT**3 <= 1 << 61 and BUDGET == 35


def anchor(scales):
    endpoints = sorted(t for e in scales for t in (e - 1, e))
    return max(0, min(253, endpoints[len(scales) - 1]))


def price(value, center):
    distance = max(0, center - value, value - center - 1)
    return 2 + distance if distance < 6 else 14


def code(value, center):
    right = value > center
    distance = value - center - 1 if right else center - value
    if distance >= 6:
        return "111111" + format(value, "08b")
    return "1" * distance + "0" + str(int(right))


def parse(stream, center):
    for distance in range(6):
        if next(stream) == "0":
            return center - distance if next(stream) == "0" else center + 1 + distance
    return int("".join(next(stream) for _ in range(8)), 2)


def transfer(body, center):
    """Physically serialize the low fields and the merged roots in bit order."""
    bits = []
    scales = [b[0] + 127 for b in body]
    roots = []
    originals = []
    for offset in (0, 4, 8):
        digits = tuple(d for b in body[offset:offset + 4] for d in b[1])
        originals.append(digits)
        # Dummy equal scales produce the bare tree root, identifier zero.
        fields = encode((0,) * 4, digits)
        for value, width in fields[:30]:
            bits.append(format(value, f"0{width}b"))
        roots.append(fields[30][0])
    payload = "".join(bits) + format(rank(roots, ROOT), "061b")
    assert len(payload) == BODY
    prefix = ""
    if center is None:
        center = anchor(scales)
        prefix = format(center, "08b")
    packet = prefix + "".join(code(e, center) for e in scales)
    assert len(packet) == len(prefix) + sum(price(e, center) for e in scales)

    stream = iter(packet)
    if prefix:
        center = int("".join(next(stream) for _ in range(8)), 2)
    decoded = [parse(stream, center) for _ in range(12)]
    assert next(stream, None) is None and decoded == scales
    recovered = unrank(int(payload[1440:], 2), ROOT, 3)
    offset = 0
    for original, root in zip(originals, recovered):
        fields = []
        for width, count in ((18, 16), (14, 8), (15, 4), (10, 2)):
            for _ in range(count):
                fields.append((int(payload[offset:offset + width], 2), width))
                offset += width
        assert decode(fields + [(root, 32)])[1] == original
    assert offset == 1440
    return anchor(decoded), len(packet)


def certificate(frames):
    """Extrema on the Cartesian superset. Track cost and queue independently."""
    # state -> (minimum total, maximum total, greatest post-service backlog)
    states = {None: (0, 0, 0)}
    peak = 0
    for frame in frames:
        later = {}
        intervals = [range(lo + 127, hi + 128) for _, _, lo, hi in frame]
        assert all(1 <= len(options) <= 2 for options in intervals)
        for vector in product(*intervals):
            new = anchor(vector)
            for previous, (lo, hi, backlog) in states.items():
                center = new if previous is None else previous
                length = sum(price(v, center) for v in vector)
                if previous is None:
                    length += 8
                a, b, q = later.get(new, (10**12, -1, 0))
                updated = max(0, backlog + length - BUDGET)
                later[new] = (min(a, lo + length), max(b, hi + length), max(q, updated))
                peak = max(peak, updated)
        states = later
    return min(t[0] for t in states.values()), max(t[1] for t in states.values()), peak


def clairvoyant(stream):
    """One best paid center per package. Also grant an arbitrary seven-scale set."""
    frequencies = Counter(block[0] + 127 for block in stream)
    costs = [sum(count * price(e, center) for e, count in frequencies.items())
             for center in range(254)]
    static = min(costs) + 8
    outside = len(stream) - sum(count for _, count in frequencies.most_common(7))
    return static, outside


def evaluate(stream):
    frames = [stream[i:i + 12] for i in range(0, len(stream), 12)]
    assert len(frames) == 120
    prediction = None
    observed = 0
    backlog = 0
    peak = 0
    for frame in frames:
        prediction, length = transfer(frame, prediction)
        observed += length
        backlog = max(0, backlog + length - BUDGET)
        peak = max(peak, backlog)
    lo, hi, worst_peak = certificate(frames)
    assert lo <= observed <= hi and peak <= worst_peak
    static, outside = clairvoyant(stream)
    allowed = BUDGET * len(frames)
    return {
        "scale_capacity_bits": allowed,
        "reconstructed_scale_bits": observed,
        "envelope_min_bits": lo,
        "envelope_max_bits": hi,
        "reconstructed_peak": peak,
        "envelope_peak": worst_peak,
        "reconstructed_end_backlog": backlog,
        "static_best_bits": static,
        "outside_best_seven": outside,
    }


def summarize(results):
    cap = results[0]["scale_capacity_bits"]
    return {
        "packages": len(results),
        "capacity_per_package": cap,
        "always_fit": sum(r["envelope_max_bits"] <= cap for r in results),
        "never_fit": sum(r["envelope_min_bits"] > cap for r in results),
        "fit_on_reconstruction": sum(r["reconstructed_scale_bits"] <= cap for r in results),
        "fit_static_best": sum(r["static_best_bits"] <= cap for r in results),
        "fit_seven": sum(not r["outside_best_seven"] for r in results),
        "max_scale_bits": max(r["envelope_max_bits"] for r in results),
        "min_scale_bits": min(r["envelope_min_bits"] for r in results),
        "max_reconstructed": max(r["reconstructed_scale_bits"] for r in results),
        "max_backlog": max(r["envelope_peak"] for r in results),
        "max_end_on_reconstruction": max(r["reconstructed_end_backlog"] for r in results),
        "sum_of_overflow_bits": sum(max(0, r["envelope_max_bits"] - cap) for r in results),
        "total_scale_bits": sum(r["reconstructed_scale_bits"] for r in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for center, value in product(range(254), range(255)):
        word = code(value, center)
        assert parse(iter(word), center) == value and len(word) == price(value, center)
    entries = json.loads((PARENT / "manifest.json").read_text())["derived_arrays"]
    assert len(entries) == 56
    detail = {}
    for relative, expected in sorted(entries.items()):
        blob = (PARENT / relative).read_bytes()
        assert sha256(blob).hexdigest() == expected
        detail[Path(relative).stem] = {k: evaluate(seq) for k, seq in layouts(blocks(blob))}
    summary = {k: summarize([data[k] for data in detail.values()])
               for k in next(iter(detail.values()))}
    args.output.write_text(json.dumps({"summary": summary, "packages": detail}, indent=2) + "\n")


if __name__ == "__main__":
    main()
