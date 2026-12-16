"""Recompute exact binary grids and decode the mixed pair frames."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import struct

from bf16_common_lattice import grouped


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/bf16-common-lattice-20261216/protocol.json"
LOW, HIGH = -148, 127


@lru_cache
def source_value(word):
    return struct.unpack("<f", struct.pack("<I", word << 16))[0]


@lru_cache
def domain(word, width):
    value = source_value(word)
    if not math.isfinite(value) or word == 32768:
        return None, None
    if not value:
        return (LOW, HIGH), None
    numerator, denominator = value.as_integer_ratio()
    magnitude = abs(numerator)
    exact_shift = 0
    while magnitude % 2 == 0:
        magnitude //= 2
        exact_shift += 1
    emax = exact_shift - (denominator.bit_length() - 1)
    limit = 2 ** (width - 1) - (value > 0)
    left, right = LOW, HIGH
    while left < right:
        middle = (left + right) // 2
        if abs(value) <= math.ldexp(limit, middle):
            right = middle
        else:
            left = middle + 1
    return ((left, emax) if left <= emax else None), left


def inside(interval, header):
    return interval is not None and interval[0] <= header <= interval[1]


def upper_endpoint_oracle(intervals):
    lows, highs = [], []
    for interval in intervals:
        if interval is not None:
            start, end = interval
            lows.append(start)
            highs.append(end)
    if not highs:
        return 0, 0
    starts = Counter(lows)
    ends = Counter(highs)
    active = maximum = exponent = 0
    for point in sorted(starts.keys() | ends.keys()):
        active += starts[point]
        if active and active >= maximum:
            maximum = active
            exponent = point
        active -= ends[point]
    assert active == 0
    return maximum, exponent


def combine(intervals):
    pairs = []
    for index in range(0, len(intervals), 2):
        a, b = intervals[index:index + 2]
        if a is not None and b is not None and max(a[0], b[0]) <= min(a[1], b[1]):
            pairs.append((max(a[0], b[0]), min(a[1], b[1])))
        else:
            pairs.append(None)
    return pairs


def word_for(integer, header):
    binary32 = struct.unpack("<I", struct.pack("<f", math.ldexp(integer, header)))[0]
    assert binary32 & 0xffff == 0
    return binary32 >> 16


def signed(value, width):
    return value - (1 << width) if value >= 1 << (width - 1) else value


def decode(frame, pairs, width, header, intervals):
    if frame[0] == 0:
        assert len(frame) == 1 + 4 * len(pairs)
        assert list(struct.iter_unpack("<HH", frame[1:])) == pairs
        return 0
    assert frame[0] == 1 and struct.unpack_from("<h", frame, 1)[0] == header
    mask_bytes = (len(pairs) + 7) // 8
    mask = int.from_bytes(frame[3:3 + mask_bytes], "little")
    assert mask >> len(pairs) == 0
    active = mask.bit_count()
    int_bytes = (2 * width * active + 7) // 8
    packed = int.from_bytes(frame[3 + mask_bytes:3 + mask_bytes + int_bytes], "little")
    at = 3 + mask_bytes + int_bytes
    carry_ops = 0
    mask_width = (1 << width) - 1
    modulus = 1 << width
    for index, (first, second) in enumerate(pairs):
        inline = (mask >> index) & 1
        assert inline == inside(intervals[index], header)
        if not inline:
            assert struct.unpack_from("<HH", frame, at) == (first, second)
            at += 4
            continue
        b = signed(packed & mask_width, width)
        r = (packed >> width) & mask_width
        packed >>= 2 * width
        a = signed((b + r) & mask_width, width)
        assert (word_for(a, header), word_for(b, header)) == (first, second)
        difference = r - modulus * (b + modulus // 2 + r >= modulus)
        assert math.ldexp(difference, header) == source_value(first) - source_value(second)
        carry_ops += 1
    assert packed == 0 and at == len(frame)
    return carry_ops


def verify(record, frame, pairs, width):
    assert record["width"] == width and record["pairs"] == len(pairs)
    values = [domain(word, width) for pair in pairs for word in pair]
    lanes = [interval for interval, _ in values]
    paired = combine(lanes)
    pairs_fit, header = upper_endpoint_oracle(paired)
    lanes_fit, _ = upper_endpoint_oracle(lanes)
    floors = [lower for _, lower in values if lower is not None]
    cover = max(floors, default=0)
    restricted = max((sum(inside(interval, point) for interval in paired), point)
                     for point in range(cover - 3, cover + 1))
    combined = 3 + (len(pairs) + 7)//8 + (2*width*pairs_fit + 7)//8 + 4*(len(pairs) - pairs_fit)
    raw = 1 + 4*len(pairs)
    metrics = dict(fits=pairs_fit, header=header, lanes=lanes_fit,
                   lanes_at_pair_header=sum(inside(interval, header) for interval in lanes),
                   cover=cover, restricted=list(restricted), raw=raw, mixed=combined,
                   selected=min(raw, combined), mode=int(combined < raw))
    assert all(record[key] == value for key, value in metrics.items())
    assert len(frame) == record["selected"] and frame[0] == record["mode"]
    return decode(frame, pairs, width, header, paired)


def require_rejection(callback):
    try:
        callback()
    except AssertionError:
        return
    raise AssertionError("Corruption accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol_bytes = PROTOCOL.read_bytes()
    protocol = json.loads(protocol_bytes)
    packed = gzip.decompress((args.directory / "frames.bin.gz").read_bytes())
    report = json.loads(gzip.decompress((args.directory / "records.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol_bytes).hexdigest()
    stats = defaultdict(Counter)
    stream = iter(report["records"])
    at = carry = 0
    skipped = []
    witness = None
    for spec in protocol["archives"]:
        for key, raw in grouped(spec, protocol):
            if any(word & 0xffff for pair in raw for word in pair):
                skipped.append(list(key))
                continue
            pairs = [(left >> 16, right >> 16) for left, right in raw]
            for width in protocol["bits"]:
                row = next(stream)
                assert row["key"] == list(key)
                length = struct.unpack_from("<H", packed, at)[0]
                frame = packed[at + 2:at + 2 + length]
                at += 2 + length
                carry += verify(row, frame, pairs, width)
                if witness is None and row["mode"] == 1:
                    witness = row, frame, pairs, width
                family = "LTX" if key[0].startswith("LTX") else "SANA"
                sizes = stats[f"{family}/{key[-1]}/{width}"]
                sizes.update(groups=1, pairs=row["pairs"], fitted=row["fits"],
                             lane_max_possible=row["lanes"], restricted_fitted=row["restricted"][0],
                             all_fit=int(row["fits"] == row["pairs"]),
                             hybrid=row["mode"], raw_bytes=row["raw"], selected_bytes=row["selected"])
    assert at == len(packed) and next(stream, None) is None
    assert skipped == report["fp32_groups"]
    row, frame, pairs, width = witness
    require_rejection(lambda: verify(row | {"fits": row["fits"] + 1}, frame, pairs, width))
    require_rejection(lambda: verify(row, b"\x00" + frame[1:], pairs, width))
    wrong = frame[:1] + struct.pack("<h", row["header"] + 1) + frame[3:]
    require_rejection(lambda: verify(row, wrong, pairs, width))
    result = dict(frame_cases=len(report["records"]), fp32_groups=len(skipped),
                  inline_pair_roundtrips=carry, rejected_corruptions=3,
                  totals={key: dict(value) for key, value in sorted(stats.items())})
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Checked {result['frame_cases']} exact frames, {carry} inline pairs and three controls",
          flush=True)


if __name__ == "__main__":
    main()
