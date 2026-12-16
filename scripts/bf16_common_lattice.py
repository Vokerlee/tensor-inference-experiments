"""Exact common-lattice admission and modular pair frames on saved BF16 patches."""

import argparse
import ast
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from math import prod
from pathlib import Path
import struct
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/bf16-common-lattice-20261216/protocol.json"
MIN_HEADER, MAX_HEADER = -148, 127


def patch_words(path):
    with zipfile.ZipFile(path) as archive, archive.open("patches.npy") as stream:
        assert stream.read(8) == b"\x93NUMPY\x01\x00"
        header = ast.literal_eval(stream.read(int.from_bytes(stream.read(2), "little")).decode("ascii"))
        assert header["descr"] == "<f4" and not header["fortran_order"]
        raw = stream.read()
    assert len(raw) == 4 * prod(header["shape"])
    return header["shape"], memoryview(raw)


def grouped(spec, protocol):
    label, location, digest = spec
    path = ROOT / location
    assert sha256(path.read_bytes()).hexdigest() == digest
    shape, raw = patch_words(path)
    if len(shape) == 4:
        patches, channels, height, width = shape
        time = 1
        slices = (0,)
    else:
        patches, channels, time, height, width = shape
        slices = tuple(protocol["temporal_slices"])
    assert (height, width) == (6, 6)
    band = protocol["channels_per_band"]
    bases = sorted({0, channels - band})
    for patch, moment, start, base in product(range(min(patches, protocol["patch_limit"])), slices,
                                              protocol["position_starts"], bases):
        y, x = start
        pairs = []
        for channel, dy, dx in product(range(base, base + band), range(2), range(4)):
            offset = (((patch * channels + channel) * time + moment) * height + y + dy) * width + x + dx
            first = struct.unpack_from("<I", raw, 4 * offset)[0]
            second = struct.unpack_from("<I", raw, 4 * (offset + 2 * width))[0]
            pairs.append((first, second))
        for size in protocol["channel_groups"]:
            stride = 8 * size
            for begin in range(0, len(pairs), stride):
                yield (label, patch, moment, y, x, base + begin // 8, size), pairs[begin:begin + stride]


def field_parts(word):
    field, fraction = divmod(word & 0x7fff, 128)
    if field == 255:
        return None
    return (128 + fraction, field - 134) if field else (fraction, -133)


def minimum_header(mantissa, exponent, limit):
    shift = mantissa.bit_length() - limit.bit_length()
    if shift >= 0:
        excess = mantissa > limit << shift
    else:
        excess = mantissa << -shift > limit
    return exponent + shift + excess


@lru_cache
def word_interval(word, width):
    parts = field_parts(word)
    if parts is None or word == 0x8000:
        return None, None
    mantissa, exponent = parts
    if not mantissa:
        return (MIN_HEADER, MAX_HEADER), None
    limit = (1 << (width - 1)) - int(not word & 0x8000)
    lower = minimum_header(mantissa, exponent, limit)
    upper = exponent + (mantissa & -mantissa).bit_length() - 1
    return ((lower, upper) if lower <= upper else None), lower


def intersection(left, right):
    if left is None or right is None:
        return None
    lower, upper = max(left[0], right[0]), min(left[1], right[1])
    return (lower, upper) if lower <= upper else None


def best(intervals):
    events = Counter()
    for interval in intervals:
        if interval is not None:
            start, end = interval
            events[start] += 1
            events[end + 1] -= 1
    current = 0
    winner = (0, 0)
    ordered = sorted(events)
    for start, next_start in zip(ordered, ordered[1:]):
        current += events[start]
        if current:
            winner = max(winner, (current, next_start - 1))
    return winner


def includes(interval, header):
    return interval is not None and interval[0] <= header <= interval[1]


def code(word, header):
    mantissa, exponent = field_parts(word)
    if not mantissa:
        return 0
    shift = exponent - header
    magnitude = mantissa << shift if shift >= 0 else mantissa >> -shift
    return -magnitude if word & 0x8000 else magnitude


def pack_pairs(pairs, intervals, width, header):
    baseline = b"\x00" + b"".join(struct.pack("<HH", *pair) for pair in pairs)
    mask = bytearray((len(pairs) + 7) // 8)
    payload = bytearray()
    escapes = bytearray()
    word_mask = (1 << width) - 1
    accumulator = bits_in_buffer = admitted = 0
    for index, ((left, right), interval) in enumerate(zip(pairs, intervals, strict=True)):
        if not includes(interval, header):
            escapes.extend(struct.pack("<HH", left, right))
            continue
        mask[index // 8] |= 1 << (index % 8)
        admitted += 1
        a, b = code(left, header), code(right, header)
        accumulator |= (b & word_mask) << bits_in_buffer
        accumulator |= ((a - b) & word_mask) << (bits_in_buffer + width)
        bits_in_buffer += 2 * width
        while bits_in_buffer >= 8:
            payload.append(accumulator & 255)
            accumulator >>= 8
            bits_in_buffer -= 8
    if bits_in_buffer:
        payload.append(accumulator)
    frame = b"\x01" + struct.pack("<h", header) + mask + payload + escapes
    return (frame if len(frame) < len(baseline) else baseline), len(frame), len(baseline), admitted


def evaluate(pairs, width):
    domains = [word_interval(word, width) for pair in pairs for word in pair]
    intervals = [interval for interval, _ in domains]
    paired = [intersection(a, b) for a, b in zip(intervals[::2], intervals[1::2], strict=True)]
    count, header = best(paired)
    lanes, _ = best(intervals)
    floors = [lower for _, lower in domains if lower is not None]
    cover = max(floors, default=0)
    restricted = max((sum(includes(interval, h) for interval in paired), h)
                     for h in range(cover - 3, cover + 1))
    frame, mixed, raw, admitted = pack_pairs(pairs, paired, width, header)
    assert admitted == count
    return dict(width=width, pairs=len(pairs), fits=count, header=header, lanes=lanes,
                lanes_at_pair_header=sum(includes(interval, header) for interval in intervals),
                cover=cover, restricted=restricted, raw=raw, mixed=mixed, selected=len(frame),
                mode=frame[0]), frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    records, frames, rejected = [], bytearray(), []
    for spec in protocol["archives"]:
        for key, source in grouped(spec, protocol):
            if any(word & 65535 for pair in source for word in pair):
                rejected.append(key)
                continue
            pairs = [(left >> 16, right >> 16) for left, right in source]
            for width in protocol["bits"]:
                record, frame = evaluate(pairs, width)
                frames.extend(struct.pack("<H", len(frame)))
                frames.extend(frame)
                records.append(dict(key=key, **record))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(raw).hexdigest(), records=records, fp32_groups=rejected)
    (args.output / "frames.bin.gz").write_bytes(gzip.compress(frames, mtime=0))
    payload = json.dumps(report, separators=(",", ":")).encode() + b"\n"
    (args.output / "records.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"Encoded {len(records)} group/width cases and flagged {len(rejected)} groups with FP32 words",
          flush=True)


if __name__ == "__main__":
    main()
