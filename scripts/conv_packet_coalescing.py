"""Exact packet compatibility at a conditional matrix issue boundary."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from bf16_common_lattice import grouped, word_interval
from conv_lattice_promotion import exact_domain, raw_integer, source_arrays, supports, UNIT


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-packet-coalescing-20261216/protocol.json"
cached_domain = lru_cache(maxsize=16384)(exact_domain)
POLICIES = ("wide", "ordered", "regroup", "segmented")


def interval_for(columns):
    if any(interval is None for interval in columns):
        return None
    lo = max(interval[0] for interval in columns)
    hi = min(interval[1] for interval in columns)
    return (lo, hi) if lo <= hi else None


def native_cover(intervals, capacity):
    remaining = sorted((interval[1], interval[0], k) for k, interval in enumerate(intervals)
                       if interval is not None)
    batches = []
    while remaining:
        exponent = remaining[0][0]
        accepted, waiting = [], []
        for hit in remaining:
            if len(accepted) < capacity and hit[1] <= exponent:
                accepted.append(hit[2])
            else:
                waiting.append(hit)
        batches.append((exponent, accepted))
        remaining = waiting
    return batches


def ordered(intervals, capacity, wide_capacity):
    batches = []
    at = 0
    while at < len(intervals):
        if intervals[at] is None:
            end = at + 1
            while end < min(at + wide_capacity, len(intervals)) and intervals[end] is None:
                end += 1
            batches.append((None, list(range(at, end))))
        else:
            lo, hi = intervals[at]
            end = at + 1
            while end < min(at + capacity, len(intervals)):
                other = intervals[end]
                if other is None or max(lo, other[0]) > min(hi, other[1]):
                    break
                lo, hi = max(lo, other[0]), min(hi, other[1])
                end += 1
            batches.append((hi, list(range(at, end))))
        at = end
    return batches


def chunks(indices, limit):
    return [indices[start:start+limit] for start in range(0, len(indices), limit)]


def options(intervals, capacity, wide_capacity):
    natives = [index for index, interval in enumerate(intervals) if interval is not None]
    wide = [index for index, interval in enumerate(intervals) if interval is None]
    return {
        "wide": [(None, part) for part in chunks(list(range(len(intervals))), wide_capacity)],
        "ordered": ordered(intervals, capacity, wide_capacity),
        "regroup": native_cover(intervals, capacity) + [(None, part) for part in chunks(wide, wide_capacity)],
        "segmented": [([intervals[index][1] for index in part], part)
                      for part in chunks(natives, capacity)]
                     + [(None, part) for part in chunks(wide, wide_capacity)],
    }


def operands(words, path):
    groups = source_arrays(words)
    arrays = [[(raw_integer(word), word) for word in group] for group in groups]
    direct, winograd = supports()
    if path == "im2col":
        prepared = [[column[support[0][0]] for column in arrays] for support in direct]
        return [sum(prepared[start:start + 9], []) for start in range(0, 36, 9)]
    return [[(sum(column[index][0] * sign for index, sign in support), None)
             for column in arrays] for support in winograd]


def score(tasks, width, packet, protocol):
    capacity = (256 if width <= 8 else 128) // packet
    wide_capacity = protocol["wide_issue_lanes"] // packet
    rows = []
    for task in tasks:
        blocks = chunks(task, packet)
        assert all(len(block) == packet for block in blocks)
        intervals = [interval_for([word_interval(word, width)[0] if word is not None
                                    else cached_domain(value, width) for value, word in block])
                     for block in blocks]
        plans = options(intervals, capacity, wide_capacity)
        rows.append(dict(intervals=intervals, plans=plans))
    return rows


def inventory(rows, protocol):
    counts = {name: Counter() for name in POLICIES}
    for task in rows:
        intervals = task["intervals"]
        for name, plans in task["plans"].items():
            record = counts[name]
            record["issues"] += len(plans)
            record["native_issues"] += sum(header is not None for header, _ in plans)
            record["header_bytes"] += sum(2 * len(header) if isinstance(header, list) else
                                          (0 if header is None else 2) for header, _ in plans)
            record["rhs_index_bytes"] += 2 * len(intervals) if name in ("regroup", "segmented") else 0
            record["lhs_bytes"] += protocol["operand_bytes"] * len(plans)
            record["external_return_bytes"] += protocol["return_bytes"] * len(plans)
            record["local_sum_return_bytes"] += protocol["return_bytes"]
    return {name: dict(value) for name, value in counts.items()}


def load(protocol):
    raw = (ROOT / protocol["source"]).read_bytes()
    assert sha256(raw).hexdigest() == protocol["source_sha256"]
    return json.loads(raw)


def capture(spec, source, protocol):
    import bf16_common_lattice
    shape, _ = bf16_common_lattice.patch_words(ROOT / spec[1])
    width = min(shape[1], protocol["max_channels"])
    values = source | dict(patch_limit=protocol["patch_limit"],
                           temporal_slices=protocol["temporal_slices"], channels_per_band=width,
                           channel_groups=[width])
    yield from grouped(spec, values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    source = load(protocol)
    results = []
    for spec in source["archives"]:
        for key, source_pairs in capture(spec, source, protocol):
            assert all(value & 65535 == 0 for pair in source_pairs for value in pair)
            pairs = [(left >> 16, right >> 16) for left, right in source_pairs]
            for path in ("im2col", "winograd"):
                tasks = operands(pairs, path)
                for bits, packet in product(protocol["source_bits"], protocol["packet_lanes"]):
                    width = bits + (2 if path == "winograd" else 0)
                    plans = score(tasks, width, packet, protocol)
                    results.append(dict(key=key, path=path, bits=bits, packet=packet, width=width,
                                        counts=inventory(plans, protocol), tasks=plans))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(raw).hexdigest(), records=results)
    (args.output / "plans.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print(f"Planned {len(results)} convolution slice/path/format/packet cases", flush=True)


if __name__ == "__main__":
    main()
