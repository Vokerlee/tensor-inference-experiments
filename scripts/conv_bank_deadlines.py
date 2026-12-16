"""Exact late source reads for a fixed convolution issue stream."""

import argparse
from collections import defaultdict
from hashlib import sha256
from heapq import heappop, heappush
from itertools import product
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-bank-deadlines-20261216/protocol.json"
SUPPORT = ((0, 2), (1, 2), (1, 2), (1, 3))


def bank_of(word, bundles, layout):
    row, col, chunk = word
    rotation = row + col if layout == "rotated" else 0
    return (chunk + rotation) % bundles


def input_stream(size, chunks, bundles, layout):
    occupied = [set() for _ in range(bundles)]
    releases = {}
    cycle = 0
    for row, col in product(range(size), repeat=2):
        next_slot = [cycle] * bundles
        for chunk in range(chunks):
            word = (row, col, chunk)
            bank = bank_of(word, bundles, layout)
            slot = next_slot[bank]
            occupied[bank].add(slot)
            releases[word] = slot + 1
            next_slot[bank] += 1
        cycle = max(next_slot)
    return releases, occupied


def requests(size, chunks, capacity, lowering, tap_groups=(9,)):
    for top, left in product(range(0, size - 2, 2), repeat=2):
        if lowering == "im2col":
            for y, x in product(range(2), repeat=2):
                words = [(top + y + i, left + x + j, chunk)
                         for i, j, chunk in product(range(3), range(3), range(chunks))]
                offset = 0
                for taps in tap_groups:
                    end = offset + taps * chunks
                    for start in range(offset, end, capacity):
                        yield words[start:min(start + capacity, end)]
                    offset = end
                assert offset == len(words)
        else:
            for a, b in product(SUPPORT, repeat=2):
                for start in range(0, chunks, capacity):
                    planes = range(start, min(start + capacity, chunks))
                    yield [(top + i, left + j, chunk)
                           for i, j, chunk in product(a, b, planes)]


def bounds(request_list, gap):
    first, last = {}, {}
    for index, words in enumerate(request_list):
        offset = index * gap
        for word in words:
            first.setdefault(word, offset)
            last[word] = offset
    return first, last


def latest(jobs_by_bank, occupied, start, single_port):
    # A read in slot t makes the word usable at timestamp t+1.
    result = {}
    for jobs, writes in zip(jobs_by_bank, occupied, strict=True):
        if not jobs:
            continue
        ordered = sorted(jobs, reverse=True)
        index = 0
        ready = []
        for slot in range(start + ordered[0][0] - 1, -1, -1):
            while index < len(ordered) and start + ordered[index][0] > slot:
                _, release, word = ordered[index]
                heappush(ready, (-release, word))
                index += 1
            if ready and -ready[0][0] > slot:
                return None
            if ready and (not single_port or slot not in writes):
                _, word = heappop(ready)
                result[word] = slot
        if ready or index != len(ordered):
            return None
    return result


def cache_peak(reads, last, start):
    events = defaultdict(int)
    for word, read in reads.items():
        events[read + 1] += 1
        events[last[word] + start] -= 1
    live = peak = 0
    for stamp in sorted(events):
        live += events[stamp]
        peak = max(peak, live)
    assert live == 0
    return peak


def evaluate(size, channels, layout, port, width, gap, lowering, protocol):
    bundles = protocol["bank_bundles"]
    chunks = channels // protocol["values_per_word"]
    capacity = width // protocol["values_per_word"]
    operands = list(requests(size, chunks, capacity, lowering))
    first, last = bounds(operands, gap)
    releases, occupied = input_stream(size, chunks, bundles, layout)
    jobs = [[] for _ in occupied]
    for word, deadline in first.items():
        bank = bank_of(word, bundles, layout)
        jobs[bank].append((deadline, releases[word], word))
    assert releases.keys() == first.keys()
    lo = 0
    hi = max(releases.values()) + max(map(len, jobs))
    while lo < hi:
        mid = (lo + hi) // 2
        if latest(jobs, occupied, mid, port == "1p") is None:
            lo = mid + 1
        else:
            hi = mid
    reads = latest(jobs, occupied, lo, port == "1p")
    assert reads is not None
    return dict(
        size=size, channels=channels, layout=layout, port=port, width=width,
        gap=gap, lowering=lowering, issue_count=len(operands), startup=lo,
        last_issue=lo + (len(operands) - 1) * gap,
        peak_words=cache_peak(reads, last, lo),
        unique_words=len(reads), total_references=sum(map(len, operands)),
        read_slots=[reads[word] for word in sorted(reads)],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    dimensions = ("input_sizes", "channels", "layouts", "ports", "reduction_widths", "issue_gaps")
    cases = [evaluate(*case, lowering, protocol)
             for case in product(*(protocol[key] for key in dimensions))
             for lowering in ("im2col", "winograd")]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "schedule.json").write_text(json.dumps({
        "protocol_sha256": sha256(raw).hexdigest(),
        "cases": cases,
    }, separators=(",", ":")) + "\n")
    print(f"Computed {len(cases)} minimum-startup source schedules", flush=True)


if __name__ == "__main__":
    main()
