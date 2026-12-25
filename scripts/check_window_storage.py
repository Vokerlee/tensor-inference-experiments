"""Audit one-visit activation delivery under a local and an auxiliary store.

No model calls, weight requests or machine timings. The arithmetic premise
is checked separately against the trained filter. This check covers the
order, exact message layout and traffic implications of that premise.
"""

import argparse
import json
from pathlib import Path

from check_window_stripe import check, direct, source
from window_stripe import PACKET, rows


LINE = 256
SLOTS = LINE // PACKET


class Seam:
    """One local line for staging, fixed-width auxiliary stack lines."""

    def __init__(self):
        self.lines = []
        self.pending = []
        self.writes = self.reads = 0

    def push_pair(self, left, right):
        # Rows will reverse but taps within a row keep their original order.
        for value in (right, left):
            check(len(value) == PACKET)
            self.pending.append(value)
            if len(self.pending) == SLOTS:
                self.lines.append(b"".join(self.pending).ljust(LINE, b"\0"))
                self.writes += 1
                self.pending.clear()

    def pop(self):
        if not self.pending:
            line = self.lines.pop()
            self.reads += 1
            self.pending = [
                line[i * PACKET:(i + 1) * PACKET] for i in range(SLOTS)
            ]
        return self.pending.pop()


def validate_small(h, w, split, keep):
    calls = []
    seam = Seam()

    def read(y, x):
        calls.append((y, x))
        return source(y, x)

    emitted = set()
    for y, x, e, taps in rows(h, w, read, split=split, keep=keep, spill=seam):
        check((y, x) not in emitted, y, x)
        check((e, tuple(taps)) == direct(h, w, y, x), y, x)
        emitted.add((y, x))
    first = [(y, x) for y in range(h) for x in range(split + 1)]
    second = [(y, x) for y in reversed(range(h)) for x in range(split + 1, w)]
    check(calls == first + second and len(calls) == len(set(calls)) == h * w)
    check(emitted == set(calls))
    check(not seam.lines and not seam.pending)
    check(seam.reads == seam.writes == 2 * (h - keep) // SLOTS)
    return dict(shape=[h, w], split=split, keep=keep, writes=seam.writes,
                reads=seam.reads, inputs=len(calls), outputs=len(emitted))


def label(index):
    return index.to_bytes(PACKET, "little")


def check_stack(n, keep):
    """Test every actual boundary address without storing an image."""
    seam = Seam()
    for i in range(n - keep):
        seam.push_pair(label(2*i), label(2*i + 1))
    peak = sum(map(len, seam.lines))
    check(not seam.pending)
    for i in reversed(range(n - keep)):
        check(seam.pop() == label(2*i) and seam.pop() == label(2*i + 1))
    check(not seam.lines and not seam.pending and seam.reads == seam.writes)
    return dict(rows=n-keep, peak_bytes=peak, writes=seam.writes, reads=seam.reads)


def ceiling(a, b):
    return -(-a // b)


def lower(n, budget, metadata):
    """Minimum w with 2^B (1 + q + ... + q^w) >= 25^(128 m)."""
    bits = 8 * LINE + metadata
    m = 2 * (n - 1)
    patterns = 25**(128*m)
    transfers = 0
    states = 1 << (8 * budget)
    while states < patterns:
        states = (states << bits) + (1 << (8 * budget))
        transfers += 1
    bands = (n-1) // 2
    split = 2*n + 2*(n//2) - 4
    extra_bits = (25**(128*split) - 1).bit_length() - 8 * budget
    return dict(sites_per_band=m, bands=bands, message_bits=bits,
                writes_per_band=transfers, raster_writes=bands*transfers,
                split_minimum_auxiliary_bytes=ceiling(extra_bits, 8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    n, budget, scratch = 1024, 128 * 1024, 4096
    usable = (budget - scratch) // LINE
    width = n // 2 + 1
    ring = ceiling(2 * width + 3, SLOTS)
    keep = (usable - ring) * SLOTS // 2
    baseline = (ceiling(2 * n + 3, SLOTS) - usable) * LINE
    cap = lower(n, budget, 64)
    stack = check_stack(n, keep)
    extra = stack["writes"] + stack["reads"]
    check(baseline < cap["split_minimum_auxiliary_bytes"] < stack["peak_bytes"])
    check(cap["raster_writes"] > extra)
    schedules = [validate_small(*case) for case in (
        (1, 2, 1, 0), (3, 5, 1, 1), (6, 8, 4, 3), (10, 9, 4, 4), (7, 8, 7, 7)
    )]
    result = dict(
        budgets=dict(side=n, local=budget, scratch=scratch, line=LINE,
                     slots=SLOTS, ring_lines=ring, kept_rows=keep),
        raster_sufficient_auxiliary_bytes=baseline, lower=cap, stack=stack,
        extra_transactions=extra, transaction_gap=cap["raster_writes"]-extra,
        schedules=schedules,
    )
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(cap, stack)


if __name__ == "__main__":
    main()
