"""Audit the packed reference separately from the trained coefficient test."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from window_stripe import CHANNELS, PACKET, answer, lane, rows, shift_for, units


def check(ok, *data):
    if not ok:
        raise AssertionError(data)


def lane_check():
    words = 0
    cases = 0
    codes = set()
    for word in range(65536):
        if word & 0x7f80 == 0x7f80:
            continue
        x = units(word)
        words += 1
        minimum = shift_for(abs(x))
        check(abs(x) <= 7 << minimum, word)
        check(minimum == 6 or abs(x) > 7 << (minimum - 1), word)
        for base in range(minimum, min(minimum + 5, 261)):
            # After four further shifts, both exact and stored answers vanish.
            label = lane(x, base)
            codes.add(label)
            for future in range(base, min(base + 5, 261)):
                expected = round(Fraction(x, 1 << future))
                check(answer(label, future - base) == expected, word, base, future)
                cases += 1
    return dict(words=words, comparisons=cases, different_lane_labels=len(codes))


def source(y, x):
    # Signed, exact ties, subnormals, mixed site scales and both row drains.
    digits = [0, 0x8000, 1, 0x8001, 0x3e60, 0x3e10, 0x3d80, 0xbe10,
              0x3de0, 0x3d50, 0x3d70, 0x3d90, 0x3eb0, 0xbdc0, 0x3d30]
    key = 17 * y + x
    if key % 7 == 0:
        return [0] * CHANNELS
    values = [digits[(i + 11 * key) % len(digits)] for i in range(CHANNELS)]
    if key % 5 == 0:
        values[key % CHANNELS] = 0x3f60
    if key % 11 == 0:
        values[-1] = 0x7f7f
    return values


def direct(h, w, y, x):
    window = []
    for i in (y - 1, y, y + 1):
        for j in (x - 1, x, x + 1):
            values = source(i, j) if 0 <= i < h and 0 <= j < w else [0] * CHANNELS
            window.append(tuple(map(units, values)))
    maximum = max(abs(v) for tap in window for v in tap)
    step = 1 << 6
    e = -127
    while maximum > 7 * step:
        step *= 2
        e += 1
    return e, tuple(bytes(round(Fraction(v, step)) & 255 for v in tap) for tap in window)


def crop(h, w, split, keep):
    calls = Counter()

    def read(y, x):
        calls[y, x] += 1
        return source(y, x)

    emitted = set()
    for y, x, e, taps in rows(h, w, read, split=split, keep=keep):
        check((y, x) not in emitted, y, x)
        check((e, tuple(taps)) == direct(h, w, y, x), y, x, e)
        emitted.add((y, x))
    coordinates = {(y, x) for y in range(h) for x in range(w)}
    check(emitted == set(calls) == coordinates)
    for y, x in coordinates:
        twice = split is not None and x in (split - 1, split) and y < h - keep
        check(calls[y, x] == 1 + twice, y, x, calls[y, x])
    return dict(height=h, width=w, split=split, keep=keep, outputs=len(emitted),
                source_visits=calls.total(), tap_lanes=CHANNELS * 9 * len(emitted))


def charges():
    n = 1024
    budget = 128 * 1024
    scratch = 4096
    available = budget - scratch
    capacity = available // PACKET
    ring = 2 * (n // 2 + 1) + 3
    keep = (capacity - ring) // 2
    raw = 2 * CHANNELS
    raw_columns = (available // raw - 3) // 2
    # A balanced partition, no seam retention for the raw baseline.
    stripes = (n - 2 + raw_columns - 3) // (raw_columns - 2)
    raw_pitch = (n + stripes - 1) // stripes + 2
    check((2 * raw_pitch + 3) * raw <= available)
    # Use exact integers for the maximum number of distinguishable sites.
    words = 1
    alphabet = 25**CHANNELS
    info_sites = 0
    while (words * alphabet - 1).bit_length() <= budget * 8:
        words *= alphabet
        info_sites += 1
    return dict(
        side=n, scratch_allowance=scratch, budget=budget, packet=PACKET,
        full_packed=(2 * n + 3) * PACKET, full_raw=(2 * n + 3) * raw,
        raw_stripes=stripes, raw_pitch=raw_pitch,
        raw_stripe_bytes=(2 * raw_pitch + 3) * raw, raw_extra=2 * n * (stripes - 1),
        raw_saved_rows=(available // raw - 2 * raw_pitch - 3) // 2,
        stripe_ring=ring * PACKET, kept_rows=keep, saved_bytes=2 * keep * PACKET,
        packed_peak_with_scratch=(ring + 2 * keep) * PACKET + scratch,
        plain_extra=2 * n, retained_extra=2 * (n - keep),
        retained_extra_bytes=2 * (n - keep) * raw, site_ceiling=info_sites,
        all_orders_floor=2 * n - 8 - info_sites,
        split_floor=2 * n + 2 * (n // 2) - 4 - info_sites,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    examples = [(1, 1, None, 0), (1, 2, 1, 1), (2, 3, 1, 0), (3, 5, 4, 2),
                (9, 12, None, 0), (9, 12, 6, 0), (9, 12, 6, 3), (9, 12, 6, 9)]
    result = dict(arithmetic=lane_check(), schedules=[crop(*case) for case in examples],
                  charges=charges())
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result["charges"])


if __name__ == "__main__":
    main()
