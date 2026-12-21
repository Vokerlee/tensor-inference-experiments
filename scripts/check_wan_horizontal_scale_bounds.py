"""Check early spatial-transform magnitude bounds on frozen Wan patches."""

import argparse
from collections import Counter
import json
from pathlib import Path

from check_wan_same_depth_transfer import BEAR, CALLS, MATCH_FIELDS, capture, checked_bytes
from conv_lattice_promotion import UNIT, raw_integer
from learned_wan_receiver_admission import PROTOCOL, wan_source_words


GROUP = 128
LIMIT = 127
ROW_TERMS = (((0, 1), (2, -1)), ((1, 1), (2, 1)), ((1, -1), (2, 1)))
SIGNED_GROUPS = (128, 32, 8, 1)
METHODS = ("absmax-128", *(f"signed-{size}" for size in SIGNED_GROUPS))


def scale_exponent(magnitude):
    if not magnitude:
        return UNIT
    ratio = (magnitude + LIMIT - 1) // LIMIT
    return UNIT + (ratio - 1).bit_length()


def interval(a, b, size, signed):
    lower = upper = 0
    for start in range(0, len(a), size):
        left = a[start:start + size]
        right = b[start:start + size]
        a_min, a_max = min(left), max(left)
        b_min, b_max = min(right), max(right)
        if signed:
            low = max(abs(a_min - b_min), abs(a_max - b_max))
            high = max(a_max - b_min, b_max - a_min)
        else:
            ma = max(-a_min, a_max)
            mb = max(-b_min, b_max)
            low = abs(ma - mb)
            high = ma + mb
        lower = max(lower, low)
        upper = max(upper, high)
    return lower, upper


def horizontal_rows(frame, offset):
    channels = [tuple(raw_integer(word) for word in tap[offset:offset + GROUP])
                for tap in frame]
    return [
        [
            tuple(sa * a + sb * b for a, b in zip(channels[3 * y + ia],
                                                  channels[3 * y + ib], strict=True))
            for (ia, sa), (ib, sb) in ROW_TERMS
        ]
        for y in range(3)
    ]


def record_window(frame, counters):
    if len(frame) != 9 or any(len(lanes) != 2 * GROUP for lanes in frame):
        raise ValueError("Expected a complete archived spatial 3x3 with C256")
    for offset in range(0, 2 * GROUP, GROUP):
        horizontal = horizontal_rows(frame, offset)
        source_is_zero = not any(word & 0x7FFF for row in frame
                                 for word in row[offset:offset + GROUP])
        certified = Counter()
        for (ia, sa), (ib, sb) in ROW_TERMS:
            for column in range(3):
                left = tuple(sa * entry for entry in horizontal[ia][column])
                right = tuple(-sb * entry for entry in horizontal[ib][column])
                exact = max(abs(a - b) for a, b in zip(left, right, strict=True))
                exponent = scale_exponent(exact)
                settings = [("absmax-128", 128, False)]
                settings.extend((f"signed-{size}", size, True) for size in SIGNED_GROUPS)
                for name, size, signed in settings:
                    lower, upper = interval(left, right, size, signed)
                    assert lower <= exact <= upper
                    lo, hi = scale_exponent(lower), scale_exponent(upper)
                    assert lo <= exponent <= hi
                    counts = counters[name]
                    counts["checks"] += 1
                    counts["same_bucket"] += lo == hi
                    counts["conservative_exact_bucket"] += hi == exponent
                    counts[f"upper_exponent_extra_{hi - exponent}"] += 1
                    certified[name] += lo == hi
        for name in METHODS:
            counts = counters[name]
            counts["corners"] += 1
            counts["source_zero_corners"] += source_is_zero
            counts["full_corner_certified"] += certified[name] == 9
            counts["nonzero_full_corner_certified"] += certified[name] == 9 and not source_is_zero
            counts[f"certified_planes_in_corner_{certified[name]}"] += 1


def run():
    spec = json.loads(PROTOCOL.read_bytes())
    directories = (spec["capture"], BEAR)
    captures = [capture(directory) for directory in directories]
    if captures[0]["checkpoint"] != captures[1]["checkpoint"]:
        raise ValueError("Checkpoint mismatch")
    frame_hashes = [item["input"]["frames_sha256"] for item in captures]
    if len(set(frame_hashes)) != 2:
        raise ValueError("The two archives must contain distinct clips")
    rows = []
    for call in CALLS:
        metas = [item["calls"][call] for item in captures]
        if any(metas[0][field] != metas[1][field] for field in MATCH_FIELDS):
            raise ValueError(f"Geometry mismatch at call {call}")
        if metas[0]["arrays_sha256"] == metas[1]["arrays_sha256"]:
            raise ValueError(f"Identical activation bytes at call {call}")
        for directory, meta in zip(directories, metas, strict=True):
            raw = checked_bytes(f'{directory}/{meta["arrays"]}', meta["arrays_sha256"])
            counts = {name: Counter() for name in METHODS}
            windows = 0
            for _, _, frames in wan_source_words(raw, list(range(8))):
                for frame in frames:
                    record_window(frame, counts)
                    windows += 1
            assert windows == 64
            assert counts["signed-1"]["same_bucket"] == 1152
            assert counts["signed-1"]["full_corner_certified"] == 128
            for name in METHODS:
                assert counts[name]["source_zero_corners"] <= counts[name]["full_corner_certified"]
                assert (counts[name]["nonzero_full_corner_certified"]
                        + counts[name]["source_zero_corners"]) == counts[name]["full_corner_certified"]
            rows.append(dict(capture=directory, call=call, cache_depth=meta["cache_shape"][2],
                             arrays_sha256=meta["arrays_sha256"], windows=windows, counts=counts))
    return dict(unit=UNIT, symmetric_code_limit=LIMIT, scale_group=GROUP, methods=METHODS,
                frames_sha256=frame_hashes, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
