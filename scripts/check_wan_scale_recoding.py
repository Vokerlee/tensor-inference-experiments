"""Measure exact power-of-two recoding on archived Wan input windows."""

import argparse
from collections import Counter
import json
from pathlib import Path

from check_wan_horizontal_scale_bounds import (
    BEAR, CALLS, GROUP, LIMIT, MATCH_FIELDS, PROTOCOL, ROW_TERMS, UNIT,
    capture, checked_bytes, horizontal_rows, scale_exponent, wan_source_words,
)


PAIRS = ((0, 1), (3, 4), (6, 7), (2, 5))
MARGINS = (0, 1, 2, 3)


def round_code(value, step):
    quotient, remainder = divmod(abs(value), step)
    rounded = quotient + (2 * remainder > step or
                          (2 * remainder == step and quotient % 2 == 1))
    return -rounded if value < 0 else rounded


def repack_exact(codes, old, new):
    old_step = 1 << (old - UNIT)
    new_step = 1 << (new - UNIT)
    result = tuple(round_code(code * old_step, new_step) for code in codes)
    assert all(abs(n) <= LIMIT and n * new_step == c * old_step
               for c, n in zip(codes, result, strict=True))
    return result


def plane_scales(values):
    exponent = scale_exponent(max(map(abs, values)))
    codes = tuple(round_code(value, 1 << (exponent - UNIT)) for value in values)
    largest = max(map(abs, codes))
    if not largest:
        return exponent, None
    assert largest <= LIMIT
    headroom = (LIMIT // largest).bit_length() - 1
    assert exponent == UNIT or headroom == 0
    union = 0
    for code in codes:
        union |= abs(code)
    trailing = (union & -union).bit_length() - 1
    bounds = (max(UNIT, exponent - headroom), exponent + trailing)
    for endpoint in bounds:
        repack_exact(codes, exponent, endpoint)
    return exponent, bounds


def paired_gap(left, right):
    left_exp, left_interval = left
    right_exp, right_interval = right
    fixed_gap = abs(left_exp - right_exp)
    if left_interval is None or right_interval is None:
        return fixed_gap, 0, 0
    left_lo, left_hi = left_interval
    right_lo, right_hi = right_interval
    return fixed_gap, fixed_gap, max(0, left_lo - right_hi, right_lo - left_hi)


def record_frame(frame, histogram, pairs, corners):
    if len(frame) != 9 or any(len(lanes) != 2 * GROUP for lanes in frame):
        raise ValueError("Expected a complete archived spatial 3x3 with C256")
    for offset in range(0, 2 * GROUP, GROUP):
        horizontal = horizontal_rows(frame, offset)
        scales = [
            plane_scales(tuple(sa * a + sb * b for a, b in zip(
                horizontal[ia][col], horizontal[ib][col], strict=True)))
            for (ia, sa), (ib, sb) in ROW_TERMS for col in range(3)
        ]
        for exponent, bounds in scales:
            if bounds is None:
                histogram["zero"] += 1
            else:
                histogram["nonzero"] += 1
                histogram[f"up_{bounds[1] - exponent}"] += 1
                histogram["can_go_down"] += bounds[0] < exponent
        gaps = [paired_gap(scales[left], scales[right]) for left, right in PAIRS]
        source_nonzero = any(word & 0x7FFF for tap in frame
                             for word in tap[offset:offset + GROUP])
        for budget in MARGINS:
            for index, name in enumerate(("canonical", "zero_flexible", "exact_recode")):
                mask = [gap[index] <= budget for gap in gaps]
                pairs[budget][name] += sum(mask)
                corners[budget][name] += all(mask)
                corners[budget][f"{name}_nonzero_source"] += all(mask) and bool(source_nonzero)
        histogram["source_nonzero"] += bool(source_nonzero)


def run():
    spec = json.loads(PROTOCOL.read_bytes())
    directories = (spec["capture"], BEAR)
    captures = [capture(directory) for directory in directories]
    if captures[0]["checkpoint"] != captures[1]["checkpoint"]:
        raise ValueError("Checkpoint mismatch")
    frame_hashes = [item["input"]["frames_sha256"] for item in captures]
    if len(set(frame_hashes)) != 2:
        raise ValueError("Expected distinct archived clips")
    rows = []
    for call in CALLS:
        metas = [item["calls"][call] for item in captures]
        if any(metas[0][field] != metas[1][field] for field in MATCH_FIELDS):
            raise ValueError(f"Geometry mismatch at call {call}")
        if metas[0]["arrays_sha256"] == metas[1]["arrays_sha256"]:
            raise ValueError(f"Identical activation bytes at call {call}")
        for directory, meta in zip(directories, metas, strict=True):
            raw = checked_bytes(f'{directory}/{meta["arrays"]}', meta["arrays_sha256"])
            histogram = Counter()
            pairs = {budget: Counter() for budget in MARGINS}
            corners = {budget: Counter() for budget in MARGINS}
            windows = 0
            for _, _, frames in wan_source_words(raw, list(range(8))):
                for frame in frames:
                    record_frame(frame, histogram, pairs, corners)
                    windows += 1
            assert windows == 64
            assert histogram["zero"] + histogram["nonzero"] == 2 * windows * 9
            assert histogram["nonzero"] == sum(value for key, value in histogram.items()
                                                if key.startswith("up_"))
            for table, total in ((pairs, 2 * windows * len(PAIRS)), (corners, 2 * windows)):
                for counts in table.values():
                    assert counts["canonical"] <= counts["zero_flexible"] <= counts["exact_recode"] <= total
            rows.append(dict(capture=directory, call=call, arrays_sha256=meta["arrays_sha256"],
                             windows=windows, code_blocks=histogram, pairs=pairs, corners=corners))
    return dict(unit=UNIT, symmetric_code_limit=LIMIT, scale_group=GROUP, pair_offsets=PAIRS,
                margins=MARGINS, frames_sha256=frame_hashes, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
