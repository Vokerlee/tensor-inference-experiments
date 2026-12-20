"""Price the four-pass capacity frontier before redesigning the LTX result path."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

from check_ltx_exact_ingress_fifo import CAPTURE, transfer
from check_ltx_ingress_geometry_transfer import load, padding_mask
from ltx_direct_ring_capture import CONTROL, PRIOR, direct_capture
from ltx_nonstallable_ingress import fifo_peak
from ltx_spatial_pair_service import ARENA, BF16_BYTES, FP32_BYTES, LHS, N, RHS, WIDTH, k_groups


def run():
    archive, archive_hash = load(PRIOR)
    control, control_hash = load(CONTROL)
    report, capture_hash = load(CAPTURE / "report.json.gz")
    evidence = next(row for row in archive["evidence"] if row["resolution"] == 256)
    spatial = next(row for row in evidence["configurations"] if row["case"] == "spatial-sfc46")
    first, second = spatial["calls"][12:14]
    call, paired = report["calls"][12:14]
    assert call["output_shape"] == paired["output_shape"]
    assert call["input_shape"] == paired["input_shape"]
    assert first["cold_rhs_bytes"] == second["cold_rhs_bytes"]
    assert call["module_padding"] == paired["module_padding"] == [0, 1, 1]
    _, channels, frames, height, width = call["output_shape"]
    groups = k_groups(channels)
    stripes = first["modes"][0]["words_per_bank"]
    masks = tuple(padding_mask(y, x, height, width, channels)
                  for _ in range(frames) for y in range(0, height, 4) for x in range(0, width, 4))
    count = len(masks)
    assert count == first["modes"][0]["patches"] == second["modes"][0]["patches"]
    planes, remainder = divmod(first["cold_rhs_bytes"], (channels // N) * len(groups) * RHS)
    assert remainder == 0
    residual = first["output_scalars"] * BF16_BYTES
    result_per_patch = (planes + 16) * channels * FP32_BYTES
    passes = 4

    @lru_cache(maxsize=None)
    def calendar(size):
        writes = []
        _, holding, ring, _, details = direct_capture(
            size, groups, control["transform_ticks"], planes, depth=stripes // 3,
            arrival_period=1, writes=writes, stripes_per_patch=stripes,
        )
        fixed = holding + ring + size * len(groups) * planes * LHS + WIDTH + 2 * RHS
        return tuple(writes), fixed, details["bank_schedule_sha256"]

    @lru_cache(maxsize=None)
    def packed(pattern):
        writes, _, _ = calendar(len(pattern))
        sizes = tuple(stripe for tile in pattern for stripe in tile)
        return transfer(sizes, writes, (1, 1), aligned=True)["circular"]["allocated"]

    def batches(start, end, packing):
        writes, fixed, digest = calendar(end - start)
        raw = fifo_peak(writes, 1) * WIDTH
        fifo = packed(masks[start:end]) if packing else raw
        return dict(start=start, end=end, raw_fifo=raw, fifo=fifo,
                    argument=fixed + fifo, bank_schedule_sha256=digest)

    def partition(max_width, packing):
        # Minimize the maximum ARG reservation across exactly four
        # contiguous batches. Encode costs are already in each edge.
        states = {0: (0, [])}
        for n in range(1, passes + 1):
            next_states = {}
            for end in range(n, min(n * max_width, count - (passes - n)) + 1):
                if end + (passes - n) * max_width < count:
                    continue
                choices = []
                for start in range(max(n - 1, end - max_width), end):
                    if start in states:
                        peak, plan = states[start]
                        batch = batches(start, end, packing)
                        choices.append((max(peak, batch["argument"]), plan + [batch]))
                if choices:
                    next_states[end] = min(choices, key=lambda x: x[0])
            states = next_states
        return states[count]

    rows = []
    for packing in (False, True):
        previous = None
        for width_limit in range((count + passes - 1) // passes, count - passes + 2):
            # Two RHS slots plus the encoded cohort alone eventually
            # exceed the previously found peak. For each width above
            # that bound the partition could already omit that edge.
            if previous is not None and width_limit * len(groups) * planes * LHS >= previous:
                break
            arg, plan = partition(width_limit, packing)
            if arg == previous:
                continue
            assert previous is None or arg < previous
            previous = arg
            result = residual + max(b["end"] - b["start"] for b in plan) * result_per_patch
            rows.append(dict(packed=packing, result=result, argument=arg,
                             result_relief=max(0, result - ARENA), fits_argument=arg <= ARENA,
                             batches=plan))
    return dict(passes=passes, capacity=ARENA, residual=residual, result_per_patch=result_per_patch,
                rows=rows, archive_sha256=archive_hash, control_sha256=control_hash, capture_sha256=capture_hash)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":")) + "\n")
