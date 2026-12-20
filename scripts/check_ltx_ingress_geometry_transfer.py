"""Transfer the geometry-only FIFO policy to the first LTX upsampling block."""

import argparse
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from check_ltx_exact_ingress_fifo import CAPTURE, LIMIT, transfer
from ltx_capture_data import attachment
from ltx_direct_ring_capture import CONTROL, PRIOR, direct_capture
from ltx_nonstallable_ingress import fifo_peak
from ltx_spatial_pair_service import (
    ARENA, BF16_BYTES, FP32_BYTES, LHS, N, RHS, VECTOR_LANES, WIDTH, div_up, issue, k_groups,
)


def load(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data)), sha256(data).hexdigest()


def padding_mask(y, x, height, width, channels):
    stripes = channels * BF16_BYTES // WIDTH
    return tuple(
        WIDTH if 0 <= y + row - 1 < height and 0 <= x + col - 1 < width else 0
        for _, row, col, _ in product(range(3), range(6), range(6), range(stripes))
    )


def compare(call, archive, transform_ticks, inverse_terms, capacity, *, latencies,
            result_relocation=0, fixed_geometry=False, address_plan=None):
    _, channels, frames, height, width = call["output_shape"]
    assert call["input_shape"] == [1, channels, frames + 2, height, width]
    assert call["module_padding"] == [0, 1, 1] and call["tile"] == [2, 4, 4]
    assert call["padding_mode"] == "zeros"
    assert height % 4 == width % 4 == 0
    positions = list(product(range(frames), range(0, height, 4), range(0, width, 4)))
    masks = tuple(padding_mask(y, x, height, width, channels) for _, y, x in positions)
    output = archive["output_scalars"]
    residual = output * BF16_BYTES
    groups = k_groups(channels)
    stripes = len(masks[0])
    count = len(positions)
    assert (stripes, count) == (archive["modes"][0]["words_per_bank"], archive["modes"][0]["patches"])
    planes, remainder = divmod(archive["cold_rhs_bytes"], (channels // N) * len(groups) * RHS)
    assert not remainder and planes > 0
    inverse_ticks = div_up(2 * inverse_terms * channels, VECTOR_LANES)
    inverse_ticks += div_up(inverse_terms * channels * FP32_BYTES, WIDTH)
    assert 0 <= result_relocation <= residual and result_relocation % WIDTH == 0
    retained = residual - result_relocation + (WIDTH if result_relocation else 0)
    result_per_patch = (planes + 16) * channels * FP32_BYTES
    smallest_result = planes * channels * FP32_BYTES if address_plan else result_per_patch
    limit = min(count, (ARENA - retained) // smallest_result)

    @lru_cache(maxsize=None)
    def calendar(size):
        writes = []
        capture = direct_capture(size, groups, transform_ticks, planes, depth=stripes // 3,
                                 arrival_period=1, writes=writes, stripes_per_patch=stripes)
        available, holding, ring, _, details = capture
        encoded = size * len(groups) * planes * LHS
        fixed = holding + ring + encoded + WIDTH
        components = (("raw_ring", ring), ("captured_group", holding),
                      ("encoded_arguments", encoded), ("input_staging", WIDTH))
        return available, tuple(writes), fixed, details["bank_schedule_sha256"], components

    @lru_cache(maxsize=None)
    def packed(pattern, delay):
        _, writes, _, _, _ = calendar(len(pattern))
        sizes = tuple(stripe for tile in pattern for stripe in tile)
        return transfer(sizes, writes, (delay, delay), aligned=True, fixed_geometry=fixed_geometry)

    @lru_cache(maxsize=None)
    def route(size, credit):
        available, _, _, _, _ = calendar(size)
        choices = [
            issue(available, planes, order, credit, True, WIDTH, rhs_rate=256,
                  channels_out=channels, parts=len(groups))
            for order in ("plane-major", "K-major")
        ]
        for option in choices:
            assert option["issue_count"] * count == archive["dense_issue_ticks"] * size
            assert option["rhs_blocks"] * RHS == archive["cold_rhs_bytes"]
        best = min(choices, key=lambda x: x["finish"])
        return best["finish"] + size * inverse_ticks

    def choose(delay):
        # Exhaustive contiguous raster partitions under the fixed producer
        # and both archived matrix traversals, including nonuniform cohorts.
        best = [(0, 0, [])]
        for end in range(1, count + 1):
            options = []
            for size in range(1, min(end, limit) + 1):
                prev = best[end - size]
                if prev is None:
                    continue
                _, writes, fixed, digest, components = calendar(size)
                raw = fifo_peak(writes, 1) * WIDTH
                pattern = masks[end - size:end]
                packing = None if delay is None else packed(pattern, delay)
                fifo = raw if packing is None else packing["circular"]["allocated"]
                if address_plan:
                    layout = address_plan(components, fifo, packing, size, planes, channels,
                                          residual, result_relocation, capacity)
                    if layout is None:
                        continue
                else:
                    credit = (capacity - fixed - fifo) // RHS
                    if credit < 2:
                        continue
                    layout = dict(credit=credit, minimum_argument=fixed + fifo + 2 * RHS,
                                  reserved_argument=fixed + fifo + credit * RHS,
                                  result_reserved=retained + size * result_per_patch)
                finish = route(size, layout["credit"])
                finish += layout.get("address_ticks", 0)
                trace = dict(width=size, raw_fifo=raw, fifo=fifo, finish=finish, trace_sha256=digest, **layout)
                if packing is not None:
                    trace["packing"] = packing
                options.append((prev[0] + finish, prev[1] + 1, prev[2] + [trace]))
            best.append(min(options, key=lambda x: (x[0], x[1])) if options else None)
        assert best[-1] is not None
        finish, batches, records = best[-1]
        return dict(delay=delay, finish=finish, loads=batches, records=records)

    plans = [choose(delay) for delay in latencies]
    # The geometry prediction above uses no numerical activation. Check
    # every available patch at its actual position after selecting a plan.
    checked = []
    arrays = attachment(CAPTURE, call["arrays"], call["arrays_sha256"])
    assert arrays["patches"].shape[1:] == (channels, 4, 6, 6)
    for position, patch in zip(arrays["positions"], arrays["patches"], strict=True):
        batch, time, y, x = map(int, position)
        assert batch == 0
        mask = np.array(padding_mask(y, x, height, width, channels)) == 0
        words = patch.view(np.uint32)
        assert not np.any(words & 65535)
        for start in range(2):
            assert (time + start, y, x) in positions
            raster = np.moveaxis(words[:, start:start + 3], 0, -1).reshape(stripes, WIDTH // BF16_BYTES)
            assert not np.any(raster[mask])
            checked.append((time + start, y, x))
    return dict(layer=call["layer"], attachment=call["arrays_sha256"], capacity=capacity,
                positions=count, checked_positions=checked, residual=residual, output=output,
                result_relocation=result_relocation, plans=plans)


def run():
    archive, archive_hash = load(PRIOR)
    control, control_hash = load(CONTROL)
    report, capture_hash = load(CAPTURE / "report.json.gz")
    evidence = next(r for r in archive["evidence"] if r["resolution"] == 256)
    spatial = next(r for r in evidence["configurations"] if r["case"] == "spatial-sfc46")
    calls = (12, 13)
    rows = []
    for capacity in (LIMIT, ARENA):
        layers = []
        for i in calls:
            entry = report["calls"][i]
            mapped = spatial["calls"][i]
            assert entry["layer"] == mapped["layer"] == f"up_blocks.0.resnets.0.conv{i - 11}.conv"
            layers.append(compare(entry, mapped, control["transform_ticks"], control["inverse_terms"],
                                  capacity, latencies=(None, 1, 3)))
        output = layers[0]["output"]
        assert layers[1]["output"] == output
        residual = layers[0]["residual"]
        bridge = div_up(6 * output, VECTOR_LANES) + div_up(2 * residual, WIDTH)
        join = div_up(output, VECTOR_LANES) + div_up(3 * residual, WIDTH)
        pair = [dict(delay=a["delay"], bridge_ready=a["finish"] + bridge,
                     finish=a["finish"] + bridge + b["finish"] + join,
                     loads=[a["loads"], b["loads"]])
                for a, b in zip(*(layer["plans"] for layer in layers), strict=True)]
        print(capacity, pair, flush=True)
        rows.append(dict(capacity=capacity, layers=layers, pair=pair, bridge=bridge, join=join))
    return dict(rows=rows, archive_sha256=archive_hash, control_sha256=control_hash, capture_sha256=capture_hash)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.parse_args().output.write_text(json.dumps(run(), separators=(",", ":")) + "\n")
