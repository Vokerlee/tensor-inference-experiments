"""Replay packed frame traffic at a common im2col and spatial Winograd source cut."""

import argparse
from collections import Counter
from functools import cache
import gzip
from hashlib import sha256
from itertools import product
import json
from math import gcd
from pathlib import Path
from zipfile import ZipFile

from audit_wan_cache_publication import GRAPH, STATISTICS, TRACE, PackedBudget, load_report, read_case, timeline
from wan_frame_lineage import trace_frames


PARENT = STATISTICS / "2026-12-17-wan-cache-publication"


def ceiling(numerator, denominator):
    return -(-numerator // denominator)


def union(intervals):
    merged = []
    for lower, upper in sorted(intervals):
        if merged and lower <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(upper, merged[-1][1])
        else:
            merged.append((lower, upper))
    return merged


def count(intervals):
    return sum(upper - lower for lower, upper in intervals)


def raster_pixels(height, width, first, stop):
    """Source pixel spans of a same-padded 3x3 raster request."""
    for row in range(first // width, (stop - 1) // width + 1):
        start = row * width
        left = max(0, first - start - 1)
        right = min(width, stop - start + 1)
        for source in range(max(0, row - 1), min(height, row + 2)):
            yield source * width + left, source * width + right


def winograd_slab_pixels(height, width, first, stop):
    """Source pixel spans of contiguous complete 2x2 output tiles."""
    assert width % 2 == 0 and first % (2 * width) == stop % (2 * width) == 0
    for row in range(first // width, stop // width, 2):
        yield max(0, row - 1) * width, min(height, row + 3) * width


def transactions(pixels, code_bits, header_bits, code_lines, beat):
    quantum = 8 * beat
    return union((base + lower * cell // quantum, base + ceiling(upper * cell, quantum))
                 for lower, upper in pixels for cell, base in ((code_bits, 0), (header_bits, code_lines)))


@cache
def footprint(channels, height, width, bits, beat, batch):
    """Cold lines and successive-batch reusable lines for one frame."""
    code_bits = channels * bits
    header_bits = 12 * (channels // gcd(channels, 128))
    pixels = height * width
    code_lines = ceiling(pixels * code_bits, 8 * beat)
    whole = code_lines + ceiling(pixels * header_bits, 8 * beat)
    requests = []
    shared_slabs = height % 2 == width % 2 == 0 and batch % (2 * width) == 0
    for first in range(0, pixels, batch):
        stop = min(first + batch, pixels)
        spans = union(raster_pixels(height, width, first, stop))
        if shared_slabs:
            assert spans == union(winograd_slab_pixels(height, width, first, stop))
        requests.append(transactions(spans, code_bits, header_bits, code_lines, beat))
    assert union(interval for batch_lines in requests for interval in batch_lines) == [(0, whole)]
    sizes = [count(lines) for lines in requests]
    overlaps = [left_size + right_size - count(union(left + right))
                for left, right, left_size, right_size in zip(requests[:-1], requests[1:], sizes[:-1], sizes[1:], strict=True)]
    # A line's uses have one uninterrupted run exactly when these quantities agree.
    # In that case holding it to the next batch saves one fetch for one boundary slot.
    assert sum(overlaps) == sum(sizes) - whole
    aligned_rows = all(width * cell % (8 * beat) == 0 for cell in (code_bits, header_bits))
    if shared_slabs and aligned_rows:
        assert all(overlap * height == 2 * whole for overlap in overlaps)
    return dict(cold=whole, batch_lines=sizes, no_carry=sum(sizes), carry=overlaps, common_slabs=shared_slabs,
                aligned_rows=aligned_rows)


class RecordedReads(PackedBudget):
    """Preserve the old eviction policy and expose identities requested from backing."""

    def __init__(self, capacity, rule, future):
        super().__init__(capacity, rule, future)
        self.visits = []

    def receive(self, required, sizes):
        super().receive(required, sizes)
        self.visits.append(tuple(frame for frame in required if frame in self.external))


def source_batches(visits, frames, bits, native_batch):
    for beat, order in product((64, 256), ("native", "two-rows", "eight-rows")):
        batches = []
        for visitors in visits:
            if not visitors:
                continue
            channels, height, width = frames[visitors[0]]
            assert all(frames[frame] == (channels, height, width) for frame in visitors)
            batch = native_batch if order == "native" else width * (2 if order == "two-rows" else 8)
            profile = footprint(channels, height, width, bits, beat, batch)
            batches.append((len(visitors), height * width, batch, profile))
        yield f"{beat}/{order}", beat, batches


def summarize(visits, frames, bits, native_batch):
    for key, beat, batches in source_batches(visits, frames, bits, native_batch):
        totals = Counter()
        for nframes, _, _, profile in batches:
            overlaps = [overlap * nframes for overlap in profile["carry"]]
            cold_lines = profile["cold"] * nframes
            totals.update(read_calls=1, frames=nframes, cold_bytes=cold_lines * beat,
                          common_slab_read_calls=int(profile["common_slabs"]),
                          aligned_row_read_calls=int(profile["aligned_rows"]))
            totals["peak_carry_for_cold_bytes"] = max(totals["peak_carry_for_cold_bytes"], max(overlaps, default=0) * beat)
            for capacity in (0, 4096, 16384, 65536, 131072):
                extra_lines = sum(max(0, overlap - capacity // beat) for overlap in overlaps)
                totals[f"read_bytes_carry_{capacity}"] += (cold_lines + extra_lines) * beat
        yield key, totals


def controls():
    cases = 0
    for height, width in product((2, 4, 6), repeat=2):
        for first in range(0, height * width, 2 * width):
            stop = min(first + 2 * width, height * width)
            literal = {(y + dy) * width + x + dx for y, x in (divmod(p, width) for p in range(first, stop))
                       for dy, dx in product((-1, 0, 1), repeat=2)
                       if 0 <= y + dy < height and 0 <= x + dx < width}
            forward = {(y + dy) * width + x + dx for y, x in (divmod(p, width) for p in range(first, stop, 2))
                       for dy, dx in product((-1, 0, 1, 2), repeat=2)
                       if 0 <= y + dy < height and 0 <= x + dx < width and y % 2 == 0}
            assert literal == forward
            for generator in (raster_pixels, winograd_slab_pixels):
                assert literal == set().union(*(range(a, b) for a, b in generator(height, width, first, stop)))
            for channels, bits, beat in product((32, 128, 192), (4, 6), (64, 256)):
                code_width = channels * bits
                header_width = 12 * (channels // gcd(channels, 128))
                code_lines = ceiling(height * width * code_width, beat * 8)
                packed = transactions(union(raster_pixels(height, width, first, stop)),
                                      code_width, header_width, code_lines, beat)
                literal_lines = set()
                for pixel in literal:
                    for stride, base in ((code_width, 0), (header_width, code_lines)):
                        for byte in range(pixel * stride // 8, ceiling((pixel + 1) * stride, 8)):
                            literal_lines.add(base + byte // beat)
                assert literal_lines == set().union(*(range(a, b) for a, b in packed))
                cases += 1
    return cases


def parent_evidence():
    manifest = json.loads((PARENT / "index.json").read_bytes())
    capsule = PARENT / "evidence.zip"
    identity, = [v for v in manifest["files"] if v["archive"] == capsule.name]
    data = capsule.read_bytes()
    assert len(data) == identity["bytes"] and sha256(data).hexdigest() == identity["sha256"]
    with ZipFile(capsule) as archive:
        return manifest["run"], json.loads(gzip.decompress(archive.read("report.json.gz")))


def archived_reads():
    trace, _ = load_report(GRAPH, TRACE)
    parent_run, parent = parent_evidence()
    for bits in (4, 6):
        report, case, _ = read_case("vtest", bits, True)
        settings = report["settings"]
        native_batch = settings["tile_batch"]
        assert settings["source_header_format"] == "class12" and settings["producer_maximum_group"] == 128
        assert settings["activation_bits"] == [8] and settings["headroom_minimum"] is None
        layers = {"decoder." + layer for layer in case["encoded_history_state"]["layers"]}
        traced, ownership = trace_frames(trace, layers)
        assert ownership == parent["ownership"]
        assert all(row["shape"][3:] == row["output"][3:] and len(row["history"]) <= 2 for row in traced.values())
        frames = {frame: (row["shape"][1], *row["shape"][3:])
                  for row in traced.values() for frame in row["current"]}
        budgets = {}

        def capture(capacity, order, future):
            simulator = RecordedReads(capacity, order, future)
            budgets[f"{capacity // 2**20}/{order}"] = simulator
            return simulator

        baseline = parent["records"][f"vtest/{bits}"]
        replay = timeline(case, traced, bits, baseline["expanded_carrier_extent_sum"], make_budget=capture)
        assert baseline == replay
        for key, budget in budgets.items():
            yield parent_run, native_batch, bits, key, budget.visits, frames, baseline["backing"][key]


def experiment():
    records = {}
    seen_shapes = set()
    for parent_run, native_batch, bits, key, visits, frames, backing in archived_reads():
        seen_shapes.update(frames.values())
        profiles = dict(summarize(visits, frames, bits, native_batch))
        for profile in profiles.values():
            assert profile["cold_bytes"] >= backing["external_read_bytes"]
        records[f"{bits}/{key}"] = {"backing": backing, "profiles": profiles}
    return dict(parent_run=parent_run, native_batch=native_batch, controls=controls(),
                shapes=sorted(seen_shapes), records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path.cwd() / "results")
    result = experiment()
    payload = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f"Verified {result['controls']} controls and traffic in {len(result['records'])} cache cases.")


if __name__ == "__main__":
    main()
