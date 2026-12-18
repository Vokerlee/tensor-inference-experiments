"""Price refill capacity and shared-port service with immutable representations."""

import argparse
from collections import defaultdict
import gzip
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PANEL_BYTES = 256
SIZES = {"bf16": 256, "int8": 130, "int4": 66, "e4m3": 130}
PORTS = ((32, 16), (32, 32), (64, 32))
CAPS = (1536, 2048)
WORKSPACES = (0, 256)


def archived_rows(directory, digest):
    path = ROOT / directory / "evidence.zip"
    assert sha256(path.read_bytes()).hexdigest() == digest
    with ZipFile(path) as archive:
        return json.loads(gzip.decompress(archive.read("report.json.gz")))["data"]


def read_order(count, cold, local_first):
    order = range(count)
    return sorted(order, key=cold.__contains__) if local_first else order


def read_peak(sizes, cold, local_first, scratch):
    live = sum(size for index, size in enumerate(sizes) if index not in cold)
    peak = live
    for index in read_order(len(sizes), cold, local_first):
        size = sizes[index]
        if index in cold:
            peak = max(peak, live + size + scratch)
        else:
            peak = max(peak, live + scratch)
            live -= size
    assert live == 0
    return peak


def repair(sizes, cold, local_first, scratch, cap):
    original = read_peak(sizes, cold, local_first, scratch)
    if original <= cap:
        return original, cold
    local = [index for index in range(len(sizes)) if index not in cold]
    best = None
    for count in range(1, len(local) + 1):
        for extra in combinations(local, count):
            footprint = sum(sizes[index] for index in extra)
            key = (footprint, count, extra)
            if best is not None and key >= best[0]:
                continue
            trial = cold.union(extra)
            if read_peak(sizes, trial, local_first, scratch) <= cap:
                best = (key, trial)
    assert best is not None
    return original, best[1]


@lru_cache(maxsize=32)
def raw_placement(order, cap, scratch):
    """Minimum immutable spill for fixed BF16 on both passes."""
    count = len(order)
    all_indices = set(range(count))
    for retained in range(min(count, cap // PANEL_BYTES), -1, -1):
        for local in combinations(range(count), retained):
            cold = all_indices.difference(local)
            live = peak = 0
            for index in order:
                peak = max(peak, live + PANEL_BYTES)
                if index not in cold:
                    live += PANEL_BYTES
            if peak <= cap and read_peak([PANEL_BYTES] * count, cold, False, scratch) <= cap:
                return peak, frozenset(cold)
    raise ValueError("The fixed raw route cannot fit a single record")


def service(sizes, cold, local_rate, backing_rate):
    local = backing = 0
    for index, size in enumerate(sizes):
        raw_ticks = (PANEL_BYTES + local_rate - 1) // local_rate
        packed_ticks = (size + local_rate - 1) // local_rate
        local += 2 * raw_ticks + packed_ticks  # Land raw, consume packed, emit output.
        if size < PANEL_BYTES:
            local += raw_ticks + packed_ticks  # Read source and store encoded.
        if index in cold:
            local += 2 * packed_ticks
            backing += 2 * ((size + backing_rate - 1) // backing_rate)
    return local + backing, max(local, backing)


def checks():
    sizes = [4, 8, 8]
    assert read_peak(sizes, {0}, False, 0) == 20
    assert read_peak(sizes, {0}, True, 0) == 16
    assert repair(sizes, {0}, False, 0, 16) == (20, {0, 1})
    assert repair(sizes, {0}, True, 2, 16) == (18, {0, 1})
    assert raw_placement((0, 1, 2), 512, 0) == (512, {1})
    assert raw_placement((2, 1, 0), 512, 0) == (512, {2})
    assert service([66], {0}, 32, 16) == (46, 36)
    assert service([256], set(), 32, 16) == (24, 24)


def study():
    checks()
    carriers = archived_rows(
        "2026-12-18-sana-single-panel-and-centered-receiver",
        "834e8144fa7053a6da6bdef5540ceeb1b6ef3149ae60f5669f7479f4ba695d52",
    )
    evictions = archived_rows(
        "2026-12-18-sana-cap-aware-retention",
        "b1be4852514481776695678e3aa560782ea09ed63284cc54c159d1242789c45f",
    )
    stats = defaultdict(lambda: defaultdict(int))
    data = []
    for carrier, eviction in zip(carriers, evictions, strict=True):
        assert (carrier["call"], carrier["row"]) == (eviction["call"], eviction["row"])
        chosen = carrier["records"]["fixed3"]["mixed"]
        sizes = [SIZES[mode] for mode in chosen["modes"]]
        count = len(sizes)
        raw = [PANEL_BYTES] * count
        assert chosen["cost"] == sum(sizes)
        evidence = {}
        for cap in CAPS:
            saved = eviction["evidence"][f"fixed3/{cap}"]
            cold = set(saved["subset_evicted"])
            assert saved["subset_spill"] == sum(sizes[index] for index in cold)
            for scratch in WORKSPACES:
                raw_peak, raw_cold = raw_placement(tuple(chosen["order"]), cap, scratch)
                raw_read = read_peak(raw, raw_cold, False, scratch)
                assert raw_read <= cap
                for local_first in (False, True):
                    read_before, repaired = repair(sizes, cold, local_first, scratch, cap)
                    peak = max(saved["subset_peak"], read_peak(sizes, repaired, local_first, scratch))
                    assert peak <= cap
                    spill = sum(sizes[index] for index in repaired)
                    assert spill >= saved["subset_spill"]
                    key = f"{cap}/{scratch}/{'local' if local_first else 'canonical'}"
                    item = stats[key]
                    item["rows"] += 1
                    item["needs_repair"] += read_before > cap
                    item["worst_read_before"] = max(item["worst_read_before"], read_before)
                    item["worst_peak"] = max(item["worst_peak"], peak)
                    item["roundtrip"] += 2 * spill
                    item["raw_roundtrip"] += 2 * PANEL_BYTES * len(raw_cold)
                    evidence[key] = (read_before, peak, sorted(repaired), max(raw_peak, raw_read))
                    for local_rate, backing_rate in PORTS:
                        tag = f"{local_rate}/{backing_rate}"
                        actual, optimistic = service(sizes, repaired, local_rate, backing_rate)
                        fixed, fixed_optimistic = service(raw, raw_cold, local_rate, backing_rate)
                        item[f"serial_{tag}"] += actual
                        item[f"fixed_serial_{tag}"] += fixed
                        item[f"overlap_floor_{tag}"] += optimistic
                        item[f"fixed_overlap_floor_{tag}"] += fixed_optimistic
                        item[f"rows_faster_{tag}"] += actual < fixed
        data.append(dict(call=carrier["call"], row=carrier["row"], cases=evidence))
    assert len(data) == 896
    return dict(summary=stats, data=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = study()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    encoded = json.dumps(result, separators=(",", ":"), sort_keys=True).encode()
    args.output.write_bytes(gzip.compress(encoded, mtime=0))
    print("TOTALS", json.dumps(result["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
