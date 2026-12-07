"""Test fixed-affine9 HIGH reuse on contiguous native rows and sampled controls.

Reset retained state at every CFG batch, K256 group and declared M tile.
Only source execution work is counted; no energy, latency or task-quality
estimate is inferred from this screen.
"""

import argparse
import gzip
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from binary_high_state import DENSE, DELTA, SPARSE, ZERO, prepare
from experiment_evidence import complete_report, save_report, source_provenance
from unsigned_affine9 import encode

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "binary_high_state.py",
    "unsigned_affine9.py",
    "post_affine_control.py",
    "producer_affine_quant.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def contexts(high, tile, *, sampled=False):
    """Yield batch/K/tile rows; never carry state across a batch or K group."""
    if high.ndim != 4 or high.dtype != np.uint8 or tile not in (4, 16, 32, 64, 128):
        raise ValueError("binary batch/token/Kgroup/K input and declared M tile required")
    selected = np.rint(np.linspace(0, high.shape[0] * high.shape[1] - 1, 4)).astype(int)
    for batch in range(high.shape[0]):
        indices = selected[selected // high.shape[1] == batch] % high.shape[1] if sampled else np.arange(high.shape[1])
        for group in range(high.shape[2]):
            for start in range(0, len(indices), tile):
                rows = indices[start:start + tile]
                yield batch, group, rows, high[batch, rows, group]


def check_schedule(schedule, raw, *, live):
    """Rebuild each mask and independently check the bounded direct/delta choice."""
    previous = None
    for row, (route, updates) in enumerate(zip(schedule.routes, schedule.updates, strict=True)):
        effective = raw[row].astype(np.int16) - int(schedule.complements[row])
        np.testing.assert_array_equal(effective, schedule.high[row])
        degree = int(np.count_nonzero(effective))
        expected = ZERO if not degree else SPARSE if degree <= 4 else DENSE
        delta = None if previous is None else effective - previous
        if live and degree and delta is not None and np.count_nonzero(delta) < degree and np.count_nonzero(delta) <= 4:
            expected = DELTA
        assert int(route) == expected
        if expected in (SPARSE, DELTA):
            vector = delta if expected == DELTA else effective
            independent = tuple((int(k), int(vector[k])) for k in np.flatnonzero(vector))
            assert independent == updates
            rebuilt = previous.copy() if expected == DELTA else np.zeros_like(effective)
            for k, sign in updates:
                rebuilt[k] += sign
            np.testing.assert_array_equal(rebuilt, effective)
        else:
            assert not updates
        if degree:
            previous = effective.copy()


def observe(values, *, tile, sampled=False):
    if values.dtype != np.float32 or values.ndim != 3 or values.shape[-1] % 256:
        raise ValueError("native batch/token/channel FP32 operand with complete K256 groups required")
    batch, tokens, width = values.shape
    source = encode(values.reshape(batch, tokens, width // 256, 256).transpose(0, 2, 1, 3).reshape(-1, tokens, 256))
    codes = source.codes.reshape(batch, width // 256, tokens, 256).transpose(0, 2, 1, 3)
    centers = source.centers.reshape(batch, width // 256, tokens).transpose(0, 2, 1)
    high = (codes >> 8).astype(np.uint8)
    cases = []
    for complement, live in ((False, False), (False, True), (True, False), (True, True)):
        total = {}
        groups = []
        for b, k, rows, raw in contexts(high, tile, sampled=sampled):
            schedule = prepare(raw, tail_complement=complement, live=live)
            check_schedule(schedule, raw, live=live)
            stats = dict(schedule.statistics)
            stats["low_vectors"] = int(np.any((codes[b, rows, k] & 255) != 0, axis=-1).sum())
            original = centers[b, rows, k].astype(np.int32)
            shifted = original + 256 * schedule.complements.astype(np.int32)
            stats["original_offset_rows"] = int(np.count_nonzero(original))
            stats["offset_rows"] = int(np.count_nonzero(shifted))
            stats["added_offset_rows"] = int(np.count_nonzero((original == 0) & (shifted != 0)))
            stats["removed_offset_rows"] = int(np.count_nonzero((original != 0) & (shifted == 0)))
            stats["array_vectors"] = stats["low_vectors"] + stats["dense_vectors"]
            histogram = np.bincount(np.count_nonzero(raw[1:] != raw[:-1], axis=-1), minlength=257)
            groups.append(dict(batch=b, k_group=k, first_row=int(rows[0]), row_count=len(rows), adjacent_high_distance=histogram.tolist(), statistics=stats))
            for key, value in stats.items():
                total[key] = max(total.get(key, 0), value) if key.startswith(("maximum", "minimum")) else total.get(key, 0) + value
        cases.append(dict(tail_complement=complement, live=live, statistics=total, groups=groups))
    return dict(tile=tile, sampled=sampled, source_identity=array_identity(values), cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", scope=__doc__, **provenance, parents=[], entries=[])
    target = args.output / "report.json"
    seen = set()
    for directory in args.source:
        parent = complete_report(directory)
        report["parents"].append(dict(directory=str(directory), report_sha256=digest(directory / "report.json")))
        for call in parent["calls"]:
            key = (call["step"], call["block"], call["operation"])
            if key in seen or not call["anchors_match_bytes"]:
                raise ValueError("source keys must be unique and anchored to native values")
            seen.add(key)
            path = directory / call["arrays"]
            if digest(path) != call["arrays_sha256"]:
                raise ValueError("consecutive native source archive changed")
            with np.load(path) as data:
                bits = data["bf16_bits"]
                if array_identity(bits) != call["bf16_bits_identity"]:
                    raise ValueError("BF16 source identity differs")
                values = (bits.astype(np.uint32) << 16).view(np.float32)
            controls = []
            for tile, sampled in ((4, True), (16, False), (32, False), (64, False), (128, False)):
                result = observe(values, tile=tile, sampled=sampled)
                filename = f"entry{len(report['entries']):02d}-m{tile}-sampled{int(sampled)}.json.gz"
                with gzip.open(args.output / filename, "wt", encoding="utf-8") as stream:
                    json.dump(result, stream, allow_nan=False, separators=(",", ":"))
                controls.append(dict(
                    tile=tile, sampled=sampled,
                    source_identity=result["source_identity"],
                    details=filename, details_sha256=digest(args.output / filename),
                    cases=[{key: case[key] for key in ("tail_complement", "live", "statistics")} for case in result["cases"]],
                ))
                del result
            report["entries"].append(dict(step=key[0], block=key[1], operation=key[2], arrays_sha256=call["arrays_sha256"], controls=controls))
            save_report(target, report)
            print("SCREEN", *key, flush=True)
    report.update(status="complete", maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save_report(target, report)


if __name__ == "__main__":
    main()
