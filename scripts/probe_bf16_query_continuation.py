"""Price a counted small-tail continuation for half-range late INT8 queries.

This is a numerical/cost gate, not a serialized sidecar implementation. The
base eleven-bit window is implemented separately. Additional masks/bytes and
dense row-relative indexes are charged explicitly. Model inputs are frozen.
"""

import argparse
from itertools import chain
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from bf16_query_window import as_float32, divided_integer_codes, encode
from experiment_evidence import save_report, source_provenance
from frozen_affine9_sources import ltx_sources, sana_sources
from probe_bf16_query_window import source_segments


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name, "bf16_query_window.py", "probe_bf16_query_window.py",
    "bf16_storage_controls.py", "frozen_affine9_sources.py",
    "array_evidence_audit.py", "experiment_evidence.py",
)


def analyze(values, size):
    assert values.dtype == np.float32
    assert np.all((values.view(np.uint32) & 65535) == 0)
    rows = len(values)
    words = (values.view(np.uint32) >> 16).astype(np.uint16).reshape(-1, size)
    magnitude = words & 0x7FFF
    stored = encode(words)
    decoded = stored.decode_words()
    upper = np.maximum(stored.maximum_words.astype(np.int32) - 1023, 0)
    lower = np.maximum(stored.maximum_words.astype(np.int32) - 1151, 0)
    extra = (magnitude > lower[..., None]) & (magnitude <= upper[..., None])
    zero_count = np.count_nonzero(decoded == 0, axis=-1).astype(np.int32)
    extra_count = np.count_nonzero(extra, axis=-1).astype(np.int32)
    # Header's unused sign bit can declare an empty/nonempty extension.
    sidecar = np.where(extra_count != 0, (zero_count + 7) // 8 + extra_count, 0)
    refined = np.where(extra, words, decoded).astype(np.uint16)
    assert np.array_equal(refined[magnitude > lower[..., None]],
                          words[magnitude > lower[..., None]])
    # An additional tail byte holds sign plus a seven-bit position in128 words.
    byte = ((words >> 8) & 128) | np.maximum(magnitude.astype(np.int32) - lower[..., None] - 1, 0)
    assert np.all((byte[extra] >= 0) & (byte[extra] <= 255))
    restored_extra = ((byte & 127) + lower[..., None] + 1) | ((byte & 128) << 8)
    np.testing.assert_array_equal(restored_extra[extra].astype(np.uint16), words[extra])
    # Separate segments retain valid cells within rows; each row's sidecar arena
    # must fit a uint16 offset. A row base pointer is also charged below.
    row_sidecar = sidecar.reshape(rows, -1).sum(axis=-1, dtype=np.int64)
    assert np.all(row_sidecar <= 65535)
    maximum = as_float32(stored.maximum_words)
    changes = {}
    arrays = dict(maximum_word=stored.maximum_words, zero_count=zero_count,
                  extra_count=extra_count, sidecar_bytes=sidecar.astype(np.int32))
    for bits in (4, 8):
        scale = np.float32(np.float32(0.5) * maximum / np.float32((1 << (bits - 1)) - 1))
        reference = divided_integer_codes(words, scale, bits)
        base_codes = divided_integer_codes(decoded, scale, bits)
        extended_codes = divided_integer_codes(refined, scale, bits)
        assert np.array_equal(reference, extended_codes)
        difference = np.count_nonzero(base_codes != reference, axis=-1).astype(np.int32)
        arrays[f"clipped_a{bits}_base_changes"] = difference
        changes[str(bits)] = dict(scalar_queries=int(words.size),
                                 base_mismatches=int(difference.sum()),
                                 extended_mismatches=0)
    base_bytes = stored.logical_bytes
    active = extra_count != 0
    active_rows = np.any(active.reshape(rows, -1), axis=-1)
    totals = dict(
        base_bytes=base_bytes, uniform_twelve_bit_bytes=2 * len(words) + words.size * 12 // 8,
        sequential_storage_bytes=base_bytes + int(sidecar.sum()),
        indexed_storage_bytes=base_bytes + int(sidecar.sum()) + 2 * len(words) + 4 * rows,
        coarse_read_bytes=base_bytes,
        fine_read_bytes=base_bytes + int(sidecar.sum()) + 2 * int(active.sum()) + 4 * int(active_rows.sum()),
        sidecar_payload_bytes=int(sidecar.sum()),
        index_storage_bytes=2 * len(words) + 4 * rows,
    )
    return arrays, dict(cell_size=size, cells=len(words), values=int(words.size),
                        active_cells=int(active.sum()), extra_values=int(extra_count.sum()),
                        zero_values=int(zero_count.sum()), row_arena_maximum=int(row_sidecar.max()),
                        totals=totals, clipped_queries=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    capture = ROOT / "results/sana-projection-capture-20261202"
    sana_frozen = ROOT / "results/fused-center-sana-receivers-20261208/report.json"
    receiver = ROOT / "results/high-fifo-real-receiver-20261207/report.json"
    native_parent = ROOT / "results/ltx-portable-native-projections-v2-20261202"
    ltx_frozen = ROOT / "results/fused-center-ltx-receivers-20261208/report.json"
    result = dict(status="running", **provenance, calls=[], aggregates={},
                  limitations=[
                      "Counted sidecars, not an implemented packed stream, hardware schedule or an energy measurement.",
                      "Full/tail segments price separate row arenas and bases; a fused layout could share their row base but is not assumed.",
                      "INT4 and INT8 half-range clipping are forced diagnostic queries, not a selected clipping policy or quality result.",
                      "Unused payload bits and uint16 offsets have explicit contracts; actual bank transactions, queues and encoder costs remain.",
                      "Source moments/raw consumers still need additional information or a raw fallback.",
                  ])
    readers = chain(sana_sources(ROOT, capture, sana_frozen),
                    ltx_sources(ROOT, receiver, native_parent, ltx_frozen))
    for index, (tags, values, _) in enumerate(readers):
        call = dict(**tags, shape=list(values.shape), cases=[])
        for nominal in (32, 256):
            key = f"{tags['network']}/{tags['operation']}/g{nominal}"
            total = result["aggregates"].setdefault(key, dict(calls=0, values=0, cells=0, totals={}, queries={}))
            total["calls"] += 1
            for size, segment in source_segments(values, nominal):
                arrays, summary = analyze(segment, size)
                name = f"call{index:03d}-g{nominal}-n{size}.npz"
                np.savez_compressed(args.output / name, **arrays)
                summary.update(nominal_cell_size=nominal, arrays=name,
                               arrays_sha256=digest(args.output / name))
                call["cases"].append(summary)
                for field in ("values", "cells"):
                    total[field] += summary[field]
                for field, number in summary["totals"].items():
                    total["totals"][field] = total["totals"].get(field, 0) + number
                for bits, observation in summary["clipped_queries"].items():
                    group = total["queries"].setdefault(bits, dict(scalar_queries=0, base_mismatches=0, extended_mismatches=0))
                    for field, number in observation.items():
                        group[field] += number
        result["calls"].append(call)
        save_report(args.output / "report.json", result)
    assert len(result["calls"]) == 68
    result["status"] = "complete"
    save_report(args.output / "report.json", result)
    print(json.dumps(result["aggregates"], indent=2), flush=True)


if __name__ == "__main__":
    main()
