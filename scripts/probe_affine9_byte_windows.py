"""Count exact byte-window opportunities on current uniform affine9 grids.

No model parameters, receiving products or new tensors are captured. Preserve
the original span/511 source grids, including CUDA preparation padding hashes,
but count only valid source rows/channels. The arbitrary-center oracle is
offline opportunity bounding, never proposed as a free runtime controller.
"""

import argparse
import hashlib
from pathlib import Path
import resource

import numpy as np

from affine9_byte_windows import recode, select
from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from fine_center_oracle import admit
from fp32_affine_range import encode as encode_fp32
from frozen_affine9_sources import ltx_sources, sana_sources
from unsigned_affine9 import encode

ROOT = Path(__file__).resolve().parents[1]
ARITHMETIC = {"reference": "a9", "fp32": "a9-fp32-valid-mean"}
SOURCES = (
    Path(__file__).name,
    "affine9_byte_windows.py",
    "fine_center_oracle.py",
    "frozen_affine9_sources.py",
    "unsigned_affine9.py",
    "post_affine_control.py",
    "producer_affine_quant.py",
    "one_sided_post_precision.py",
    "winograd_precision_control.py",
    "fp32_affine_range.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def add(total, values):
    for key, value in values.items():
        if type(value) is int:
            total[key] = total.get(key, 0) + value


def analyze(values, previous, arithmetic):
    assert values.dtype == np.float32 and values.ndim == 2
    assert np.isfinite(values).all() and not np.any(values.view(np.uint32) & 65535)
    old = {
        o["limit"]: o
        for o in previous["outputs"]
        if o["mode"] == ARITHMETIC[arithmetic]
    }
    assert set(old) == {0, 1, 2, 4}
    assert old[0]["input_shape"] == list(values.shape)
    panels = (old[0]["output_shape"][1] + 127) // 128
    fingerprint = hashlib.sha256()
    contexts = []
    totals = {str(limit): dict(baseline={}, candidate={}, oracle={}) for limit in old}
    for first_m in range(0, len(values), 128):
        valid_m = min(128, len(values) - first_m)
        host_m = max(32, (valid_m + 15) // 16 * 16)
        for first_k in range(0, values.shape[1], 256):
            valid_k = min(256, values.shape[1] - first_k)
            chunk = np.zeros((1, host_m, 256), np.float32)
            chunk[0, :valid_m, :valid_k] = values[
                first_m : first_m + valid_m, first_k : first_k + valid_k
            ]
            source = (
                encode(chunk)
                if arithmetic == "reference"
                else encode_fp32(chunk, bits=9)[0]
            )
            for item in (source.codes, source.steps, source.centers):
                fingerprint.update(np.ascontiguousarray(item).tobytes())
            codes = source.codes[0, :valid_m, :valid_k]
            oracle = admit((codes - 256)[None])
            controls = []
            for limit in (0, 1, 2, 4):
                result = select(codes, limit=limit, panels=panels)
                recode(codes, np.asarray(result["formats"], np.uint8))
                original = np.asarray(result["original_degree"])
                candidate = np.asarray(result["selected_degree"])
                possible = oracle.degrees[0] <= limit
                assert np.all(possible | (candidate > limit))
                bound = dict(
                    dense_high_vectors=int(np.count_nonzero(~possible)) * panels,
                    further_elidable_high_vectors=int(
                        np.count_nonzero(possible & (candidate > limit))
                    )
                    * panels,
                    additional_dense_rows_over_baseline=int(
                        np.count_nonzero(possible & (original > limit))
                    ),
                )
                add(totals[str(limit)]["baseline"], result["baseline"])
                add(totals[str(limit)]["candidate"], result["candidate"])
                add(totals[str(limit)]["oracle"], bound)
                controls.append(dict(**result, oracle=bound))
            contexts.append(
                dict(
                    first_row=first_m,
                    first_channel=first_k,
                    valid_rows=valid_m,
                    valid_k=valid_k,
                    host_rows=host_m,
                    source_codes=array_identity(codes),
                    source_steps=array_identity(source.steps[0, :valid_m]),
                    original_high_degree=np.count_nonzero(
                        codes >= 256, axis=1
                    ).tolist(),
                    middle_high_degree=np.count_nonzero(
                        (codes < 128) | (codes >= 384), axis=1
                    ).tolist(),
                    oracle_degree=oracle.degrees[0].tolist(),
                    oracle_center=oracle.centers[0].tolist(),
                    controls=controls,
                )
            )
    identity = fingerprint.hexdigest()
    assert all(o["source_grid_sha256"] == identity for o in old.values())
    for limit, expected in old.items():
        before = expected["receiver_work"]["products"]
        actual = totals[str(limit)]["baseline"]
        for current, historical in [
            ("low_array_vectors", "logical_low_array_vectors"),
            ("high_array_vectors", "logical_high_array_vectors"),
            ("sparse_weight_row_reads", "sparse_weight_row_reads"),
        ]:
            assert actual[current] == before[historical], (arithmetic, limit, current)
    return dict(
        arithmetic=arithmetic,
        historical_mode=ARITHMETIC[arithmetic],
        input_shape=list(values.shape),
        output_panels=panels,
        source_grid_sha256=identity,
        all_historical_source_grids_and_baseline_counts_match=True,
        contexts=contexts,
        totals=totals,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--capture", type=Path, default=Path("results/sana-projection-capture-20261202")
    )
    p.add_argument(
        "--sana-frozen",
        type=Path,
        default=Path("results/fused-center-sana-receivers-20261208/report.json"),
    )
    p.add_argument(
        "--receiver",
        type=Path,
        default=Path("results/high-fifo-real-receiver-20261207/report.json"),
    )
    p.add_argument(
        "--native-parent",
        type=Path,
        default=Path("results/ltx-portable-native-projections-v2-20261202"),
    )
    p.add_argument(
        "--ltx-frozen",
        type=Path,
        default=Path("results/fused-center-ltx-receivers-20261208/report.json"),
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    a.output.resolve().relative_to(ROOT / "results")
    a.output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="running",
        **provenance,
        calls=[],
        groups={},
        parent_sha256={
            str(path): digest(path)
            for path in (
                a.capture / "report.json",
                a.sana_frozen,
                a.receiver,
                a.native_parent / "report.json",
                a.ltx_frozen,
            )
        },
        model_parameter_payload_bytes_read=0,
        limitations=[
            "Known exact recoding on unchanged current affine9 grids, not a new quantization identity or full neural trajectory.",
            "Only frozen native sources; no receiving product executes or selects a mode. Oracle sorting is offline only.",
            "Matrix/weight-row counts, signed descriptors and source observations are separate resources, not cycles or physical energy.",
            "All LOW rows remain charged; no extra whole-LOW zero gating advantage is assumed.",
            "Extra selector/index-sign/counter bits are proposed payloads, not an implemented packed layout or buffer/port proof.",
            "Floating-mean modes need a separate exact integer SUMW restoration before scaling, which this source count does not price as free.",
        ],
    )
    readers = (
        sana_sources(ROOT, a.capture, a.sana_frozen),
        ltx_sources(ROOT, a.receiver, a.native_parent, a.ltx_frozen),
    )
    for reader in readers:
        for tags, values, previous in reader:
            cases = [analyze(values, previous, arithmetic) for arithmetic in ARITHMETIC]
            result["calls"].append(dict(**tags, outputs=cases))
            for case in cases:
                key = f"{tags['network']}/{tags['operation']}/{case['arithmetic']}"
                group = result["groups"].setdefault(
                    key,
                    dict(
                        calls=0,
                        contexts=0,
                        source_values=0,
                        totals={
                            str(k): dict(baseline={}, candidate={}, oracle={})
                            for k in (0, 1, 2, 4)
                        },
                    ),
                )
                group["calls"] += 1
                group["contexts"] += len(case["contexts"])
                group["source_values"] += values.size
                for limit, data in case["totals"].items():
                    for kind in data:
                        add(group["totals"][limit][kind], data[kind])
            print(
                "BYTE_WINDOW_SOURCE",
                len(result["calls"]),
                tags["network"],
                tags["operation"],
                flush=True,
            )
            if len(result["calls"]) % 8 == 0:
                save_report(a.output / "report.json", result)
    assert len(result["calls"]) == 68
    result.update(
        status="complete",
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(a.output / "report.json", result)


if __name__ == "__main__":
    main()
