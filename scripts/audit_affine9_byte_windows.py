"""Independent histogram audit and wider-threshold opportunity controls.

Shares only trusted input readers/current encoders. Does not import candidate
selection, recoding or the fifteen-extreme oracle. Exhausts all 257 useful byte
windows offline and preserves source hashes before comparing count frontiers.
"""

import argparse
import hashlib
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from byte_window_histogram import histogram, choose
from experiment_evidence import source_provenance, save_report
from fp32_affine_range import encode as encode_fp32
from frozen_affine9_sources import sana_sources, ltx_sources
from unsigned_affine9 import encode

ROOT = Path(__file__).resolve().parents[1]
LIMITS = (0, 1, 2, 4, 8, 16, 32, 64)
FAMILIES = ("binary", "middle", "header", "oracle")


def contexts(values, arithmetic):
    for first_m in range(0, len(values), 128):
        m = min(128, len(values) - first_m)
        host = max(32, (m + 15) // 16 * 16)
        for first_k in range(0, values.shape[1], 256):
            k = min(256, values.shape[1] - first_k)
            chunk = np.zeros((1, host, 256), np.float32)
            chunk[0, :m, :k] = values[first_m : first_m + m, first_k : first_k + k]
            source = (
                encode(chunk)
                if arithmetic == "reference"
                else encode_fp32(chunk, bits=9)[0]
            )
            yield source, m, k


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screen", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "byte_window_histogram.py",
            "frozen_affine9_sources.py",
            "unsigned_affine9.py",
            "fp32_affine_range.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    screen = json.loads(a.screen.read_text())
    assert screen["status"] == "complete"
    readers = (
        sana_sources(
            ROOT,
            ROOT / "results/sana-projection-capture-20261202",
            ROOT / "results/fused-center-sana-receivers-20261208/report.json",
        ),
        ltx_sources(
            ROOT,
            ROOT / "results/high-fifo-real-receiver-20261207/report.json",
            ROOT / "results/ltx-portable-native-projections-v2-20261202",
            ROOT / "results/fused-center-ltx-receivers-20261208/report.json",
        ),
    )
    result = dict(
        status="running",
        **provenance,
        parent_sha256=digest(a.screen),
        groups={},
        calls_checked=0,
        source_contexts_checked=0,
        controls_checked=0,
        limitations=[
            "Histogram/count audit independent of candidate/oracle implementations; source readers and encoders are shared and historical source hashes bind their values.",
            "Extended limits beyond4 and zero-point-derived windows are hypothetical action controls, not implemented receiver instructions.",
            "Oracle exhausts useful byte windows offline; its controller/descriptor costs are not a free hardware proposal.",
            "Nonzero-center gating is symmetrically assumed for all cost controls; the current reference may still execute zero center operations.",
            "Floating-offset controls retain their original floating correction and pay integer restoration for shifted windows.",
            "No target energy, bank timing, task-quality change, new network inputs or model downloads are measured.",
        ],
    )
    a.output.parent.mkdir(parents=True, exist_ok=False)
    for reader in readers:
        for tags, values, _ in reader:
            old = screen["calls"][result["calls_checked"]]
            assert {k: old[k] for k in tags} == tags
            for case in old["outputs"]:
                arithmetic = case["arithmetic"]
                key = f"{tags['network']}/{tags['operation']}/{arithmetic}"
                group = result["groups"].setdefault(
                    key,
                    dict(
                        rows=0,
                        panels=case["output_panels"],
                        controls={
                            f"{family}/limit{limit}": {}
                            for family in FAMILIES
                            for limit in LIMITS
                        },
                    ),
                )
                fingerprint = hashlib.sha256()
                for (source, m, k), record in zip(
                    contexts(values, arithmetic), case["contexts"], strict=True
                ):
                    codes = source.codes[0, :m, :k]
                    for item in (source.codes, source.steps, source.centers):
                        fingerprint.update(np.ascontiguousarray(item).tobytes())
                    assert array_identity(codes) == record["source_codes"]
                    prefix, _, degree = histogram(codes)
                    assert np.minimum(degree, 5).tolist() == record["oracle_degree"]
                    assert (k - prefix[:, 256]).tolist() == record[
                        "original_high_degree"
                    ]
                    middle = k - (prefix[:, 384] - prefix[:, 128])
                    assert middle.tolist() == record["middle_high_degree"]
                    z = -source.centers[0, :m].astype(np.int32)
                    for limit, before in zip(
                        (0, 1, 2, 4), record["controls"], strict=True
                    ):
                        lower = k - prefix[:, 256]
                        upper = (lower > limit) & (k - lower <= limit)
                        original = np.where(upper, k - lower, lower)
                        selected = (middle <= limit) & (
                            (original > limit) | (middle < original)
                        )
                        formats = np.where(selected, 2, upper).astype(np.uint8)
                        assert formats.tolist() == before["formats"]
                        assert (
                            np.where(selected, middle, original).tolist()
                            == before["selected_degree"]
                        )
                        result["controls_checked"] += 1
                    for family in FAMILIES:
                        for limit in LIMITS:
                            work = choose(
                                prefix,
                                z,
                                limit=limit,
                                family=family,
                                floating=arithmetic == "fp32",
                            )
                            total = group["controls"][f"{family}/limit{limit}"]
                            for name, value in work.items():
                                scale = (
                                    case["output_panels"]
                                    if name
                                    in (
                                        "low_vectors",
                                        "high_vectors",
                                        "sparse_weight_rows",
                                        "sparse_vector_adds",
                                        "negative_sparse_weight_rows",
                                        "nonzero_integer_center_vectors",
                                        "floating_offset_vectors",
                                    )
                                    else 1
                                )
                                total[name] = total.get(name, 0) + value * scale
                    group["rows"] += m
                    result["source_contexts_checked"] += 1
                assert fingerprint.hexdigest() == case["source_grid_sha256"]
            result["calls_checked"] += 1
            print("WINDOW_HISTOGRAM_AUDIT", result["calls_checked"], flush=True)
    assert result["calls_checked"] == 68
    result.update(
        status="complete",
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(a.output, result)


if __name__ == "__main__":
    main()
