"""Screen original-source post-F2 exception coverage without weights or dots."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from post_precision_coverage import FORMATS, encoded, route_statistics, split
from winograd_error_observer import subtile_inputs


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "probe_post_precision_coverage.py",
    "post_precision_coverage.py",
    "one_sided_post_precision.py",
    "winograd_precision_control.py",
    "winograd_error_observer.py",
    "winograd_reference.py",
    "spatial_affine_winograd.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.source.read_text())
    assert parent["status"] == "complete" and len(parent["operators"]) == 48
    precision_path = ROOT / parent["precision_report"]
    post_path = ROOT / parent["post_report"]
    assert (
        digest(precision_path) == parent["precision_report_sha256"]
        and digest(post_path) == parent["post_report_sha256"]
    )
    precision = json.loads(precision_path.read_text())
    post = json.loads(post_path.read_text())
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        precision_report=str(precision_path.relative_to(ROOT)),
        precision_report_sha256=digest(precision_path),
        post_report=str(post_path.relative_to(ROOT)),
        post_report_sha256=digest(post_path),
        operators=[],
        limitations=[
            "Old48 sampled patches only, not full-image row probabilities or changed-network outputs.",
            "No weights or receiving products are loaded; inherited operator metrics require exact code/step identity matches.",
            "Sparse correction work is projected, not executed for these post-transform formats.",
            "Burst reads assume aligned K-major padded N128 W8 rows, not actual target banking or cache hits.",
            "Nibble diagnostics retain HIGH as signed I8; +8 is legal there. No K512 fusion, half-MMA credit or implemented I4 backend.",
            "Zero-aware arrays, output coalescing and sparse injection remain strong physical alternatives; vectors are not energy.",
        ],
    )
    for index, old in enumerate(parent["operators"]):
        path = ROOT / old["source_arrays"]
        assert digest(path) == old["source_arrays_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            patches = archive["patches"]
        values = subtile_inputs(torch.from_numpy(patches), 2).numpy()
        first_old = next(c for c in old["cases"] if c["key"] == "exact-producer-trim")
        panels = (first_old["groups"][0]["weight_codes"]["shape"][-1] + 127) // 128
        assert all(
            g["prepared_digit_bank_bytes"] == 16 * panels * 32768
            for g in first_old["groups"]
        )
        previous, wide = precision["operators"][index], post["operators"][index]
        for item in (previous, wide):
            assert (item["capture"], item["layer"], item["source_arrays_sha256"]) == (
                old["capture"],
                old["layer"],
                old["source_arrays_sha256"],
            )
        saved = {}
        cases = []
        for name, bits, radix in FORMATS:
            old_key = ("a8" if name == "a8-nibble" else name) + "w8"
            control = next(
                c
                for c in (previous["cases"] if bits in (8, 9, 10) else wide["cases"])
                if c["key"] == old_key
            )
            groups = []
            for g, first in enumerate(range(0, values.shape[-1], 256)):
                source = values[:, :, first : first + 256]
                encoding = encoded(source, bits)
                golden = control["groups"][g]
                assert array_identity(encoding.codes) == golden["source_codes"]
                assert array_identity(encoding.steps) == golden["source_steps"]
                low, high = split(encoding.codes, radix)
                np.testing.assert_array_equal(
                    low.astype(np.int32) + radix * high.astype(np.int32), encoding.codes
                )
                arrays, statistics = route_statistics(low, high, panels=panels)
                reconstructed = (
                    encoding.codes.astype(np.float64) * encoding.steps[:, :, None]
                )
                energy = np.sum(source.astype(np.float64) ** 2, axis=-1)
                error = np.sum((reconstructed - source) ** 2, axis=-1)
                prefix = f"{name}_g{g}_"
                saved.update({prefix + key: value for key, value in arrays.items()})
                saved[prefix + "low_present"] = np.any(low != 0, axis=-1)
                saved[prefix + "coefficient_energy"] = energy
                saved[prefix + "coefficient_error_squared"] = error
                groups.append(
                    dict(
                        channel_start=first,
                        logical_k=source.shape[-1],
                        physical_k=256,
                        source_codes=array_identity(encoding.codes),
                        source_steps=array_identity(encoding.steps),
                        low_codes=array_identity(low),
                        high_codes=array_identity(high),
                        coefficient_energy=float(energy.sum()),
                        coefficient_error_squared=float(error.sum()),
                        historical_source_identity_match=True,
                        **statistics,
                    )
                )
            cases.append(
                dict(
                    name=name,
                    precision=bits,
                    radix=radix,
                    inherited_operator_metrics=control["metrics"],
                    groups=groups,
                    dense_part_vectors=sum(g["dense_part_vectors"] for g in groups),
                )
            )
        raw = next(c for c in cases if c["name"] == "a8")
        assert raw["dense_part_vectors"] == sum(
            g["issued_vectors"]
            for g in next(c for c in previous["cases"] if c["key"] == "a8w8")["groups"]
        )
        path = output / f"operator{index:03d}.npz"
        np.savez_compressed(path, **saved)
        report["operators"].append(
            dict(
                capture=old["capture"],
                layer=old["layer"],
                source_arrays=old["source_arrays"],
                source_arrays_sha256=old["source_arrays_sha256"],
                output_panels=panels,
                cases=cases,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
            )
        )
        # Position histograms make the complete report large. Keep progress in
        # the per-operator log and avoid rewriting every earlier histogram
        # after each short case; final completion still saves every statistic.
        if (index + 1) % 12 == 0:
            save_report(output / "report.json", report)
        print(
            json.dumps(
                dict(
                    operator=index,
                    layer=old["layer"],
                    elapsed_seconds=time.monotonic() - start,
                )
            ),
            flush=True,
        )
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - start,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
