"""Screen exact source recodings on frozen rows before changing precision policy."""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from centered_carry_codes import MODES, recode
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from winograd_error_observer import subtile_inputs
from winograd_precision_control import encode

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "probe_centered_carry_codes.py",
    "centered_carry_codes.py",
    "frozen_spatial_inputs.py",
    "winograd_error_observer.py",
    "winograd_precision_control.py",
    "winograd_reference.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)
PRICES = (0, 1, 2, 4)


def bound_parent(parent, field):
    path = ROOT / parent[field]
    assert digest(path) == parent[field + "_sha256"]
    data = json.loads(path.read_text())
    assert data["status"] == "complete"
    return path, data


def statistics(result, mask):
    old = result.original_degree[mask]
    degree = result.degree[mask]
    centers = result.centers[mask]
    return dict(
        rows=int(mask.sum()),
        original_entries=int(old.sum()),
        centered_entries=int(degree.sum()),
        offset_rows=int(np.count_nonzero(centers)),
        changed_rows=int(np.count_nonzero(centers)),
        zero_low_rows=int(np.sum(~np.any(result.low[mask], axis=-1))),
        weighted_score=int(result.score[mask].sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(args.source.read_text())
    assert parent["status"] == "complete"
    _, affine = bound_parent(parent, "affine_report")
    _, adaptive = bound_parent(affine, "adaptive_report")
    _, spatial = bound_parent(adaptive, "source_report")
    _, precision = bound_parent(spatial, "precision_report")
    work_path, _ = bound_parent(precision, "source_report")
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        work_report=str(work_path.relative_to(ROOT)),
        work_report_sha256=digest(work_path),
        operators=[],
        limitations=[
            "Exact representation screen only; no changed precision decisions, receiver products, full-network quality, physical cycles or energy measured.",
            "Each source uses the old symmetric9 encoder and frozen FP32 F2 graph. No extra receiving GEMM selects a center.",
            "Declared integer offset prices compare source work units, not characterized energies. Exhaustive search is an expensive opportunity ceiling.",
            "Both all-fine rows and the unchanged original S8-selected rows are retained; all-fine statistics cannot be substituted for an executed adaptive network.",
            "Centered rows need sum-weight preparation/read/retention, integer correction service and metadata even when HIGH count falls.",
        ],
    )
    save_report(output / "report.json", report)
    for index, (identity, data, weight, _bias) in enumerate(operators(ROOT, work_path)):
        old = parent["operators"][index]
        assert all(old[k] == v for k, v in identity.items())
        golden = next(c for c in old["cases"] if c["name"] == "fixed9")
        coefficient = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
        groups, arrays = [], {}
        for g, first in enumerate(range(0, coefficient.shape[-1], 256)):
            fine = encode(coefficient[:, :, first : first + 256], 9)
            assert array_identity(fine.codes) == golden["groups"][g]["source_codes"]
            assert array_identity(fine.steps) == golden["groups"][g]["source_steps"]
            q = fine.codes.reshape(-1, fine.codes.shape[-1])
            degree = np.count_nonzero((q < -128) | (q > 127), axis=-1)
            fixed = (degree > 0) & (degree <= 8)
            arrays[f"g{g}_fixed_s8"] = fixed
            cases = []
            for mode in MODES:
                for price in PRICES:
                    r = recode(q, mode=mode, offset_price=price)
                    restored = (
                        r.low.astype(np.int32)
                        + 256 * r.high.astype(np.int32)
                        + r.centers[:, None]
                    )
                    np.testing.assert_array_equal(restored, q)
                    name = f"{mode}-p{price}"
                    for field in ("centers", "degree", "score"):
                        arrays[f"g{g}_{name}_{field}"] = getattr(r, field)
                    cases.append(
                        dict(
                            name=name,
                            candidate_evaluations_per_row=r.candidate_count,
                            all_fine=statistics(r, np.ones(len(q), bool)),
                            fixed_s8=statistics(r, fixed),
                        )
                    )
            groups.append(
                dict(
                    channel_start=first,
                    source_codes=array_identity(fine.codes),
                    source_steps=array_identity(fine.steps),
                    cases=cases,
                )
            )
        path = output / f"operator{index:03d}.npz"
        np.savez_compressed(path, **arrays)
        report["operators"].append(
            dict(
                **identity,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
                output_channels=int(weight.shape[0]),
                groups=groups,
            )
        )
        save_report(output / "report.json", report)
        print(json.dumps(dict(operator=index, layer=identity["layer"])), flush=True)
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
