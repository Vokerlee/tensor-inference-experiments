"""Source-only shared-affine comparison on existing SANA and LTX captures.

No network/receiving weights or receiving products are loaded. Preserve the
original source bits and affine controls, including matrix-transform +0, then
measure the same globally fixed degree4 refinement rule across source roles.
"""

import argparse
import json
from pathlib import Path
import resource
import sys

import numpy as np

from affine_shared_refinement import prepare
from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from probe_affine_shared_refinement import SOURCES as OLD_SOURCES, coefficients
from range_carry_precision import select
from winograd_precision_control import encode

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(dict.fromkeys((Path(__file__).name, *OLD_SOURCES)))


def cohorts(entry):
    path = ROOT / entry["source_arrays"]
    assert digest(path) == entry["source_arrays_sha256"]
    with np.load(path, allow_pickle=False) as data:
        if entry["family"] == "sana-dc-ae-post-f2":
            value = coefficients(data["patches"])
            # The original matrix product returns +0. Explicit sparse terms
            # can produce -0 without changing a real value or quantizer code.
            value[value == 0] = np.float32(0)
            return [value[..., i : i + 256] for i in range(0, value.shape[-1], 256)]
        if entry["family"] == "ltx-denoiser-projection":
            value = data["source_rows"]
            return [value.reshape(value.shape[0], -1, 256)]
    raise ValueError("a recorded SANA transform or LTX projection family required")


def observe(values, previous):
    assert array_identity(values) == previous["source_identity"]
    prepared = prepare(values)
    coarse, fine = prepared.coarse, encode(values, 9)
    assert (
        array_identity(coarse.codes)
        == previous["source_code_identities"]["zero-point8"]
    )
    assert (
        array_identity(coarse.steps)
        == previous["source_step_identities"]["zero-point8"]
    )
    old = select(values, coarse, fine, threshold=4, gain=1.0)
    policies = {}
    energy = float(np.square(values.astype(np.float64)).sum(axis=-1).sum())
    assert energy == previous["reference_squared_energy"]
    for name, selected in (
        ("zero-point8", coarse),
        ("old-two-div-hybrid", old),
        ("shared-affine-half-step-s4", prepared.selection),
    ):
        codes = selected.codes.astype(np.int32)
        high = (codes + 128) // 256
        low = codes - 256 * high
        degrees = np.count_nonzero(high, axis=-1)
        decoded = (
            codes.astype(np.float64) + selected.centers[..., None]
        ) * selected.steps[..., None]
        errors = np.square(decoded - values.astype(np.float64)).sum(axis=-1)
        sse = float(errors.sum())
        if name == "zero-point8":
            assert sse == previous["ideal_source_errors"][name]["sum_squared_error"]
        policies[name] = dict(
            codes=array_identity(codes),
            steps=array_identity(selected.steps),
            centers=array_identity(selected.centers),
            sum_squared_error=sse,
            relative_l2=float(np.sqrt(sse / energy)) if energy else None,
            source_low_live_rows=int(np.any(low != 0, axis=-1).sum()),
            source_offset_rows=int(np.count_nonzero(selected.centers)),
            source_sparse_rows=int(np.count_nonzero(degrees)),
            source_sparse_entries=int(degrees.sum()),
            high_degree_histogram=np.bincount(degrees.ravel(), minlength=257).tolist(),
            high_magnitude_histogram=np.bincount(
                np.abs(high).ravel(), minlength=3
            ).tolist(),
            selection=None if name == "zero-point8" else selected.statistics,
        )
    return dict(
        shape=list(values.shape),
        source_identity=array_identity(values),
        source_values=values.size,
        source_rows=coarse.steps.size,
        reference_squared_energy=energy,
        inherited_other_format_errors=previous["ideal_source_errors"],
        shared_preparation=prepared.statistics,
        policies=policies,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    old = json.loads(args.source.read_text())
    assert old["status"] == "complete" and len(old["entries"]) == 336
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **source_provenance(ROOT, SOURCES),
        source_report=str(args.source),
        source_report_sha256=digest(args.source),
        entries=[],
        limitations=[
            "Source-only reuse of48 old SANA operators and288 sampled LTX projection calls, not new independent inputs or a changed neural trajectory.",
            "No receiving weights/products, output error, task quality, physical traffic, cycles or energy are evaluated. Sparse/offset counts are unique source-row opportunities before output-panel fanout.",
            "SANA retains the original matrix transform positive zero; an explicit sparse FP32 transform has negative zero in18 cases. Preflight and all source identities verify this correction.",
            "LTX rows come from three nonconsecutive steps on one trajectory; they cannot validate a causal next-step range predictor.",
            "One globally fixed degree4 rule, not per-layer fitted thresholds. Magnitude510/HIGH2 needs the new fine policy; existing overflow codecs are not silently reused.",
        ]
    )
    save_report(destination / "report.json", report)
    for index, entry in enumerate(old["entries"]):
        values = cohorts(entry)
        assert len(values) == len(entry["groups"])
        identity = {
            k: v
            for k, v in entry.items()
            if k not in ("groups", "arrays", "arrays_sha256")
        }
        groups = [observe(v, p) for v, p in zip(values, entry["groups"], strict=True)]
        report["entries"].append(dict(**identity, groups=groups))
        if (index + 1) % 24 == 0:
            save_report(destination / "report.json", report)
            print(json.dumps(dict(entries=index + 1)), flush=True)
    assert "torch" not in sys.modules
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(destination / "report.json", report)


if __name__ == "__main__":
    main()
