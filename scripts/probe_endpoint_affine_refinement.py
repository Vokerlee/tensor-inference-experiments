"""Source-only endpoint-refinement screen on all existing SANA/LTX cohorts.

Every selected integer query is also reconstructed through direct scalar
equations. No receiving weights, controller GEMM, new model or calibration is
used. Source counts precede output-panel fanout and are not physical energy.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_bounded_ltx_refinement import direct_sources
from endpoint_affine_refinement import prepare
from experiment_evidence import save_report, source_provenance
from probe_shared_affine_portability import SOURCES as PORTABLE_SOURCES, cohorts

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "endpoint_affine_refinement.py",
            "audit_bounded_ltx_refinement.py",
            "bounded_bf16_parameters.py",
            *PORTABLE_SOURCES,
        )
    )
)


def verify_direct(values, selected):
    direct = direct_sources(values)
    coarse, step, center = direct["zero-point8"]
    fine = np.rint(np.float32(2) * (values / step[..., None])).astype(np.int32)
    full = selected.full_codes()
    for index in np.ndindex(values.shape[:-1]):
        row = fine[index]
        high = (row + 128) // 256
        fmt, correction = 0, int(center[index])
        if np.any(values[index] != 0):
            if np.count_nonzero(high) <= 4:
                fmt, correction = 1, 0
            else:
                lo, hi = min(0, int(row.min())), max(0, int(row.max()))
                lower_count = int(np.count_nonzero(row > lo + 255))
                upper_count = int(np.count_nonzero(row < hi - 255))
                if hi - lo <= 511:
                    if lower_count <= 4 and lower_count <= upper_count:
                        fmt, correction = 2, lo + 128
                    elif upper_count <= 4:
                        fmt, correction = 3, hi - 127
        assert int(selected.formats[index]) == fmt
        assert int(selected.centers[index]) == correction
        expected = row if fmt else coarse[index].astype(np.int32) + int(center[index])
        np.testing.assert_array_equal(full[index], expected)
        expected_high = (
            (row - correction + 128) // 256 if fmt else np.zeros(row.shape, np.int32)
        )
        np.testing.assert_array_equal(selected.high[index], expected_high)
        np.testing.assert_array_equal(
            selected.low[index], expected - correction - 256 * expected_high
        )
        np.testing.assert_array_equal(
            selected.steps[index], np.ldexp(step[index], -1) if fmt else step[index]
        )
    return direct


def observe(values, previous, *, endpoint_provider="reduced"):
    assert array_identity(values) == previous["source_identity"]
    selected = prepare(values, endpoint_provider=endpoint_provider)
    direct = verify_direct(values, selected)
    shared = direct["shared-affine-half-step-s4"]
    expected = previous["policies"]["shared-affine-half-step-s4"]
    for field, a in zip(("codes", "steps", "centers"), shared, strict=True):
        assert array_identity(a) == expected[field], field
    decoded = selected.full_codes().astype(np.float64) * selected.steps[
        ..., None
    ].astype(np.float64)
    error = np.square(decoded - values.astype(np.float64)).sum(axis=-1)
    return dict(
        source_identity=array_identity(values),
        source_values=int(values.size),
        source_rows=int(selected.steps.size),
        low_identity=array_identity(selected.low),
        high_identity=array_identity(selected.high),
        centers_identity=array_identity(selected.centers),
        steps_identity=array_identity(selected.steps),
        formats_identity=array_identity(selected.formats),
        full_codes_identity=array_identity(selected.full_codes()),
        reference_squared_energy=previous["reference_squared_energy"],
        sum_squared_error=float(error.sum()),
        per_row_squared_errors=error.tolist(),
        old_policies={
            name: {
                key: record[key]
                for key in (
                    "codes",
                    "steps",
                    "centers",
                    "sum_squared_error",
                    "source_offset_rows",
                    "source_sparse_entries",
                    "source_low_live_rows",
                )
            }
            for name, record in previous["policies"].items()
        },
        statistics=selected.statistics,
        all_direct_queries_and_representations_match=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and len(source["entries"]) == 336
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for entry in source["entries"]:
        values = cohorts(entry)
        groups = [observe(v, p) for v, p in zip(values, entry["groups"], strict=True)]
        entries.append(
            dict(**{k: v for k, v in entry.items() if k != "groups"}, groups=groups)
        )
        if len(entries) % 24 == 0:
            print(json.dumps(dict(entries=len(entries))), flush=True)
    assert "torch" not in sys.modules
    report = dict(
        status="complete",
        **provenance,
        source_report=str(args.source),
        source_report_sha256=digest(args.source),
        entries=entries,
        limitations=[
            "All original336 frozen sources, not new independent inputs, a receiving projection or a changed neural trajectory.",
            "Generic endpoint recoding and affine compensation are established arithmetic, including prior Panacea mechanisms; no novelty claim.",
            "The fixed degree4 rule preserves previously admitted fine rows, then tests two endpoint formats on previously rejected rows; no threshold fitting.",
            "Endpoint queries require retained-carrier service: the proposed extra pass and integer comparisons are recorded, not assumed free or fused.",
            "Coexisting HIGH and SUMW offsets require a new receiver contract; the old exclusive-offset path is not reused silently.",
            "Counts are unique source opportunities before output-panel fanout, not full-call traffic, cycles or hardware energy.",
            "Dense NumPy temporaries are offline reference storage, not evidence of physical packet/arena capacity.",
        ],
    )
    save_report(output / "report.json", report)
    print(
        json.dumps(
            dict(
                status="complete",
                entries=len(entries),
                source_values=sum(
                    g["source_values"] for e in entries for g in e["groups"]
                ),
            )
        )
    )


if __name__ == "__main__":
    main()
