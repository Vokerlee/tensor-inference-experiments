"""Verify a joint ten-bit carrier and cheap center on frozen SANA/LTX sources.

This records source decisions, source error and declared prefix work only.
Source error is not receiving/task error; bus beat counts are not chip timing.
No model downloads, extra receiving products for decisions, or tensor copies.
"""

import argparse
import json
from pathlib import Path
import resource
import sys

import numpy as np

from affine_shared_refinement import prepare as shared_prepare
from array_evidence_audit import array_identity, digest
from audit_bounded_ltx_refinement import direct_sources
from endpoint_affine_refinement import header_endpoints, prepare
from experiment_evidence import save_report, source_provenance
from probe_header_endpoint_refinement import SOURCES as OLD_SOURCES
from probe_shared_affine_portability import cohorts
from shared_query_carrier import pack
from shared_query_retention import retain

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "shared_query_carrier.py",
            "shared_query_retention.py",
            *OLD_SOURCES,
        )
    )
)


def prefix_work(prepared, beat_width):
    """Stop fine-only work once all four capped degree4 candidates fail.

    This is an offline replay of ordered values using the full current range
    header. All coarse normalization/encoding continues through the whole row.
    Counts assume enable boundaries every beat_width values; no ports or cycles.
    """
    fine = prepared.fine.codes
    lower, upper = header_endpoints(prepared)
    centers = (
        np.zeros_like(lower),
        lower + 128,
        upper - 127,
        2 * prepared.coarse.centers,
    )
    # Direct integer interval tests are independent of byte-boundary lowering.
    masks = np.stack(
        [(fine < c[..., None] - 128) | (fine > c[..., None] + 127) for c in centers],
        axis=0,
    )
    active = prepared.selection.gain_eligible
    counts = np.zeros(masks.shape[:-1], np.int16)
    consumed = np.full(active.shape, fine.shape[-1], np.int32)
    stopped = np.zeros(active.shape, bool)
    for first in range(0, fine.shape[-1], beat_width):
        end = min(first + beat_width, fine.shape[-1])
        counts = np.minimum(counts + masks[..., first:end].sum(axis=-1), 5)
        failed = (counts > 4).all(axis=0)
        newly = active & ~stopped & failed
        consumed[newly] = end
        stopped |= newly
    expected_rejects = active & (masks.sum(axis=-1) > 4).all(axis=0)
    np.testing.assert_array_equal(stopped, expected_rejects)
    return dict(
        fine_only_values_avoided=int(
            np.where(active, fine.shape[-1] - consumed, 0).sum()
        ),
        early_stopped_rows=int(np.count_nonzero(active & (consumed < fine.shape[-1]))),
        fully_rejected_rows=int(stopped.sum()),
        coarse_values_still_required=int(fine.size),
    )


def observe(values, previous):
    assert array_identity(values) == previous["source_identity"]
    source = shared_prepare(values)
    direct_coarse, direct_step, direct_center = direct_sources(values)["zero-point8"]
    np.testing.assert_array_equal(source.coarse.codes, direct_coarse)
    np.testing.assert_array_equal(source.coarse.steps, direct_step)
    np.testing.assert_array_equal(source.coarse.centers, direct_center)
    direct_fine = np.rint(np.float32(2) * (values / direct_step[..., None])).astype(
        np.int32
    )
    np.testing.assert_array_equal(source.fine.codes, direct_fine)
    stored = pack(source.coarse.codes, source.fine.codes, source.coarse.centers)
    coarse, fine = stored.queries()
    np.testing.assert_array_equal(coarse, source.coarse.codes)
    np.testing.assert_array_equal(fine, source.fine.codes)
    old = prepare(values, endpoint_provider="header")
    for field in ("low", "high", "centers", "steps", "formats"):
        assert (
            array_identity(getattr(old, field)) == previous[field + "_identity"]
        ), field
    assert old.statistics == previous["statistics"]
    selected = prepare(values, endpoint_provider="header", extra_coarse_center=True)
    np.testing.assert_array_equal(
        selected.full_codes()[selected.refined], fine[selected.refined]
    )
    for field in ("low", "high", "centers", "steps", "formats", "refined"):
        np.testing.assert_array_equal(
            getattr(selected, field)[old.refined], getattr(old, field)[old.refined]
        )
    added = selected.refined & ~old.refined
    expected_high = (fine - 2 * source.coarse.centers[..., None] + 128) // 256
    expected_added = (
        source.selection.gain_eligible
        & ~old.refined
        & (np.count_nonzero(expected_high, axis=-1) <= 4)
    )
    np.testing.assert_array_equal(added, expected_added)
    np.testing.assert_array_equal(selected.high[added], expected_high[added])
    assert np.all(source.coarse.centers[added] != 0)
    assert np.abs(selected.high[added]).max(initial=0) <= 1
    old_error = np.square(
        old.full_codes().astype(np.float64) * old.steps[..., None] - values
    ).sum(axis=-1)
    error = np.square(
        selected.full_codes().astype(np.float64) * selected.steps[..., None] - values
    ).sum(axis=-1)
    assert np.all(
        error <= old_error + np.finfo(np.float64).eps * np.maximum(1, old_error)
    )
    retention = {}
    for layout in ("quarter12", "joint10"):
        kept = retain(source, selected.refined, layout=layout)
        retained_coarse, retained_fine = kept.queries()
        np.testing.assert_array_equal(retained_coarse, source.coarse.codes)
        np.testing.assert_array_equal(
            retained_fine[selected.refined], fine[selected.refined]
        )
        lengths = np.diff(kept.offsets).astype(np.int64)
        retention[layout] = dict(
            actual_payload_bytes=int(kept.payload.nbytes),
            actual_directory_mode_zero_bytes=int(
                kept.stored_bytes - kept.payload.nbytes
            ),
            actual_stored_bytes=int(kept.stored_bytes),
            independently_aligned_row_256B_payload_transfers=int(
                ((lengths + 255) // 256).sum()
            ),
            ideal_contiguous_256B_total_transfer_lower_bound=int(
                (kept.stored_bytes + 255) // 256
            ),
        )
    return dict(
        source_identity=array_identity(values),
        rows=int(selected.steps.size),
        values=int(values.size),
        old_sum_squared_error=float(old_error.sum()),
        new_sum_squared_error=float(error.sum()),
        additional_fine_rows=int(added.sum()),
        old_offset_rows=int(np.count_nonzero(old.centers)),
        new_offset_rows=int(np.count_nonzero(selected.centers)),
        old_sparse_entries=int(np.count_nonzero(old.high)),
        new_sparse_entries=int(np.count_nonzero(selected.high)),
        fine_zero_gain_rows=int(
            np.count_nonzero(selected.refined & np.all((fine & 1) == 0, axis=-1))
        ),
        old_carrier_payload_bytes=int(
            source.statistics["proposed_packed_carrier_bytes"]
        ),
        new_carrier_payload_bytes=stored.payload_bytes,
        pending_coarse_zero_point_bytes=stored.pending_zero_point_bytes,
        selected_identities={
            f: array_identity(getattr(selected, f))
            for f in ("low", "high", "centers", "steps", "formats")
        },
        matched_retention=retention,
        prefix_work={str(width): prefix_work(source, width) for width in (64, 128)},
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
        groups = [
            observe(v, p) for v, p in zip(cohorts(entry), entry["groups"], strict=True)
        ]
        entries.append(dict(family=entry["family"], groups=groups))
        if len(entries) % 24 == 0:
            print(json.dumps(dict(entries=len(entries))), flush=True)
    assert "torch" not in sys.modules
    report = dict(
        status="complete",
        **provenance,
        source_report=str(args.source),
        source_report_sha256=digest(args.source),
        entries=entries,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limitations=[
            "Same 336 frozen source cases, not independent samples or changed network trajectories.",
            "Ten-bit byte packing is implemented; scales, modes, selected LOW/HIGH, counters, all other headers and lifetimes remain additional costs.",
            "Matched post-decision quarter12/joint10 storage keeps plain coarse bytes on rejected rows, preserving fine queries only on selected rows. It pays actual directories, byte modes and pending zero headers; source staging and final center/scale metadata are additional.",
            "Ideal contiguous transfer counts are only byte lower bounds; actual bank service, staging, allocation and replay are not established.",
            "Pending coarse zero points are explicit bytes; final selected centers cannot replace them before recoding.",
            "A 320-byte and a 384-byte independent row both need two aligned 256-byte transfers; no bandwidth gain follows without a paid packing schedule.",
            "Prefix counts are proposed fine-only gating opportunities after a complete current-range header; normalization/coarse work and header acquisition remain required.",
            "Beat widths64/128 are declared observation boundaries; source order is preserved and these are not measured chip cycles.",
            "Extra fine admissions can increase sparse correction work; source SSE nonincrease is not a receiving/task error or physical energy guarantee.",
        ],
    )
    save_report(output / "report.json", report)
    print(
        json.dumps(
            dict(
                status="complete",
                entries=len(entries),
                maximum_rss_kib=report["maximum_rss_kib"],
            )
        )
    )


if __name__ == "__main__":
    main()
