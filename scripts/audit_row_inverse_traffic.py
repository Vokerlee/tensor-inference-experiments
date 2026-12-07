"""Independent symbolic vector-event audit of saved row inverse probes.

Rebuild slot read/write order without importing the receiver or executing
products. Check source Git blobs, old numeric identities and explicit provider
context counts. This audits logical events, not target transactions or energy.
"""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

from array_evidence_audit import digest
from experiment_evidence import save_report

ROOT = Path(__file__).resolve().parents[1]


def current_preparation(op, source_mode, inverse, im2col_reserve, header_mode="local"):
    """Independent counters/arena for the frozen U64/C512/O512 contract."""
    record = op["current_source_preparation"]
    windows, groups, panels = 64, 2, 4
    retained_groups = groups if inverse == "late" else 1
    code_rows = 4 * windows * retained_groups if source_mode == "column" else 0
    header_rows = 16 * windows * groups if header_mode == "cohort" else code_rows
    rows = 16 * windows * groups * panels
    observed_rows = rows // panels if header_mode == "cohort" else rows
    header_work = None
    if header_mode == "cohort":
        header_work = dict(
            observed_rows=header_rows,
            observed_values=header_rows * 256,
            header_write_bytes=6 * header_rows,
            encoder_header_read_bytes=(panels - 1) * 6 * header_rows,
            receiver_header_read_bytes=(
                panels * 6 * header_rows if source_mode == "column" else 0
            ),
            retained_header_bytes=6 * header_rows,
            offline_initialization_bitmap_bytes=header_rows,
        )
        assert record["cohort_headers"] == header_work
    writes = rows * (256 if header_work else 262) if source_mode == "column" else 0
    reads = writes
    if header_work:
        writes += header_work["header_write_bytes"]
        reads += (
            header_work["encoder_header_read_bytes"]
            + header_work["receiver_header_read_bytes"]
        )
    expected = dict(
        contexts=16 * groups * panels,
        rows=rows,
        column_preparations=(
            4 * panels * (groups if inverse == "early" else 1)
            if source_mode == "column"
            else 0
        ),
        source_transform_fp32_additions=(48 if source_mode == "direct" else 32)
        * windows
        * 512
        * panels,
        source_values_read=(64 if source_mode == "direct" else 32)
        * windows
        * 512
        * panels,
        source_range_values=observed_rows * 256,
        source_division_values=rows * 256,
        range_rows=observed_rows,
        source_cache_write_bytes=writes,
        source_cache_read_bytes=reads,
        retained_cache_bytes=code_rows * 256 + header_rows * 6,
        direct_code_scratch_bytes=256,
    )
    for key, value in expected.items():
        assert record[key] == value, (source_mode, inverse, key)
    sizes = dict(
        disjoint_bf16_source=16 * 512 * 36 * 2,
        current_w8_bank=32768,
        current_weight_steps=512,
        current_int16_weight_sums=256,
        declared_transform_encoder_scratch=65536,
        scalar_control=4096,
        im2col_reserve=im2col_reserve,
        current_column_codes=code_rows * 256,
        source_steps=header_rows * 4,
        source_centers=header_rows * 2,
    )
    reservation = op["argument_reservation"]
    assert reservation == record["argument_reservation"]
    assert set(reservation["argument_components"]) == set(sizes)
    offset = 0
    for name, size in sizes.items():
        offset = (offset + 63) // 64 * 64
        assert reservation["argument_components"][name] == dict(
            offset=offset, bytes=size
        )
        offset += size
    assert reservation["argument_reserved_bytes"] == (offset + 63) // 64 * 64
    assert reservation["mode"] == source_mode and reservation["inverse"] == inverse
    assert reservation.get("header_mode", "local") == header_mode
    assert op["actual_compact_cache_bytes"] == code_rows * 256 + header_rows * 6
    assert op["offline_oracle_cache_bytes"] == 16 * windows * (512 + 6 * groups)
    if header_work:
        expected["cohort_headers"] = header_work
    return expected


def symbolic_events(groups, windows, mode):
    planes = 7 if mode == "late" else 6
    reads = [0] * planes
    writes = [0] * planes
    trace = hashlib.sha256()

    def event(write, slot, window):
        (writes if write else reads)[slot] += 1
        trace.update(struct.pack("<BII", int(write), slot, window))

    def update(slot, window):
        event(False, slot, window)
        event(True, slot, window)

    def vertical(row, window):
        if row == 0:
            event(True, 4, window)
        elif row == 1:
            update(4, window)
            event(True, 5, window)
        elif row == 2:
            update(4, window)
            update(5, window)
        else:
            update(5, window)

    def horizontal(column, group):
        for y in range(2):
            for u in range(windows):
                event(False, 4 + y, u)
                if column < 3:
                    if group == column == 0:
                        event(True, 2 * y, u)
                    else:
                        update(2 * y, u)
                if column > 0:
                    if group == 0 and column == 1:
                        event(True, 2 * y + 1, u)
                    else:
                        update(2 * y + 1, u)

    if mode == "early":
        for group in range(groups):
            for column in range(4):
                for row in range(4):
                    for u in range(windows):
                        vertical(row, u)
                horizontal(column, group)
    else:
        for column in range(4):
            for row in range(4):
                for group in range(groups):
                    for u in range(windows):
                        if group < groups - 1:
                            if group:
                                event(False, 6, u)
                            event(True, 6, u)
                        else:
                            if group:
                                event(False, 6, u)
                            vertical(row, u)
            horizontal(column, 0)
    for y in range(2):
        for x in range(2):
            for u in range(windows):
                event(False, 2 * y + x, u)
    assert (
        sum(reads) + sum(writes)
        == (72 * groups if mode == "early" else 32 * (groups - 1) + 72) * windows
    )
    return dict(
        per_plane_vector_reads=reads,
        per_plane_vector_writes=writes,
        result_vector_reads=sum(reads),
        result_vector_writes=sum(writes),
        result_access_trace_sha256=trace.hexdigest(),
    )


def audit(root, source, mode):
    r = json.loads(source.read_text())
    assert (
        r["status"] == "complete"
        and r["full_12_operator_coverage"]
        and len(r["operators"]) == 12
    )
    assert r["row_mode"] == mode and not r["experiments"]["dirty"]
    source_mode = r.get("source_mode", "all")
    assert source_mode in ("all", "direct", "column")
    header_mode = r.get("header_mode", "local")
    assert header_mode in ("local", "cohort")
    commit = r["experiments"]["commit"]
    for name, checksum in r["source_sha256"].items():
        data = subprocess.check_output(
            ["git", "show", f"{commit}:scripts/{name}"], cwd=root
        )
        assert hashlib.sha256(data).hexdigest() == checksum
    for name, checksum in (
        ("source_report", "source_report_sha256"),
        ("weight_report", "weight_report_sha256"),
    ):
        assert digest(root / r[name]) == r[checksum]
    parent = json.loads((root / r["source_report"]).read_text())
    lookup = {(op["capture"], op["layer"]): op for op in parent["operators"]}
    expected = symbolic_events(2, 64, mode)
    rows = []
    for op in r["operators"]:
        original = lookup[op["capture"], op["layer"]]
        key = (
            "local-zp8-local-w8-early"
            if mode == "early"
            else "local-zp8-local-w8-late-inverse"
        )
        control = next(c for c in original["cases"] if c["case"] == key)
        for field in ("output_identity", "metrics", "source"):
            assert op[field] == control[field]
        expected_work = dict(control["work"])
        preparation = None
        if source_mode != "all":
            preparation = current_preparation(
                op, source_mode, mode, r["im2col_reserve_bytes"], header_mode
            )
            for key in ("source_range_values", "source_division_values", "range_rows"):
                visits = (
                    4
                    if header_mode == "local" or key == "source_division_values"
                    else 1
                )
                assert preparation[key] == visits * expected_work[key]
                expected_work[key] = preparation[key]
        assert op["work"] == expected_work
        assert (
            op["receiver_bits_work_and_metrics_verified"]
            and op["unchanged_source_headers_and_codes_verified"]
        )
        assert (
            op["argument_reservation"]["capacity_fits"]
            and op["argument_reservation"]["argument_reserved_bytes"] <= 2 * 1024**2
        )
        assert len(op["result_panels"]) == 4
        for panel in op["result_panels"]:
            for field, value in expected.items():
                assert panel[field] == value, (mode, op["layer"], field)
            assert (
                panel["state"] == "complete"
                and panel["provider_contexts"] == panel["weight_contexts"] == 32
            )
            assert panel["provider_rows"] == 32 * 64
            assert panel["collector_planes"] == (6 if mode == "early" else 7)
            assert (
                panel["register_bytes"] == 1024
                and panel["declared_provider_scratch_bytes"] == 4096
            )
            assert (
                panel["result_reserved_bytes"]
                == panel["collector_arena_bytes"]
                + panel["register_bytes"]
                + panel["declared_provider_scratch_bytes"]
                <= 2 * 1024**2
            )
            assert panel["external_output_write_bytes"] == 4 * 64 * 128 * 4
        assert (
            sum(p["k_fp32_additions"] for p in op["result_panels"])
            == op["work"]["k_fp32_additions"]
        )
        assert (
            sum(p["inverse_fp32_additions"] for p in op["result_panels"])
            == op["work"]["inverse_fp32_additions"]
        )
        rows.append(
            dict(
                capture=op["capture"],
                layer=op["layer"],
                source=op["source"],
                output_identity=op["output_identity"],
                work=op["work"],
                metrics=op["metrics"],
                source_preparation=preparation,
                argument_bytes=op["argument_reservation"]["argument_reserved_bytes"],
                result_bytes=max(
                    p["result_reserved_bytes"] for p in op["result_panels"]
                ),
                result_vector_reads=sum(
                    p["result_vector_reads"] for p in op["result_panels"]
                ),
                result_vector_writes=sum(
                    p["result_vector_writes"] for p in op["result_panels"]
                ),
                contexts=sum(p["weight_contexts"] for p in op["result_panels"]),
            )
        )
    return dict(
        mode=mode,
        source_mode=source_mode,
        header_mode=header_mode,
        source_report=str(source.relative_to(root)),
        source_report_sha256=digest(source),
        verified_source_commit=commit,
        source_git_blobs_verified=len(r["source_sha256"]),
        operators=rows,
        maximum_probe_rss_kib=r["maximum_rss_kib"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--early", type=Path, required=True)
    p.add_argument("--late", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    a, b = (
        audit(ROOT, path.resolve(), mode)
        for mode, path in (("early", args.early), ("late", args.late))
    )
    assert a["source_mode"] == b["source_mode"]
    assert a["header_mode"] == b["header_mode"]
    for first, last in zip(a["operators"], b["operators"], strict=True):
        assert (first["capture"], first["layer"]) == (last["capture"], last["layer"])
        assert (
            first["source"] == last["source"] and first["contexts"] == last["contexts"]
        )
        if a["source_mode"] != "column":
            assert first["argument_bytes"] == last["argument_bytes"]
        for field in first["work"]:
            if field not in ("k_fp32_additions", "inverse_fp32_additions"):
                assert first["work"][field] == last["work"][field]
    counts = [
        sum(
            o["result_vector_reads"] + o["result_vector_writes"] for o in r["operators"]
        )
        for r in (a, b)
    ]
    report = dict(
        status="complete",
        source_mode=a["source_mode"],
        header_mode=a["header_mode"],
        early=a,
        late=b,
        logical_result_vector_accesses_early=counts[0],
        logical_result_vector_accesses_late=counts[1],
        logical_result_byte_actions_early=512 * counts[0],
        logical_result_byte_actions_late=512 * counts[1],
        result_access_reduction=1 - counts[1] / counts[0],
        output_words_reverified=2 * 12 * 16 * 512 * 16,
        audit_source_sha256=digest(Path(__file__)),
        limitations=[
            "Symbolic event/hash and saved-numeric-identity audit, not a new receiver, model or hardware execution.",
            "Both schedules use the same source representation and two collector vector registers. Current column source retains one K group early and all groups late, with independent arena/counter checks; source work repeats over output panels. Provider scratch is additional.",
            "Counts are logical serialized RESULT SRAM vector accesses. Physical banks/ports, cache/fusion alternatives and whole-device energy are unmeasured.",
            "Early and late preserve their own prior FP32 associations; their outputs need not match one another. No new full-network fidelity conclusion follows.",
        ],
    )
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(args.output / "report.json", report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "status",
                    "logical_result_byte_actions_early",
                    "logical_result_byte_actions_late",
                    "result_access_reduction",
                    "output_words_reverified",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
