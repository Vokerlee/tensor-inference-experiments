"""Independent saved-evidence audit for compact hybrid source composition.

Checks historical hashes, known source/correction counts, aligned reservations
and symbolic inverse events. This does not rerun tensors or certify physical
ports, clocks, energy or complete-network accuracy.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from array_evidence_audit import digest
from audit_row_inverse_traffic import symbolic_events
from experiment_evidence import save_report

ROOT = Path(__file__).resolve().parents[1]


def audit(root, path, mode):
    report = json.loads(path.read_text())
    assert (
        report["status"] == "complete"
        and report["full_12_operator_coverage"]
        and len(report["operators"]) == 12
    )
    assert report["row_mode"] == mode and not report["experiments"]["dirty"]
    commit = report["experiments"]["commit"]
    for name, sha in report["source_sha256"].items():
        data = subprocess.check_output(
            ["git", "show", commit + ":scripts/" + name], cwd=root
        )
        assert hashlib.sha256(data).hexdigest() == sha
    for item in report["input_reports"]:
        assert digest(root / item["path"]) == item["sha256"]
    old = json.loads((root / report["input_reports"][2]["path"]).read_text())
    lookup = {(o["capture"], o["layer"]): o for o in old["operators"]}
    events = symbolic_events(2, 64, mode)
    rows = []
    for op in report["operators"]:
        previous = lookup[op["capture"], op["layer"]]
        assert (op["source_arrays"], op["source_arrays_sha256"]) == (
            previous["source_arrays"],
            previous["source_arrays_sha256"],
        )
        control = next(c for c in previous["cases"] if c["name"] == "range-carry-t4-g1")
        assert len(op["source_groups"]) == len(control["groups"]) == 2
        for actual, expected in zip(
            op["source_groups"], control["groups"], strict=True
        ):
            for key, value in actual.items():
                assert value == expected[key], key
        assert op["selection"] == [g["selection"] for g in control["groups"]]
        assert op["original_final_bits_match"] == (
            op["output_identity"] == control["output_identity"]
        )
        if op["original_final_bits_match"]:
            assert op["historical_regional_metrics"] == control["metrics"]
        assert (
            op["historical_source_and_retirement_verified"]
            and op["canonical_inverse_bits_verified"]
        )
        selection = [g["selection"] for g in control["groups"]]
        entries = sum(s["sparse_high_entries"] for s in selection)
        assert (
            op["actual_sparse_entries"] == entries
            and op["fixed_sparse_capacity_entries"] == 8192
        )
        expected_work = dict(
            low_array_vectors=sum(g["matrix_low_vectors"] for g in control["groups"]),
            sparse_high_vectors=sum(
                g["sparse_correction_vectors"] for g in control["groups"]
            ),
            sparse_128_lane_steps=sum(
                g["padded_vector_correction_steps"] for g in control["groups"]
            ),
            affine_correction_vectors=sum(
                g["offset_correction_vectors"] for g in control["groups"]
            ),
            selected_fine_rows=sum(s["refined_rows"] for s in selection),
            source_range_values=16 * 64 * 512,
            source_division_values=2 * 16 * 64 * 512,
            range_rows=16 * 64 * 2,
            sumw_context_bytes=128 * 256,
            independent_dot_words_checked=16 * 64 * 2 * 4 * 128,
            source_scale_products=16 * 64 * 2 * 4 * 128,
            weight_scale_products=16 * 64 * 2 * 4 * 128,
            k_integer_additions=0,
            k_fp32_additions=16 * 64 * 512 if mode == "late" else 0,
            inverse_fp32_additions=(24 if mode == "late" else 52) * 64 * 512,
        )
        assert op["work"] == expected_work
        assert (
            op["logical_rhs_sparse_row_read_bytes"]
            == 128 * expected_work["sparse_128_lane_steps"]
        )
        assert op["reader"] == dict(
            contexts=128,
            rows=8192,
            packet_read_bytes=4 * (16 * 64 * 2 * 263 + 2 * entries),
            decoded_i32_scratch_bytes=1024,
            sparse_entries_read=4 * entries,
        )
        assert op["actual_cache_bytes"] == 555008
        sizes = dict(
            disjoint_bf16_source=589824,
            all_coordinate_codes=524288,
            source_steps=8192,
            source_centers=4096,
            current_w8_bank=32768,
            current_weight_steps=512,
            current_int16_weight_sums=256,
            declared_transform_encoder_scratch=65536,
            scalar_control=4096,
            im2col_reserve=report["im2col_reserve_bytes"],
            high_counts=2048,
            high_indices=8192,
            high_signs=8192,
        )
        reserve = op["argument_reservation"]
        offset = 0
        assert set(sizes) == set(reserve["argument_components"])
        for name, size in sizes.items():
            offset = (offset + 63) // 64 * 64
            assert reserve["argument_components"][name] == dict(
                offset=offset, bytes=size
            )
            offset += size
        assert (
            reserve["argument_reserved_bytes"]
            == (offset + 63) // 64 * 64
            <= 2 * 1024**2
        )
        assert (
            reserve["capacity_fits"]
            and reserve["encoded_cache_logical_bytes"] == 555008
        )
        assert reserve["input_transform_order"] == "vertical-then-horizontal"
        assert len(op["result_panels"]) == 4
        for panel in op["result_panels"]:
            for key, value in events.items():
                assert panel[key] == value, key
            assert (
                panel["state"] == "complete"
                and panel["weight_contexts"] == panel["provider_contexts"] == 32
            )
            assert panel["provider_rows"] == 2048
            assert panel["result_reserved_bytes"] == (
                234496 if mode == "late" else 201728
            )
            assert panel["logical_weight_code_load_bytes"] == 32 * 32768
            assert panel["logical_weight_scale_load_bytes"] == 32 * 512
            assert panel["logical_weight_sum_load_bytes"] == 32 * 256
        rows.append(
            dict(
                capture=op["capture"],
                layer=op["layer"],
                source_groups=op["source_groups"],
                selection=op["selection"],
                work=op["work"],
                metrics=op["metrics"],
                old_final_match=op["original_final_bits_match"],
                source_read_bytes=op["reader"]["packet_read_bytes"],
                sparse_entries=entries,
                logical_rhs_sparse_row_read_bytes=op[
                    "logical_rhs_sparse_row_read_bytes"
                ],
                argument_bytes=reserve["argument_reserved_bytes"],
                cache_bytes=555008,
            )
        )
    return dict(
        mode=mode,
        source_report=str(path.relative_to(root)),
        source_report_sha256=digest(path),
        verified_source_commit=commit,
        source_git_blobs_verified=len(report["source_sha256"]),
        operators=rows,
        maximum_probe_rss_kib=report["maximum_rss_kib"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--early", type=Path, required=True)
    p.add_argument("--late", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    a = audit(ROOT, args.early.resolve(), "early")
    b = audit(ROOT, args.late.resolve(), "late")
    for first, last in zip(a["operators"], b["operators"], strict=True):
        assert (first["capture"], first["layer"]) == (last["capture"], last["layer"])
        assert (
            first["source_groups"] == last["source_groups"]
            and first["selection"] == last["selection"]
        )
        for key in first["work"]:
            if key not in ("k_fp32_additions", "inverse_fp32_additions"):
                assert first["work"][key] == last["work"][key]
    result = dict(
        status="complete",
        early=a,
        late=b,
        audit_source_sha256=digest(Path(__file__)),
        symbolic_inverse_source_sha256=digest(
            Path(__file__).with_name("audit_row_inverse_traffic.py")
        ),
        output_words_reverified=2 * 12 * 16 * 512 * 16,
        limitations=[
            "Historical-source/intermediate hashes and saved counters, not a new numerical tensor execution.",
            "Logical byte actions and declared capacity do not certify physical banks, hardware energy or complete-network accuracy.",
            "Early/late source and integer boundaries match; final output equality to the historical inverse is reported separately.",
        ],
    )
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(args.output / "report.json", result)
    print(
        json.dumps(
            dict(
                status="complete",
                output_words_reverified=result["output_words_reverified"],
                old_final_early=sum(o["old_final_match"] for o in a["operators"]),
                old_final_late=sum(o["old_final_match"] for o in b["operators"]),
            )
        )
    )


if __name__ == "__main__":
    main()
