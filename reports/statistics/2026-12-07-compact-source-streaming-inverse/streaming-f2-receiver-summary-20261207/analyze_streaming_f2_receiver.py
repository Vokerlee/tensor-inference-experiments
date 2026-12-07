"""Portable saved-evidence binding and capacity/count audit; no receiver rerun."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def analyze(root, path):
    r = json.loads(path.read_text())
    assert (
        r["status"] == "complete"
        and r["full_12_operator_coverage"]
        and len(r["operators"]) == 12
    )
    commit = r["experiments"]["commit"]
    assert not r["experiments"]["dirty"]
    for name, checksum in r["source_sha256"].items():
        data = subprocess.check_output(
            ["git", "show", f"{commit}:scripts/{name}"], cwd=root
        )
        assert hashlib.sha256(data).hexdigest() == checksum
    for a, b in (
        ("source_report", "source_report_sha256"),
        ("weight_report", "weight_report_sha256"),
    ):
        assert digest(root / r[a]) == r[b]
    parent = json.loads((root / r["source_report"]).read_text())
    lookup = {(op["capture"], op["layer"]): op for op in parent["operators"]}
    rows = []
    for op in r["operators"]:
        old = lookup[op["capture"], op["layer"]]
        control = next(
            c for c in old["cases"] if c["case"] == "local-zp8-local-w8-late-inverse"
        )
        source = old["cases"][0]
        assert (
            op["receiver_bits_work_and_metrics_verified"]
            and op["unchanged_source_headers_and_codes_verified"]
        )
        for key in ("output_identity", "metrics", "work"):
            assert op[key] == control[key]
        assert op["source"] == source["source"]
        arg = op["argument_reservation"]
        slots = arg["argument_components"]
        ranges = []
        for slot in slots.values():
            assert slot["offset"] % 64 == 0 and slot["bytes"] >= 0
            ranges.append((slot["offset"], slot["offset"] + slot["bytes"]))
        ranges.sort()
        assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))
        assert (
            max(b for a, b in ranges) == arg["argument_reserved_bytes"] <= 2 * 1024**2
        )
        assert slots["im2col_reserve"]["bytes"] == r["im2col_reserve_bytes"]
        assert op["actual_compact_cache_bytes"] == sum(
            slots[k]["bytes"]
            for k in ("all_coordinate_codes", "source_steps", "source_centers")
        )
        assert len(op["result_panels"]) == 4
        for panel in op["result_panels"]:
            assert panel["state"] == "complete" and panel["collector_planes"] == 8
            assert panel["collector_arena_bytes"] == 8 * 64 * 128 * 4
            assert (
                panel["result_reserved_bytes"]
                == panel["collector_arena_bytes"]
                + panel["declared_provider_scratch_bytes"]
                <= 2 * 1024**2
            )
            assert (
                panel["provider_calls"] == 32
                and panel["provider_values_checked"] == 32 * 64 * 128
            )
        assert (
            sum(p["k_fp32_additions"] for p in op["result_panels"])
            == op["work"]["k_fp32_additions"]
        )
        assert (
            sum(p["inverse_fp32_additions"] for p in op["result_panels"])
            == op["work"]["inverse_fp32_additions"]
        )
        assert (
            sum(p["external_output_commit_bytes"] for p in op["result_panels"])
            == op["external_output_tensor_bytes"]
        )
        rows.append(
            dict(
                capture=op["capture"],
                layer=op["layer"],
                argument_bytes=arg["argument_reserved_bytes"],
                result_bytes=max(
                    p["result_reserved_bytes"] for p in op["result_panels"]
                ),
                cache_bytes=op["actual_compact_cache_bytes"],
                weight_contexts=sum(p["weight_contexts"] for p in op["result_panels"]),
                input_transform_fp32_additions=arg["source_transform_fp32_additions"],
                array_egress_bytes=op["work"]["low_array_vectors"] * 512,
                output_words=op["external_output_tensor_bytes"] // 4,
            )
        )
    return dict(
        status="complete",
        source_report=str(path.relative_to(root)),
        source_report_sha256=digest(path),
        verified_source_commit=commit,
        source_git_blobs_verified=len(r["source_sha256"]),
        operators=rows,
        receiving_output_words_reverified=sum(o["output_words"] for o in rows),
        encoded_source_values_reverified=12 * 16 * 64 * 512,
        source_header_rows_reverified=12 * 2 * 16 * 64,
        total_input_transform_additions=sum(
            o["input_transform_fp32_additions"] for o in rows
        ),
        total_weight_contexts=sum(o["weight_contexts"] for o in rows),
        total_fixed_array_egress_bytes=sum(o["array_egress_bytes"] for o in rows),
        maximum_probe_rss_kib=r["maximum_rss_kib"],
        limitations=[
            "Saved identities, historical source blobs and arithmetic/count/capacity formulas are audited; no independent receiver or model execution occurs here.",
            "The source probe executes all products and requires matching prior outputs/work/metrics, but physical ARG/RESULT scratch, bank ports/DMA and application-wide general-memory residency are not proved.",
            "Caching and inverse reassociation are established controls, not evidence of new algorithmic novelty or measured hardware energy.",
        ],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repository", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    r = analyze(args.repository.resolve(), args.source.resolve())
    r["analysis_sha256"] = digest(Path(__file__))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(
        json.dumps(r, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                k: r[k]
                for k in (
                    "status",
                    "source_git_blobs_verified",
                    "receiving_output_words_reverified",
                    "encoded_source_values_reverified",
                    "total_weight_contexts",
                    "maximum_probe_rss_kib",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
