"""Audit saved graph routes, retained source payloads and placement equivalence.

This checks saved graph consistency, not a second alias-analysis compiler or
physical peak-memory proof. Separate saved-array audits verify final quality.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def check_layer(layer, mode, settings, plan):
    row = None if plan is None else plan["layers"][layer["layer"]]
    actual = mode
    if mode == "producer-pre8" and settings["route_policy"] != "all":
        eligible = row["writer_eligible"]
        selected = eligible if settings["route_policy"] == "eligible" else not eligible
        actual = "producer-pre8" if selected else "raw-post8"
    assert layer["source_mode"] == actual
    n, c, h, w = layer["input_shape"]
    storage = layer["source_storage"]
    owned = (
        mode == "producer-pre8"
        and settings["source_placement"] == "writer"
        and row["writer_eligible"]
        and actual == "producer-pre8"
    )
    if owned:
        groups = (c + 127) // 128
        assert storage["code_bytes"] == n * groups * 128 * h * w
        assert storage["tag_bytes"] == 2 * n * groups * h * w
        assert (
            storage["retained_tensor_bytes"]
            == storage["code_bytes"] + storage["tag_bytes"]
        )
        assert storage["original_bf16_payload_bytes"] == 2 * n * c * h * w
        assert (
            storage["stored_full_input_bf16_values"]
            == storage["stored_global_i32_exponent_values"]
            == 0
        )
    else:
        assert storage["retained_input_bf16_bytes"] == 2 * n * c * h * w
    for batch in layer["source_batches"]:
        assert batch["source_placement"] == ("writer" if owned else "consumer")
        regions = len(batch["locations_yx"])
        if actual == "producer-pre8":
            assert batch["tagged_codes"]["shape"] == [
                regions,
                ((c + 127) // 128) * 128,
                6,
                6,
            ]
            assert batch["tagged_headers"]["shape"] == [regions, (c + 127) // 128, 6, 6]
            if owned:
                assert batch["raw_patch_identity"] is None
        else:
            assert not batch["stripes"] and layer["work"]["high_vectors"] == 0
    return owned


def graph_consistency(plan):
    for block in plan["blocks"].values():
        nodes = {row["name"]: row for row in block["nodes"]}
        consumers = {row["target"] for row in block["convolutions"]}
        matrix_nodes = {
            r["name"]
            for r in block["nodes"]
            if r["operation"] == "call_module" and r["target"] in consumers
        }
        for row in block["convolutions"]:
            source = nodes[row["source_node"]]
            assert source["users"] == row["source_users"]
            assert row["other_consumers"] == [
                name for name in source["users"] if name not in matrix_nodes
            ]
            if row["writer_eligible"]:
                assert (
                    not row["other_consumers"] and source["operation"] == "call_module"
                )
                assert row["writer_target"] == source["target"]
    for name, row in plan["layers"].items():
        if row["writer_eligible"]:
            assert row["writer_target"] and not row["other_consumers"]


def equivalent(current, previous):
    assert (
        current["selected_layers"] == previous["selected_layers"]
        and current["crop"] == previous["crop"]
    )
    checked = 0
    for actual, old in zip(current["cases"], previous["cases"], strict=True):
        for key in (
            "mode",
            "output_identity",
            "quality",
            "issued_vectors",
            "two_product_rows",
        ):
            assert actual[key] == old[key], key
        for layer, prior in zip(actual["layers"], old["layers"], strict=True):
            for key in ("layer", "work", "input_statistics"):
                assert layer[key] == prior[key], key
            for batch, past in zip(
                layer["source_batches"], prior["source_batches"], strict=True
            ):
                for field in (
                    "locations_yx",
                    "grid_statistics",
                    "tagged_headers",
                    "tagged_codes",
                    "stripes",
                ):
                    if field in past:
                        assert batch[field] == past[field], field
                        if field in ("tagged_codes", "tagged_headers"):
                            checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        ("audit_owned_source.py", "array_evidence_audit.py", "experiment_evidence.py"),
    )
    report = json.loads(args.source.read_text())
    assert report["status"] == "complete" and not report["experiments"]["dirty"]
    for name, expected in report["source_sha256"].items():
        blob = subprocess.check_output(
            ["git", "show", report["experiments"]["commit"] + ":scripts/" + name],
            cwd=ROOT,
        )
        assert hashlib.sha256(blob).hexdigest() == expected
    owned_count = checked_layers = 0
    for case in report["cases"][1:]:
        assert len(case["layers"]) == 6
        graphs = case["source_graphs"]
        plan = graphs[0] if graphs else None
        if plan is not None:
            assert len(graphs) == 1
            graph_consistency(plan)
        for layer in case["layers"]:
            owned_count += check_layer(layer, case["mode"], report["settings"], plan)
            checked_layers += 1
    if report["settings"]["source_placement"] == "writer":
        assert owned_count == 3
    else:
        assert owned_count == 0
    hashes = 0
    if "previous_report" in report:
        path = ROOT / report["previous_report"]
        assert digest(path) == report["previous_sha256"]
        hashes = equivalent(report, json.loads(path.read_text()))
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    save_report(
        output / "report.json",
        dict(
            status="complete",
            **provenance,
            source_report=str(args.source.resolve().relative_to(ROOT)),
            source_report_sha256=digest(args.source),
            layers_checked=checked_layers,
            owned_layers_checked=owned_count,
            paired_source_hash_records_checked=hashes,
            limitations=[
                "Saved graph/route/retained-payload consistency and declared placement-equivalence audit only. Not a second source encoder, alias-analysis compiler, neural-network forward, allocator-peak measurement or physical energy model."
            ]
        ),
    )


if __name__ == "__main__":
    main()
