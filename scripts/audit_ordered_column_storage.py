"""Independent byte admission and semantic column/K cache replay.

No ordered-column producer, inverse, footprint, planner or permutation helper
is imported. Reuse the independent typed inventory/cache arithmetic and header
coverage audit, with explicit column-lifetime options.
"""

import argparse
import json
from pathlib import Path

from array_evidence_audit import digest
from audit_typed_convolution_storage import event_replay, inventory
from convolution_context_headers import read_campaign
from experiment_evidence import save_report, source_provenance
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]
SERVICE = dict(
    inflight_state_bytes_per_packet=512,
    descriptor_bytes_per_packet=64,
    version_tag_bytes_per_vector=8,
    prefix_tag_bytes_per_vector=8,
)


def check_row(row):
    streamed = row["execution_order"] == "panel,column,K,orbit,piece,row"
    expected_order = (
        "panel,column,K,orbit,piece,row"
        if "-ordered-" in row["case"] or "-rowwise-" in row["case"]
        else "panel,K,orbit,piece,row"
    )
    if row["execution_order"] != expected_order:
        raise ValueError("matched consumer execution descriptor required")
    geometry = dict(input_geometry="complex46", format=row["case"].rsplit("-", 1)[1])
    r, contract = row["cohort_regions"], row["contract"]
    if type(r) is not int or not 1 <= r <= row["regions"]:
        raise ValueError("bounded complete cohort required")

    def use(count):
        return inventory(
            geometry,
            row["channels"],
            row["outputs"],
            count,
            row["slots"],
            contract,
            SERVICE,
            ordered_columns=streamed,
            rowwise_columns="-rowwise-" in row["case"],
        )

    actual = use(r)
    if (
        actual != row["inventory"]
        or actual["argument_peak_bytes"] > contract["argument_bytes"]
        or actual["result_peak_bytes"] > contract["result_bytes"]
    ):
        raise ValueError("typed column inventory/admission changed")
    following = None if r == row["regions"] else use(r + 1)
    if following != row["next_cohort_inventory"]:
        raise ValueError("next cohort inventory changed")
    if (
        following is not None
        and following["argument_peak_bytes"] <= contract["argument_bytes"]
        and following["result_peak_bytes"] <= contract["result_bytes"]
    ):
        raise ValueError("cohort is not maximal")
    area = row["regions"] * row["outputs"]
    if row["spatial_logical_accesses"] != dict(
        spatial_partial_read_bytes=224 * area,
        spatial_partial_write_bytes=288 * area,
        spatial_final_read_bytes=64 * area,
    ):
        raise ValueError("spatial partial traffic omitted")
    return streamed


def audit(path):
    with lines(path) as stream:
        report = json.load(stream)
    if report["status"] != "complete":
        raise ValueError("complete column storage campaign required")
    methods = {}
    for source in report["inputs"]:
        parent = ROOT / source["path"]
        if digest(parent) != source["sha256"]:
            raise ValueError("current source evidence changed")
        with lines(parent) as stream:
            labels = [
                case["case"]
                for case in json.load(stream)["cases"]
                if "-ordered-" in case["case"]
                or "-packed-" in case["case"]
                or "-rowwise-" in case["case"]
            ]
        _, current = read_campaign(parent, labels)
        methods.update(current)
    seen = set()
    for row in report["scenarios"]:
        streamed = check_row(row)
        key = row["case"], row["layer"], row["contract"]["padded_source"], row["slots"]
        if key in seen:
            raise ValueError("duplicate scenario")
        seen.add(key)
        item = methods[row["case"]]
        contexts = item["contexts"][row["layer"]]
        if row["inherited_quality"] != item["case"]["vs_native"]:
            raise ValueError("quality inheritance changed")
        for policy in ("lru", "mru", "min"):
            expected = event_replay(
                contexts,
                row["cohort_regions"],
                row["slots"],
                policy,
                ordered_columns=streamed,
            )
            if expected != row["policies"][policy]:
                raise ValueError("column/K cache or PE event changed")
        original = event_replay(
            contexts, 16, row["slots"], "lru", ordered_columns=streamed
        )
        if original != row["original_cohort_lru"]:
            raise ValueError("original cohort permutation changed")
    required = {
        (label, layer, padded, slots)
        for label, item in methods.items()
        for layer in item["calls"]
        for padded in (False, True)
        for slots in (1, 4, 16)
    }
    if seen != required:
        raise ValueError("complete matched scenarios required")
    for summary in report["summaries"]:
        rows = [
            row
            for row in report["scenarios"]
            if row["case"] == summary["case"]
            and row["contract"]["padded_source"] == summary["padded_source"]
            and row["slots"] == summary["slots"]
        ]
        if (
            summary["layers"] != len(rows)
            or summary["minimum_cohort"] != min(row["cohort_regions"] for row in rows)
            or summary["maximum_cohort"] != max(row["cohort_regions"] for row in rows)
        ):
            raise ValueError("summary coverage changed")
        for policy, values in summary["policies"].items():
            if values != {
                key: sum(row["policies"][policy][key] for row in rows) for key in values
            }:
                raise ValueError("summary events changed")
    return dict(
        scenarios=len(seen),
        cache_policy_replays=3 * len(seen),
        summaries=report["summaries"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_typed_convolution_storage.py",
            "audit_coherent46_headers.py",
            "convolution_context_headers.py",
            "convolution_residency.py",
            "operand_replacement.py",
            "statistical_jsonl.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    result = audit(args.report)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete", **provenance, report_sha256=digest(args.report), **result
        ),
    )


if __name__ == "__main__":
    main()
