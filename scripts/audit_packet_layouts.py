"""Audit preserved packet lengths and service evidence without codec imports.

This verifies accounting and recorded trajectory identities, not an independent
quantizer, feasible hardware schedule or energy model. No model is loaded.
"""

import argparse
import gzip
import json
from math import ceil
from pathlib import Path

from array_evidence_audit import digest
from audit_byte_window_trajectories import audit as audit_trajectory
from experiment_evidence import complete_report, save_report, source_provenance


def audit_record(record, rows):
    lengths, stats = record["compact_row_bytes"], record["statistics"]
    assert len(lengths) == rows and all(type(n) is int and n > 0 for n in lengths)
    assert sum(lengths) + 8 == record["encoded_bytes"]
    assert stats["context_bytes"] == 8 and stats["padding_bytes"] == 0
    components = (
        "context_bytes",
        "row_header_bytes",
        "code_bytes",
        "low_bytes",
        "index_bytes",
        "bitmap_bytes",
    )
    assert sum(stats.get(k, 0) for k in components) == record["encoded_bytes"]
    for width in (64, 128, 256):
        key = str(width)
        aligned = 1 + sum(ceil(n / width) for n in lengths)
        assert record["row_aligned_beats"][key] == aligned
        assert record["row_aligned_bytes"][key] == aligned * width
        assert record["stream_beats"][key] == ceil(record["encoded_bytes"] / width)


def add_record(total, record, panels):
    total["encoded_bytes"] = total.get("encoded_bytes", 0) + record["encoded_bytes"]
    for key in ("statistics", "row_aligned_bytes", "stream_beats", "row_aligned_beats"):
        target = total.setdefault(key, {})
        for field, value in record[key].items():
            target[field] = target.get(field, 0) + value
    for layout in ("stream", "row_aligned"):
        target = total.setdefault(layout + "_arg_read_beats", {})
        for width, value in record[layout + "_beats"].items():
            target[width] = target.get(width, 0) + value * panels


def audit_layouts(directory, report):
    variant = next(v for v in report["variants"] if v["mode"] == "a9")
    path = directory / variant["packet_layouts"]
    assert digest(path) == variant["packet_layouts_sha256"]
    calls = variant["calls"]
    totals, shapes, counts, words = {}, {}, {}, 0
    with gzip.open(path, "rt") as stream:
        for line in stream:
            item = json.loads(line)
            projection = item["projection"]
            call = calls[projection]
            m, k = call["input_shape"]
            panels = ceil(call["output_shape"][1] / 128)
            context = counts.get(projection, 0)
            assert item["context"] == context
            counts[projection] = context + 1
            valid_m, valid_k = item["valid_m"], item["valid_k"]
            assert 0 < valid_m <= 128 and 0 < valid_k <= 256
            shapes.setdefault(projection, []).append((valid_m, valid_k))
            words += valid_m * valid_k
            assert len(item["controls"]) == 17
            for label, record in item["controls"].items():
                audit_record(record, valid_m)
                add_record(
                    totals.setdefault(projection, {}).setdefault(label, {}),
                    record,
                    panels,
                )
    for projection, call in enumerate(calls):
        m, k = call["input_shape"]
        expected = sorted(
            (min(128, m - i), min(256, k - j))
            for i in range(0, m, 128)
            for j in range(0, k, 256)
        )
        assert sorted(shapes[projection]) == expected
        assert totals[projection] == call["receiver_work"]["packet_storage"]
        evidence = call["receiver_work"]["packet_evidence"]
        assert evidence["contexts"] == len(expected)
        assert evidence["source_code_words"] == m * k
        assert evidence["compact_reference_code_words_verified"] == 17 * m * k
        assert evidence["aligned_reference_code_words_verified"] == 6 * m * k
        assert evidence["forwarded_decoded_code_words"] == m * k
    assert set(counts) == set(range(len(calls)))
    return dict(
        projections=len(calls),
        contexts=sum(counts.values()),
        source_words=words,
        control_records=17 * sum(counts.values()),
    )


def audit_demand(result, config):
    if not result["feasible"]:
        assert result["reason"]
        return
    resources = result["resources"]
    floor = max(resources.values())
    assert result["service_floor"] == floor
    assert result["bottlenecks"] == [k for k, v in resources.items() if v == floor]
    for resource, port in (
        ("argument", config["argument_port"]),
        ("result", config["result_port"]),
    ):
        read, write = (
            result[f"{resource}_{direction}_beats"] for direction in ("read", "write")
        )
        expected = read + write if port == "1rw" else max(read, write)
        assert resources[resource] == expected
    assert resources["vector"] == ceil(result["vector_jobs"] / config["vector_units"])
    for name in ("argument", "result"):
        assert result["reserved"][name + "_bytes"] <= config[name + "_bytes"]


def audit_floor(directory, report):
    path = directory / report["details"]
    assert digest(path) == report["details_sha256"]
    totals, matrices, count = {}, set(), 0
    with gzip.open(path, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            result = record["demand"]
            audit_demand(result, report["configurations"][record["scenario"]])
            key = record["group"], record["scenario"], record["control"]
            total = totals.setdefault(
                key,
                dict(
                    feasible_matrices=0,
                    sum_service_floor=0,
                    bottlenecks={},
                    resources={},
                ),
            )
            if result["feasible"]:
                total["feasible_matrices"] += 1
                total["sum_service_floor"] += result["service_floor"]
                for resource, value in result["resources"].items():
                    total["resources"][resource] = (
                        total["resources"].get(resource, 0) + value
                    )
                for resource in result["bottlenecks"]:
                    total["bottlenecks"][resource] = (
                        total["bottlenecks"].get(resource, 0) + 1
                    )
            matrices.add(record["matrix"])
            count += 1
    for group, values in report["groups"].items():
        for scenario, cases in values["cases"].items():
            for label, result in cases.items():
                assert totals[group, scenario, label] == result
            valid = {
                k: v
                for k, v in cases.items()
                if v["feasible_matrices"] == values["matrices"]
            }
            binary = {k: v for k, v in valid.items() if k.startswith("binary")}
            if binary:
                baseline = min(binary, key=lambda k: binary[k]["sum_service_floor"])
                selected = min(valid, key=lambda k: valid[k]["sum_service_floor"])
                assert values["frontiers"][scenario] == dict(
                    baseline=baseline,
                    selected=selected,
                    reduction_of_sum_floors=1
                    - valid[selected]["sum_service_floor"]
                    / binary[baseline]["sum_service_floor"],
                )
    assert count == report["cases"] and matrices == set(range(report["matrices"]))
    return dict(cases=count, matrices=len(matrices), aggregate_controls=len(totals))


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", type=Path, required=True)
    p.add_argument("--historical", type=Path, required=True)
    p.add_argument("--floor", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    source = source_provenance(
        root,
        (
            Path(__file__).name,
            "audit_byte_window_trajectories.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    full, historical, floor = (
        complete_report(getattr(a, name)) for name in ("full", "historical", "floor")
    )
    trajectories = audit_trajectory(full, historical)
    a.output.resolve().relative_to(root / "results")
    a.output.parent.mkdir(parents=True, exist_ok=False)
    save_report(
        a.output,
        dict(
            status="complete",
            **source,
            scope=__doc__,
            parents={
                name: digest(getattr(a, name) / "report.json")
                for name in ("full", "historical", "floor")
            },
            layouts=audit_layouts(a.full, full),
            floors=audit_floor(a.floor, floor),
            trajectory_identities_exact=[v["mode"] for v in trajectories],
        ),
    )


if __name__ == "__main__":
    main()
