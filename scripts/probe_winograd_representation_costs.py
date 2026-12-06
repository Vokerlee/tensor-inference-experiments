"""Compare three explicit finite Winograd representation schedules using metadata.

No energy prices, new tensor arithmetic or neural quality are measured. The
materialized stage is an AVAILABLE subset of64MiB after other live data, not a
complete global-memory allocation or a claim that full tensors fit.
"""

import argparse
from itertools import product
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from joint_raw_winograd import Policy, audit_weight_trace, weight_contract
from materialized_winograd_retention import (
    MaterializedPolicy,
    frontier as materialized_frontier,
)
from probe_joint_raw_winograd import captured_shapes
from producer_stream_retention import ProducerPolicy, frontier as producer_frontier
from winograd_representation_actions import ACTION_NAMES, raw_actions


ROOT = Path(__file__).resolve().parents[1]


def clean_report(path):
    report = json.loads(path.read_text())
    assert report["status"] == "complete" and report["experiments"]["dirty"] is False
    for name, value in report["source_sha256"].items():
        assert Path(name).name == name and digest(ROOT / "scripts" / name) == value
    return report


def verify_inputs(raw_path, audit_path, producer_path, pair_path):
    raw, audit, producer, pair = [
        clean_report(p) for p in (raw_path, audit_path, producer_path, pair_path)
    ]
    assert audit["source_report_sha256"] == digest(raw_path)
    assert audit["frontier_points_checked"] == raw["frontier_points"]
    assert audit["profiles_checked"] == raw["profiles_checked"]
    source_path = ROOT / raw["source_report"]
    assert digest(source_path) == raw["source_report_sha256"]
    source = json.loads(source_path.read_text())
    assert len(source["operators"]) == len(producer["operators"]) == 48
    parent_path = ROOT / producer["source_report"]
    assert digest(parent_path) == producer["source_report_sha256"]
    total = coordinates = 0
    for old, new in zip(source["operators"], producer["operators"], strict=True):
        for key in (
            "capture",
            "layer",
            "source_arrays_sha256",
            "weight_fp32_sha256",
            "bias_fp32_sha256",
        ):
            assert old[key] == new[key]
        for group in new["groups"]:
            tags = {(c["coordinate"], c["column"]) for c in group["coordinates"]}
            assert (
                tags == set(product(range(4), repeat=2))
                and len(group["coordinates"]) == 16
            )
            k = group["channels"]
            assert 0 < k <= 256 and group["transform_scratch_bytes"] == 4 * k
            assert group["digit_buffer_bytes"] == 2 * k
            for coordinate in group["coordinates"]:
                m = coordinate["windows"]
                assert (
                    coordinate["channels"] == k
                    and sum(coordinate["presence_histogram"]) == m
                )
                assert group["common_header_bytes"] == 2 * m
                total += m * k
                coordinates += 1
    assert (
        total == producer["code_values_checked"]
        and coordinates == producer["coordinates_checked"]
    )
    assert (
        pair["additional_partial_register_bytes"]
        == pair["caller_owned_matrix_result_vector_bytes"]
        == 512
    )
    assert {(c["k"], c["repeated_weight"]) for c in pair["cases"]} == set(
        product((1, 7, 128, 256), (-128, -127, -1, 0, 1, 127))
    )
    assert len(pair["cases"]) == 24 and all(
        c["checked_values"] == 65279 for c in pair["cases"]
    )
    assert pair["uniform_dot_values_checked"] == 24 * 65279
    assert pair["directed_boundary_values_checked"] == 9 * 16384
    return raw, source


def weight_modes(shape):
    equivalents = {}
    for name in ("padded", "compact-expanded", "live"):
        signature = tuple(weight_contract(shape, Policy(weights=name)).items())
        equivalents.setdefault(signature, []).append(name)
    return list(equivalents.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "raw-schedules",
        "raw-audit",
        "producer-stream",
        "radix-proof",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--stage-mib", type=int, nargs="+", default=[4, 64])
    args = parser.parse_args()
    if len(set(args.stage_mib)) != len(args.stage_mib) or any(
        not 1 <= m <= 64 for m in args.stage_mib
    ):
        parser.error("distinct available stage budgets in1..64MiB required")
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "winograd_representation_actions.py",
            "producer_stream_retention.py",
            "materialized_winograd_retention.py",
            "joint_raw_winograd.py",
            "raw_winograd_retention.py",
            "operand_replacement.py",
            "probe_joint_raw_winograd.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    raw, source = verify_inputs(
        args.raw_schedules, args.raw_audit, args.producer_stream, args.radix_proof
    )
    shapes, operators, captures = captured_shapes(source)
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    inputs = {
        name: dict(report=str(path.resolve().relative_to(ROOT)), sha256=digest(path))
        for name, path in (
            ("raw_schedules", args.raw_schedules),
            ("raw_audit", args.raw_audit),
            ("producer_stream", args.producer_stream),
            ("radix_proof", args.radix_proof),
        )
    }
    report = dict(
        status="running",
        **provenance,
        inputs=inputs,
        operators=operators,
        captured_shapes=captures,
        action_names=list(ACTION_NAMES),
        raw_controls=[],
        profiles=[],
        limitations=[
            "Listed logical actions and declared rectangular schedules, not all legal schedules or a complete physical energy/control model.",
            "Producer BF16-to-I8 recoding happens at every source ingress; BF16 remains in general memory for VPU/fanout readers. No global-format memory saving is borrowed.",
            "One- and two-part actions are dense conditional controls, not measured full-image digit rates or universal lower/upper quality guarantees.",
            "Materialized preparation and consumption share transient arguments but preserve the same weight-slot offsets; stage budgets exclude other live graph data.",
            "Six fixed preparation caps explore subblocking; no optimality over arbitrary preparation partitions or bank mappings is claimed.",
            "Raw-frontier projection adds only constants/nonnegative copies of its original varying axes; prior pruning remains valid within that declared family.",
            "No new tensor/model inference. Linked arithmetic and sampled code identities do not establish complete-network quality, physical clocks or energy. A hardware cost map and bank/service analysis are additional.",
        ],
    )
    for i, profile in enumerate(raw["profiles"]):
        shape = shapes[profile["shape_key"]]
        for j, row in enumerate(profile["frontier"]):
            report["raw_controls"].append(
                dict(
                    raw_profile=i,
                    raw_row=j,
                    shape_key=profile["shape_key"],
                    line_bytes=profile["line_bytes"],
                    policy=profile["policy"],
                    tile_windows=row["tile_windows"],
                    cohorts=row["cohorts"],
                    cache_slots=row["cache_slots"],
                    weight_fetches=row["weight_fetches"],
                    argument_reserved_bytes=row["argument_reserved_bytes"],
                    result_reserved_bytes=row["result_reserved_bytes"],
                    actions=raw_actions(shape, row),
                )
            )
    for key, shape in shapes.items():
        for aliases, line in product(weight_modes(shape), (0, 131072)):
            weights = aliases[0]
            for source_mode, loop, cache in product(
                ("retained", "stripe"), ("cohort", "panel"), ("cold", "mru")
            ):
                layouts = (
                    ("compact", "padded128") if shape.channels % 128 else ("compact",)
                )
                headers = (
                    ("source", "current")
                    if source_mode == "retained" and shape.channels > 256
                    else ("source",)
                )
                for layout, header in product(layouts, headers):
                    policy = ProducerPolicy(
                        source_mode, loop, weights, cache, layout, header
                    )
                    profile = producer_frontier(shape, policy, line_bytes=line)
                    assert profile["frontier"]
                    for row in profile["frontier"]:
                        row["weight_replay"] = audit_weight_trace(
                            row, policy.base(), profile["weight_contract"]
                        )
                    profile.update(shape_key=key, equivalent_weight_modes=aliases)
                    report["profiles"].append(profile)
            for prep, storage, cache, stage in product(
                ("window", "cap4", "cap8", "cap16", "cap32", "cohort"),
                ("coordinate", "retained", "argument"),
                ("cold", "mru"),
                args.stage_mib,
            ):
                if storage == "argument" and stage != args.stage_mib[0]:
                    continue
                policy = MaterializedPolicy(prep, storage, weights, cache)
                profile = materialized_frontier(
                    shape, policy, line_bytes=line, stage_budget=stage * 1024**2
                )
                assert profile["frontier"]
                for row in profile["frontier"]:
                    row["weight_replay"] = audit_weight_trace(
                        row, policy.base(), profile["weight_contract"]
                    )
                profile.update(shape_key=key, equivalent_weight_modes=aliases)
                report["profiles"].append(profile)
        save_report(output / "report.json", report)
        print(
            f"shape {key}: {len(report['profiles'])} cumulative profiles audited",
            flush=True,
        )
    report.update(
        status="complete",
        unique_shapes=len(shapes),
        raw_points_projected=len(report["raw_controls"]),
        profiles_checked=len(report["profiles"]),
        frontier_points=sum(len(p["frontier"]) for p in report["profiles"]),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
