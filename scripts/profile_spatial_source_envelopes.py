"""Ideal source/query/inverse demand envelopes on existing joint-mode traces."""

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from profile_spatial_receiver_resources import work
from profile_spatial_source_packets import dense_stream_bytes, price_call
from replay_spatial_joint_thresholds import causal_counts, query_table
from spatial_work_envelope import Contract, envelope


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "spatial_work_envelope.py",
    "profile_spatial_receiver_resources.py",
    "spatial_inverse_program.py",
    "profile_spatial_source_packets.py",
    "spatial_source_packet.py",
    "replay_spatial_joint_thresholds.py",
    "spatial_joint_thresholds.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def scenarios(records):
    for source, bandwidth, lanes, (predictor, units) in product(
        ("fp32", "bf16", "packed"),
        (256, 512, 1024),
        (0, 1, 2, 4),
        (("cold", 0), ("cold", 1), ("cold", 4), ("last", 1), ("last", 4)),
    ):
        for bits in (5, 6, 7, 8) if source == "packed" else (6,):
            contract = Contract(source, bandwidth, lanes, units, predictor, bits)
            stages = {}
            for record in records:
                result = envelope(record, contract)
                stage = record["layer"].split(".")[1]
                counts = stages.setdefault(stage, Counter())
                counts.update(
                    dense=result["dense"],
                    candidate=result["candidate"],
                    calls=1,
                    shorter=int(result["candidate"] < result["dense"]),
                    equal=int(result["candidate"] == result["dense"]),
                    longer=int(result["candidate"] > result["dense"]),
                    dense_source_at_max=int(
                        result["dense_demands"]["source"] == result["dense"]
                    ),
                    candidate_source_at_max=int(
                        result["candidate_demands"]["source"] == result["candidate"]
                    ),
                )
            totals = Counter()
            for values in stages.values():
                totals.update(values)
            yield dict(
                contract=asdict(contract),
                totals=dict(totals),
                stages={key: dict(value) for key, value in stages.items()},
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(gzip.decompress(args.parent.read_bytes()))
    settings = parent["settings"]
    assert parent["status"] == "complete"
    assert settings["energy_allocator"] == "joint" and settings["tile_size"] == 4
    assert (
        settings["product_oracle"] == "cpu-int8"
        and settings["fold_inverse_normalization"]
    )
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(exist_ok=False)
    table = query_table()
    report = dict(
        status="running",
        **provenance,
        parent=dict(
            path=str(args.parent.resolve().relative_to(ROOT)),
            sha256=digest(args.parent),
        ),
        settings=settings,
        cases=[],
        scope=[
            "Ideal maxima of independent work demands, not causal schedules, actual chip cycles, energy, speedup bounds or whole-model latency. Fill/drain, weight setup, readiness, buffers and contention are omitted.",
            "Source bandwidths256/512/1024B per abstract opportunity are explicit alternatives, separate from the fixed256B matrix input and128-FP32 result interfaces. No actual general-memory bus is inferred.",
            "FP32/BF16 source formats are hypothetical placements on the saved FP32 trajectories, not a new BF16 numerical run. Prepared mixed packet bytes are derived from saved modes, not re-encoded hidden activations; encoding/prepass costs are outside that source scenario.",
            "Complete partial/bias service is one declared pipeline opportunity; inverse either shares that resource or has1/2/4 dedicated vector lanes. Query units price complete price predicates, not one scalar comparator or a free circuit.",
            "Query work reuses the already validated causal-last hint; current prices only determine offline replay work. Modes, outputs and model weights do not change. Source observation, boundaries, transform/codec service and physical controller implementation remain additional.",
            "Only the selected18 output projections are covered. All K/N tails and dense final writes are paid. Counts and inherited task metrics do not establish energy, population quality or speed superiority.",
        ],
    )
    save_report(args.output / "report.json", report)
    for case in parent["cases"]:
        if "energy-t" not in case["case"]:
            continue
        path = args.parent.parent / Path(case["arrays"]).name
        assert digest(path) == case["arrays_sha256"]
        records = []
        with np.load(path, allow_pickle=False) as arrays:
            for call in case["calls"]:
                prefix = call["trace_prefix"]
                widths = arrays[prefix + "-widths"]
                truth = arrays[prefix + "-joint-high_prices"]
                cold = arrays[prefix + "-joint-evaluations"]
                _, hints = causal_counts(truth, cold, table, "last")
                h, w, k, n = call["shape"]
                edge = h * w - len(widths) * 16
                assert widths.shape == ((h // 4) * (w // 4), 16)
                assert edge == call["direct_edge_rows"]
                assert int(np.count_nonzero(widths)) + edge == call["retained_rows"]
                assert int(cold.sum()) == call["source_price_evaluations"]
                counts = work(
                    call,
                    widths,
                    4,
                    not case["case"].startswith("identity"),
                    folded=True,
                )
                assert counts["inverse_add_uops"] * n == call[
                    "compiled_inverse_adds"
                ] * ((n + 127) // 128)
                assert call["compiled_inverse_halves"] == 0
                packed = price_call(call, widths, 4)
                record = dict(
                    layer=call["layer"],
                    input_index=call["input_index"],
                    shape=call["shape"],
                    packets=len(widths),
                    source_values=h * w * k,
                    retained_rows=call["retained_rows"],
                    final_vectors=h * w * ((n + 127) // 128),
                    packed_source_bytes=packed["packed_source_bytes"],
                    fixed_packed_bytes={
                        str(bits): dense_stream_bytes(h * w, k, bits)
                        for bits in (5, 6, 7, 8)
                    },
                    queries=dict(cold=int(cold.sum()), last=int(hints.sum())),
                    source_transform_adds=call["source_transform_adds"],
                    integer_square_values=call["integer_square_values"],
                    **counts,
                )
                assert (
                    record["dense_matrix_vector_issues"] * 32768
                    == call["dense_k256_n128_products"]
                )
                assert (
                    record["retained_matrix_vector_issues"] * 32768
                    == call["retained_k256_n128_products"]
                )
                records.append(record)
        report["cases"].append(
            dict(
                case=case["case"],
                array=dict(
                    path=str(path.resolve().relative_to(ROOT)), sha256=digest(path)
                ),
                inherited_metrics={
                    key: value
                    for key, value in case["metrics"].items()
                    if key != "predictions"
                },
                records=records,
                scenarios=list(scenarios(records)),
            )
        )
        save_report(args.output / "report.json", report)
        print("COMPLETE_CASE", case["case"], len(records), flush=True)
    report["status"] = "complete"
    save_report(args.output / "report.json", report)
    print(
        dict(
            status="complete",
            calls=sum(len(case["records"]) for case in report["cases"]),
            scenarios=sum(len(case["scenarios"]) for case in report["cases"]),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
