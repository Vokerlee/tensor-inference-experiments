"""Matched saved-mode source ledger with charged prepared-observer reads."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from spatial_observer_composition import compose, summarize


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument(
        "--observer-lanes", type=int, choices=(16, 32, 64, 128), default=128
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_observer_composition.py",
            "profile_spatial_source_obligations.py",
            "profile_spatial_source_packets.py",
            "spatial_source_packet.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    parent = json.loads(gzip.decompress(args.parent.read_bytes()))
    assert (
        parent["status"] == "complete"
        and parent["settings"]["energy_allocator"] == "joint"
    )
    assert parent["settings"]["tile_size"] == 4
    assert (
        parent["settings"]["product_oracle"] == "cpu-int8"
        and parent["settings"]["fold_inverse_normalization"]
    )
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        parent=dict(
            path=str(args.parent.resolve().relative_to(ROOT)),
            sha256=digest(args.parent),
        ),
        observer_lanes=args.observer_lanes,
        settings=parent["settings"],
        cases=[],
        scope=[
            "Saved-mode geometry/count replay only; no new model inference, source codes, task outputs or calibration.",
            "Inline memory graph reuses the historical materialized-fine8 obligations. Literal prepared observer adds an all-fine word read; producer fusion is not inferred from prepared-source service.",
            "Literal observer reserves fixed256B group slots, including unaccessed K-tail padding. Old inline fine buffers store valid K values. Reservations are not minimum liveness, a new bank writer or joint ARG/RESULT/weight fit.",
            "Packed argument metadata is fetched once; coefficient/edge strips repeat per N128 panel. Full word reads and fixed5/6/7/8 streams retain source tails/alignment.",
            "Subset byte-price thresholds cover named fine and argument edges only with hypothetical uniform prices per edge. No total energy/speed/impossibility bound or memory-technology equivalence.",
            "Other range/transform/encoder/control/inverse operations, source readiness and SRAM transactions remain separate. No extra receiving matrix multiplication enters any decision.",
        ],
    )
    for case in parent["cases"]:
        if "energy-t" not in case["case"]:
            continue
        path = args.parent.parent / Path(case["arrays"]).name
        assert digest(path) == case["arrays_sha256"]
        records = []
        with np.load(path, allow_pickle=False) as data:
            for call in case["calls"]:
                records.append(
                    compose(
                        call,
                        data[call["trace_prefix"] + "-widths"],
                        case["case"],
                        observer_lanes=args.observer_lanes,
                    )
                )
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
                **summarize(records),
            )
        )
        save_report(args.output / "report.json", report)
        print(
            "COMPLETE",
            case["case"],
            len(records),
            report["cases"][-1]["totals"],
            flush=True,
        )
    report["status"] = "complete"
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
