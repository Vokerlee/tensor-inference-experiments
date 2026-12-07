"""Compare declared packet-service floors using only preserved statistics.

No weights/models, new approximation or hardware timings. Public capacity
sweeps are generic1MiB/4MiB alternatives, not a disclosed target architecture.
All weak outcomes and source/weight reload tradeoffs remain in gzip JSONL.
"""

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path

from array_evidence_audit import digest
from byte_window_packet_evidence import accumulate
from experiment_evidence import complete_report, save_report, source_provenance
from packet_service_floor import Contract, demand

ROOT = Path(__file__).resolve().parents[1]
FIELDS = (
    "low_vectors",
    "high_vectors",
    "sparse_weight_rows",
    "sparse_vector_adds",
    "nonzero_integer_center_vectors",
    "floating_offset_vectors",
)
PRODUCTS = dict(
    low_vectors="logical_low_array_vectors",
    high_vectors="logical_high_array_vectors",
    sparse_weight_rows="sparse_weight_row_reads",
    sparse_vector_adds="sparse_integer_vector_adds",
    nonzero_integer_center_vectors="integer_center_vector_uses",
    floating_offset_vectors="floating_offset_vector_uses",
)


def scenarios():
    # More units/cache/ports are explicit additional hardware, never free gains.
    platforms = (
        ("shared-v1-stored", dict()),
        ("shared-v4-stored", dict(vector_units=4)),
        ("localw1-v4-stored", dict(vector_units=4, local_weight_ports=1)),
        (
            "localw1-v4-fused",
            dict(vector_units=4, local_weight_ports=1, result_placement="fused"),
        ),
        (
            "localw4-v8-fused-1r1w",
            dict(
                vector_units=8,
                local_weight_ports=4,
                result_placement="fused",
                argument_port="1r1w",
                result_port="1r1w",
            ),
        ),
    )
    for result_width in (256, 512):
        for capacity in (1 << 20, 4 << 20):
            for platform, extras in platforms:
                for layout in ("stream", "row_aligned"):
                    for loop in ("MKN", "NKM"):
                        for placement in ("operand", "producer"):
                            name = f"r{result_width}/b{capacity}/{platform}/{layout}/{loop}/{placement}"
                            yield (
                                name,
                                Contract(
                                    capacity,
                                    capacity,
                                    source_layout=layout,
                                    result_beat_bytes=result_width,
                                    loop_order=loop,
                                    source_placement=placement,
                                    **extras,
                                ),
                            )


def frozen_matrices(directory):
    parent = complete_report(directory)
    details = directory / parent["details"]
    assert digest(details) == parent["details_sha256"]
    frozen = {
        network: complete_report(
            ROOT / f"results/fused-center-{network}-receivers-20261208"
        )
        for network in ("sana", "ltx")
    }
    matrices = {}
    with gzip.open(details, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            call = parent["calls"][record["call"]]
            network, _, arithmetic = record["group"].split("/")
            old = next(
                c
                for c in frozen[network]["calls"]
                if (
                    c.get("capture_call") == call.get("capture_call")
                    if network == "sana"
                    else all(c[k] == call[k] for k in ("block", "step", "operation"))
                )
            )
            output = next(
                o
                for o in old["outputs"]
                if o["mode"]
                == ("a9" if arithmetic == "reference" else "a9-fp32-valid-mean")
            )
            geometry = [*output["input_shape"], output["output_shape"][1]]
            panels = parent["groups"][record["group"]]["output_panels"]
            key = record["call"], record["group"]
            matrix = matrices.setdefault(
                key,
                dict(group="frozen/" + record["group"], shape=geometry, controls={}),
            )
            for name, result in record["controls"].items():
                if name == "uniform":
                    continue
                control = matrix["controls"].setdefault(
                    name, dict(packet={}, work={key: 0 for key in FIELDS})
                )
                accumulate(control["packet"], result, panels=panels)
                for key in FIELDS:
                    control["work"][key] += result["service"][key] * panels
    yield from matrices.values()


def full_matrices(packet_path, binary_path):
    parent, binary = complete_report(packet_path), complete_report(binary_path)
    assert parent["packet_accounting"] and parent["byte_window_family"] == "header"
    current = next(v for v in parent["variants"] if v["mode"] == "a9")
    previous = next(v for v in binary["variants"] if v["mode"] == "a9")
    assert current["final_identity"] == previous["final_identity"]
    for call, old in zip(current["calls"], previous["calls"], strict=True):
        for key in ("source", "output", "source_grid_sha256", "weight_grid_sha256"):
            assert call[key] == old[key]
        storage = call["receiver_work"]["packet_storage"]
        controls = {}
        legacy = (
            ("binary/limit16", "binary16", old["receiver_work"]["products"]),
            ("header/limit8", "header8", call["receiver_work"]["products"]),
        )
        if call["receiver_work"]["packet_evidence"].get("full_threshold_sweep"):
            panels = (call["output_shape"][1] + 127) // 128
            for label, packet in storage.items():
                if label == "uniform":
                    continue
                stats = packet["statistics"]
                rows = call["logical_source_rows"]
                work = dict(
                    low_vectors=rows * panels,
                    high_vectors=stats["dense_high_rows"] * panels,
                    sparse_weight_rows=stats["sparse_weight_rows"] * panels,
                    sparse_vector_adds=stats["sparse_integer_vector_adds"] * panels,
                    nonzero_integer_center_vectors=stats["nonzero_integer_center_rows"]
                    * panels,
                    floating_offset_vectors=stats["floating_offset_rows"] * panels,
                )
                controls[label] = dict(packet=packet, work=work)
            assert len(controls) == 16
            for label, products in (
                ("header/limit8", call["receiver_work"]["products"]),
                ("binary/limit16", old["receiver_work"]["products"]),
            ):
                assert controls[label]["work"] == {
                    name: products[field] for name, field in PRODUCTS.items()
                }
        else:
            for label, key, products in legacy:
                controls[label] = dict(
                    packet=storage[key],
                    work={name: products[field] for name, field in PRODUCTS.items()},
                )
        yield dict(
            group="full/sana/ffn_last/reference",
            shape=[*call["input_shape"], call["output_shape"][1]],
            controls=controls,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packets", type=Path, required=True)
    p.add_argument("--full", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    source = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "packet_service_floor.py",
            "byte_window_packet_evidence.py",
            "byte_window_packet.py",
            "integer_bitstream.py",
            "byte_window_selection.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    a.output.resolve().relative_to(ROOT / "results")
    a.output.mkdir(parents=True, exist_ok=False)
    configurations = dict(scenarios())
    report = dict(
        status="running",
        **source,
        scope=__doc__,
        configurations={name: asdict(c) for name, c in configurations.items()},
        groups={},
        matrices=0,
        cases=0,
        parents={
            name: digest(getattr(a, name) / "report.json")
            for name in ("packets", "full", "binary")
        },
        limitations=[
            "Normalized capacity work floors, not feasible schedules, speedups, energy or chip clocks. No fill/drain, bank conflicts, arbitration or pipeline quality guarantee.",
            "MKN retains one M tile's all-N partials; NKM retains an N tile's all-M partials. Capacity failure is recorded. Alternative tilings may do better.",
            "Weight banks reload per M tile in MKN and once per K/N bank in NKM; GENERAL source reads/ARG writes repeat per N tile. Neither loop nest is universally strongest.",
            "Producer storage requires compatible exclusive consumers; overwriting BF16 shared with vector units is not permitted by this experiment.",
            "Local weight ports and fused retirement are proposed additional hardware, with explicit reserved payloads. Register/SRAM energy, area, GENERAL capacity and whole-network live sets remain unverified.",
            "Integer FMA and HIGH constant merge retain exact integer bounds; two general scales/floating offset operations remain distinct. Bias/sign-load costs can add work.",
            "Frozen scopes compare all8 binary/header thresholds. Full SANA follows supplied evidence: legacy packets compare two controls; full-sweep packets compare all8 thresholds per family.",
        ],
    )
    details = a.output / "matrix-floors.jsonl.gz"
    with gzip.open(details, "wt") as stream:
        for matrix in (*frozen_matrices(a.packets), *full_matrices(a.full, a.binary)):
            group = report["groups"].setdefault(
                matrix["group"], dict(matrices=0, cases={}, frontiers={})
            )
            for name, config in configurations.items():
                scores = group["cases"].setdefault(name, {})
                for label, control in matrix["controls"].items():
                    result = demand(
                        matrix["shape"],
                        control["packet"],
                        control["work"],
                        config,
                        header_window=label.startswith("header"),
                    )
                    total = scores.setdefault(
                        label,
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
                        for k, v in result["resources"].items():
                            total["resources"][k] = total["resources"].get(k, 0) + v
                        for key in result["bottlenecks"]:
                            total["bottlenecks"][key] = (
                                total["bottlenecks"].get(key, 0) + 1
                            )
                    stream.write(
                        json.dumps(
                            dict(
                                matrix=report["matrices"],
                                group=matrix["group"],
                                shape=matrix["shape"],
                                scenario=name,
                                control=label,
                                demand=result,
                            ),
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    report["cases"] += 1
            group["matrices"] += 1
            report["matrices"] += 1
    for group in report["groups"].values():
        for name, cases in group["cases"].items():
            valid = {
                key: value
                for key, value in cases.items()
                if value["feasible_matrices"] == group["matrices"]
            }
            baseline = {k: v for k, v in valid.items() if k.startswith("binary")}
            if baseline:
                old = min(baseline, key=lambda k: baseline[k]["sum_service_floor"])
                new = min(valid, key=lambda k: valid[k]["sum_service_floor"])
                group["frontiers"][name] = dict(
                    baseline=old,
                    selected=new,
                    reduction_of_sum_floors=1
                    - valid[new]["sum_service_floor"]
                    / baseline[old]["sum_service_floor"],
                )
    report.update(
        status="complete", details=details.name, details_sha256=digest(details)
    )
    assert report["matrices"] == 192
    save_report(a.output / "report.json", report)


if __name__ == "__main__":
    main()
