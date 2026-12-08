"""Compare quality and distinct resource events on one complete decoder scope.

No energy coefficients or latency are invented. Weight program bytes assume
one context per bounded region cohort; this is not permanent weight storage.
A lower multiplication count is not a universal hardware win.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from audit_bf16_control_headers import audit
from audit_coherent46_headers import audit as audit_coherent
from experiment_evidence import save_report, source_provenance
from statistical_jsonl import lines

ROOT = Path(__file__).resolve().parents[1]


def compare(path):
    with lines(path) as stream:
        report = json.load(stream)
    audited = audit(path)
    cases = {c["case"]: c for c in report["cases"]}
    if any("coherent46_guards" in c for c in cases.values()):
        audited["cases"].update(audit_coherent(path)["cases"])
    integer = {
        k: v
        for k, v in cases.items()
        if v.get("retirement_layout") == "raw-scale-cache"
    }
    if len(integer) != 1:
        raise ValueError("exactly one executed local INT8 reference required")
    label, case = next(iter(integer.items()))
    layers = {
        c["layer"]: dict(
            array_vectors=0,
            valid_macs=0,
            valid_lhs_bytes=0,
            weight_payload_bytes=0,
            weight_contexts=0,
        )
        for c in case["calls"]
    }
    batch = report["settings"]["regions_per_batch"]
    expected = {
        (c["layer"], i)
        for c in case["calls"]
        for i in range(0, c["input_shape"][-2] * c["input_shape"][-1] // 16, batch)
    }
    seen = set()
    with gzip.open(path.parent / report["headers"], "rt") as stream:
        for line in stream:
            record = json.loads(line)
            if record["case"] != label:
                continue
            layer, start = record["layer"], record["batch_start"]
            if (layer, start) not in expected or (layer, start) in seen:
                raise ValueError("unique declared INT8 region required")
            seen.add((layer, start))
            call = next(c for c in case["calls"] if c["layer"] == layer)
            c, nout = call["input_shape"][1], call["output_shape"][1]
            if [g["channel_start"] for g in record["groups"]] != list(range(0, c, 256)):
                raise ValueError("complete original INT8 K256 groups required")
            for group in record["groups"]:
                k = min(256, c - group["channel_start"])
                support = np.asarray(group["code_coordinate_active"], bool)
                if support.shape != (16, 4 * len(record["locations_yx"])):
                    raise ValueError("complete INT8 coordinate rows required")
                panels = group["pre_return_panels"]
                if [p["panel_start"] for p in panels] != list(range(0, nout, 128)):
                    raise ValueError("complete INT8 output panels required")
                for panel in panels:
                    n = min(128, nout - panel["panel_start"])
                    active = (
                        support
                        & np.asarray(panel["weight_coordinate_active"], bool)[:, None]
                    )
                    vectors, contexts = int(active.sum()), int(active.any(axis=1).sum())
                    row = layers[layer]
                    row["array_vectors"] += vectors
                    row["valid_macs"] += vectors * k * n
                    row["valid_lhs_bytes"] += vectors * k
                    row["weight_payload_bytes"] += contexts * k * n
                    row["weight_contexts"] += contexts
    if seen != expected:
        raise ValueError("all INT8 regions required")
    for call in case["calls"]:
        if layers[call["layer"]]["array_vectors"] != call["work"]["issued_vectors"]:
            raise ValueError("INT8 issue counts differ")
    audited["cases"][label] = dict(
        layers=layers,
        totals={
            key: sum(layer[key] for layer in layers.values())
            for key in next(iter(layers.values()))
        },
    )
    summary = {}
    for name, result in audited["cases"].items():
        current = cases[name]
        if [c["layer"] for c in current["calls"]] != [
            c["layer"] for c in case["calls"]
        ]:
            raise ValueError("ordered identical modified layer scope required")
        totals = result["totals"]
        returns = sum(
            c["work"].get("fixed_return_vectors", c["work"]["issued_vectors"])
            for c in current["calls"]
        )
        operand_bytes = (
            1
            if name == label
            or "f4_integer_method" in current
            or "coherent46_guards" in current
            else 2
        )
        summary[name] = dict(
            quality=current["vs_native"],
            tails=current["tails"],
            **totals,
            fixed_return_vectors=returns,
            fixed_argument_bytes=256 * totals["array_vectors"],
            fixed_return_bytes=512 * returns,
            logical_two_operand_use_bytes=2 * operand_bytes * totals["valid_macs"],
            current_range_values=sum(
                c["work"].get("current_range_values", 0) for c in current["calls"]
            ),
            scalar_scale_multiplies=sum(
                c["work"].get("scalar_scale_multiplies", 0) for c in current["calls"]
            ),
            observer_scalar_additions=sum(
                c["work"].get("observer_scalar_additions", 0) for c in current["calls"]
            ),
            peak_retained_plane_bytes=max(
                c["work"]["retained_plane_bytes"] for c in current["calls"]
            ),
            layers=result["layers"],
        )
    base = summary[label]
    for name, row in summary.items():
        row["event_ratios_to_int8"] = {
            key: row[key] / base[key]
            for key in (
                "array_vectors",
                "valid_macs",
                "valid_lhs_bytes",
                "weight_payload_bytes",
                "fixed_return_vectors",
                "logical_two_operand_use_bytes",
            )
        }
    # Per-layer event tradeoffs only: final quality is not additive across layers.
    layer_relations = {}
    for name, row in summary.items():
        if name == label:
            continue
        layer_relations[name] = {
            layer: {
                key: values[key] / base["layers"][layer][key]
                if base["layers"][layer][key]
                else None
                for key in ("array_vectors", "valid_macs", "weight_payload_bytes")
            }
            for layer, values in row["layers"].items()
        }
    return dict(
        report_sha256=digest(path),
        summary=summary,
        per_layer_event_ratios=layer_relations,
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
            "audit_bf16_control_headers.py",
            "audit_coherent46_headers.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    result = compare(args.report)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            **result,
            limitations=[
                "Logical two-operand byte uses count mathematical operand consumption; they are not physical SRAM/NoC transfers or energy, and must not be added to a MAC energy coefficient already including operand movement.",
                "Program bytes assume only within-cohort weight reuse, not an optimal global context schedule. Fixed interface bytes do not equal useful payload bytes.",
                "Transforms, quantization statistics/encoding, scalar scaling/inverse work, metadata, spatial/raw/cache SRAM events, bank ports, queues and context timing still require separate pricing. No total energy or timing result is asserted.",
                "Per-layer event ratios do not predict the accuracy of a hybrid full-network policy. Different paths execute on their own propagated inputs; this is one cropped reconstruction.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
