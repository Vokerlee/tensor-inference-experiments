"""Independent coverage, numerical-trajectory and return/workspace accounting.

No decoder, source quantizer, local aggregator or product is imported. A serial
flush service count and output-energy ceiling are bounds, not chip predictions.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from audit_pre_return_roles import counts
from experiment_evidence import save_report, source_provenance
from packed_inverse_traffic import grid_identity

ROOT = Path(__file__).resolve().parents[1]


def audit(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        report = json.load(stream)
    if report["status"] != "complete":
        raise ValueError("complete campaign required")
    headers = path.parent / report["headers"]
    if digest(headers) != report["headers_sha256"]:
        raise ValueError("current source header container changed")
    cases = {c["case"]: c for c in report["cases"]}
    chosen = {
        name: c for name, c in cases.items() if c.get("proposed_local_aggregation")
    }
    if len(cases) != len(report["cases"]) or not chosen:
        raise ValueError("unique cases and a local aggregation comparison required")
    expected, seen, grids, weights = set(), set(), {}, {}
    batch = report["settings"]["regions_per_batch"]
    if batch < 1:
        raise ValueError("positive region batch required")
    for label, case in cases.items():
        if case["status"] != "complete":
            raise ValueError("all cases must be complete")
        if len({c["layer"] for c in case["calls"]}) != len(case["calls"]):
            raise ValueError("unique layers required in each case")
        for call in case["calls"]:
            h, w = call["input_shape"][-2:]
            expected.update(
                (label, call["layer"], start)
                for start in range(0, len(range(0, h, 4)) * len(range(0, w, 4)), batch)
            )
    totals = {
        name: dict(
            array_vectors=0, return_vectors=0, isolated_return_vectors=0, layers={}
        )
        for name in chosen
    }
    cache_events = {
        name: dict(eligible_scalars=0, pending_scalars=0) for name in chosen
    }
    with gzip.open(headers, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            label, layer, start = record["case"], record["layer"], record["batch_start"]
            visit = label, layer, start
            if visit not in expected or visit in seen:
                raise ValueError("unique declared case/layer/region visit required")
            seen.add(visit)
            case = cases[label]
            call = next(c for c in case["calls"] if c["layer"] == layer)
            h, w = call["input_shape"][-2:]
            locations = [[y, x] for y in range(0, h, 4) for x in range(0, w, 4)]
            if record["locations_yx"] != locations[start : start + batch]:
                raise ValueError("region geometry differs")
            if [g["channel_start"] for g in record["groups"]] != list(
                range(0, call["input_shape"][1], 256)
            ):
                raise ValueError("complete original K groups required")
            for group in record["groups"]:
                key = layer, start, group["channel_start"]
                if label not in chosen:
                    grids[label, key] = grid_identity(group)
                    for panel in group["packet_panels"]:
                        weights[label, key, panel["panel_start"]] = panel[
                            "weight_coordinate_active"
                        ]
                    continue
                reference = case["matched_replay"]["reference"]
                if grids[reference, key] != grid_identity(group):
                    raise ValueError(
                        "current codes/scales/decisions differ from reference"
                    )
                mode, index = np.asarray(group["mode"]), np.asarray(group["outlier"])
                if np.any(mode != 2) or np.any(index != 1):
                    raise ValueError("fixed-isolate1 raw roles required")
                flags = np.asarray(group["code_coordinate_active"], bool).reshape(
                    4, 4, 4 * len(record["locations_yx"])
                )
                panels = group["pre_return_panels"]
                if [p["panel_start"] for p in panels] != list(
                    range(0, call["output_shape"][1], 128)
                ):
                    raise ValueError("complete output panels required")
                for panel in panels:
                    if (
                        weights[reference, key, panel["panel_start"]]
                        != panel["weight_coordinate_active"]
                    ):
                        raise ValueError("prepared weight support differs")
                    active = flags & np.asarray(
                        panel["weight_coordinate_active"], bool
                    ).reshape(4, 4, 1)
                    original, returned = counts(active, mode, index)
                    if case.get("retirement_layout") == "raw-scale-cache":
                        n = min(128, call["output_shape"][1] - panel["panel_start"])
                        eligible = active[[0, 2, 3]].all(axis=0)
                        pending = (active[0] | (active[2] & active[3])) & ~eligible
                        events = cache_events[label].setdefault(
                            layer,
                            dict(
                                eligible_scalars=0,
                                pending_scalars=0,
                                raw_additions=0,
                                raw_signs=0,
                            ),
                        )
                        events["eligible_scalars"] += int(eligible.sum()) * n
                        events["pending_scalars"] += int(pending.sum()) * n
                        events["raw_additions"] += (
                            int((active[2] & (active[0] | active[3]) & ~eligible).sum())
                            * n
                        )
                        events["raw_signs"] += (
                            int(((active[2] | active[3]) & ~eligible).sum()) * n
                        )
                    if [c["column"] for c in panel["columns"]] != list(range(4)):
                        raise ValueError("complete inverse columns required")
                    for column in panel["columns"]:
                        j = column["column"]
                        alias = np.flatnonzero(
                            active[2, j] & ~active[0, j] & ~active[3, j]
                        ).tolist()
                        if (
                            column["ordinary_array_vectors"] != int(original[j].sum())
                            or column["returned_vectors"] != int(returned[j].sum())
                            or column["signed_alias_rows"] != alias
                        ):
                            raise ValueError(
                                "independent return/alias accounting differs"
                            )
                    total = totals[label]
                    per_layer = total["layers"].setdefault(
                        layer,
                        dict(
                            array_vectors=0, return_vectors=0, isolated_return_vectors=0
                        ),
                    )
                    for target in (total, per_layer):
                        target["array_vectors"] += int(original.sum())
                        target["return_vectors"] += int(returned.sum())
                        target["isolated_return_vectors"] += int(active[1].sum())
    if expected != seen:
        raise ValueError(
            "complete case/layer/region coverage required, including zero-work regions"
        )
    for label, total in totals.items():
        case = chosen[label]
        reference = cases[case["matched_replay"]["reference"]]
        if (
            case["output_identity"] != reference["output_identity"]
            or case["vs_native"] != reference["vs_native"]
        ):
            raise ValueError("matched final words or quality differ")
        if [c["layer"] for c in case["calls"]] != [
            c["layer"] for c in reference["calls"]
        ]:
            raise ValueError("complete ordered matching layer trajectories required")
        for current, before in zip(case["calls"], reference["calls"]):
            if (
                current["layer"],
                current["input_identity"],
                current["output_identity"],
            ) != (before["layer"], before["input_identity"], before["output_identity"]):
                raise ValueError("matched layer trajectory differs")
            data, old = current["work"], before["work"]
            for name in (
                "scalar_scale_product_formations",
                "scale_exception_fallbacks",
                "spatial_scalar_additions",
                "scalar_zero_synthesis",
            ):
                if data[name] != old[name]:
                    raise ValueError("common postprocessing arithmetic differs")
            counts_for_layer = total["layers"][current["layer"]]
            if (
                data["issued_vectors"] != old["issued_vectors"]
                or data["issued_vectors"] != counts_for_layer["array_vectors"]
                or data["fixed_return_vectors"] != counts_for_layer["return_vectors"]
                or data["software_integer_matmul_calls"]
                != old["software_integer_matmul_calls"]
            ):
                raise ValueError("ordinary product/return/context work differs")
            h, w = current["input_shape"][-2:]
            m, n = 4 * min(batch, h * w // 16), min(128, current["output_shape"][1])
            raw_scale = case.get("retirement_layout") == "raw-scale-cache"
            if (
                data["consumer_spatial_bytes"] != 16 * m * n
                or data["local_prefix_bytes"] != (4 if raw_scale else 8) * m * n
                or data["consumer_row_scratch_bytes"] != 8 * n
                or data["retained_plane_bytes"] != 24 * m * n
                or data["scalar_scale_multiplies"] != old["scalar_scale_multiplies"]
            ):
                raise ValueError("semantic workspace or unchanged scale work differs")
            if raw_scale:
                events = cache_events[label].get(
                    current["layer"], dict(eligible_scalars=0, pending_scalars=0)
                )
                eligible, pending = (
                    events["eligible_scalars"],
                    events["pending_scalars"],
                )
                expected_events = dict(
                    consumer_raw_scale_cache_bytes=4 * m * n,
                    local_row_scratch_bytes=8 * n,
                    local_prefix_scalar_reads=2 * eligible,
                    local_prefix_scalar_writes=2 * eligible,
                    cache_scale_scalar_writes=eligible,
                    cache_raw_scalar_reads=pending,
                    cache_raw_scalar_writes=pending,
                    local_scalar_additions=2 * eligible,
                    local_leading_scalar_negations=eligible,
                    consumer_raw_scalar_additions=events.get("raw_additions", 0),
                    consumer_raw_scalar_negations=events.get("raw_signs", 0),
                )
                if data["scale_exception_fallbacks"] == 0:
                    expected_events["cache_scale_scalar_reads"] = eligible
                elif not 0 <= data["cache_scale_scalar_reads"] <= eligible:
                    raise ValueError("invalid exceptional-scale cache read count")
                if any(data.get(k) != v for k, v in expected_events.items()):
                    raise ValueError(
                        "typed raw/scale state or independent events differ"
                    )
                counts_for_layer["raw_scale_events"] = {
                    **expected_events,
                    "cache_scale_scalar_reads": data["cache_scale_scalar_reads"],
                }
        saved = total["array_vectors"] - total["return_vectors"]
        total["saved_fixed_fp32_interface_bytes"] = 512 * saved
        total["serial_product_then_role_flush_service_units"] = (
            total["array_vectors"]
            + total["return_vectors"]
            - total["isolated_return_vectors"]
        )
        total["ideal_array_return_overlap_floor_units"] = total["array_vectors"]
        total["zero_added_cost_whole_energy_saving_ceilings"] = {
            str(f): f * saved / total["array_vectors"]
            if total["array_vectors"]
            else None
            for f in (0.02, 0.05, 0.1, 0.2, 0.4)
        }
    return dict(
        report_sha256=digest(path),
        headers_sha256=report["headers_sha256"],
        cases=totals,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_pre_return_roles.py",
            "packed_inverse_traffic.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    results = {str(p.resolve().relative_to(ROOT)): audit(p) for p in args.reports}
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            reports=results,
            limitations=[
                "Six semantic numerical planes plus O(N) row scratch are checked, not bank placement, queues or a realizable overlapped schedule.",
                "The serial service count assumes one ordinary product or transfer per abstract unit and zero local/postprocessing latency; it is not chip time or a feasible full-device schedule.",
                "The optimistic whole-energy ceilings assume a declared return-path energy fraction, linear per-return cost and zero added cost. Fractions are scenario parameters, not measured target energy shares.",
            ],
        ),
    )


if __name__ == "__main__":
    main()
