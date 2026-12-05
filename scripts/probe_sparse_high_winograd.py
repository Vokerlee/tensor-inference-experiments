"""Full exact-output substitution and cost obligations for sparse high weights.

Keep the original current-code fast/direct selector fixed. Prepared degree
thresholds replace high-weight matrix products with explicit ELL gathers and
integer multiply/add steps, retaining all padding and optimistic bank bounds.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from probe_spatial_affine_winograd import windows
from regional_int8_quantization import encode_rows
from sparse_high_winograd import evaluate, prepare


ROOT = Path(__file__).resolve().parents[1]
POLICIES = (0, 1, 2, 4, 8, None)


def label(limit):
    return "all" if limit is None else "degree-" + str(limit)


def gather_totals(planes):
    return {
        str(b): {
            str(m): {
                key: sum(
                    p["active_rows"] * p["reads"][str(b)][str(m)][key]
                    for p in planes
                    if p["admitted"]
                )
                for key in ("read_rounds", "scalar_words")
            }
            for m in (False, True)
        }
        for b in (32, 64, 128, 256)
    }


def totals(groups):
    panels = [p for g in groups for p in g["panels"]]
    planes = [p for panel in panels for p in panel["planes"]]
    result = {
        name: sum(p[name] for p in panels)
        for name in (
            "original_issued_vectors",
            "issued_vectors",
            "removed_high_matrix_vectors",
            "fast_rows",
            "fallback_rows",
            "fallback_vectors",
            "prepared_array_bank_bytes",
            "prepared_ell_payload_bytes",
        )
    }
    result.update(
        {
            name: sum(p[name] for p in planes)
            for name in (
                "sparse_vector_steps",
                "sparse_nonzero_scalar_products",
                "sparse_physical_lane_cells",
                "correction_shift_add_vectors",
            )
        }
    )
    result["active_removed_high_bank_loads"] = sum(
        p["admitted"] and p["active_rows"] > 0 for p in planes
    )
    result["gather_obligations"] = gather_totals(planes)
    return result


def input_totals(operators, policies):
    rows = []
    for capture in sorted({o["capture"] for o in operators}):
        for policy in policies:
            selected = [
                next(c for c in o["cases"] if c["policy"] == policy)["totals"]
                for o in operators
                if o["capture"] == capture
            ]
            numeric = {
                name: sum(s[name] for s in selected)
                for name in selected[0]
                if name != "gather_obligations"
            }
            reads = {
                str(b): {
                    str(m): {
                        key: sum(
                            s["gather_obligations"][str(b)][str(m)][key]
                            for s in selected
                        )
                        for key in ("read_rounds", "scalar_words")
                    }
                    for m in (False, True)
                }
                for b in (32, 64, 128, 256)
            }
            rows.append(
                dict(
                    capture=capture,
                    policy=policy,
                    operators=len(selected),
                    **numeric,
                    gather_obligations=reads,
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "sparse_high_winograd.py",
            "spatial_digit_execution.py",
            "spatial_affine_winograd.py",
            "probe_spatial_affine_winograd.py",
            "regional_int8_quantization.py",
            "frozen_spatial_inputs.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    parent = json.loads(args.source.read_text())
    assert parent["status"] == "complete"
    assert parent["quantization_contract"]["source_encoding"] == "linear"
    assert parent["quantization_contract"]["weight_encoding"] == "linear"
    work_path = ROOT / parent["source_report"]
    assert digest(work_path) == parent["source_report_sha256"]
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        work_report=str(work_path.relative_to(ROOT)),
        policies=[label(p) for p in POLICIES],
        operators=[],
        integer_mode_values_checked=0,
        limitations=[
            "Same captured regional linear8 codes and original fast/direct subset; not a new quality controller or changed full-network trajectory",
            "ELL vector steps require integer multiply/add and gather; one step is not an assumed hardware cycle",
            "Fixed modulo-bank read rounds assume ideal routing, one INT16 word per bank and optional perfect address multicast; real gather hardware is not supplied",
            "Prepared array/ELL payloads are aggregate representations, not compulsory transfers, residency or energy",
            "Transforms, normalization, source-wide decode, preparation, inverse, compaction, output state and actual bank programming still require a finite schedule",
        ],
    )
    save_report(args.output / "report.json", report)
    for index, (identity, data, weight, bias) in enumerate(operators(ROOT, work_path)):
        original = next(
            o
            for o in parent["operators"]
            if o["capture"] == identity["capture"] and o["layer"] == identity["layer"]
        )
        for name, value in identity.items():
            if name in original:
                assert original[name] == value
        path = ROOT / original["arrays"]
        assert digest(path) == original["arrays_sha256"]
        cases = [dict(policy=label(p), degree_limit=p, groups=[]) for p in POLICIES]
        inventory = []
        packets = {}
        with np.load(path, allow_pickle=False) as previous:
            for group, start in enumerate(range(0, weight.shape[1], 256)):
                activation = encode_rows(
                    data["patches"][:, start : start + 256], "linear"
                )
                kernel = encode_rows(weight[:, start : start + 256], "linear")
                expected = previous["integer_group_outputs"][group]
                old = next(
                    r
                    for r in original["execution"]
                    if r["group"] == group and r["source_mode"] == "none"
                )
                assert array_identity(activation.codes) == old["source_code_identity"]
                assert array_identity(kernel.codes) == old["weight_code_identity"]
                tiles = windows(activation.codes)
                group_cases = [dict(group=group, panels=[]) for _ in cases]
                for first in range(0, len(weight), 128):
                    last = min(first + 128, len(weight))
                    prepared = prepare(kernel.codes[first:last])
                    prefix = f"g{group}-n{first}-"
                    inventory.append(
                        dict(
                            group=group,
                            output_start=first,
                            prepared_dense_digit_bank_bytes=int(
                                prepared.matrix.presence.sum()
                            )
                            * 32768,
                            planes=[
                                dict(
                                    plane=p,
                                    packet=prefix + str(p),
                                    degree=program.steps,
                                    nonzeros=program.nonzeros,
                                    payload_bytes=program.payload_bytes,
                                    reads=program.read_contracts,
                                )
                                for p, program in enumerate(prepared.programs)
                            ],
                        )
                    )
                    packets.update(
                        {
                            prefix + str(p): np.frombuffer(program.to_bytes(), np.uint8)
                            for p, program in enumerate(prepared.programs)
                        }
                    )
                    for case, current, limit in zip(cases, group_cases, POLICIES):
                        actual, cost = evaluate(tiles, prepared, degree_limit=limit)
                        np.testing.assert_array_equal(actual, expected[:, first:last])
                        report["integer_mode_values_checked"] += actual.size
                        retained = int(prepared.matrix.presence.sum()) * 32768
                        retained -= sum(
                            p["static_dense_high_bank_bytes"]
                            for p in cost["planes"]
                            if p["admitted"]
                        )
                        cost.update(
                            output_start=first,
                            integer_output_identity=array_identity(actual),
                            prepared_array_bank_bytes=retained,
                            prepared_ell_payload_bytes=sum(
                                p["static_ell_bytes"] for p in cost["planes"]
                            ),
                        )
                        current["panels"].append(cost)
                for case, current in zip(cases, group_cases):
                    assert (
                        sum(p["original_issued_vectors"] for p in current["panels"])
                        == old["issued_vectors"]
                    )
                    case["groups"].append(current)
        for case in cases:
            case["totals"] = totals(case["groups"])
            # Keep static prepared read descriptions only in the inventory.
            for g in case["groups"]:
                for panel in g["panels"]:
                    for plane in panel["planes"]:
                        del plane["reads"]
        target = args.output / f"operator{index:03d}.npz"
        np.savez_compressed(target, **packets)
        report["operators"].append(
            dict(
                **identity,
                source_shape=list(data["patches"].shape),
                parent_arrays=original["arrays"],
                parent_arrays_sha256=original["arrays_sha256"],
                cases=cases,
                programs=inventory,
                arrays=str(target.relative_to(ROOT)),
                arrays_sha256=digest(target),
            )
        )
        save_report(args.output / "report.json", report)
        print(
            f"operator {index}: {identity['layer']}, all six routes exact", flush=True
        )
    report.update(
        status="complete",
        inputs=input_totals(report["operators"], report["policies"]),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)
    print(json.dumps(report["inputs"], indent=2), flush=True)


if __name__ == "__main__":
    main()
