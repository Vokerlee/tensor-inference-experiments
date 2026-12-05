"""Independently verify sparse packets, routing costs and parent-bound outputs.

Recompute original canonical outputs by direct integer convolution. Check every
reported route's output identity against them, and replay every packet/degree/
bank/padding ledger. This is not a second invocation of the sparse executor.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_spatial_digit_quality import encode_current
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from sparse_high_audit import (
    POLICIES,
    aggregate,
    direct_group,
    packets,
    panel_cost,
    split,
    transformed,
)


ROOT = Path(__file__).resolve().parents[1]


def sum_records(rows):
    assert rows and all(set(r) == set(rows[0]) for r in rows)
    return {
        key: (
            sum_records([r[key] for r in rows])
            if isinstance(value, dict)
            else sum(r[key] for r in rows)
        )
        for key, value in rows[0].items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "sparse_high_audit.py",
            "audit_spatial_digit_quality.py",
            "audit_spatial_affine_winograd.py",
            "frozen_spatial_inputs.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete" and source["policies"] == list(POLICIES)
    parent_path = ROOT / source["source_report"]
    assert digest(parent_path) == source["source_report_sha256"]
    parent = json.loads(parent_path.read_text())
    assert parent["status"] == "complete"
    work_path = ROOT / parent["source_report"]
    assert digest(work_path) == parent["source_report_sha256"]
    assert source["work_report"] == str(work_path.relative_to(ROOT))
    assert all(
        parent["quantization_contract"][n] == "linear"
        for n in ("source_encoding", "weight_encoding")
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        direct_integer_values_checked=0,
        mode_identity_values_bound=0,
        packets_checked=0,
    )
    save_report(args.output / "report.json", report)
    derived = []
    for identity, data, weight, bias in operators(ROOT, work_path):
        op = next(
            o
            for o in source["operators"]
            if o["capture"] == identity["capture"] and o["layer"] == identity["layer"]
        )
        original = next(
            o
            for o in parent["operators"]
            if o["capture"] == identity["capture"] and o["layer"] == identity["layer"]
        )
        for key, value in identity.items():
            assert op[key] == value
        assert (
            op["parent_arrays"] == original["arrays"]
            and op["parent_arrays_sha256"] == original["arrays_sha256"]
        )
        program_path = ROOT / op["arrays"]
        old_path = ROOT / op["parent_arrays"]
        assert (
            digest(program_path) == op["arrays_sha256"]
            and digest(old_path) == op["parent_arrays_sha256"]
        )
        cache = {}
        allowed = set()
        groups = (weight.shape[1] + 255) // 256
        panels = (len(weight) + 127) // 128
        assert len(op["programs"]) == groups * panels
        with np.load(program_path, allow_pickle=False) as programs, np.load(
            old_path, allow_pickle=False
        ) as previous:
            for group, start in enumerate(range(0, weight.shape[1], 256)):
                codes, _, _, _ = encode_current(
                    data["patches"][:, start : start + 256], "linear"
                )
                kernel, _, _, _ = encode_current(
                    weight[:, start : start + 256], "linear"
                )
                direct = direct_group(codes, kernel)
                np.testing.assert_array_equal(
                    direct, previous["integer_group_outputs"][group]
                )
                report["direct_integer_values_checked"] += direct.size
                left, right, direct_vectors = transformed(codes, kernel)
                for first in range(0, len(weight), 128):
                    last = min(first + 128, len(weight))
                    panel = right[:, :, first:last]
                    lo, hi = split(panel)
                    inventory = next(
                        p
                        for p in op["programs"]
                        if p["group"] == group and p["output_start"] == first
                    )
                    live = sum(
                        int(np.any(p[plane])) for p in (lo, hi) for plane in range(16)
                    )
                    assert inventory["prepared_dense_digit_bank_bytes"] == live * 32768
                    assert len(inventory["planes"]) == 16
                    descriptors = []
                    for plane in range(16):
                        name = f"g{group}-n{first}-{plane}"
                        allowed.add(name)
                        descriptor = packets(hi[plane], programs[name])
                        assert inventory["planes"][plane] == dict(
                            plane=plane, packet=name, **descriptor
                        )
                        descriptors.append(descriptor)
                        report["packets_checked"] += 1
                    cache[group, first] = (
                        left,
                        panel,
                        direct_vectors,
                        descriptors,
                        direct[:, first:last],
                    )
            assert set(programs.files) == allowed
            assert [(c["policy"], c["degree_limit"]) for c in op["cases"]] == list(
                POLICIES.items()
            )
            current_cases = []
            for case in op["cases"]:
                assert [g["group"] for g in case["groups"]] == list(range(groups))
                expected_panels = []
                for g in case["groups"]:
                    assert [p["output_start"] for p in g["panels"]] == list(
                        range(0, len(weight), 128)
                    )
                    group_issued = 0
                    for record in g["panels"]:
                        left, right, direct_vectors, descriptors, integer = cache[
                            g["group"], record["output_start"]
                        ]
                        expected = panel_cost(
                            left,
                            right,
                            direct_vectors,
                            descriptors,
                            case["degree_limit"],
                        )
                        expected_panels.append(expected)
                        comparable = {
                            **expected,
                            "planes": [
                                {k: v for k, v in p.items() if k != "reads"}
                                for p in expected["planes"]
                            ],
                        }
                        assert record == dict(
                            output_start=record["output_start"],
                            integer_output_identity=array_identity(integer),
                            **comparable,
                        )
                        report["mode_identity_values_bound"] += integer.size
                        group_issued += expected["original_issued_vectors"]
                    old = next(
                        r
                        for r in original["execution"]
                        if r["group"] == g["group"] and r["source_mode"] == "none"
                    )
                    assert group_issued == old["issued_vectors"]
                total = aggregate(expected_panels)
                assert case["totals"] == total
                current_cases.append(dict(policy=case["policy"], totals=total))
        derived.append(dict(capture=op["capture"], cases=current_cases))
        report["operators"].append(
            dict(
                capture=op["capture"],
                layer=op["layer"],
                policies_checked=len(op["cases"]),
            )
        )
        save_report(args.output / "report.json", report)
        print(f"audited {len(report['operators'])}: {op['layer']}", flush=True)
    expected_inputs = []
    for capture in sorted({o["capture"] for o in derived}):
        for policy in POLICIES:
            rows = [
                next(c for c in o["cases"] if c["policy"] == policy)["totals"]
                for o in derived
                if o["capture"] == capture
            ]
            expected_inputs.append(
                dict(
                    capture=capture,
                    policy=policy,
                    operators=len(rows),
                    **sum_records(rows),
                )
            )
    assert source["inputs"] == expected_inputs
    assert report["mode_identity_values_bound"] == source["integer_mode_values_checked"]
    assert len(report["operators"]) == len(source["operators"])
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
