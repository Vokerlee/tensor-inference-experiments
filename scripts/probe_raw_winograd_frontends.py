"""Check strong frontend-storage controls on all frozen raw BF16 operators.

Reproduce the old post-A8/W8 baseline exactly, then measure new intermediate
precision/rematerialization/encoder controls. All candidate products are offline
evaluation, not a deployed policy. Large outputs are regenerable, not archived.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from raw_winograd_frontends import MODES, transform
from raw_winograd_receiver import evaluate
from stripe_replay_statistics import measure
from winograd_precision_control import coefficients


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "raw_winograd_frontends.py",
    "raw_winograd_receiver.py",
    "stripe_replay_statistics.py",
    "winograd_column_scatter.py",
    "winograd_precision_control.py",
    "winograd_input_encoding.py",
    "winograd_reference.py",
    "winograd_error_observer.py",
    "spatial_affine_winograd.py",
    "spatial_digit_execution.py",
    "probe_spatial_digit_quality.py",
    "frozen_spatial_inputs.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, *SOURCES))
    parent = json.loads(args.parent.read_text())
    assert parent["status"] == "complete"
    work = ROOT / parent["source_report"]
    assert digest(work) == parent["source_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        parent_report=str(args.parent.resolve().relative_to(ROOT)),
        parent_report_sha256=digest(args.parent),
        work_report=str(work.relative_to(ROOT)),
        work_report_sha256=digest(work),
        operators=[],
        limitations=[
            "Same48 old operators/two existing captures, not complete neural trajectories or new inputs.",
            "Legacy/division baseline is exact replay, not new evidence for that already measured point.",
            "BF16 intermediates and rematerialization are known strong controls, not new transform principles.",
            "Candidate GEMMs and rational rounding diagnostics are OFFLINE validation, never controller work.",
            "Declared byte widths/add/quantizer counts are logical contracts; host allocations/times are not ASIC state, cycles or energy.",
            "All modes still materialize arrays in this numerical reference; no bounded streaming frontend/bank implementation is claimed.",
            "Containing-step arithmetic is a separate scalar range operation; reciprocal counts do not price it or assume free hardware rounding.",
        ],
    )
    for identity, data, weight, bias in operators(ROOT, work):
        index = len(report["operators"])
        old = parent["operators"][index]
        assert all(old[k] == v for k, v in identity.items())
        old_case = next(c for c in old["cases"] if c["key"] == "a8w8")
        legacy, kernel = coefficients(data["patches"], weight)
        outputs = {}
        frontends = []
        extra_arrays = {}
        for mode, reciprocal in [(m, False) for m in MODES] + [("legacy", True)]:
            key = mode + ("-reciprocal" if reciprocal else "")
            front = transform(data["patches"], mode)
            if mode == "legacy":
                np.testing.assert_array_equal(front.values, legacy)
            values, groups, receiver = evaluate(
                front.values, kernel, bias, reciprocal=reciprocal
            )
            if key == "legacy":
                for before, after in zip(old_case["groups"], groups):
                    assert all(before[k] == after[k] for k in before)
                assert len(groups) == len(old_case["groups"])
                path = ROOT / old["arrays"]
                assert digest(path) == old["arrays_sha256"]
                with np.load(path, allow_pickle=False) as archive:
                    np.testing.assert_array_equal(
                        values["late"].view(np.uint32),
                        archive["a8w8_output"].view(np.uint32),
                    )
            for inverse, value in values.items():
                outputs[key + "/" + inverse] = value
            delta = front.values.astype(np.float64) - legacy.astype(np.float64)
            extra_arrays[key + "_transform_region_sse"] = (
                (delta**2)
                .reshape(16, 4, len(data["patches"]), weight.shape[1])
                .sum((0, 1, 3))
            )
            frontends.append(
                dict(
                    key=key,
                    source_transform_identity=array_identity(front.values),
                    source_transform_delta=dict(
                        sum_squared_delta=float(np.sum(delta**2)),
                        maximum_absolute_delta=float(np.max(np.abs(delta))),
                        numerically_different_values=int(np.count_nonzero(delta)),
                        different_word_bits=int(
                            np.count_nonzero(
                                front.values.view(np.uint32) != legacy.view(np.uint32)
                            )
                        ),
                    ),
                    preparation=front.statistics,
                    groups=groups,
                    receiver=receiver,
                )
            )
        cases, arrays = measure(
            outputs, data["reference_fp64"], baseline_key="legacy/late"
        )
        assert (
            cases[0]["key"] == "legacy/late"
            and cases[0]["metrics"] == old_case["metrics"]
        )
        path = output / f"operator{index:03d}.npz"
        np.savez_compressed(path, **arrays, **extra_arrays)
        report["operators"].append(
            dict(
                **identity,
                weight_shape=list(weight.shape),
                frontends=frontends,
                cases=cases,
                original_baseline_word_identical=True,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
            )
        )
        save_report(output / "report.json", report)
        print(
            f"operator {index+1}: {identity['layer']}, all8 frontends/16 outputs checked",
            flush=True,
        )
    assert len(report["operators"]) == len(parent["operators"]) == 48
    pooled = []
    keys = [c["key"] for c in report["operators"][0]["cases"]]
    for capture in (0, 1):
        ops = [op for op in report["operators"] if op["capture"] == capture]
        for key in keys:
            rows = [next(c for c in op["cases"] if c["key"] == key) for op in ops]
            fronts = [
                next(f for f in op["frontends"] if f["key"] == key.split("/")[0])
                for op in ops
            ]
            sse = sum(row["metrics"]["sum_squared_error"] for row in rows)
            energy = sum(row["metrics"]["reference_squared_energy"] for row in rows)
            pooled.append(
                dict(
                    capture=capture,
                    key=key,
                    relative_l2=float(np.sqrt(sse / energy)),
                    sum_squared_error=sse,
                    reference_squared_energy=energy,
                    issued_vectors=sum(
                        g["issued_vectors"] for f in fronts for g in f["groups"]
                    ),
                    changed_codes_from_division=sum(
                        g["source_codes_different_from_division"]
                        for f in fronts
                        for g in f["groups"]
                    ),
                    changed_codes_division_matches_exact_ratio=sum(
                        g["changed_codes_division_matches_exact_ratio"]
                        for f in fronts
                        for g in f["groups"]
                    ),
                    changed_codes_reciprocal_matches_exact_ratio=sum(
                        g["changed_codes_reciprocal_matches_exact_ratio"]
                        for f in fronts
                        for g in f["groups"]
                    ),
                    output_delta_squared=sum(
                        row["delta"]["sum_squared_delta"] for row in rows
                    ),
                )
            )
    report.update(
        status="complete",
        pooled=pooled,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)
    print(json.dumps(pooled, indent=2), flush=True)


if __name__ == "__main__":
    main()
