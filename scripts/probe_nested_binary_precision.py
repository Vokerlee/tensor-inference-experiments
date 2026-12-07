"""Frozen-operator gate for shared binary8/9-bit activation queries.

Replays arbitrary-step controls, checks every shared code against independent
direct rounding, and executes the same receiving products for binary controls.
No calibration or receiving product selects runtime precision. This is not a
complete changed network trajectory or target clock simulation.
"""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from nested_binary_precision import prepare
from probe_activation_high_correction import encoded_weights
from probe_opportunistic_precision import SOURCES as OLD_SOURCES, execute_policy
from probe_spatial_digit_quality import error_record
from winograd_error_observer import subtile_inputs
from winograd_precision_control import encode


ROOT = Path(__file__).resolve().parents[1]
POLICIES = (("fixed8", 8, 0), ("adaptive9-s4", 0, 4), ("adaptive9-s8", 0, 8))
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "nested_binary_precision.py",
            "quarter_lattice_source.py",
            "integer_microscale_source.py",
            *OLD_SOURCES,
        )
    )
)


def bound(report, key):
    path = ROOT / report[key]
    assert digest(path) == report[key + "_sha256"]
    record = json.loads(path.read_text())
    assert record["status"] == "complete"
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    comparison_path = args.comparison.resolve()
    comparison = json.loads(comparison_path.read_text())
    assert comparison["status"] == "complete"
    affine = bound(comparison, "affine_report")
    adaptive = bound(affine, "adaptive_report")
    parent = bound(adaptive, "source_report")
    precision = bound(parent, "precision_report")
    work_path = ROOT / precision["source_report"]
    assert digest(work_path) == precision["source_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(
        status="running",
        **source_provenance(ROOT, SOURCES),
        comparison_report=str(comparison_path.relative_to(ROOT)),
        comparison_report_sha256=digest(comparison_path),
        work_report=str(work_path.relative_to(ROOT)),
        work_report_sha256=digest(work_path),
        policies=["arbitrary-" + p[0] for p in POLICIES]
        + ["binary-" + p[0] for p in POLICIES],
        operators=[],
        limitations=[
            "Frozen captured source operators, not changed-network trajectories, FID or measured chip energy.",
            "One shared round-to-odd source decode, two integer queries; both candidate arrays remain materialized in this reference.",
            "Inherited offline_encoding_values counts two candidate queries for binary cases, not two FP32 encoders.",
            "Eleven-bit carrier is a proposed packed format; INT16 NumPy containers and full codes are not physical SRAM transfers.",
            "Independent direct source rounding and FP64 integer dots are offline validation, never runtime selectors.",
            "Binary scales, residual precision and round-to-odd are established prior art; no standalone novelty claimed.",
        ],
    )
    for index, (identity, data, weight, bias) in enumerate(operators(ROOT, work_path)):
        old = comparison["operators"][index]
        assert all(old[key] == value for key, value in identity.items())
        historic = next(
            case
            for case in parent["operators"][index]["cases"]
            if case["key"] == "exact-producer-trim"
        )
        weights = encoded_weights(weight, historic["groups"])
        coefficient = subtile_inputs(torch.from_numpy(data["patches"]), 2).numpy()
        arbitrary, binary, frontend, saved = [], [], [], {}
        for group, first in enumerate(range(0, coefficient.shape[-1], 256)):
            value = coefficient[:, :, first : first + 256]
            arbitrary.append((encode(value, 8), encode(value, 9)))
            shared = prepare(value)
            binary.append((shared.coarse, shared.fine))
            for name, encoding in (("coarse", shared.coarse), ("fine", shared.fine)):
                direct = np.rint(
                    value.astype(np.float64) / encoding.steps[..., None]
                ).astype(np.int32)
                np.testing.assert_array_equal(encoding.codes, direct)
                saved[f"g{group}_{name}_code_identity"] = np.frombuffer(
                    bytes.fromhex(array_identity(direct)["sha256"]), np.uint8
                )
            saved[f"g{group}_exponents"] = shared.exponents
            frontend.append(
                dict(
                    channel_start=first,
                    source_identity=array_identity(value),
                    exponents=array_identity(shared.exponents),
                    carrier=array_identity(shared.carrier),
                    **shared.statistics,
                )
            )
        cases = []
        for family, prepared in (("arbitrary", arbitrary), ("binary", binary)):
            for policy in POLICIES:
                values, groups = execute_policy(prepared, weights, bias, policy, {})
                metrics, regions = error_record(values, data["reference_fp64"])
                key = family + "-" + policy[0]
                saved[key + "_region_error_squared"] = regions
                if family == "arbitrary":
                    golden = next(
                        case
                        for case in adaptive["operators"][index]["cases"]
                        if case["name"] == policy[0]
                    )
                    assert (
                        groups == golden["groups"]
                        and metrics == golden["metrics"]
                        and array_identity(values) == golden["output_identity"]
                    )
                cases.append(
                    dict(
                        name=key,
                        metrics=metrics,
                        groups=groups,
                        output_identity=array_identity(values),
                        historical_match=family == "arbitrary",
                    )
                )
        attachment = output / f"operator{index:03d}.npz"
        np.savez_compressed(attachment, **saved)
        nearest = [
            dict(
                name=case["name"],
                metrics=case["metrics"],
                output_identity=case["output_identity"],
            )
            for case in old["cases"]
            if case["name"] in ("zero-point8", "range-carry-t4-g1")
        ]
        assert len(nearest) == 2
        report["operators"].append(
            dict(
                **identity,
                arrays=str(attachment.relative_to(ROOT)),
                arrays_sha256=digest(attachment),
                frontend=frontend,
                cases=cases,
                inherited_comparators=nearest,
            )
        )
        if (index + 1) % 12 == 0:
            save_report(output / "report.json", report)
        print(json.dumps(dict(operator=index, complete=True)), flush=True)
    assert len(report["operators"]) == 48
    report.update(
        status="complete",
        elapsed_seconds=time.monotonic() - start,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
