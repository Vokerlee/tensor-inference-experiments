"""Frozen receiving-quality gate for one-normalization arbitrary-scale queries."""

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
from probe_activation_high_correction import encoded_weights
from probe_nested_binary_precision import bound
from probe_opportunistic_precision import SOURCES as OLD_SOURCES, execute_policy
from probe_spatial_digit_quality import error_record
from shared_normalization_source import prepare
from winograd_error_observer import subtile_inputs
from winograd_precision_control import encode


ROOT = Path(__file__).resolve().parents[1]
POLICIES = (("fixed8", 8, 0), ("adaptive9-s4", 0, 4), ("adaptive9-s8", 0, 8))
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "shared_normalization_source.py",
            "producer_affine_quant.py",
            "quarter_lattice_source.py",
            "integer_microscale_source.py",
            "probe_nested_binary_precision.py",
            "nested_binary_precision.py",
            *OLD_SOURCES,
        )
    )
)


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
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    report = dict(
        status="running",
        **source_provenance(ROOT, SOURCES),
        comparison_report=str(comparison_path.relative_to(ROOT)),
        comparison_report_sha256=digest(comparison_path),
        work_report=str(work_path.relative_to(ROOT)),
        work_report_sha256=digest(work_path),
        policies=[
            family + "-" + p[0] for family in ("arbitrary", "shared") for p in POLICIES
        ],
        operators=[],
        limitations=[
            "Frozen operators from two development captures, not complete changed network trajectories or task accuracy.",
            "One conservative FP32 reciprocal per row, one FP32 multiplication per source value and two integer queries remain paid.",
            "Reciprocal/multiply codes differ from the old FP32 division contract. Fine step is Sc/2 with magnitude254, not old independently selected symmetric9 magnitude255.",
            "Direct separate-query and dense receiving products are offline validation, never runtime mode selectors.",
            "Full normalized/candidate arrays are materialized; eleven-bit packing, source lifetime, ports and target energy are not implemented.",
            "Source sharing, round-to-odd and residual precision are established components; no standalone novelty claimed.",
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
        arbitrary, shared, frontend, saved = [], [], [], {}
        for group, first in enumerate(range(0, coefficient.shape[-1], 256)):
            values = coefficient[:, :, first : first + 256]
            old_coarse, old_fine = encode(values, 8), encode(values, 9)
            arbitrary.append((old_coarse, old_fine))
            prepared = prepare(values)
            shared.append((prepared.coarse, prepared.fine))
            np.testing.assert_array_equal(prepared.coarse.steps, old_coarse.steps)
            coarse_direct = np.rint(
                np.multiply(values, prepared.reciprocals[..., None], dtype=np.float32)
            ).astype(np.int32)
            fine_direct = np.rint(
                np.multiply(
                    values,
                    np.ldexp(prepared.reciprocals, 1)[..., None],
                    dtype=np.float32,
                )
            ).astype(np.int32)
            np.testing.assert_array_equal(prepared.coarse.codes, coarse_direct)
            np.testing.assert_array_equal(prepared.fine.codes, fine_direct)
            saved[f"g{group}_coarse_scales"] = prepared.coarse.steps
            saved[f"g{group}_reciprocals"] = prepared.reciprocals
            saved[f"g{group}_fine_degree"] = np.count_nonzero(
                (fine_direct + 128) // 256, axis=-1
            ).astype(np.uint16)
            frontend.append(
                dict(
                    channel_start=first,
                    source_identity=array_identity(values),
                    coarse_scales=array_identity(prepared.coarse.steps),
                    reciprocals=array_identity(prepared.reciprocals),
                    carrier=array_identity(prepared.carrier),
                    direct_query_words_checked=2 * values.size,
                    coarse_code_differences_vs_old_divide=int(
                        np.count_nonzero(coarse_direct != old_coarse.codes)
                    ),
                    fine_code_differences_vs_old_symmetric9=int(
                        np.count_nonzero(fine_direct != old_fine.codes)
                    ),
                    **prepared.statistics,
                )
            )
        cases = []
        for family, encodings in (("arbitrary", arbitrary), ("shared", shared)):
            for policy in POLICIES:
                values, groups = execute_policy(encodings, weights, bias, policy, {})
                metrics, regions = error_record(values, data["reference_fp64"])
                name = family + "-" + policy[0]
                saved[name + "_region_error_squared"] = regions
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
                        name=name,
                        metrics=metrics,
                        groups=groups,
                        output_identity=array_identity(values),
                        historical_match=family == "arbitrary",
                    )
                )
        attachment = output / f"operator{index:03d}.npz"
        np.savez_compressed(attachment, **saved)
        inherited = [
            dict(
                name=case["name"],
                metrics=case["metrics"],
                output_identity=case["output_identity"],
            )
            for case in old["cases"]
            if case["name"] in ("zero-point8", "range-carry-t4-g1")
        ]
        assert len(inherited) == 2
        report["operators"].append(
            dict(
                **identity,
                arrays=str(attachment.relative_to(ROOT)),
                arrays_sha256=digest(attachment),
                frontend=frontend,
                cases=cases,
                inherited_comparators=inherited,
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
