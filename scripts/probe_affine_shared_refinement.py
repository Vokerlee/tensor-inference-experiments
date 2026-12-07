"""Frozen operator test of one affine division and bounded half-step refinement.

The new quantizer is compared with unchanged affine8 and the previous two-DIV
hybrid, using identical vertical-first transforms and weight banks. Extra
products and full arrays are offline controls only, not runtime decisions.
"""

import argparse
import gc
import json
from pathlib import Path
import resource
import sys

import numpy as np

from affine_shared_refinement import prepare
from array_evidence_audit import array_identity, digest
from compact_f2_source_cache import TERMS
from experiment_evidence import local_checkpoint, save_report, source_provenance
from post_affine_control import encode as coarse_encode, multiply as coarse_multiply
from probe_common_k_precision import (
    CachedParameters,
    REPOSITORY,
    REVISION,
    prepare_weights,
)
from probe_compact_hybrid_receiver import SOURCES as OLD_SOURCES, canonical_inverse
from probe_spatial_digit_quality import error_record
from range_carry_precision import multiply, select
from winograd_precision_control import encode as symmetric_encode

ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(
    dict.fromkeys(
        (
            Path(__file__).name,
            "affine_shared_refinement.py",
            "quarter_lattice_source.py",
            "integer_microscale_source.py",
            "lowbit_extension.py",
            *OLD_SOURCES,
        )
    )
)


def coefficients(patches):
    """Preserve the historical vertical-then-horizontal FP32 association."""
    regions, channels = patches.shape[:2]
    result = np.empty((16, 4 * regions, channels), np.float32)
    for window in range(4 * regions):
        subtile, region = divmod(window, regions)
        y, x = 2 * (subtile // 2), 2 * (subtile % 2)
        tile = patches[region, :, y : y + 4, x : x + 4]
        for row, ((r0, a0), (r1, a1)) in enumerate(TERMS):
            vertical = a0 * tile[:, r0] + a1 * tile[:, r1]
            for column, ((c0, b0), (c1, b1)) in enumerate(TERMS):
                result[4 * row + column, window] = (
                    b0 * vertical[:, c0] + b1 * vertical[:, c1]
                )
    return result


def source_error(codes, steps, centers, source):
    decoded = (codes.astype(np.float64) + centers[..., None]) * steps[..., None]
    return float(np.sum((decoded - source.astype(np.float64)) ** 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "weights", "hybrid", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    parents = [
        json.loads(p.read_text()) for p in (args.source, args.weights, args.hybrid)
    ]
    assert all(p["status"] == "complete" for p in parents)
    assert parents[0]["full_12_operator_coverage"]
    destination = args.output.resolve()
    destination.relative_to(ROOT / "results")
    destination.mkdir(parents=True, exist_ok=False)
    lookup = {(o["capture"], o["layer"]): o for o in parents[2]["operators"]}
    banks = {
        (o["capture"], o["layer"]): next(c for c in o["cases"] if c["key"] == "a8w8")[
            "groups"
        ]
        for o in parents[1]["operators"]
    }
    report = dict(
        status="running",
        **source_provenance(ROOT, SOURCES),
        input_reports=[
            dict(path=str(p.resolve().relative_to(ROOT)), sha256=digest(p))
            for p in (args.source, args.weights, args.hybrid)
        ],
        cases=["zero-point8", "old-two-div-hybrid", "shared-affine-half-step-s4"],
        operators=[],
        limitations=[
            "Same twelve frozen operators, not new independent inputs or complete-network quality.",
            "New fine query has magnitude510 and HIGH up to2; it is not the previous symmetric9 policy. Zero-HIGH refinements are included.",
            "One source DIV and two integer queries remain paid. Normal half-step guard requires a coarse fallback outside its admitted domain.",
            "Full source/intermediate arrays and comparator products are offline validation, never runtime selectors. No new packet/ARG/ports or energy proof is inherited.",
            "Source ranges use the established FP64 reference containment observer, not a synthesized hardware observer.",
        ],
    )
    save_report(destination / "report.json", report)
    parameters = CachedParameters(
        local_checkpoint(REPOSITORY, REVISION)
        / "vae/diffusion_pytorch_model.safetensors"
    )
    for op in parents[0]["operators"]:
        old = lookup[op["capture"], op["layer"]]
        for key in (
            "source_arrays",
            "source_arrays_sha256",
            "weight_fp32_sha256",
            "bias_fp32_sha256",
        ):
            assert op[key] == old[key]
        historical = next(c for c in old["cases"] if c["name"] == "range-carry-t4-g1")
        path = ROOT / op["source_arrays"]
        assert digest(path) == op["source_arrays_sha256"]
        with np.load(path, allow_pickle=False) as data:
            patches, reference = data["patches"], data["reference_fp64"]
        transformed = coefficients(patches)
        weight = parameters.read_bf16(
            "decoder." + op["layer"] + ".weight",
            (512, 512, 3, 3),
            op["weight_fp32_sha256"],
        )
        bias = parameters.read_bf16(
            "decoder." + op["layer"] + ".bias", (512,), op["bias_fp32_sha256"]
        )
        quantized, scales, _ = prepare_weights(
            weight, banks[op["capture"], op["layer"]]
        )
        weights, weight_steps = quantized[0], scales[0]
        del weight, quantized, scales
        products = {name: [] for name in report["cases"]}
        groups = []
        for group in range(2):
            source = transformed[:, :, group * 256 : (group + 1) * 256]
            prepared = prepare(source)
            original_coarse = coarse_encode(source, mode="zero-point8")
            for key in ("codes", "steps", "centers"):
                np.testing.assert_array_equal(
                    getattr(prepared.coarse, key), getattr(original_coarse, key)
                )
            old_selection = select(
                source,
                original_coarse,
                symmetric_encode(source, 9),
                threshold=4,
                gain=1.0,
            )
            group_weights = weights[:, group * 256 : (group + 1) * 256]
            assert group_weights.shape == (16, 256, 512)
            policies = {}
            for name in report["cases"]:
                if name == "zero-point8":
                    selected = original_coarse
                    part, _, integer, _, work = coarse_multiply(selected, group_weights)
                else:
                    selected = (
                        old_selection
                        if name == "old-two-div-hybrid"
                        else prepared.selection
                    )
                    part, integer, work = multiply(selected, group_weights, threshold=4)
                identities = dict(
                    source_codes=array_identity(selected.codes.astype(np.int32)),
                    source_steps=array_identity(selected.steps),
                    source_centers=array_identity(selected.centers),
                    integer_output_identity=array_identity(integer),
                    fp32_source_retirement_identity=array_identity(part),
                )
                if name == "old-two-div-hybrid":
                    for key, value in identities.items():
                        assert value == historical["groups"][group][key], (
                            op["layer"],
                            group,
                            key,
                        )
                products[name].append(part)
                policies[name] = dict(
                    **identities,
                    work=work,
                    source_error_squared=source_error(
                        selected.codes, selected.steps, selected.centers, source
                    ),
                )
                if name != "zero-point8":
                    policies[name]["selection"] = selected.statistics
            groups.append(
                dict(
                    source=array_identity(source),
                    coarse_bits_verified=True,
                    shared_preparation=prepared.statistics,
                    policies=policies,
                )
            )
        cases = []
        for name in report["cases"]:
            output = canonical_inverse(
                np.stack(products[name]), weight_steps, bias, "late"
            )
            metrics, _ = error_record(output, reference)
            if name == "old-two-div-hybrid":
                assert array_identity(output) == historical["output_identity"]
                assert metrics == historical["metrics"]
            cases.append(
                dict(name=name, output_identity=array_identity(output), metrics=metrics)
            )
        report["operators"].append(
            dict(
                capture=op["capture"],
                layer=op["layer"],
                source_arrays=op["source_arrays"],
                source_arrays_sha256=op["source_arrays_sha256"],
                groups=groups,
                cases=cases,
            )
        )
        save_report(destination / "report.json", report)
        print(
            json.dumps(
                dict(
                    capture=op["capture"],
                    layer=op["layer"],
                    cases=[
                        dict(name=c["name"], sse=c["metrics"]["sum_squared_error"])
                        for c in cases
                    ],
                )
            ),
            flush=True,
        )
        del (
            transformed,
            patches,
            reference,
            weights,
            weight_steps,
            products,
            output,
            source,
            prepared,
            original_coarse,
            old_selection,
            selected,
            part,
            integer,
        )
        gc.collect()
    assert "torch" not in sys.modules
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(destination / "report.json", report)


if __name__ == "__main__":
    main()
