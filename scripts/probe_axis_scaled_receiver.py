"""Execute fixed/current-range axis-sharing controls on frozen convolutions.

Native symmetric INT8 dots supply exact integer-valued FP32 returns. Each
control executes products for offline evaluation; none informs its selector.
The legacy per-coordinate grid/output must replay exactly before comparisons.
No model download, full changed decoder or hardware timing is performed.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from axis_scaled_scatter import AxisScaledScatter
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from inverse_axis_scale_sharing import shared, select
from one_sided_post_precision import full_signed_dot
from probe_raw_winograd_frontends import SOURCES
from probe_spatial_digit_quality import error_record
from raw_winograd_frontends import transform
from winograd_column_scatter import ColumnScatter, assemble_tiles
from winograd_precision_control import Encoding, coefficients

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    "coordinate",
    "weight-column",
    "column-early",
    "column-late",
    "range1.5",
    "range2.0",
    "range4.0",
)


def orient(encoding, axis):
    if axis == "column":
        return encoding

    def transpose(value):
        return np.ascontiguousarray(
            value.reshape(4, 4, *value.shape[1:]).swapaxes(0, 1).reshape(value.shape)
        )

    return Encoding(transpose(encoding.codes), transpose(encoding.steps))


def replay(
    patches,
    weight,
    bias,
    previous,
    *,
    axis="column",
    receiver_factory=AxisScaledScatter,
):
    if axis not in ("column", "row"):
        raise ValueError("a fixed row/column axis is required")
    names = tuple(name.replace("column", axis) for name in CASES)
    source = transform(patches, "fp32-horizontal").values
    _, kernel = coefficients(patches, weight)
    old = next(f for f in previous["frontends"] if f["key"] == "fp32-horizontal")
    assert array_identity(source) == old["source_transform_identity"]
    m, c = source.shape[1:]
    n = kernel.shape[-1]
    groups = (c + 255) // 256
    receivers = {
        name: [
            receiver_factory(groups=groups, windows=m, outputs=min(128, n - start))
            for start in range(0, n, 128)
        ]
        for name in names
    }
    work = {
        name: dict(
            issued_native_int8_vectors=0,
            prepared_weight_bank_bytes=0,
            policy_matrix_products=0,
        )
        for name in names
    }
    references = [
        ColumnScatter(groups=groups, windows=m, outputs=min(128, n - start))
        for start in range(0, n, 128)
    ]
    grids = []
    for k, start in enumerate(range(0, c, 256)):
        values = source[:, :, start : start + 256]
        a0, a1 = shared(values, "coordinate"), shared(values, axis)
        weights = kernel[:, start : start + 256].transpose(0, 2, 1)
        w0, w1 = shared(weights, "coordinate"), shared(weights, axis)
        before = old["groups"][k]
        for actual, key in (
            (a0.codes, "source_codes"),
            (a0.steps, "source_steps"),
            (w0.codes.transpose(0, 2, 1), "weight_codes"),
            (w0.steps, "weight_steps"),
        ):
            assert array_identity(actual) == before[key], key
        empty = np.zeros((4, m), bool)
        full = np.ones((4, m), bool)
        choices = {
            "coordinate": (a0, w0, empty),
            "weight-" + axis: (a0, w1, empty),
            axis + "-early": (a1, w1, empty),
            axis + "-late": (a1, w1, full),
        }
        decisions = {}
        for ratio in (1.5, 2.0, 4.0):
            encoded, decision = select(values, a0, a1, axis=axis, ratio=ratio)
            choices[f"range{ratio}"] = (encoded, w1, decision["admitted"])
            decisions[f"range{ratio}"] = dict(
                shared_groups=decision["shared_groups"],
                admitted=decision["admitted"].tolist(),
            )
        grids.append(
            dict(
                channel_start=start,
                source_shape=list(values.shape),
                legacy_source_codes=before["source_codes"],
                legacy_weight_codes=before["weight_codes"],
                decisions=decisions,
                weight_axis_codes=array_identity(w1.codes),
                weight_axis_steps=array_identity(w1.steps),
            )
        )
        for panel, first_n in enumerate(range(0, n, 128)):
            stop = min(first_n + 128, n)
            for name, (left, right, flags) in choices.items():
                left, right = orient(left, axis), orient(right, axis)
                receiver = receivers[name][panel]
                banks = right.codes[:, first_n:stop].astype(np.int8)
                weight_active = np.any(banks != 0, axis=(1, 2))
                active = np.any(left.codes != 0, axis=-1)
                receiver.begin_group(
                    k,
                    left.steps,
                    right.steps[:, first_n:stop],
                    flags,
                    active,
                    weight_active,
                )
                work[name]["prepared_weight_bank_bytes"] += 32768 * int(
                    weight_active.sum()
                )
                for j in range(4):
                    reference_scaled = (
                        np.empty((4, m, stop - first_n), np.float32)
                        if name == "coordinate"
                        else None
                    )
                    for i in range(4):
                        plane = 4 * i + j
                        product = np.zeros((m, stop - first_n), np.float32)
                        rows = np.flatnonzero(active[plane])
                        if weight_active[plane] and len(rows):
                            integer = full_signed_dot(
                                left.codes[plane, rows].astype(np.int8), banks[plane].T
                            )
                            product[rows] = integer.astype(np.float32)
                            work[name]["issued_native_int8_vectors"] += len(rows)
                        if reference_scaled is not None:
                            reference_scaled[i] = (
                                product
                                * left.steps[plane, :, None]
                                * right.steps[plane, None, first_n:stop]
                            )
                        for window in range(m):
                            receiver.push(k, j, i, window, product[window])
                    if reference_scaled is not None:
                        references[panel].push(k, j, reference_scaled)
    outputs = {}
    for name in names:
        windows = np.concatenate([r.finish() for r in receivers[name]], axis=1)
        if axis == "row":
            windows = windows.swapaxes(-1, -2)
        result = assemble_tiles(windows)
        if bias is not None:
            result += bias[None, :, None, None]
        outputs[name] = result
        work[name].update(
            padded_argument_vector_bytes=work[name]["issued_native_int8_vectors"] * 256,
            fixed_fp32_return_bytes=work[name]["issued_native_int8_vectors"] * 512,
            panels=[r.report() for r in receivers[name]],
        )
    historical = next(
        c for c in previous["cases"] if c["key"] == "fp32-horizontal/scatter"
    )
    reference = np.concatenate([r.finish() for r in references], axis=1)
    if axis == "row":
        reference = reference.swapaxes(-1, -2)
    reference = assemble_tiles(reference)
    if bias is not None:
        reference += bias[None, :, None, None]
    assert array_identity(outputs["coordinate"]) == array_identity(reference)
    identical = array_identity(outputs["coordinate"]) == historical["output_identity"]
    if axis == "column":
        assert identical
    work["coordinate"].update(
        independent_axis_reference_exact=True, historical_output_identical=identical
    )
    return outputs, work, grids


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--axis", choices=("column", "row"), default="column")
    a = p.parse_args()
    source = source_provenance(
        ROOT,
        tuple(
            dict.fromkeys(
                (
                    Path(__file__).name,
                    "axis_scaled_scatter.py",
                    "inverse_axis_scale_sharing.py",
                    "one_sided_post_precision.py",
                    "winograd_online_scatter.py",
                    "probe_raw_winograd_frontends.py",
                    *SOURCES,
                )
            )
        ),
    )
    parent = json.loads(a.parent.read_text())
    assert parent["status"] == "complete"
    workpath = ROOT / parent["work_report"]
    assert digest(workpath) == parent["work_report_sha256"]
    a.output.resolve().relative_to(ROOT / "results")
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    report = dict(
        status="running",
        **source,
        scope=__doc__,
        parent_sha256=digest(a.parent),
        operators=[],
        cases=tuple(name.replace("column", a.axis) for name in CASES),
        axis=a.axis,
        limitations=[
            "Same48 frozen convolution operands/two old inputs, not a full changed decoder, final-image quality or population test.",
            "Native full signed-INT8 provider is an established stronger control; removing legacy7-bit digit splitting is not attributed to scale sharing. K256/N128 mode and exact integer-valued FP32 return are declared execution contracts, not proof of target ISA support.",
            "Column-sharing weight steps are coarser prepared quantization; weight-only and same-code early/late controls separate this from activation sharing and receiving reassociation.",
            "Reference retains complete transformed operands/metadata; no bounded frontend/code-cache, real ports/banks, hardware controller or energy/speedup claim.",
            "All cases use current range-only activation decisions, with zero policy products. Repeated evaluation products are offline validation, not deployed algorithm work.",
        ],
    )
    for identity, data, weight, bias in operators(ROOT, workpath):
        old = parent["operators"][len(report["operators"])]
        assert all(old[k] == v for k, v in identity.items())
        outputs, work, grids = replay(data["patches"], weight, bias, old, axis=a.axis)
        cases = {}
        for name, value in outputs.items():
            metrics, regions = error_record(value, data["reference_fp64"])
            delta, _ = error_record(value, outputs["coordinate"])
            cases[name] = dict(
                output_identity=array_identity(value),
                metrics=metrics,
                per_region_sse=regions.tolist(),
                difference_from_coordinate=delta,
                work=work[name],
            )
        historical = next(
            c for c in old["cases"] if c["key"] == "fp32-horizontal/scatter"
        )
        if a.axis == "column":
            assert cases["coordinate"]["metrics"] == historical["metrics"]
        report["operators"].append(
            dict(
                **identity,
                weight_shape=list(weight.shape),
                legacy_coordinate_output_exact=work["coordinate"][
                    "historical_output_identical"
                ],
                independent_axis_reference_exact=True,
                grids=grids,
                cases=cases,
            )
        )
        save_report(a.output / "report.json", report)
        print("AXIS_OPERATOR", len(report["operators"]), flush=True)
    assert len(report["operators"]) == 48
    report.update(
        status="complete",
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(a.output / "report.json", report)


if __name__ == "__main__":
    main()
