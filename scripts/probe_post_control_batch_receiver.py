"""Check both batched post controls across the existing 48 frozen operators.

Use the older source encoders and executed integer corrections, then explicitly
declare the current early inverse association. This is a numerical verification
oracle; its additional reference products never choose runtime precision.
"""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from activation_high_correction import multiply as sparse_reference
from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from opportunistic_precision import select_refinement
from post_affine_control import encode as affine_encode, multiply as affine_reference
from post_control_batch_receiver import DEFAULT_MODES as MODES, prepare_control, replay
from probe_cpu_sana_post_controls import SOURCES as PIPELINE_SOURCES
from probe_lowbit_extension_vision import disk_guard
from producer_batch_receiver import prepare
from winograd_error_observer import subtile_inputs
from winograd_precision_control import encode as symmetric

ROOT = Path(__file__).resolve().parents[1]


def direct_frontend(patches):
    """Independent NumPy replay of the declared three-add coordinate graph."""
    terms = (((0, 1), (2, -1)), ((1, 1), (2, 1)), ((2, 1), (1, -1)), ((1, 1), (3, -1)))
    selected = np.concatenate(
        [patches[:, :, y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)]
    )
    result = np.empty((16, len(selected), patches.shape[1]), np.float32)
    for i, ((r0, a0), (r1, a1)) in enumerate(terms):
        for j, ((c0, b0), (c1, b1)) in enumerate(terms):
            left = b0 * selected[:, :, r0, c0] + b1 * selected[:, :, r0, c1]
            right = b0 * selected[:, :, r1, c0] + b1 * selected[:, :, r1, c1]
            result[4 * i + j] = a0 * left + a1 * right
    return result


def reference(patches, prepared, *, mode):
    source = direct_frontend(patches)
    groups = (prepared.channels + 255) // 256
    output = np.empty((len(patches), prepared.outputs, 4, 4), np.float32)
    for panel in range(0, prepared.outputs, 128):
        width = min(128, prepared.outputs - panel)
        accumulated = np.empty((source.shape[1], width, 2, 2), np.float32)
        for group in range(groups):
            first = 256 * group
            data = source[:, :, first : first + 256]
            weights = np.stack(
                [prepared.banks[panel, first, plane].codes.T for plane in range(16)]
            ).astype(np.int8)
            if mode == "zero-point8":
                left = affine_encode(data, mode=mode)
                scaled, _, _, _, _ = affine_reference(left, weights)
            else:
                left = select_refinement(
                    symmetric(data, 8), symmetric(data, 9), threshold=8
                )
                integer, _ = sparse_reference(left.codes, weights, threshold=8)
                scaled = integer * left.steps[:, :, None]
            steps = np.stack(
                [prepared.banks[panel, first, plane].steps for plane in range(16)]
            )
            scaled *= steps[:, None]
            for column in range(4):
                p = scaled[np.arange(4) * 4 + column]
                vertical = ((p[0] + p[1]) + p[2], (p[1] - p[2]) - p[3])
                for y, value in enumerate(vertical):
                    if column < 3:
                        if group == column == 0:
                            accumulated[:, :, y, 0] = value
                        else:
                            accumulated[:, :, y, 0] += value
                    if column > 0:
                        if group == 0 and column == 1:
                            accumulated[:, :, y, 1] = value
                        elif column == 1:
                            accumulated[:, :, y, 1] += value
                        else:
                            accumulated[:, :, y, 1] -= value
        result = (
            accumulated.reshape(2, 2, len(patches), width, 2, 2)
            .transpose(2, 3, 0, 4, 1, 5)
            .reshape(len(patches), width, 4, 4)
        )
        if prepared.bias is not None:
            result += prepared.bias[None, panel : panel + width, None, None]
        output[:, panel : panel + width] = result
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    disk_guard()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(
        ROOT,
        tuple(
            dict.fromkeys(
                (
                    *PIPELINE_SOURCES,
                    "probe_post_control_batch_receiver.py",
                    "activation_high_correction.py",
                )
            )
        ),
    )
    parent = json.loads(args.source.read_text())
    assert parent["status"] == "complete" and parent["full_48_operator_coverage"]
    work_path = ROOT / parent["work_report"]
    assert digest(work_path) == parent["work_report_sha256"]
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        work_report=parent["work_report"],
        work_report_sha256=parent["work_report_sha256"],
        operators=[],
        limitations=[
            "Reused 48 operators from two development inputs, not new conditions or full-network inference.",
            "Old source/correction executors plus an independent replay of the declared direct FP32 input graph and explicit early inverse, not independent source-quantizer or hardware implementation.",
            "Historical matrix-based source transforms have different FP32 association; changed-word counts are retained rather than requiring their codes/final outputs to match this graph.",
            "Extra reference products are offline verification only and do not select runtime precision or establish physical latency/energy.",
        ]
    )
    save_report(output / "report.json", report)
    checked = 0
    with torch.inference_mode():
        for index, (identity, arrays, weight, bias) in enumerate(
            operators(ROOT, work_path)
        ):
            assert all(identity[k] == parent["operators"][index][k] for k in identity)
            prepared = prepare(weight, bias)
            cases = []
            direct = direct_frontend(arrays["patches"])
            legacy = subtile_inputs(torch.from_numpy(arrays["patches"]), 2).numpy()
            legacy_changes = int(
                np.count_nonzero(direct.view(np.uint32) != legacy.view(np.uint32))
            )
            for mode in MODES:
                actual = replay(
                    arrays["patches"], prepare_control(prepared, mode=mode), mode=mode
                )
                expected = reference(arrays["patches"], prepared, mode=mode)
                np.testing.assert_array_equal(
                    actual.output.view(np.uint32), expected.view(np.uint32)
                )
                checked += actual.output.size
                cases.append(
                    dict(
                        mode=mode,
                        output_identity=array_identity(actual.output),
                        output_values_checked=actual.output.size,
                        work=actual.work,
                        source_statistics=list(actual.source_statistics),
                    )
                )
            report["operators"].append(
                dict(
                    **identity,
                    legacy_transform_changed_words=legacy_changes,
                    cases=cases
                )
            )
            save_report(output / "report.json", report)
            print(
                json.dumps(dict(operator=index + 1, values_checked=checked)), flush=True
            )
    assert len(report["operators"]) == 48
    report.update(
        status="complete",
        output_words_checked=checked,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        elapsed_seconds=time.monotonic() - started,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
