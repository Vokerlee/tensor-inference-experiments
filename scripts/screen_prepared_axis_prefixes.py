"""Compare current-source norms against prepared-weight bounds, without GEMM.

Reuses old cached weights and saved source headers only. Captured NPZ identities
are checked by the common iterator, but no tensor payload from them is opened.
Only statistics are saved. This is a byte-plan screen, not an allocated codec.
"""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from audit_axis_scale_headers import grouped
from axis_prefix_layout import layout
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from inverse_axis_scale_sharing import shared
from prepared_axis_prefix_bounds import prepared_table, byte_width
from winograd_reference import transform_weights, transforms

ROOT = Path(__file__).resolve().parents[1]


def visits(p):
    a = int(p[0]) + int(p[1]) + int(p[2])
    a += int(p[0] and p[1]) + int((p[0] or p[1]) and p[2]) + int(p[:3].any())
    b = int(p[1]) + int(p[2]) + int(p[1] and p[2]) + int(p[1:3].any())
    return a, b


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "raw", "column", "row", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "prepared_axis_prefix_bounds.py",
            "axis_prefix_layout.py",
            "audit_axis_scale_headers.py",
            "inverse_axis_scale_sharing.py",
            "winograd_precision_control.py",
            "winograd_reference.py",
            "frozen_spatial_inputs.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    source = json.loads(args.source.read_text())
    details = args.source.parent / source["details"]
    assert digest(details) == source["details_sha256"]
    raw = json.loads(args.raw.read_text())
    work = ROOT / raw["work_report"]
    assert digest(work) == raw["work_report_sha256"]
    receivers = {
        axis: json.loads(getattr(args, axis).read_text()) for axis in ("column", "row")
    }
    for receiver in receivers.values():
        if receiver["status"] != "complete" or any(
            "weight_axis_codes" not in grid or "weight_axis_steps" not in grid
            for op in receiver["operators"]
            for grid in op["grids"]
        ):
            raise ValueError(
                "regenerate receiver evidence with prepared-grid identities"
            )
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        **provenance,
        status="running",
        policies={},
        groups=[],
        parents={
            key: digest(getattr(args, key))
            for key in ("source", "raw", "column", "row")
        },
        limitations=[
            "Known weight-L1 theorem, prepared symmetric INT8 weights; no new activation calibration or current magnitude observer for the prepared control.",
            "Prepared width table needs16 source-presence patterns times2 roles times2bits =8bytes per inverse column/N panel/K group. Four columns need32bytes. Prepared numerical bounds would be larger than this width-only table.",
            "Same chosen codes, zero-gated liveness and modes; only width plans differ. Source presence still needs current code-zero flags and the range selector. No receiving products, output quality, executed arena, bank timing or energy.",
            "The joint minimum control combines the two valid widths; its extra current L1 reduction is still paid. Raw/source metrics are retained elsewhere, not regenerated here.",
        ],
    )
    torch.set_num_threads(2)
    with gzip.open(details, "rt") as stream:
        for index, (identity, unused_npz, weight, unused_bias) in enumerate(
            operators(ROOT, work)
        ):
            assert (
                identity["weight_fp32_sha256"]
                == receivers["column"]["operators"][index]["weight_fp32_sha256"]
            )
            kernel = transform_weights(
                torch.from_numpy(weight), transforms(2, dtype=torch.float32)
            ).numpy()
            for start in range(0, weight.shape[1], 256):
                record = json.loads(next(stream))
                assert record["operator"] == index and record["channel_start"] == start
                encoded = {
                    axis: shared(
                        kernel[:, start : start + 256].transpose(0, 2, 1), axis
                    )
                    for axis in receivers
                }
                for axis, current_weights in encoded.items():
                    grid = next(
                        g
                        for g in receivers[axis]["operators"][index]["grids"]
                        if g["channel_start"] == start
                    )
                    assert (
                        array_identity(current_weights.codes)
                        == grid["weight_axis_codes"]
                    )
                    assert (
                        array_identity(current_weights.steps)
                        == grid["weight_axis_steps"]
                    )
                    q = current_weights.codes.reshape(4, 4, weight.shape[0], -1)
                    if axis == "column":
                        q = q.swapaxes(0, 1)
                    for first in range(0, weight.shape[0], 128):
                        outputs = min(128, weight.shape[0] - first)
                        tables = [
                            prepared_table(q[j, :, first : first + outputs])
                            for j in range(4)
                        ]
                        report["groups"].append(
                            dict(
                                operator=index,
                                axis=axis,
                                channel_start=start,
                                output_start=first,
                                bounds=[t.tolist() for t in tables],
                            )
                        )
                        for suffix in (None, "1.5", "2.0", "4.0"):
                            name = axis if suffix is None else f"{axis}/ratio{suffix}"
                            control = record["controls"][name]
                            norms = grouped(
                                np.asarray(control["code_l1"], np.int32), axis
                            )
                            flags = (
                                np.ones((4, norms.shape[-1]), bool)
                                if suffix is None
                                else np.asarray(control["decision"]["admitted"], bool)
                            )
                            total = report["policies"].setdefault(
                                name,
                                dict(
                                    current_norm_traffic=0,
                                    prepared_weight_traffic=0,
                                    joint_minimum_traffic=0,
                                    strong_fp32_traffic=0,
                                    prepared_table_bytes=0,
                                    on_role_width_pairs={},
                                ),
                            )
                            counts = Counter(total["on_role_width_pairs"])
                            total["prepared_table_bytes"] += 32
                            for j in range(4):
                                plan = layout(norms[j], flags[j], outputs=outputs)
                                total["current_norm_traffic"] += plan[
                                    "typed_vertical_payload_traffic"
                                ]
                                total["strong_fp32_traffic"] += plan[
                                    "zero_gated_fp32_payload_traffic"
                                ]
                                for m, slot in enumerate(plan["slots"]):
                                    p = norms[j, :, m] > 0
                                    pattern = sum(int(p[i]) << i for i in range(4))
                                    for role, access in enumerate(visits(p)):
                                        current_words = slot[
                                            "a_words" if role == 0 else "b_words"
                                        ]
                                        width = (
                                            byte_width(int(tables[j][pattern, role]))
                                            if flags[j, m]
                                            else 4
                                        )
                                        if not access:
                                            width = 0
                                        prepared_words = (outputs * width + 3) // 4
                                        total["prepared_weight_traffic"] += (
                                            4 * access * prepared_words
                                        )
                                        total["joint_minimum_traffic"] += (
                                            4
                                            * access
                                            * min(current_words, prepared_words)
                                        )
                                        if flags[j, m] and access:
                                            counts[
                                                f"source{current_words}words/prepared{prepared_words}words"
                                            ] += 1
                            total["on_role_width_pairs"] = dict(counts)
            print("WEIGHT_BOUND_OPERATOR", index + 1, flush=True)
        assert not stream.read().strip()
    report["status"] = "complete"
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
