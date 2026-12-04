"""Profile counterfactual residency from hash-matched observed native shapes.

No model execution. The original capture's full tensor shapes are observed;
its selected numerical rows do not establish full-row codec coverage. Native
BF16 execution and hypothetical INT8/POT mapping are explicitly distinct.
"""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from matmul_residency import ledger
from probe_integer_partial_codec import read_parent


ROOT = Path(__file__).resolve().parents[1]


def observed_shapes(capture, parent):
    if capture["status"] != "complete" or parent["status"] != "complete":
        raise ValueError("complete native capture and arithmetic parent required")
    observed = {}
    for call in capture["calls"]:
        key = (call["checkpoint_key"], call["step"])
        if key in observed:
            raise ValueError("duplicate native receiver/step")
        source, output = call["input_shape"], call["output_shape"]
        if (
            len(source) < 2
            or source[:-1] != output[:-1]
            or any(type(x) is not int or x <= 0 for x in (*source, *output))
        ):
            raise ValueError("invalid or inconsistent native tensor shapes")
        observed[key] = call
    weights = {row["key"]: row for row in parent["weights"]}
    selected = []
    for call in parent["calls"]:
        key = (call["checkpoint_key"], call["step"])
        native = observed[key]
        kn = weights[call["checkpoint_key"]]["shape_kn"]
        if [native["input_shape"][-1], native["output_shape"][-1]] != kn:
            raise ValueError("sampled weights and full native shape disagree")
        selected.append(
            dict(
                checkpoint_key=key[0],
                step=key[1],
                input_shape=native["input_shape"],
                output_shape=native["output_shape"],
                sampled_rows=call["rows"],
                native_arrays_sha256=native["arrays_sha256"],
            )
        )
    return selected


def require_capture_identity(capture_sha, parent):
    if capture_sha != parent["capture_report_sha256"]:
        raise ValueError("native capture SHA256 differs from arithmetic parent")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--result-bytes", required=True, type=int)
    parser.add_argument("--argument-bytes", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "matmul_residency.py",
            "operand_replacement.py",
            "probe_integer_partial_codec.py",
            "integer_partial_codec.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    capture, capture_sha = read_parent(args.capture)
    parent, parent_sha = read_parent(args.parent)
    require_capture_identity(capture_sha, parent)
    selected = observed_shapes(capture, parent)
    geometries = sorted(
        set((tuple(row["input_shape"]), tuple(row["output_shape"])) for row in selected)
    )
    cases, stored = [], {}

    def retain(array):
        key = hashlib.sha256(
            (array.dtype.str + str(array.shape)).encode() + array.tobytes()
        ).hexdigest()
        stored[key] = array
        return key

    for source, output in geometries:
        for batch, m in (
            ("flatten-leading-dimensions", math.prod(source[:-1])),
            ("one-leading-batch-element", math.prod(source[1:-1])),
        ):
            for mode in ("raw", "pooled", "dedicated"):
                for staging in (1, 128, 512, "whole-tile"):
                    for scales in ("argument", "separate-control"):
                        for replacement in ("cold", "lru", "pinned", "min"):
                            result, references, trace = ledger(
                                m=m,
                                k=source[-1],
                                n=output[-1],
                                result_bytes=args.result_bytes,
                                argument_bytes=args.argument_bytes,
                                mode=mode,
                                staging_rows=staging,
                                scale_location=scales,
                                replacement=replacement,
                            )
                            cases.append(
                                dict(
                                    source_shape=source,
                                    output_shape=output,
                                    batch_policy=batch,
                                    requested_lhs_staging=staging,
                                    references_array=retain(references),
                                    replacement_array=retain(trace),
                                    **result,
                                )
                            )
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "operand-traces.npz", **stored)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            native_capture_sha256=capture_sha,
            arithmetic_parent_sha256=parent_sha,
            native_capture_settings=capture["settings"],
            native_shape_records=len(capture["calls"]),
            selected_native_shapes=selected,
            geometry_count=len(geometries),
            arrays="operand-traces.npz",
            arrays_sha256=digest(args.output / "operand-traces.npz"),
            unique_trace_arrays=len(stored),
            calls=cases,
            limitations=[
                "Native full shapes observed; INT8/POT schedule counterfactual, not a native quantized generation",
                "One weight-stationary active array context, N panel outer then M tile then ordered K blocks",
                "MIN is an established future-reference miss bound; control/hint hardware is not synthesized",
                "Argument retention avoids backing fetches, not repeated internal array programming",
                "Local, secondary, dedicated and codec-staging reservations are separate",
                "Dedicated accumulation has real state/access/adder cost; zero result SRAM is not zero energy",
                "Pooled full-row exception coverage unknown; all-compact and all-raw inventories are bounds",
                "Full-layer scheduling, DMA overlap, banking, controls and energy require separate verification",
            ],
        ),
    )
    print(
        "Complete", len(cases), "cases;", len(stored), "unique trace arrays", flush=True
    )


if __name__ == "__main__":
    main()
