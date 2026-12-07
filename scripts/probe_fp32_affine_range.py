"""Compare FP32-only range preparation with original grids on pinned receivers.

Source and output diagnostics are offline; no alternative-product oracle is a
runtime decision. Integer products use exact bounded CPU FP32 sums, checked by
prior CUDA identities. Host duration is not target-chip performance.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest, round_bf16
from bounded_projection_refinement import weight_bank
from experiment_evidence import save_report, source_provenance
from fp32_affine_range import encode as encode_fp32
from pinned_receiver_inputs import ReceiverInputs
from post_affine_control import encode as encode8
from probe_bounded_ltx_refinement import metrics
from unsigned_affine9 import encode as encode9

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "fp32_affine_range.py",
    "pinned_receiver_inputs.py",
    "post_affine_control.py",
    "unsigned_affine9.py",
    "producer_affine_quant.py",
    "bounded_projection_refinement.py",
    "bounded_bf16_parameters.py",
    "experiment_evidence.py",
    "array_evidence_audit.py",
    "probe_bounded_ltx_refinement.py",
)


def contribution(chunk, source, bank, scales, *, folded):
    codes = source.codes.astype(np.float32)
    if folded:
        codes -= np.float32(128 if source.mode == "zero-point9-unsigned" else 0)
        offset = (
            chunk.mean(-1, dtype=np.float32)
            - codes.mean(-1, dtype=np.float32) * source.steps
        )
    else:
        codes += source.centers[..., None]
    # Bound511*127*256<2^24 keeps every possible integer partial exact in FP32.
    raw = codes.reshape(256, 256) @ bank.astype(np.float32)
    value = raw * source.steps.reshape(256, 1)
    value *= scales[None]
    if folded:
        sums = bank.sum(0, dtype=np.int32).astype(np.float32) * scales
        value += offset.reshape(256, 1) * sums[None]
    return value.reshape(2, 128, 128)


def evaluate(values, weights, bias, previous, prior_folded):
    outputs = {
        (bits, observer, folded): np.zeros((2, 128, 128), np.float32)
        for bits in (8, 9)
        for observer in ("reference", "fp32")
        for folded in (False, True)
    }
    diagnostics = {
        bits: dict(
            values=0,
            rows=0,
            raw_codes_changed=0,
            semantic_codes_changed=0,
            centers_changed=0,
            source_squared_error_reference=0.0,
            source_squared_error_fp32=0.0,
            step_ulp_histogram=[0] * 33,
            original_high_degree=[0] * 257,
            fp32_high_degree=[0] * 257,
            work={},
        )
        for bits in (8, 9)
    }
    for group in range(values.shape[-1] // 256):
        chunk = values[:, :, group * 256 : (group + 1) * 256]
        bank, scales = weight_bank(weights[:, group * 256 : (group + 1) * 256])
        bank = bank[0]
        for bits in (8, 9):
            original = (
                encode9(chunk) if bits == 9 else encode8(chunk, mode="zero-point8")
            )
            current, work = encode_fp32(chunk, bits=bits)
            row = diagnostics[bits]
            row["values"] += chunk.size
            row["rows"] += chunk.shape[0] * chunk.shape[1]
            row["raw_codes_changed"] += int(
                np.count_nonzero(original.codes != current.codes)
            )
            row["semantic_codes_changed"] += int(
                np.count_nonzero(
                    original.codes.astype(np.int32) + original.centers[..., None]
                    != current.codes.astype(np.int32) + current.centers[..., None]
                )
            )
            row["centers_changed"] += int(
                np.count_nonzero(original.centers != current.centers)
            )
            for name, val in work.items():
                if type(val) is int:
                    row["work"][name] = row["work"].get(name, 0) + val
            distance = current.steps.view(np.uint32).astype(
                np.int64
            ) - original.steps.view(np.uint32).astype(np.int64)
            assert np.all(distance >= 0)
            histogram = np.bincount(np.minimum(distance, 32).ravel(), minlength=33)
            row["step_ulp_histogram"] = [
                int(a + b)
                for a, b in zip(row["step_ulp_histogram"], histogram, strict=True)
            ]
            for observer, source in (("reference", original), ("fp32", current)):
                row["source_squared_error_" + observer] += float(
                    np.square(source.reconstructed() - chunk.astype(np.float64)).sum()
                )
                if bits == 9:
                    histogram = np.bincount(
                        (source.codes >> 8).sum(-1).ravel(), minlength=257
                    )
                    field = (
                        "original_high_degree"
                        if observer == "reference"
                        else "fp32_high_degree"
                    )
                    row[field] = [
                        int(a + b) for a, b in zip(row[field], histogram, strict=True)
                    ]
                for folded in (False, True):
                    outputs[bits, observer, folded] += contribution(
                        chunk, source, bank, scales, folded=folded
                    )
    reference = (
        values.reshape(256, -1).astype(np.float64) @ weights.astype(np.float64).T
        + bias.astype(np.float64)[None]
    ).reshape(2, 128, 128)
    refstore = round_bf16(reference.astype(np.float32))
    results = []
    for (bits, observer, folded), value in outputs.items():
        value += bias[None, None]
        if observer == "reference":
            control = next(
                v
                for v in (prior_folded["outputs"] if folded else previous["outputs"])
                if v["bits"] == bits and (not folded or v["mode"] == "folded-source")
            )
            key = "fp32_identity" if folded else "final_fp32_identity"
            assert array_identity(value) == control[key]
        results.append(
            dict(
                bits=bits,
                observer=observer,
                folded=folded,
                identity=array_identity(value),
                fp32_vs_native_real=metrics(value, reference),
                bf16_vs_native_store=metrics(round_bf16(value), refstore),
            )
        )
    return dict(
        outputs=results,
        source_diagnostics=diagnostics,
        all_four_reference_paths_match_existing_cuda_bytes=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receiver", required=True, type=Path)
    parser.add_argument("--native-parent", required=True, type=Path)
    parser.add_argument("--cuda-reference", required=True, type=Path)
    parser.add_argument("--folded-reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    previous, folded = (
        json.loads(path.read_text())
        for path in (args.cuda_reference, args.folded_reference)
    )
    for control in (previous, folded):
        assert control["status"] == "complete" and len(control["calls"]) == 12
        assert control["receiver_sha256"] == digest(args.receiver)
        assert control["native_parent_sha256"] == digest(
            args.native_parent / "report.json"
        )
    inputs = ReceiverInputs(ROOT, args.receiver, args.native_parent)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        scope=__doc__,
        receiver_sha256=digest(args.receiver),
        native_parent_sha256=digest(args.native_parent / "report.json"),
        cuda_reference_sha256=digest(args.cuda_reference),
        folded_reference_sha256=digest(args.folded_reference),
        calls=[],
        limitations=[
            "FP32 reciprocal is correctly rounded then decremented; approximate reciprocal/FTZ is not silently equivalent.",
            "No range/mean observer circuit, packed bank layout, hardware throughput or energy is implemented.",
            "All twelve firstN128 local receiving cases, not full-network/video quality.",
        ],
    )
    for values, weights, bias, parent in inputs.cases():
        key = parent["step"], parent["block"], parent["operation"]

        def matching(control):
            return next(
                c
                for c in control["calls"]
                if (c["step"], c["block"], c["operation"]) == key
            )

        report["calls"].append(
            dict(
                step=key[0],
                block=key[1],
                operation=key[2],
                **evaluate(values, weights, bias, matching(previous), matching(folded)),
            )
        )
        save_report(args.output / "report.json", report)
        print("FP32_RANGE", *key, flush=True)
    report.update(
        status="complete",
        selected_parameters=inputs.selected_parameters,
        parameter_payload_bytes_read=inputs.reader.payload_bytes_read,
        whole_weight_hash_repeated=False,
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
