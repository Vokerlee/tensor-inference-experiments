"""Test fixed current-mean bypasses on twelve hash-pinned LTX receiver inputs.

Every source uses the existing A8/A9 grid and exactly the baseline INT8 matrix
products. Mean corrections use scalar-vector operations only. FP64 native
references and diagnostic products are offline validation, not runtime work.
Only statistics/hashes are saved; no checkpoint or activation copy is made.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest, round_bf16
from bounded_projection_refinement import weight_bank
from cuda_affine_group import prepare, product
from current_mean_correction import correct, source_means, weight_means
from experiment_evidence import save_report, source_provenance
from floating_mean_bypass import encode as encode_floating, product as floating_product
from pinned_receiver_inputs import ReceiverInputs
from post_affine_control import encode as encode8
from probe_bounded_ltx_refinement import metrics
from unsigned_affine9 import encode as encode9

ROOT = Path(__file__).resolve().parents[1]
MODES = ("baseline", "source", "weight", "joint")
SOURCES = (
    Path(__file__).name,
    "current_mean_correction.py",
    "floating_mean_bypass.py",
    "pinned_receiver_inputs.py",
    "cuda_affine_group.py",
    "unsigned_affine9.py",
    "post_affine_control.py",
    "producer_affine_quant.py",
    "bounded_projection_refinement.py",
    "bounded_bf16_parameters.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
    "probe_bounded_ltx_refinement.py",
)


def work_counts(rows, groups, bits, mode):
    """Logical operations, not target cycles; no zero-elision credit."""
    weight_correction = mode in ("weight", "joint")
    source_correction = mode in ("source", "joint", "folded-source")
    folded = mode == "folded-source"
    observed = int(weight_correction) + int(source_correction)
    terms = 0 if folded else observed
    cells = rows * groups
    return dict(
        matrix_row_vectors=cells * (2 if bits == 9 else 1),
        additional_matrix_products=0,
        original_mean_reduction_adds=cells * 255 if observed else 0,
        original_mean_reciprocal_multiplies=cells if observed else 0,
        quantized_mean_integer_reduction_adds=cells * 255 if source_correction else 0,
        quantized_mean_scalar_operations=cells * 5 if source_correction else 0,
        correction_scalar_vector_multiplies=cells * terms,
        correction_vector_adds=cells * terms,
        floating_offset_replaces_integer_center=folded,
        floating_offset_vector_multiplies=cells if folded else 0,
        floating_offset_vector_adds=cells if folded else 0,
        vector_lanes=128,
        extra_weight_difference_metadata_bytes=groups * 512 if weight_correction else 0,
        source_mean_logical_metadata_bytes=cells * 4 if observed else 0,
        possible_quantized_weight_sum_fp32_cache_bytes=groups * 512
        if source_correction
        else 0,
        hardware_mean_reduction_and_postprocess_pipeline_not_implemented=True,
    )


@torch.inference_mode()
def evaluate(values, weights, bias, previous, *, folded=False):
    modes = (*MODES, "folded-source") if folded else MODES
    rows = int(np.prod(values.shape[:-1]))
    groups = values.shape[-1] // 256
    outputs = {
        (bits, mode): torch.zeros((rows, 128), device="cuda", dtype=torch.float32)
        for bits in (8, 9)
        for mode in modes
    }
    diagnostics = {bits: {"source_mean_error_sse": 0.0} for bits in (8, 9)}
    for group in range(groups):
        original = weights[:, group * 256 : (group + 1) * 256]
        bank, scales = weight_bank(original)
        metadata = weight_means(original, bank[0], scales)
        chunk = values[:, :, group * 256 : (group + 1) * 256]
        for bits in (8, 9):
            source = encode9(chunk) if bits == 9 else encode8(chunk, mode="zero-point8")
            moments = source_means(chunk, source)
            delta = moments.original.astype(np.float64) - moments.reconstructed
            diagnostics[bits]["source_mean_error_sse"] += float(np.square(delta).sum())
            _, base = product(prepare(source, device="cuda"), bank[0], scales)
            outputs[bits, "baseline"].add_(base)
            for mode in MODES[1:]:
                outputs[bits, mode].add_(correct(base, moments, metadata, mode=mode))
            if folded:
                _, fused = floating_product(
                    encode_floating(chunk, source, device="cuda"), bank[0], scales
                )
                outputs[bits, "folded-source"].add_(fused)
    reference = (
        values.reshape(rows, -1).astype(np.float64) @ weights.astype(np.float64).T
    )
    reference += bias.astype(np.float64)[None]
    reference_store = round_bf16(reference.astype(np.float32))
    cuda_bias = torch.from_numpy(bias.copy()).to("cuda")
    previous_outputs = {row["bits"]: row for row in previous["outputs"]}
    result = []
    for (bits, mode), output in outputs.items():
        output.add_(cuda_bias[None])
        value = output.cpu().numpy().reshape(*values.shape[:2], 128)
        stored = output.to(torch.bfloat16).float().cpu().numpy().reshape(value.shape)
        if mode == "baseline":
            assert (
                array_identity(value) == previous_outputs[bits]["final_fp32_identity"]
            )
        result.append(
            dict(
                bits=bits,
                mode=mode,
                fp32_identity=array_identity(value),
                bf16_identity=array_identity(stored),
                fp32_vs_native_real=metrics(value.reshape(rows, 128), reference),
                bf16_vs_native_store=metrics(
                    stored.reshape(rows, 128), reference_store
                ),
                work=work_counts(rows, groups, bits, mode),
                folded_epilogue_extra_scalar_vector_operations=0
                if mode == "folded-source"
                else None,
                folded_source_header_logical_extra_bytes=rows * groups * 2
                if mode == "folded-source"
                else None,
                folded_rounding_differs_from_unfolded=mode == "folded-source",
            )
        )
    return dict(
        rows=rows,
        reduction=values.shape[-1],
        baseline_a8_a9_bitwise_match_existing_cuda_receiver=True,
        original_source_identity=array_identity(values),
        native_real_reference_identity=array_identity(reference),
        native_store_reference_identity=array_identity(reference_store),
        diagnostics=diagnostics,
        outputs=result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receiver", type=Path, required=True)
    parser.add_argument("--native-parent", type=Path, required=True)
    parser.add_argument("--cuda-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folded", action="store_true")
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    previous = json.loads(args.cuda_reference.read_text())
    assert previous["status"] == "complete" and len(previous["calls"]) == 12
    assert previous["receiver_sha256"] == digest(args.receiver)
    assert previous["native_parent_sha256"] == digest(
        args.native_parent / "report.json"
    )
    inputs = ReceiverInputs(ROOT, args.receiver, args.native_parent)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.5)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        scope=__doc__,
        receiver_sha256=digest(args.receiver),
        native_parent_sha256=digest(args.native_parent / "report.json"),
        cuda_reference_sha256=digest(args.cuda_reference),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        calls=[],
        folded_mean_bypass=args.folded,
        limitations=[
            "First N128, twelve predeclared inputs, not full-network/video quality.",
            "Fixed centering-related baselines, not a novel selector or CentriQ reproduction.",
            "FP32 mean reduction/reference arithmetic is not target hardware validation.",
            "Source means require observation/buffering; metadata/read ports are not free.",
            "Logical counts omit physical layout and do not estimate energy or chip time.",
        ],
    )
    for values, weights, bias, parent in inputs.cases():
        key = parent["step"], parent["block"], parent["operation"]
        prior = next(
            call
            for call in previous["calls"]
            if (call["step"], call["block"], call["operation"]) == key
        )
        result = evaluate(values, weights, bias, prior, folded=args.folded)
        report["calls"].append(
            dict(step=key[0], block=key[1], operation=key[2], **result)
        )
        save_report(args.output / "report.json", report)
        print("MEAN_CORRECTION", *key, flush=True)
    report.update(
        status="complete",
        selected_parameters=inputs.selected_parameters,
        parameter_payload_bytes_read=inputs.reader.payload_bytes_read,
        whole_weight_hash_repeated=False,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
