"""Check affine8/affine9 CUDA INT8 execution on actual pinned receiver panels.

Affine9 checks prior integer/scaled/final identities; affine8 uses fresh dense
INT64 oracles. All rows/fullK, firstN128 only. Comparator products are offline
validation, never runtime policy work. CUDA time is not accelerator timing.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from bounded_projection_refinement import weight_bank
from cuda_affine_group import prepare, product
from experiment_evidence import save_report, source_provenance
from pinned_receiver_inputs import ReceiverInputs
from post_affine_control import encode as encode8
from unsigned_affine9 import encode as encode9

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "pinned_receiver_inputs.py",
    "cuda_affine_group.py",
    "unsigned_affine9.py",
    "post_affine_control.py",
    "producer_affine_quant.py",
    "bounded_projection_refinement.py",
    "bounded_bf16_parameters.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


@torch.inference_mode()
def evaluate(values, weights, bias, parent):
    previous = {(row["batch"], row["k_group"]): row for row in parent["contexts"]}
    outputs = {
        bits: torch.zeros((256, 128), device="cuda", dtype=torch.float32)
        for bits in (8, 9)
    }
    integer_words = {bits: 0 for bits in outputs}
    affine8_cpu_output = np.zeros((256, 128), np.float32)
    for group in range(values.shape[-1] // 256):
        bank, scales = weight_bank(weights[:, group * 256 : (group + 1) * 256])
        bank = bank[0]
        chunk = values[:, :, group * 256 : (group + 1) * 256]
        for bits in outputs:
            source = encode9(chunk) if bits == 9 else encode8(chunk, mode="zero-point8")
            raw, scaled = product(prepare(source, device="cuda"), bank, scales)
            integers = raw.cpu().numpy().reshape(2, 128, 128)
            assert np.array_equal(
                integers, integers.astype(np.int32).astype(np.float32)
            )
            scaled_host = scaled.cpu().numpy().reshape(2, 128, 128)
            if bits == 9:
                for batch in range(2):
                    context = previous[batch, group]
                    assert (
                        array_identity(source.codes[batch : batch + 1])
                        == context["source_codes"]
                    )
                    assert array_identity(bank) == context["weight_codes"]
                    assert array_identity(scales) == context["weight_steps"]
                    assert (
                        array_identity(integers[batch].astype(np.int32))
                        == context["integer_oracle"]
                    )
                    assert (
                        array_identity(scaled_host[batch])
                        == context["weight_scaled_oracle"]
                    )
            else:
                exact = (
                    source.codes.reshape(256, 256).astype(np.int64)
                    + source.centers.reshape(256, 1)
                ) @ bank.astype(np.int64)
                np.testing.assert_array_equal(integers.reshape(256, 128), exact)
                expected = np.multiply(
                    exact.astype(np.float32),
                    source.steps.reshape(256, 1),
                    dtype=np.float32,
                )
                expected = np.multiply(expected, scales[None], dtype=np.float32)
                np.testing.assert_array_equal(
                    scaled_host.reshape(256, 128).view(np.uint32),
                    expected.view(np.uint32),
                )
                np.add(affine8_cpu_output, expected, out=affine8_cpu_output)
            outputs[bits].add_(scaled)
            integer_words[bits] += integers.size
    final = []
    for bits, output in outputs.items():
        output.add_(torch.from_numpy(bias.copy()).to("cuda")[None])
        identity = array_identity(output.cpu().numpy().reshape(2, 128, 128))
        if bits == 8:
            np.add(affine8_cpu_output, bias[None], out=affine8_cpu_output)
            assert identity == array_identity(affine8_cpu_output.reshape(2, 128, 128))
        if bits == 9:
            reference = next(
                row
                for row in parent["outputs"]
                if row["degree_limit"] == 0 and not row["reuse"]
            )
            assert identity == reference["final_fp32_identity"]
        final.append(
            dict(
                bits=bits,
                integer_words_exact=integer_words[bits],
                final_fp32_identity=identity,
            )
        )
    return dict(
        outputs=final,
        all_integer_and_scaled_words_exact=True,
        affine9_final_fp32_matches_parent=True,
        affine8_final_fp32_matches_independent_accumulation=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receiver", type=Path, required=True)
    parser.add_argument("--native-parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.5)
    torch.backends.cuda.matmul.allow_tf32 = False
    inputs = ReceiverInputs(ROOT, args.receiver, args.native_parent)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        scope=__doc__,
        receiver_sha256=digest(args.receiver),
        native_parent_sha256=digest(args.native_parent / "report.json"),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        output_panel=[0, 128],
        calls=[],
        whole_weight_hash_repeated=False,
    )
    for values, weights, bias, parent in inputs.cases():
        result = evaluate(values, weights, bias, parent)
        report["calls"].append(
            dict(
                step=parent["step"],
                block=parent["block"],
                operation=parent["operation"],
                **result,
            )
        )
        save_report(args.output / "report.json", report)
        print(
            "CUDA_RECEIVER",
            parent["step"],
            parent["block"],
            parent["operation"],
            flush=True,
        )
    report.update(
        status="complete",
        selected_parameters=inputs.selected_parameters,
        parameter_payload_bytes_read=inputs.reader.payload_bytes_read,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
