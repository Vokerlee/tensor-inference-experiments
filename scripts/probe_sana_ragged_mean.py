"""Replay all frozen SANA-Sprint last-FFN operands through ragged affine tiles.

Nine fixed controls, all56 calls/28 blocks/two steps, all captured16 rows and
all1152 output columns. Extra FP64 references are offline; no complete model
trajectory, new model download or activation/output archive is performed.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from probe_bounded_ltx_refinement import metrics
from ragged_affine_projection import prepare_weights, project

ROOT = Path(__file__).resolve().parents[1]
MODES = {
    "w8": (None, "reference", "none"),
    "a8": (8, "reference", "none"),
    "a9": (9, "reference", "none"),
    "a8-padded-mean": (8, "reference", "padded"),
    "a9-padded-mean": (9, "reference", "padded"),
    "a8-valid-mean": (8, "reference", "valid"),
    "a9-valid-mean": (9, "reference", "valid"),
    "a8-fp32-valid-mean": (8, "fp32", "valid"),
    "a9-fp32-valid-mean": (9, "fp32", "valid"),
}
SOURCES = (
    Path(__file__).name,
    "ragged_affine_projection.py",
    "floating_mean_bypass.py",
    "cuda_affine_group.py",
    "fp32_affine_range.py",
    "bounded_projection_refinement.py",
    "post_affine_control.py",
    "unsigned_affine9.py",
    "producer_affine_quant.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
    "probe_bounded_ltx_refinement.py",
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads((args.capture / "report.json").read_text())
    assert (
        parent["status"] == "complete"
        and parent["read_only_capture_matches_native_bytes"]
    )
    assert len(parent["calls"]) == 56 and len(parent["weights"]) == 28
    assert digest(args.capture / "latent.npz") == parent["latent_arrays_sha256"]
    assert digest(args.capture / "repeat-latent.npz") == parent["repeat_latent_sha256"]
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.5)
    torch.backends.cuda.matmul.allow_tf32 = False
    report = dict(
        status="running",
        **provenance,
        scope=__doc__,
        parent_report_sha256=digest(args.capture / "report.json"),
        settings=parent["settings"],
        modes={
            name: dict(bits=x[0], arithmetic=x[1], mean=x[2])
            for name, x in MODES.items()
        },
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        calls=[],
        weights=[],
        limitations=[
            "Frozen16-row samples from original states, not full modified trajectories or final generation quality.",
            "All28 last-FFN projections, not all denoiser or cold-request operators.",
            "Tail zeros have zero padded weights; this does not solve general spatial im2col zero-support corrections.",
            "CUDA work/time is not target-chip performance or energy; source observers and packing remain reference work.",
        ],
    )
    for weight in parent["weights"]:
        path = args.capture / weight["arrays"]
        assert digest(path) == weight["arrays_sha256"]
        with np.load(path, allow_pickle=False) as data:
            original = data["weight"]
        assert array_identity(original) == weight["weight_identity"]
        assert original.shape == (1152, 2880) and original.dtype == np.float32
        prepared = prepare_weights(original)
        report["weights"].append(
            dict(
                block=weight["block"],
                source_arrays_sha256=digest(path),
                weight_grid_sha256=prepared.grid_sha256,
            )
        )
        for number, call in enumerate(parent["calls"]):
            if call["block"] != weight["block"]:
                continue
            source_path = args.capture / call["arrays"]
            assert digest(source_path) == call["arrays_sha256"]
            with np.load(source_path, allow_pickle=False) as data:
                source = data["source_rows"]
                native = data["native_projection_rows"]
                gate = data["gate"]
                indices = data["indices"]
            assert source.shape == (16, 2880) and native.shape == (16, 1152)
            reference = source.astype(np.float64) @ original.astype(np.float64).T
            reference_store = (
                torch.from_numpy(reference.astype(np.float32))
                .to(torch.bfloat16)
                .float()
                .numpy()
            )
            inputs = torch.from_numpy(source).to("cuda", torch.bfloat16)
            assert np.array_equal(inputs.float().cpu().numpy(), source)
            variants = []
            identities = {}
            for name, (bits, arithmetic, mean) in MODES.items():
                output, evidence = project(
                    inputs, prepared, bits=bits, arithmetic=arithmetic, mean=mean
                )
                value = output.cpu().numpy()
                stored = output.to(torch.bfloat16).float().cpu().numpy()
                if bits is not None:
                    key = bits, arithmetic
                    assert (
                        identities.setdefault(key, evidence["source_grid_sha256"])
                        == evidence["source_grid_sha256"]
                    )
                variants.append(
                    dict(
                        mode=name,
                        fp32_identity=array_identity(value),
                        bf16_identity=array_identity(stored),
                        fp32_vs_native_real=metrics(value, reference, gate),
                        bf16_vs_reference_store=metrics(stored, reference_store),
                        bf16_vs_captured_native=metrics(stored, native, gate),
                        **evidence,
                    )
                )
            report["calls"].append(
                dict(
                    capture_call=number,
                    block=call["block"],
                    step=number // 28,
                    source_archive_sha256=digest(source_path),
                    source_identity=array_identity(source),
                    sampled_indices=indices.tolist(),
                    captured_native_identity=array_identity(native),
                    captured_native_vs_reference_store=metrics(native, reference_store),
                    outputs=variants,
                )
            )
            save_report(args.output / "report.json", report)
            print("SANA_RAGGED", number, call["block"], flush=True)
    report.update(
        status="complete",
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
