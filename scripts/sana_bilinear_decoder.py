#!/usr/bin/env python3
"""Compare complete SANA decoder controls with current-group INT8 scales.

Both modified paths retain the strong BF16-F4 narrow-channel control. Wide
layers use either established F2 or established SFC-4. No quality observer
or free per-input oracle selects the path in this baseline campaign.
"""

import argparse
from contextlib import contextmanager, ExitStack, nullcontext
from functools import partial
import json
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np
import torch

from activation_pilot import ROOT, ENGINE, digest, revision
from decoder_trial import run
from modern_models import SANA
from symbolic_fourier import sfc4
from winograd_decoder_pilot import eligible, modified
from winograd_scale_decoder import changed
from winograd_streaming import use_product_backend


SOURCES = (
    "sana_bilinear_decoder.py",
    "winograd_scale_decoder.py",
    "scaled_winograd.py",
    "symbolic_fourier.py",
    "rational_winograd.py",
    "block_scale_formats.py",
    "winograd_reference.py",
    "winograd_streaming.py",
    "winograd_decoder_pilot.py",
    "decoder_trial.py",
    "sana_decoder_feedback.py",
    "modern_models.py",
    "activation_pilot.py",
)


@contextmanager
def mixed(layers, record, *, method, tile_batch):
    narrow = {
        name: layer
        for name, layer in layers.items()
        if 36 * ((layer.in_channels + 127) // 128)
        <= 64 * ((layer.in_channels + 255) // 256)
    }
    wide = {name: layer for name, layer in layers.items() if name not in narrow}
    with ExitStack() as stack:
        metadata = stack.enter_context(
            modified(narrow, "f4-bf16", record["calls"], tile_batch)
        )
        record.update(metadata)
        stack.enter_context(
            changed(
                wide,
                record,
                activation_format="linear",
                weight_format="linear",
                tile=2 if method == "f2" else 4,
                tile_batch=tile_batch,
                scheme_factory=(
                    None
                    if method == "f2"
                    else lambda weight: sfc4().torch(
                        dtype=torch.float32, device=weight.device
                    )
                ),
            )
        )
        record["narrow_layers"] = list(narrow)
        record["wide_method"] = method
        yield


@torch.inference_mode()
def main():
    from diffusers import AutoencoderDC

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--tile-batch", type=int, default=64)
    parser.add_argument("--engine-library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.count, args.tile_batch) < 1:
        parser.error("positive input and tile batch counts required")
    if revision(ROOT)["dirty"] or revision(ENGINE)["dirty"]:
        raise ValueError("committed clean sources required")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    input_path, manifest_path = args.inputs / "inputs.npz", args.inputs / "inputs.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest["status"] != "complete"
        or digest(input_path) != manifest["arrays_sha256"]
    ):
        raise ValueError("complete unchanged native inputs required")
    with np.load(input_path, allow_pickle=False) as arrays:
        inputs, reference = (
            arrays["inputs"][: args.count].copy(),
            arrays["raw"][: args.count].copy(),
        )
    if len(inputs) != args.count:
        raise ValueError("requested native inputs unavailable")
    directory = Path(
        snapshot_download(
            SANA[0], revision=SANA[1], allow_patterns=["vae/*"], local_files_only=True
        )
    )
    checkpoint = {
        "repository": SANA[0],
        "revision": SANA[1],
        "files_sha256": {
            str(path.relative_to(directory)): digest(path)
            for path in sorted((directory / "vae").glob("*"))
            if path.is_file()
        },
    }
    if any(
        checkpoint[key] != manifest["checkpoint"][key]
        for key in ("repository", "revision")
    ) or any(
        manifest["checkpoint"]["files_sha256"].get(name) != sha
        for name, sha in checkpoint["files_sha256"].items()
    ):
        raise ValueError("native checkpoint identity changed")
    model = AutoencoderDC.from_pretrained(
        directory, subfolder="vae", torch_dtype=torch.bfloat16
    )
    model.eval().requires_grad_(False).to("cuda")
    layers = {
        name: layer
        for name, layer in eligible(model.decoder).items()
        if layer.out_channels >= 128
    }
    report = {
        "schema": 1,
        "kind": "sana-bilinear-decoder-controls",
        "model": "dc-ae-sana-decoder",
        "experiments": revision(ROOT),
        "engine": revision(ENGINE),
        "checkpoint": checkpoint,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "product_backend": "engine",
        "product_library_sha256": digest(args.engine_library),
        "input_sha256": digest(input_path),
        "input_manifest_sha256": digest(manifest_path),
        "inputs": manifest,
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in SOURCES},
        "settings": {
            "count": args.count,
            "tile_batch": args.tile_batch,
            "minimum_outputs": 128,
            "activation_format": "linear",
            "weight_format": "linear",
            "TF32": False,
        },
        "limitations": [
            "Established F2/SFC-4 controls and current-group scales; no new identity, calibrated transform or per-input path selector",
            "BF16-F4 narrow-channel rule is unchanged between modified paths; all other model operations remain native",
            "All original outputs must exactly match frozen captures; changed paths are measured over complete propagated trajectories",
            "Reused captured decoder inputs; pixel fidelity is not a generative task or independent population metric",
            "K256 INT8 is proposed hardware geometry, numerically executed with exact integer-valued BF16 products and FP32 partial scales",
            "Weights, transforms, buffers and output traffic need separate scheduling/cost evidence; CUDA execution is not chip timing or energy",
        ],
    }
    contexts = {"original": lambda row: nullcontext()}
    for method in ("f2", "sfc4"):
        contexts["mixed-linear-" + method] = partial(
            mixed, layers, method=method, tile_batch=args.tile_batch
        )

    def decode(values):
        return (
            model.decode(
                torch.from_numpy(values).to("cuda", torch.bfloat16), return_dict=False
            )[0]
            .float()
            .cpu()
            .numpy()
        )

    with use_product_backend("engine", args.engine_library):
        run(args.output, report, inputs, reference, decode, contexts)


if __name__ == "__main__":
    main()
