#!/usr/bin/env python3
"""Replay complete SANA decodes with producer-grid encoded convolutions."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download

from activation_pilot import ENGINE, ROOT, digest, revision, write_json
from modern_models import SANA
from producer_grid_models import Configuration, modified
from sana_decoder_feedback import image_values, metrics, save_outputs
from winograd_decoder_pilot import eligible


@torch.inference_mode()
def main() -> None:
    from diffusers import AutoencoderDC

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--tile", type=int, choices=(2, 4), default=2)
    parser.add_argument("--spatial", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--origin", type=int, default=0)
    parser.add_argument("--source-bits", type=int, choices=(4, 8), default=8)
    parser.add_argument("--source-group", type=int, choices=(32, 128, 256), default=32)
    parser.add_argument("--working-bits", type=int, choices=(16, 24), default=16)
    parser.add_argument("--operand-bits", type=int, choices=(4, 8), default=8)
    parser.add_argument("--floating-control", action="store_true")
    parser.add_argument("--tile-batch", type=int, default=64)
    parser.add_argument("--minimum-outputs", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.count, args.tile_batch) < 1 or args.minimum_outputs < 1:
        parser.error("positive input count, tile batch and output-channel minimum required")
    configuration = Configuration(**{key: getattr(args, key) for key in asdict(Configuration())})
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    source = args.inputs / "inputs.npz"
    manifest = json.loads((args.inputs / "inputs.json").read_text())
    if manifest["status"] != "complete" or digest(source) != manifest["arrays_sha256"]:
        raise ValueError("complete unchanged captured inputs required")
    with np.load(source, allow_pickle=False) as archive:
        inputs = archive["inputs"][:args.count].copy()
        expected = archive["raw"][:args.count].copy()
    if len(inputs) != args.count:
        raise ValueError("requested more inputs than captured")
    directory = Path(snapshot_download(SANA[0], revision=SANA[1], allow_patterns=["vae/*"]))
    model = AutoencoderDC.from_pretrained(directory, subfolder="vae", torch_dtype=torch.bfloat16)
    model.eval().requires_grad_(False).to("cuda")
    layers = {name: layer for name, layer in eligible(model.decoder).items()
              if layer.out_channels >= args.minimum_outputs}
    if not layers:
        raise ValueError("no eligible convolution selected")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 1, "status": "running", "model": "dc-ae-sana-decoder",
        "experiments": revision(ROOT), "engine": revision(ENGINE),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "checkpoint": {"repository": SANA[0], "revision": SANA[1],
                       "files_sha256": {str(path.relative_to(directory)): digest(path)
                                        for path in sorted((directory / "vae").glob("*")) if path.is_file()}},
        "inputs": manifest, "input_sha256": digest(source),
        "settings": {"count": args.count, "tile_batch": args.tile_batch,
                     "minimum_outputs": args.minimum_outputs, **asdict(configuration)},
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in (
            "producer_grid_decoder.py", "producer_grid_models.py", "producer_grid.py",
            "producer_grid_winograd.py", "producer_grid_convolution.py",
            "winograd_input_encoding.py", "integer_winograd.py", "winograd_reference.py",
            "winograd_streaming.py", "winograd_decoder_pilot.py", "sana_decoder_feedback.py",
            "modern_models.py", "activation_pilot.py")},
        "eligible_layers": list(layers), "cases": [],
        "limitations": [
            "Real encoded source values feed complete modified convolutions and subsequent decoder operations",
            "Reused decoder inputs; no independent new-prompt or distributional quality evaluation",
            "Integer K256 is proposed; FP8 support does not imply an integer mode",
            "Source codes are byte containers, including logical INT4; no measured packed hardware traffic",
            "Source grid is materialized; bank scheduling, observer retention and format costs remain",
            "FP64 alignment diagnostics and generic unused floating windows are oracle instrumentation",
            "FP32 inverse transforms and prepared integer weights are shared by matched controls",
            "GPU execution time is not target-chip cycles or energy",
            "Convolution/quantization components are established; the run does not establish novelty",
        ],
    }
    path = args.output / "report.json"
    write_json(path, report)
    original = None
    for case in ("original", "producer-grid"):
        record = {"case": case, "status": "running", "calls": [], "per_input": []}
        report["cases"].append(record)
        write_json(path, report)
        outputs = []

        def decode_all():
            for index, values in enumerate(inputs):
                before = len(record["calls"])
                result = model.decode(torch.from_numpy(values[None]).to("cuda", torch.bfloat16),
                                      return_dict=False)[0].float().cpu().numpy()
                if case == "original" and not np.array_equal(result, expected[index:index + 1]):
                    raise ValueError("unchanged replay differs from captured reference")
                outputs.append(result)
                for call in record["calls"][before:]:
                    call["input_index"] = index
                reference = expected[index:index + 1]
                record["per_input"].append({
                    "index": index, "raw_vs_original": metrics(result, reference),
                    "image_vs_original": metrics(image_values(result), image_values(reference)),
                    **save_outputs(args.output / case / f"input-{index:04d}", result),
                })
                write_json(path, report)
                os.sync()
                print(f"{case}: decoded {index + 1}/{len(inputs)}", flush=True)

        if case == "original":
            decode_all()
        else:
            with modified(layers, configuration, record["calls"], tile_batch=args.tile_batch) as metadata:
                record.update(metadata)
                decode_all()
        raw = np.concatenate(outputs)
        if not np.isfinite(raw).all():
            raise ValueError("nonfinite decoder output")
        if case == "original":
            original = raw
        record["raw_vs_original"] = metrics(raw, original)
        record["image_vs_original"] = metrics(image_values(raw), image_values(original))
        record.update(save_outputs(args.output / case, raw))
        record["status"] = "complete"
        write_json(path, report)
        os.sync()
        print(case, record["image_vs_original"], flush=True)
    report["status"] = "complete"
    write_json(path, report)
    os.sync()


if __name__ == "__main__":
    main()
