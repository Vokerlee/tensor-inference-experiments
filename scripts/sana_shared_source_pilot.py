#!/usr/bin/env python3
"""Evaluate one shared quantized source for each SANA upsampling block.

Convolution and shortcut consume the same reconstructed values. Existing
native convolution arithmetic is unchanged; packed storage remains a ledger.
"""

import argparse
from contextlib import nullcontext
from functools import partial
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download
import numpy as np
import torch

from activation_pilot import ENGINE, ROOT, digest, revision, write_json
from adaptive_source_quantization import quantize_source as adaptive_source
from modern_models import SANA
from sana_decoder_feedback import image_values, metrics, save_outputs
from sana_resize_pilot import upsampling_blocks
from shared_source_quantization import changed_inputs
from replicated_winograd_models import NUMERICAL_SOURCES, changed_convolutions, prepare_blocks


@torch.inference_mode()
def main():
    from diffusers import AutoencoderDC

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--bits", type=int, choices=(4, 8), action="append")
    parser.add_argument("--threshold-shift", type=int, choices=range(1, 9), action="append")
    parser.add_argument("--skip-fixed", action="store_true", help="run adaptive policies and original only")
    parser.add_argument("--f2-mode", choices=("on", "off", "auto"), action="append",
                        help="also replay the selected source policies with integer F2 convolution")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("positive input count required")
    if args.skip_fixed and (not args.threshold_shift or args.bits):
        parser.error("--skip-fixed needs adaptive shifts and excludes --bits")
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    arrays_path = args.inputs / "inputs.npz"
    manifest = json.loads((args.inputs / "inputs.json").read_text())
    if manifest["status"] != "complete" or digest(arrays_path) != manifest["arrays_sha256"]:
        raise ValueError("complete unchanged captured inputs required")
    with np.load(arrays_path, allow_pickle=False) as arrays:
        inputs = arrays["inputs"][:args.count].copy()
        expected = arrays["raw"][:args.count].copy()
    if len(inputs) != args.count:
        raise ValueError("requested more inputs than captured")
    directory = Path(snapshot_download(SANA[0], revision=SANA[1], allow_patterns=["vae/*"]))
    model = AutoencoderDC.from_pretrained(directory, subfolder="vae", torch_dtype=torch.bfloat16)
    model.eval().requires_grad_(False).to("cuda")
    blocks = upsampling_blocks(model.decoder)
    if not blocks:
        raise ValueError("no supported nearest2 blocks selected")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": 3, "kind": "shared-block-source", "status": "running",
        "model": "dc-ae-sana-decoder", "experiments": revision(ROOT), "engine": revision(ENGINE),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "checkpoint": {"repository": SANA[0], "revision": SANA[1],
                       "files_sha256": {str(path.relative_to(directory)): digest(path)
                                        for path in sorted((directory / "vae").glob("*")) if path.is_file()}},
        "inputs": manifest, "input_sha256": digest(arrays_path), "count": args.count,
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in (
            "sana_shared_source_pilot.py", "shared_source_quantization.py", "winograd_input_encoding.py",
            "sana_resize_pilot.py", "sana_decoder_feedback.py", "activation_pilot.py", "modern_models.py",
            "adaptive_source_quantization.py", *NUMERICAL_SOURCES)},
        "blocks": list(blocks), "cases": [],
        "limitations": [
            "Reuses captured latents; pixel fidelity is not generation task quality",
            "Only selected upsampling block inputs change; other decoder inputs remain native",
            "All internal readers share reconstructed inputs; outside-block readers are not rewritten",
            "Native cases retain convolution arithmetic; F2 cases use prepared INT8 weights/operands",
            "F2 elision still computes full floating input transforms; reduced source feeder not implemented",
            "Array issue counts are not target-chip cycles or energy; no INT4 throughput mode inferred",
            "Packed source bytes and INT16 scale metadata are hypothetical representations",
            "Observer retention, tags, bank scheduling and any alternate copy require separate accounting",
            "Source error sums are evaluation diagnostics, not deployed controller costs",
            "Per-input evidence is saved immediately; interrupted series must retain incomplete status",
        ],
    }
    path = args.output / "report.json"
    write_json(path, report)
    requested = list(dict.fromkeys(args.bits or (8, 4)))
    policies = [("original", None, None, None)]
    if not args.skip_fixed:
        policies.extend((f"shared-source-a{bits}", bits, None, None) for bits in requested)
    policies.extend((f"shared-source-auto-p{shift}", "auto", shift, None)
                    for shift in dict.fromkeys(args.threshold_shift or ()))
    base_policies = policies[1:]
    for mode in dict.fromkeys(args.f2_mode or ()):
        policies.extend((f"{label}-f2-{mode}", bits, shift, mode)
                        for label, bits, shift, _ in base_policies)
    prepared = prepare_blocks(blocks) if args.f2_mode else None
    for label, bits, shift, f2_mode in policies:
        record = {"case": label, "bits": bits, "threshold_shift": shift,
                  "f2_mode": f2_mode, "convolution_calls": [],
                  "status": "running", "calls": [], "per_input": []}
        report["cases"].append(record)
        outputs = []
        quantizer = partial(adaptive_source, threshold_shift=shift) if bits == "auto" else None
        context = (nullcontext() if bits is None else changed_inputs(
            blocks, record["calls"], bits=bits, quantizer=quantizer))
        arithmetic = (nullcontext() if f2_mode is None else changed_convolutions(
            blocks, prepared, record["convolution_calls"], mode=f2_mode))
        with arithmetic, context:
            for index, values in enumerate(inputs):
                before = len(record["calls"])
                before_convolution = len(record["convolution_calls"])
                raw = model.decode(torch.from_numpy(values[None]).to("cuda", torch.bfloat16),
                                   return_dict=False)[0].float().cpu().numpy()
                if not np.isfinite(raw).all():
                    raise ValueError("nonfinite decoder output")
                reference = expected[index:index + 1]
                if bits is None and not np.array_equal(raw, reference):
                    raise ValueError("unchanged decoder differs from captured reference")
                for call in record["calls"][before:]:
                    call["input_index"] = index
                for call in record["convolution_calls"][before_convolution:]:
                    call["input_index"] = index
                row = {"index": index, "raw_vs_original": metrics(raw, reference),
                       "image_vs_original": metrics(image_values(raw), image_values(reference)),
                       **save_outputs(args.output / label / f"input-{index:04d}", raw)}
                record["per_input"].append(row)
                outputs.append(raw)
                write_json(path, report)
                os.sync()
                print(f"{label}: preserved {index + 1}/{len(inputs)}", flush=True)
        joined = np.concatenate(outputs)
        record.update(status="complete", raw_vs_original=metrics(joined, expected),
                      image_vs_original=metrics(image_values(joined), image_values(expected)))
        write_json(path, report)
        os.sync()
        print(label, record["image_vs_original"], flush=True)
    report["status"] = "complete"
    write_json(path, report)
    os.sync()


if __name__ == "__main__":
    main()
