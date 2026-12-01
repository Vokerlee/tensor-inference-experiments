#!/usr/bin/env python3
"""Analyze pinned decoder temporal reach without evaluating pretrained weights."""

import argparse
import inspect
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
import torch

from activation_pilot import ROOT, digest, revision, write_json
from report_winograd import write_table
from wan_temporal_support import (
    SUPPORTED_VAE_SOURCE_SHA256,
    analyze,
    positive_surrogate,
)


def main():
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanDecoder3d

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--latent-frames", type=int, default=129)
    parser.add_argument("--native-surrogate", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.latent_frames < 81:
        parser.error("at least81 latent frames required to include interior support")
    torch.set_num_threads(4)
    capture_path = args.capture / "report.json"
    capture = json.loads(capture_path.read_text())
    if (
        capture["status"] != "complete"
        or not capture["capture_matches_native"]
        or capture["installed_vae_source_sha256"] != SUPPORTED_VAE_SOURCE_SHA256
        or digest(Path(inspect.getfile(WanDecoder3d))) != SUPPORTED_VAE_SOURCE_SHA256
    ):
        raise ValueError("matched supported installed decoder implementation required")
    checkpoint = capture["checkpoint"]
    configuration_path = Path(
        hf_hub_download(
            checkpoint["repository"],
            "vae/config.json",
            revision=checkpoint["revision"],
            local_files_only=True,
        )
    )
    if digest(configuration_path) != checkpoint["files_sha256"]["vae/config.json"]:
        raise ValueError("pinned decoder configuration changed")
    configuration = json.loads(configuration_path.read_text())
    result = analyze(configuration, args.latent_frames)
    indices = [0, 1, args.latent_frames // 2]
    verified = (
        positive_surrogate(indices, args.latent_frames) if args.native_surrogate else []
    )
    if (
        verified != [result["impulses"][index] for index in indices]
        and args.native_surrogate
    ):
        raise ValueError("actual cached control flow differs from symbolic support")
    report = {
        "schema": 1,
        "kind": "wan-temporal-structural-support",
        "status": "complete",
        "experiments": revision(ROOT),
        "torch": torch.__version__,
        "device": "cpu",
        "checkpoint": checkpoint,
        "capture_sha256": digest(capture_path),
        "installed_vae_source_sha256": SUPPORTED_VAE_SOURCE_SHA256,
        "source_sha256": {
            name: digest(ROOT / "scripts" / name)
            for name in (
                "probe_wan_temporal_support.py",
                "wan_temporal_support.py",
                "activation_pilot.py",
            )
        },
        "settings": {
            "latent_frames": args.latent_frames,
            "native_surrogate": args.native_surrogate,
            "impulses": indices,
        },
        "result": result,
        "native_surrogate": verified,
        "limitations": [
            "Structural possible reach, not a nonzero pretrained Jacobian or error-amplification estimate",
            "Reduced-channel positive linear surrogate verifies actual cache/upsampling control flow only",
            "Channel-only norms and frame-local spatial attention do not enlarge temporal reach",
            "Adaptive decisions coupling more positions or persistent EMA state require an extended dependency graph",
            "A161-frame numerical clip covers only a little beyond this native structural horizon",
            "No full-model quality, target timing, energy or new filtering algorithm is established",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "report.json", report)
    write_table(args.output / "stages.csv", result["stages"])
    write_table(args.output / "impulses.csv", result["impulses"])
    print(
        json.dumps(
            {
                "maximum_latent_lag": result["stages"][-1]["maximum_latent_lag"],
                "verified_impulses": verified,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
