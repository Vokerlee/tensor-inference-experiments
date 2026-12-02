"""Private follow-up native LTX256 decoder capture with inherited weight identity.

Unmodified encode/decode only. No model/media download or target-chip timing.
"""

import hashlib
import inspect
import json
from math import prod
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
import torch.nn.functional as functional

CENTRAL = Path(__file__).resolve().parents[2]
ROOT = CENTRAL / "code/tensor-inference-experiments"
sys.path.insert(0, str(ROOT / "scripts"))
from video_input import load as load_video
from diffusers import AutoencoderKLLTXVideo


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array(value):
    return value.detach().float().cpu().numpy()


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    directory = (
        Path.home()
        / ".cache/huggingface/hub/models--Lightricks--LTX-Video-0.9.7-dev/snapshots/2101082f5eb5540770a2df43747feadb6f69b889"
    )
    config = directory / "vae/config.json"
    weights = directory / "vae/diffusion_pytorch_model.safetensors"
    assert config.is_file() and weights.is_file()
    media = ROOT / "results/wan-real-video-capture-20261201"
    pixels, manifest, filename = load_video(media, frames=9, height=256, width=256)
    # Exact saved RGB is reused. Resizing is deterministic CPU Torch bilinear
    # with antialias, then one rounding/saturation into a retained uint8 view.
    raw = torch.from_numpy(pixels.copy()).permute(0, 3, 1, 2).float()
    resized = (
        functional.interpolate(
            raw, size=(256, 256), mode="bilinear", align_corners=False, antialias=True
        )
        .round()
        .clamp(0, 255)
        .byte()
    )
    values = (
        (resized.float() / 127.5 - 1)
        .permute(1, 0, 2, 3)[None]
        .to(device="cuda", dtype=torch.bfloat16)
    )
    out = Path(__file__).with_name("ltx-bear-native-3d-followup256-20261202")
    out.mkdir(exist_ok=False)
    installed = Path(inspect.getfile(AutoencoderKLLTXVideo))
    shutil.copyfile(installed, out / "installed_autoencoder_kl_ltx.py")
    report = dict(
        status="running",
        scope=__doc__,
        checkpoint=dict(
            repository="Lightricks/LTX-Video-0.9.7-dev",
            revision=directory.name,
            config_sha256=digest(config),
            weight_sha256=digest(weights),
        ),
        original_media_manifest=manifest,
        original_frames_sha256=digest(media / "frames.rgb"),
        settings=dict(
            frames=9,
            height=256,
            width=256,
            posterior="mode",
            decoder_timestep=0,
            samples_per_call=8,
            model_config=json.loads(config.read_text()),
        ),
        installed_source_sha256=digest(installed),
        script_sha256=digest(Path(__file__)),
        calls=[],
        limitations=[
            "Same media clip at a different resolution is not an independent media/task dataset.",
            "No optimization is applied; recorded activation regions are bounded deterministic samples.",
            "This pinned LTX decoder is noncausal; repeated temporal-edge padding is performed by its parent modules.",
            "Only complete2x4x4output regions are sampled; unpaired frames/spatial tails are recorded, not silently accelerated.",
            "Native BF16 GPU arithmetic and software memory are not target-chip cycles/energy.",
        ],
    )

    def save():
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    save()
    model = (
        AutoencoderKLLTXVideo.from_pretrained(
            directory,
            subfolder="vae",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        .eval()
        .requires_grad_(False)
        .cuda()
    )
    latent = model.encode(values).latent_dist.mode()
    temb = torch.zeros(1, device="cuda", dtype=torch.bfloat16)
    baseline = model.decode(latent, temb=temb, return_dict=False)[0]
    np.savez_compressed(
        out / "baseline.npz",
        rgb=resized.permute(0, 2, 3, 1).numpy(),
        latent=array(latent),
        native_output=array(baseline),
    )
    report["baseline"] = dict(
        arrays="baseline.npz",
        sha256=digest(out / "baseline.npz"),
        latent_shape=list(latent.shape),
        output_shape=list(baseline.shape),
    )
    save()
    print("encoded", list(latent.shape), "decoded", list(baseline.shape), flush=True)

    def recorder(name):
        def hook(layer, arguments, output):
            value = arguments[0]
            eligible = (
                layer.kernel_size == (3, 3, 3)
                and layer.stride == (1, 1, 1)
                and layer.dilation == (1, 1, 1)
                and layer.groups == 1
            )
            row = dict(
                layer=name,
                input_shape=list(value.shape),
                output_shape=list(output.shape),
                kernel=list(layer.kernel_size),
                stride=list(layer.stride),
                dilation=list(layer.dilation),
                groups=layer.groups,
                module_padding=list(layer.padding),
                padding_mode=layer.padding_mode,
                macs=output.numel()
                * (layer.in_channels // layer.groups)
                * prod(layer.kernel_size),
                eligible=eligible,
            )
            if eligible:
                assert layer.padding_mode == "zeros"
                pt, ph, pw = layer.padding
                source = functional.pad(value, (pw, pw, ph, ph, pt, pt))
                assert tuple(source.shape[2:]) == tuple(n + 2 for n in output.shape[2:])
                grid = (
                    output.shape[0],
                    output.shape[2] // 2,
                    output.shape[3] // 4,
                    output.shape[4] // 4,
                )
                row.update(
                    complete_regions=prod(grid),
                    unpaired_frames=output.shape[2] % 2,
                    spatial_tail=[output.shape[3] % 4, output.shape[4] % 4],
                    padded_source_shape=list(source.shape),
                )
                if prod(grid):
                    selected = (
                        torch.linspace(
                            0, prod(grid) - 1, min(8, prod(grid)), device="cpu"
                        )
                        .round()
                        .long()
                        .tolist()
                    )
                    patches = []
                    references = []
                    positions = []
                    for i in selected:
                        b, t, y, x = np.unravel_index(i, grid)
                        t, y, x = int(t) * 2, int(y) * 4, int(x) * 4
                        b = int(b)
                        patches.append(
                            array(source[b, :, t : t + 4, y : y + 6, x : x + 6])
                        )
                        references.append(
                            array(output[b, :, t : t + 2, y : y + 4, x : x + 4])
                        )
                        positions.append([b, t, y, x])
                    file = f'call{len(report["calls"]):03d}.npz'
                    np.savez_compressed(
                        out / file,
                        patches=np.stack(patches),
                        native_regions=np.stack(references),
                        positions=np.array(positions, np.int64),
                        bias=(
                            np.zeros(layer.out_channels, np.float32)
                            if layer.bias is None
                            else array(layer.bias)
                        ),
                    )
                    row.update(
                        arrays=file,
                        arrays_sha256=digest(out / file),
                        samples=len(selected),
                        weight_sha256=hashlib.sha256(
                            array(layer.weight).tobytes()
                        ).hexdigest(),
                        bias_present=layer.bias is not None,
                    )
            report["calls"].append(row)
            save()
            print(
                "call",
                len(report["calls"]) - 1,
                name,
                "eligible",
                eligible,
                "samples",
                row.get("samples", 0),
                flush=True,
            )

        return hook

    previous = json.loads(
        (out.parent / "ltx-bear-native-3d-capture-20261202/report.json").read_text()
    )
    report["parent_capture_sha256"] = digest(
        out.parent / "ltx-bear-native-3d-capture-20261202/report.json"
    )
    report["weight_inheritance"] = (
        "Original per-call BF16 weight arrays, checked against current module weight bytes"
    )
    original_recorder = recorder

    def recorder(name):
        base_hook = original_recorder(name)

        def validated_hook(layer, arguments, output):
            base_hook(layer, arguments, output)
            index = len(report["calls"]) - 1
            current = report["calls"][index]
            parent = previous["calls"][index]
            assert (
                current["layer"] == parent["layer"]
                and current["weight_sha256"] == parent["weight_sha256"]
            )
            current["parent_weight_arrays"] = parent["arrays"]
            current["parent_weight_arrays_sha256"] = parent["arrays_sha256"]
            save()

        return validated_hook

    handles = [
        layer.register_forward_hook(recorder(name))
        for name, layer in model.decoder.named_modules()
        if isinstance(layer, torch.nn.Conv3d)
    ]
    try:
        captured = model.decode(latent, temb=temb, return_dict=False)[0]
    finally:
        for h in handles:
            h.remove()
    assert torch.equal(captured, baseline)
    report.update(
        status="complete",
        capture_matches_native=True,
        native_dense_macs=sum(c["macs"] for c in report["calls"]),
        sampled_calls=sum("arrays" in c for c in report["calls"]),
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )
    save()
    print(
        "COMPLETE",
        len(report["calls"]),
        "calls",
        report["sampled_calls"],
        "sampled",
        flush=True,
    )


if __name__ == "__main__":
    main()
