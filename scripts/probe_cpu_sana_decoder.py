"""Create a fresh CPU reference for a complete small-resolution SANA decoder."""

import argparse
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from cpu_sana_decoder import load_decoder
from experiment_evidence import local_checkpoint, save_report, source_provenance
from modern_models import SANA
from probe_lowbit_extension_vision import disk_guard

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--latent-size", type=int, choices=(4, 8), default=8)
    parser.add_argument("--repeats", type=int, choices=(1, 2), default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    disk_guard()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    provenance = source_provenance(
        ROOT,
        (
            "probe_cpu_sana_decoder.py",
            "cpu_sana_decoder.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
            "modern_models.py",
            "probe_lowbit_extension_vision.py",
        ),
    )
    manifest_path = args.inputs / "inputs.json"
    arrays_path = args.inputs / "inputs.npz"
    manifest = json.loads(manifest_path.read_text())
    assert (
        manifest["status"] == "complete"
        and digest(arrays_path) == manifest["arrays_sha256"]
    )
    checkpoint = manifest["checkpoint"]
    assert (checkpoint["repository"], checkpoint["revision"]) == SANA
    folder = local_checkpoint(*SANA) / "vae"
    for name in ("config.json", "diffusion_pytorch_model.safetensors"):
        assert digest(folder / name) == checkpoint["files_sha256"]["vae/" + name]
    with np.load(arrays_path, allow_pickle=False) as archive:
        full = archive["inputs"]
        assert 0 <= args.index < len(full)
        values = full[args.index]
        height, width = values.shape[-2:]
        size = args.latent_size
        assert min(height, width) >= size
        y, x = (height - size) // 2, (width - size) // 2
        cropped = values[:, y : y + size, x : x + size].copy()
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        phase="load-decoder",
        **provenance,
        torch=torch.__version__,
        inputs_manifest=str(manifest_path.resolve().relative_to(ROOT)),
        inputs_manifest_sha256=digest(manifest_path),
        original_input_arrays_sha256=digest(arrays_path),
        checkpoint=checkpoint,
        crop=dict(
            index=args.index,
            origin_yx=[y, x],
            latent_size=size,
            original_input_shape=list(values.shape),
            input_identity=array_identity(cropped),
        ),
        repeats=[],
        limitations=[
            "Complete decoder at128px or256px from an existing latent crop, not original1024px generation, new prompts, independent quality samples or a spatial tile of the original decoded image.",
            "Fresh CPU BF16 reference; equality to old GPU reference bits is neither required nor inferred. Two repeats test this specific CPU execution only.",
            "Only cached decoder parameters are loaded, converted one tensor at a time; no encoder, text model, denoiser or new checkpoint is allocated/downloaded.",
            "Convolution shapes/MACs and output moments are offline observations, not target energy, bank transactions or hardware latency. CPU duration is diagnostic only.",
        ],
    )
    save_report(output / "report.json", report)
    started = time.monotonic()
    decoder, information = load_decoder(folder)
    report["decoder_load"] = information
    import diffusers
    from diffusers.models.autoencoders import autoencoder_dc

    report["diffusers"] = diffusers.__version__
    report["library_decoder_source_sha256"] = digest(Path(autoencoder_dc.__file__))
    layer_records = []

    def observe(name):
        def hook(layer, inputs, result):
            source = inputs[0]
            layer_records.append(
                dict(
                    layer=name,
                    input_shape=list(source.shape),
                    output_shape=list(result.shape),
                    output_min=float(result.amin()),
                    output_max=float(result.amax()),
                    dense_macs=int(result.numel() * layer.weight.shape[1] * 9),
                )
            )

        return hook

    handles = [
        layer.register_forward_hook(observe(name))
        for name, layer in decoder.named_modules()
        if isinstance(layer, torch.nn.Conv2d)
        and layer.kernel_size == (3, 3)
        and layer.groups == 1
    ]
    reference = None
    try:
        for repeat in range(args.repeats):
            report["phase"] = "decode-" + str(repeat)
            save_report(output / "report.json", report)
            layer_records.clear()
            result = decoder(torch.from_numpy(cropped[None]).bfloat16()).float().numpy()
            assert np.isfinite(result).all() and result.shape == (
                1,
                3,
                32 * size,
                32 * size,
            )
            identity = array_identity(result)
            if reference is None:
                reference = result.copy()
                np.savez_compressed(
                    output / "reference.npz", input=cropped, raw=reference
                )
                report["arrays"] = "reference.npz"
                report["arrays_sha256"] = digest(output / "reference.npz")
            else:
                assert np.array_equal(result.view(np.uint32), reference.view(np.uint32))
            report["repeats"].append(
                dict(
                    index=repeat,
                    output_identity=identity,
                    convolutions=layer_records.copy(),
                    dense_3x3_macs=sum(r["dense_macs"] for r in layer_records),
                )
            )
            save_report(output / "report.json", report)
            print(
                json.dumps(
                    dict(
                        repeat=repeat,
                        output_shape=list(result.shape),
                        identical_to_first=True,
                        convolutions=len(layer_records),
                    )
                ),
                flush=True,
            )
    finally:
        for handle in handles:
            handle.remove()
    report.update(
        status="complete",
        phase="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        elapsed_seconds=time.monotonic() - started,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
