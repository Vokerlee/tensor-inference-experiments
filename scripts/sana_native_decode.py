"""Native SANA-Sprint decode boundary with real decoder parameters only.

Construct the VAE on meta and assign one mapped decoder tensor at a time.
Encoder parameters remain meta; no encoder/checkpoint replica is allocated.
Use the installed native decode and image processor, preserving BF16 conversion
before division by the configured scale. No images or tensors are exported.
"""

import inspect
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from cpu_sana_decoder import load_prefix


@torch.inference_mode()
def load_decoder_pipeline(folder, *, device="cuda"):
    from diffusers import AutoencoderDC, SanaSprintPipeline

    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    with torch.device("meta"):
        vae = AutoencoderDC.from_config(config)
    vae = vae.to(dtype=torch.bfloat16).eval().requires_grad_(False)
    loading = load_prefix(vae.decoder, folder / "diffusion_pytorch_model.safetensors")
    vae.decoder.to(device)
    assert all(p.device.type == "meta" for p in vae.encoder.parameters())
    assert all(
        p.device.type == torch.device(device).type for p in vae.decoder.parameters()
    )
    vae.disable_tiling()
    vae.disable_slicing()
    pipeline = SanaSprintPipeline(None, None, vae, None, None)
    loading.update(
        encoder_parameters_remain_meta=True,
        decoder_device=str(torch.device(device)),
        scaling_factor=vae.config.scaling_factor,
        spatial_compression=vae.spatial_compression_ratio,
        tiling=False,
        slicing=False,
        installed_vae_sha256=digest(Path(inspect.getfile(AutoencoderDC))),
        installed_pipeline_sha256=digest(Path(inspect.getfile(SanaSprintPipeline))),
        installed_image_processor_sha256=digest(
            Path(inspect.getfile(type(pipeline.image_processor)))
        ),
        config_sha256=digest(folder / "config.json"),
    )
    return pipeline, loading


@torch.inference_mode()
def decode(pipeline, latent, *, height, width):
    """Return raw NCHW and native postprocessed NHWC FP32 host arrays.

    `latent` is the final output_type=latent result, after the scheduler's own
    sigma normalization. Do not apply that normalization again. Resize/crop
    matches the default resolution-binning output path of the original pipeline.
    """
    if (
        latent.dtype != np.float32
        or latent.ndim != 4
        or latent.shape[0] != 1
        or latent.shape[1] != pipeline.vae.config.latent_channels
        or not np.isfinite(latent).all()
        or any(type(x) is not int or x < 1 for x in (height, width))
        or pipeline.vae.use_tiling
        or pipeline.vae.use_slicing
    ):
        raise ValueError(
            "one finite final FP32 latent and an untiled native decoder required"
        )
    device = next(pipeline.vae.decoder.parameters()).device
    values = torch.from_numpy(latent).to(device=device, dtype=pipeline.vae.dtype)
    # Exact operation order of SanaSprintPipeline.__call__.
    scaled = values / pipeline.vae.config.scaling_factor
    metadata = dict(
        latent_identity=array_identity(latent),
        vae_input_identity=array_identity(scaled.float().cpu().numpy()),
        cast_before_scale=True,
        sigma_normalization_reapplied=False,
    )
    image = pipeline.vae.decode(scaled, return_dict=False)[0]
    image = pipeline.image_processor.resize_and_crop_tensor(image, width, height)
    raw = image.float().cpu().numpy()
    pixels = pipeline.image_processor.postprocess(image, output_type="np")
    assert raw.shape == (1, 3, height, width)
    assert pixels.shape == (1, height, width, 3)
    assert np.isfinite(raw).all() and np.isfinite(pixels).all()
    metadata.update(
        raw_identity=array_identity(raw),
        pixel_identity=array_identity(pixels),
        raw_below_minus_one=int(np.count_nonzero(raw < -1)),
        raw_above_one=int(np.count_nonzero(raw > 1)),
        zero_pixels=int(np.count_nonzero(pixels == 0)),
        unit_pixels=int(np.count_nonzero(pixels == 1)),
    )
    return raw, pixels, metadata


def comparison(value, reference, *, unit_range=False):
    """Aggregate diagnostics without serializing full pixel or error tensors."""
    if (
        value.dtype != np.float32
        or reference.dtype != np.float32
        or value.shape != reference.shape
        or not value.size
        or not np.isfinite(value).all()
        or not np.isfinite(reference).all()
    ):
        raise ValueError("matching nonempty finite FP32 arrays required")
    error = value.astype(np.float64) - reference.astype(np.float64)
    squared = np.square(error)
    energy = float(np.square(reference.astype(np.float64)).sum())
    sse = float(squared.sum())
    mse = sse / value.size
    result = dict(
        values=value.size,
        sum_squared_error=sse,
        mean_squared_error=mse,
        root_mean_squared_error=float(np.sqrt(mse)),
        relative_l2=float(np.sqrt(sse / energy)) if energy else None,
        mean_error=float(error.mean()),
        maximum_absolute_error=float(np.abs(error).max()),
        absolute_error_percentiles={
            str(p): float(np.percentile(np.abs(error), p))
            for p in (50, 90, 99, 99.9, 100)
        },
        identical_value_fraction=float(np.mean(value == reference)),
        identical_word_fraction=float(
            np.mean(value.view(np.uint32) == reference.view(np.uint32))
        ),
    )
    if unit_range:
        if (
            np.any(value < 0)
            or np.any(value > 1)
            or np.any(reference < 0)
            or np.any(reference > 1)
        ):
            raise ValueError("unit-range PSNR requires values in [0,1]")
        result["psnr_unit_range_db"] = -10 * float(np.log10(mse)) if mse else None
    return result
