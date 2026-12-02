"""Explicit, paired LTX decoder execution settings.

Tiling is a memory aid and can change decoded pixels. It does not change the
denoising trajectory or represent an accelerator optimization under evaluation.
"""

UNTILED = {"mode": "untiled"}
TILED = {
    "mode": "spatial-and-temporal-tiles",
    "tile_sample_min_height": 256,
    "tile_sample_min_width": 256,
    "tile_sample_min_num_frames": 16,
    "tile_sample_stride_height": 224,
    "tile_sample_stride_width": 224,
    "tile_sample_stride_num_frames": 8,
}


def settings(enabled):
    return dict(TILED if enabled else UNTILED)


def require_matching(current, reference):
    """Legacy evidence used the default untiled decoder."""
    if current != reference.get("settings", {}).get("vae_execution", UNTILED):
        raise ValueError("paired cases require identical VAE execution settings")


def configure(vae, execution):
    if execution == UNTILED:
        vae.disable_tiling()
        vae.use_framewise_decoding = False
        return
    if execution != TILED:
        raise ValueError("unsupported LTX VAE execution settings")
    for axis, compression in (
        ("height", vae.spatial_compression_ratio),
        ("width", vae.spatial_compression_ratio),
        ("num_frames", vae.temporal_compression_ratio),
    ):
        size = execution[f"tile_sample_min_{axis}"]
        stride = execution[f"tile_sample_stride_{axis}"]
        if size % compression or stride % compression or not 0 < stride < size:
            raise ValueError("decoder tiles must align with latent compression")
    parameters = {key: value for key, value in execution.items() if key != "mode"}
    vae.enable_tiling(**parameters)
    # Diffusers 0.35.2 enable_tiling enables only spatial splitting. Temporal
    # splitting is independently selected by _decode's framewise flag.
    vae.use_framewise_decoding = True
    if not vae.use_tiling or any(
        getattr(vae, key) != value for key, value in parameters.items()
    ):
        raise ValueError("installed VAE did not apply the requested tile settings")
