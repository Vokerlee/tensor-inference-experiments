"""Structural temporal support of one pinned residual Wan decoder implementation.

Sets describe possible dependency paths, not nonzero trained Jacobians or an
error-amplification estimate. Spatial attention and channel normalization are
frame-local. Stateful range predictors need their own extended graph.
"""

import torch


SUPPORTED_VAE_SOURCE_SHA256 = (
    "2b4ab9e71a221ecc538d196b8dd3bf312972cc2affee5cc3ae1c09b24ffec571"
)


def causal_convolution(sequence):
    return [
        frozenset().union(*sequence[max(0, index - 2) : index + 1])
        for index in range(len(sequence))
    ]


def residual(sequence):
    branch = causal_convolution(causal_convolution(sequence))
    return [left | right for left, right in zip(sequence, branch)]


def temporal_upsample(sequence):
    filtered = causal_convolution(sequence)
    return [filtered[0]] + [item for entry in filtered[1:] for item in (entry, entry)]


def analyze(configuration, latent_frames):
    if (
        configuration.get("is_residual") is not True
        or configuration.get("dim_mult") != [1, 2, 4, 4]
        or configuration.get("num_res_blocks") != 2
        or configuration.get("temperal_downsample") != [False, True, True]
        or not isinstance(latent_frames, int)
        or isinstance(latent_frames, bool)
        or latent_frames < 1
    ):
        raise ValueError(
            "pinned residual Wan2.2 configuration and positive latent length required"
        )
    sequence = [frozenset([index]) for index in range(latent_frames)]
    stages = []

    def record(name):
        stages.append(
            {
                "stage": name,
                "frames": len(sequence),
                "maximum_latent_lag": max(max(deps) - min(deps) for deps in sequence),
                "maximum_reachable_latent_frames": max(map(len, sequence)),
            }
        )

    sequence = causal_convolution(sequence)
    record("conv_in")
    for _ in range(2):
        sequence = residual(sequence)
    record("mid_block")
    temporal_flags = configuration["temperal_downsample"][::-1]
    for index in range(4):
        shortcut = sequence
        for _ in range(3):
            sequence = residual(sequence)
        if index < 3 and temporal_flags[index]:
            sequence = temporal_upsample(sequence)
            duplicated = [shortcut[0]] + [
                item for entry in shortcut[1:] for item in (entry, entry)
            ]
            sequence = [left | right for left, right in zip(sequence, duplicated)]
        else:
            sequence = [left | right for left, right in zip(sequence, shortcut)]
        record(f"up_blocks.{index}")
    sequence = causal_convolution(sequence)
    record("conv_out")
    rows = [
        {
            "output_frame": index,
            "first_latent": min(deps),
            "last_latent": max(deps),
            "latent_dependencies": sorted(deps),
        }
        for index, deps in enumerate(sequence)
    ]
    impulses = []
    for latent in range(latent_frames):
        reached = [index for index, deps in enumerate(sequence) if latent in deps]
        impulses.append(
            {
                "latent": latent,
                "first": min(reached),
                "last": max(reached),
                "count": len(reached),
                "output_frames": len(sequence),
            }
        )
    return {"stages": stages, "outputs": rows, "impulses": impulses}


@torch.inference_mode()
def positive_surrogate(indices, latent_frames):
    """Use actual cached decoder control flow with positive linearized operators.

    Channel counts and spatial sizes are reduced; pretrained weights, channel
    normalization, SiLU and spatial attention are not evaluated. This checks
    temporal cache/upsampling phases, not a learned model's numeric sensitivity.
    """
    from diffusers.models.autoencoders.autoencoder_kl_wan import (
        WanAttentionBlock,
        WanDecoder3d,
        WanRMS_norm,
    )

    model = (
        WanDecoder3d(
            dim=1,
            z_dim=1,
            dim_mult=[1, 1, 1, 1],
            num_res_blocks=2,
            temperal_upsample=[True, True, False],
            is_residual=True,
            out_channels=1,
        )
        .double()
        .eval()
    )
    for name, module in list(model.named_modules()):
        if isinstance(module, (WanRMS_norm, WanAttentionBlock, torch.nn.SiLU)):
            parent, _, child = name.rpartition(".")
            model.get_submodule(parent)._modules[child] = torch.nn.Identity()
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Conv3d)):
            torch.nn.init.ones_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
    rows = []
    for impulse in indices:
        cache = [None] * 1000
        outputs = []
        for index in range(latent_frames):
            source = torch.full(
                (1, 1, 1, 1, 1), float(index == impulse), dtype=torch.float64
            )
            outputs.append(
                model(source, feat_cache=cache, feat_idx=[0], first_chunk=index == 0)
            )
        values = torch.cat(outputs, 2)
        if not torch.isfinite(values).all():
            raise ValueError("positive structural surrogate overflow")
        reached = values.ne(0).any((0, 1, 3, 4)).nonzero().flatten().tolist()
        rows.append(
            {
                "latent": impulse,
                "first": min(reached),
                "last": max(reached),
                "count": len(reached),
                "output_frames": values.shape[2],
            }
        )
    return rows
