"""Load only cached DC-AE decoder parameters, without allocating an encoder.

Construct on meta and convert one mapped checkpoint tensor at a time. Reopening
the reader per tensor releases its FP32 mapping before the next allocation.
The resulting BF16 state is assigned, not copied into another dense model.
"""

import json
from pathlib import Path

from safetensors import safe_open
import torch


@torch.inference_mode()
def load_prefix(module, path, *, prefix="decoder.", dtype=torch.bfloat16):
    expected = module.state_dict()
    if not expected or any(t.device.type != "meta" for t in expected.values()):
        raise ValueError("a nonempty meta-only module is required")
    with safe_open(path, framework="pt", device="cpu") as reader:
        keys = {k for k in reader.keys() if k.startswith(prefix)}
    if keys != {prefix + k for k in expected}:
        raise ValueError("checkpoint prefix and decoder state do not match exactly")
    state = {}
    maximum_source = maximum_converted = 0
    for name, target in expected.items():
        with safe_open(path, framework="pt", device="cpu") as reader:
            value = reader.get_tensor(prefix + name)
            if value.shape != target.shape or not value.is_floating_point():
                raise ValueError("decoder tensor shape/dtype mismatch")
            maximum_source = max(maximum_source, value.numel() * value.element_size())
            converted = value.to(dtype=dtype, copy=True)
            maximum_converted = max(
                maximum_converted, converted.numel() * converted.element_size()
            )
            del value
        state[name] = converted
    module.load_state_dict(state, strict=True, assign=True)
    module.eval().requires_grad_(False)
    if any(t.device.type != "cpu" for t in module.state_dict().values()):
        raise ValueError("decoder retains a non-CPU tensor")
    return dict(
        loaded_tensors=len(state),
        parameter_values=sum(p.numel() for p in module.parameters()),
        assigned_state_bytes=sum(t.numel() * t.element_size() for t in state.values()),
        maximum_mapped_source_tensor_bytes=maximum_source,
        maximum_converted_tensor_bytes=maximum_converted,
        dtype=str(dtype),
        encoder_loaded=False,
    )


def load_decoder(folder):
    from diffusers.models.autoencoders.autoencoder_dc import Decoder

    config = json.loads((folder / "config.json").read_text())
    fields = {
        "in_channels": "in_channels",
        "latent_channels": "latent_channels",
        "attention_head_dim": "attention_head_dim",
        "block_type": "decoder_block_types",
        "block_out_channels": "decoder_block_out_channels",
        "layers_per_block": "decoder_layers_per_block",
        "qkv_multiscales": "decoder_qkv_multiscales",
        "norm_type": "decoder_norm_types",
        "act_fn": "decoder_act_fns",
        "upsample_block_type": "upsample_block_type",
        "in_shortcut": "decoder_in_shortcut",
        "conv_act_fn": "decoder_conv_act_fn",
    }
    with torch.device("meta"):
        decoder = Decoder(
            **{dest: config[src] for dest, src in fields.items() if src in config}
        )
    decoder = decoder.to(dtype=torch.bfloat16)
    information = load_prefix(decoder, folder / "diffusion_pytorch_model.safetensors")
    return decoder, information
