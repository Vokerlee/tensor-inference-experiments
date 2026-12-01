"""Model-dependent convolution replacement; shared source changes are separate."""

from contextlib import contextmanager

import torch

from integer_winograd import prepare
from replicated_winograd_convolution import convolution
from winograd_reference import transform_weights, transforms


NUMERICAL_SOURCES = (
    "replicated_winograd_models.py", "replicated_winograd_convolution.py",
    "replicated_winograd_elision.py", "integer_winograd.py", "winograd_reference.py",
    "winograd_streaming.py", "winograd_rounding.py", "winograd_shift_rounding.py",
)


def prepare_blocks(blocks: dict):
    prepared = {}
    for name, block in blocks.items():
        layer = block.conv
        if (layer.kernel_size != (3, 3) or layer.padding != (1, 1) or layer.stride != (1, 1)
                or layer.dilation != (1, 1) or layer.groups != 1 or layer.padding_mode != "zeros"):
            raise ValueError("dense stride1 same-padding 3x3 convolution required")
        scheme = transforms(2, dtype=torch.float32, device=layer.weight.device)
        prepared[name] = prepare(transform_weights(layer.weight.float(), scheme), block=256)
    return prepared


@contextmanager
def changed_convolutions(blocks: dict, prepared: dict, records: list, *, mode: str):
    """Change only convolution arithmetic; caller must arrange shared inputs."""
    originals = {name: block.conv.forward for name, block in blocks.items()}

    def replacement(name, layer):
        def forward(values):
            output, stats = convolution(values, prepared[name], layer.bias, mode=mode)
            records.append({"layer": name, "input_shape": list(values.shape),
                            "output_shape": list(output.shape), **stats})
            return output.to(values.dtype)
        return forward

    try:
        for name, block in blocks.items():
            block.conv.forward = replacement(name, block.conv)
        yield
    finally:
        for name, block in blocks.items():
            block.conv.forward = originals[name]
