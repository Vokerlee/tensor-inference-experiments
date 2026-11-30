"""Model-side convolution adapters for reusable source-grid experiments."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass

import torch

from integer_winograd import prepare
from producer_grid_convolution import convolution
from winograd_reference import transform_weights, transforms


@dataclass(frozen=True)
class Configuration:
    tile: int = 2
    source_bits: int = 8
    source_group: int = 32
    spatial: int = 4
    working_bits: int = 16
    operand_bits: int = 8
    floating_control: bool = False
    origin: int = 0


@contextmanager
def modified(layers: dict, configuration: Configuration, records: list,
             *, tile_batch: int = 64):
    """Replace complete convolutions and restore every forward on exit."""
    for layer in layers.values():
        if (not isinstance(layer, torch.nn.Conv2d) or layer.groups != 1
                or layer.kernel_size != (3, 3) or layer.stride != (1, 1)
                or layer.dilation != (1, 1) or layer.padding not in ((0, 0), (1, 1))
                or layer.padding_mode != "zeros"):
            raise ValueError("dense stride-one zero-padded3x3 convolution required")
    options = asdict(configuration)
    originals = {name: layer.forward for name, layer in layers.items()}
    weights = {}
    for name, layer in layers.items():
        scheme = transforms(configuration.tile, dtype=torch.float32, device=layer.weight.device)
        weights[name] = prepare(transform_weights(layer.weight, scheme), 256)

    def replacement(name, layer):
        def forward(values):
            result, statistics = convolution(values, weights[name], layer.bias,
                                              tile_batch=tile_batch, padding=layer.padding[0], **options)
            records.append({"layer": name, "input_shape": list(values.shape),
                            "output_shape": list(result.shape), "operand_format": "int8",
                            "original_channels": layer.in_channels,
                            "padded_channels": weights[name].codes.shape[1], **statistics})
            return result
        return forward

    try:
        for name, layer in layers.items():
            layer.forward = replacement(name, layer)
        yield {"configuration": options, "weight_preparation": "existing INT8 per-column/K256 scales"}
    finally:
        for name, layer in layers.items():
            layer.forward = originals[name]
