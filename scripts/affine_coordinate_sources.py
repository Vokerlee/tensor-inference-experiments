"""Independent affine8/affine9 grids for two matched projection coordinates.

Uniform grids retain the original batched execution/hash layout. Unequal grids
have separate typed encodings and products; an INT8 plane is never relabeled as
unsigned9. These are host functional products, not target-chip cycle estimates.
"""

from dataclasses import dataclass, replace
import struct

import numpy as np
import torch

from cuda_affine_group import prepare, product
from post_affine_control import encode as encode8
from unsigned_affine9 import encode as encode9
from fp32_affine_range import encode as encode_fp32


@dataclass(frozen=True)
class Coordinates:
    bitwidths: tuple
    encodings: tuple
    devices: tuple
    reconstruction: np.ndarray
    hash_layout: str
    arithmetic: str = "reference"
    observer_work: dict | None = None

    @property
    def low_calls(self):
        return len(self.devices)

    @property
    def high_calls(self):
        return sum(item.high is not None for item in self.devices)

    @property
    def low_row_vectors(self):
        return sum(item.low.shape[0] for item in self.devices)

    @property
    def high_row_vectors(self):
        return sum(item.high.shape[0] for item in self.devices if item.high is not None)

    def update_hash(self, checksum):
        if self.hash_layout == "uniform-batched-v1":
            # Keep the existing code/step/center ordering across both planes.
            for name in ("codes", "steps", "centers"):
                value = np.concatenate([getattr(item, name) for item in self.encodings])
                checksum.update(np.ascontiguousarray(value).tobytes())
        else:
            checksum.update(b"coordinate-affine-v1")
            for bits, source in zip(self.bitwidths, self.encodings, strict=True):
                checksum.update(struct.pack("<B", bits))
                for value in (source.codes, source.steps, source.centers):
                    checksum.update(np.ascontiguousarray(value).tobytes())

    def contribution(self, weights, weight_steps):
        values = [product(item, weights, weight_steps)[1] for item in self.devices]
        return values[0] if len(values) == 1 else torch.cat(values)


def encode(values, bitwidths, *, device, arithmetic="reference"):
    if (
        arithmetic not in ("reference", "fp32")
        or values.dtype != np.float32
        or values.ndim != 3
        or values.shape[0] != 2
        or not 1 <= values.shape[1] <= 128
        or values.shape[-1] != 256
        or type(bitwidths) is not tuple
        or len(bitwidths) != 2
        or any(type(bits) is not int or bits not in (8, 9) for bits in bitwidths)
    ):
        raise ValueError(
            "two M1..128/K256 FP32 coordinates and explicit 8/9 bits required"
        )

    observer_work = {}

    def quantize(chunk, bits):
        if arithmetic == "fp32":
            source, work = encode_fp32(chunk, bits=bits)
            for name, value in work.items():
                if type(value) is int:
                    observer_work[name] = observer_work.get(name, 0) + value
            return source
        return encode9(chunk) if bits == 9 else encode8(chunk, mode="zero-point8")

    if bitwidths[0] == bitwidths[1]:
        source = quantize(values, bitwidths[0])
        encodings = tuple(
            replace(
                source,
                codes=source.codes[first : first + 1],
                steps=source.steps[first : first + 1],
                centers=source.centers[first : first + 1],
            )
            for first in range(2)
        )
        devices = (prepare(source, device=device),)
        layout = "uniform-batched-v1"
    else:
        encodings = tuple(
            quantize(values[first : first + 1], bits)
            for first, bits in enumerate(bitwidths)
        )
        devices = tuple(prepare(item, device=device) for item in encodings)
        layout = "separate-coordinate-v1"
    reconstructed = np.concatenate([item.reconstructed() for item in encodings])
    return Coordinates(
        bitwidths,
        encodings,
        devices,
        reconstructed,
        layout,
        arithmetic,
        observer_work or None,
    )
