"""Floating-offset execution for existing typed two-coordinate source grids.

Uniform grids retain one batched M256 product; mixed grids use separate M128
products. Offset hashes describe FP32 metadata, not packed physical transfers.
The original integer-grid hash remains available as separate provenance.
"""

from dataclasses import dataclass, replace
import struct

import numpy as np
import torch

from floating_mean_bypass import encode as encode_source, product


@dataclass(frozen=True)
class FoldedCoordinates:
    parts: tuple
    bits: tuple

    def contribution(self, weights, scales):
        values = [product(part, weights, scales)[1] for part in self.parts]
        return values[0] if len(values) == 1 else torch.cat(values)

    def update_metadata_hash(self, checksum):
        checksum.update(b"floating-mean-offset-v1")
        checksum.update(bytes(self.bits))
        for part in self.parts:
            checksum.update(struct.pack("<II", *part.offset.shape))
            checksum.update(np.ascontiguousarray(part.offset).tobytes())


def encode(values, coordinates):
    if coordinates.bitwidths[0] == coordinates.bitwidths[1]:
        source = replace(
            coordinates.encodings[0],
            **{
                name: np.concatenate(
                    [getattr(item, name) for item in coordinates.encodings]
                )
                for name in ("codes", "steps", "centers")
            },
        )
        parts = (
            encode_source(values, source, device=coordinates.devices[0].low.device),
        )
    else:
        parts = tuple(
            encode_source(values[index : index + 1], source, device=device.low.device)
            for index, (source, device) in enumerate(
                zip(coordinates.encodings, coordinates.devices, strict=True)
            )
        )
    assert len(parts) == coordinates.low_calls
    assert sum(part.device.high is not None for part in parts) == coordinates.high_calls
    return FoldedCoordinates(parts, coordinates.bitwidths)
