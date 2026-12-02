"""Physical packed-factor controls for the paired-error numerical observer.

The runtime descriptor stores only factors and shared field exponents. The
preparation-only output basis is not needed for prediction. Decoding here
materializes floating factors and explicitly exposes that temporary size;
this is not a packed reader implementation or measured memory-traffic gain.
"""

from coefficient_codecs import PackedCoefficients, encode, decode
from paired_error_model import Geometry
import torch


def encode_geometry(geometry: Geometry, format: str) -> PackedCoefficients:
    fields = torch.cat(
        (geometry.delta_factor, geometry.source_factor, geometry.residual_factor), -1
    )
    return encode(fields, format)


def decode_geometry(packed: PackedCoefficients, *, dtype=torch.float32) -> Geometry:
    if packed.codes.ndim != 3 or packed.codes.shape[-1] not in (3, 5, 7):
        raise ValueError("rank0/1/2 paired-error factor fields required")
    fields = decode(packed, dtype=dtype)
    rank = (fields.shape[-1] - 3) // 2
    # Basis is preparation provenance; a decoded runtime descriptor has none.
    basis = fields.new_empty(fields.shape[0], 0, rank)
    return Geometry(
        fields[:, :, :rank].contiguous(),
        fields[:, :, rank : 2 * rank].contiguous(),
        fields[:, :, 2 * rank :].contiguous(),
        basis,
    )
