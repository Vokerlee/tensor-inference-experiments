"""Matched current-group source/error inputs for bilinear observer controls."""

from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from block_scale_formats import encode, prepare, dequantize_weights
from symbolic_fourier_46 import sfc4_46
from winograd_reference import transforms, transform_inputs, transform_weights


@dataclass(frozen=True)
class PlaneInputs:
    source: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor
    original_weights: torch.Tensor
    quantized_weights: torch.Tensor
    inverse_energy: torch.Tensor
    regions: int
    subtiles: int

    def residual(self, dtype):
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("FP32 or FP64 residual arithmetic required")
        reconstructed = (
            self.codes.to(dtype) * self.scales.to(dtype)[..., None]
        ).flatten(-2)[:, :, : self.source.shape[-1]]
        source = self.source.to(dtype)
        return source, reconstructed - source

    def region_estimates(self, energy):
        if energy.shape != self.source.shape[:2]:
            raise ValueError("one energy per plane and source row required")
        weighted = energy * self.inverse_energy.to(energy.dtype)[:, None]
        return weighted.sum(0).reshape(self.subtiles, self.regions).sum(0)


def prepare_inputs(patches, weight, family):
    if (
        patches.ndim != 4
        or patches.shape[-2:] != (6, 6)
        or weight.ndim != 4
        or weight.shape[-2:] != (3, 3)
        or patches.shape[1] != weight.shape[1]
        or min(patches.shape) < 1
        or min(weight.shape) < 1
        or patches.device != weight.device
        or family not in ("f2", "sfc46")
    ):
        raise ValueError(
            "matching common-output patches, dense kernel and known family required"
        )
    if family == "f2":
        scheme = transforms(2, dtype=torch.float32, device=patches.device)
        selected = torch.cat(
            [patches[:, :, y : y + 4, x : x + 4] for y in (0, 2) for x in (0, 2)]
        )
        source = transform_inputs(selected, scheme)
        coefficients = transform_weights(weight, scheme)
        energy = scheme.output.double().square().sum(0)
        inverse_energy = (energy[:, None] * energy[None, :]).flatten()
        subtiles = 4
    else:
        b, g, a = sfc4_46().torch(dtype=torch.float32, device=patches.device)
        source = torch.einsum("mci,pi->pmc", patches.float().flatten(2), b).contiguous()
        coefficients = torch.einsum(
            "nck,pk->pcn", weight.float().flatten(2), g
        ).contiguous()
        inverse_energy = a.double().square().sum(-1)
        subtiles = 1
    padded = functional.pad(source, (0, (-source.shape[-1]) % 256))
    codes, scales = encode(padded.reshape(*source.shape[:2], -1, 256), "linear")
    weights = prepare(coefficients, "linear", 256)
    return PlaneInputs(
        source,
        codes,
        scales,
        coefficients.double(),
        dequantize_weights(weights),
        inverse_energy,
        len(patches),
        subtiles,
    )
