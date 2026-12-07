"""Writer-owned pixel128 codes and tagged16-bit scales, consumed without BF16.

The persistent object retains codes, tags and scalar diagnostics only. Semantic
I32 exponents are decoded on the gathered patch, not stored for the full input.
This is a numerical Torch wrapper; encoder scratch and physical writer/reader
buffers remain additional costs and do not follow from the retained payload.
"""

from dataclasses import dataclass
from math import prod

import torch

from array_evidence_audit import array_identity
from producer_grid import ProducerGrid
from producer_zero_headers import ZERO, TaggedProducer, quantize


@torch.inference_mode()
def input_statistics(values):
    x = values.detach().float()
    return dict(
        values=x.numel(),
        minimum=float(x.amin()),
        maximum=float(x.amax()),
        sum_abs=float(x.abs().sum(dtype=torch.float64)),
        sum_squared=float(x.double().square().sum()),
        negative_values=int((x < 0).sum()),
        zero_values=int((x == 0).sum()),
        numerical_input=array_identity(x.numpy()),
    )


@dataclass(frozen=True)
class OwnedActivation:
    codes: torch.Tensor
    tags: torch.Tensor
    shape: tuple
    original_statistics: dict

    def __post_init__(self):
        n, c, h, w = self.shape
        if (
            n != 1
            or min(c, h, w) < 1
            or h % 4
            or w % 4
            or self.codes.dtype != torch.int8
            or self.tags.dtype != torch.int16
            or self.codes.device.type != "cpu"
            or self.tags.device.type != "cpu"
            or tuple(self.codes.shape) != (n, ((c + 127) // 128) * 128, h, w)
            or tuple(self.tags.shape) != (n, (c + 127) // 128, h, w)
        ):
            raise ValueError(
                "one four-aligned CPU image with pixel128 I8 codes/I16 tags required"
            )
        if bool(((self.tags != ZERO) & ((self.tags < -139) | (self.tags > 122))).any()):
            raise ValueError("finite-BF16 source tags required")

    def storage(self):
        return dict(
            code_bytes=self.codes.numel(),
            tag_bytes=2 * self.tags.numel(),
            retained_tensor_bytes=self.codes.numel() + 2 * self.tags.numel(),
            original_bf16_payload_bytes=2 * prod(self.shape),
            stored_full_input_bf16_values=0,
            stored_global_i32_exponent_values=0,
            scope="retained source payload after writer returns; excludes encoder scratch, residual input, weights, results, reader patches and physical packing/ports",
        )

    @torch.inference_mode()
    def gather(self, locations):
        """Gather exact6x6 code/tag patches with known-zero boundary padding."""
        _, channels, height, width = self.shape
        locations = list(locations)
        if not locations or any(
            y % 4 or x % 4 or not 0 <= y <= height - 4 or not 0 <= x <= width - 4
            for y, x in locations
        ):
            raise ValueError("nonempty aligned4x4 output-region locations required")
        codes = torch.zeros(
            (len(locations), self.codes.shape[1], 6, 6), dtype=torch.int8
        )
        tags = torch.full(
            (len(locations), self.tags.shape[1], 6, 6), ZERO, dtype=torch.int16
        )
        for i, (y, x) in enumerate(locations):
            sy, sx = max(0, y - 1), max(0, x - 1)
            ey, ex = min(height, y + 5), min(width, x + 5)
            dy, dx = sy - y + 1, sx - x + 1
            codes[i, :, dy : dy + ey - sy, dx : dx + ex - sx] = self.codes[
                0, :, sy:ey, sx:ex
            ]
            tags[i, :, dy : dy + ey - sy, dx : dx + ex - sx] = self.tags[
                0, :, sy:ey, sx:ex
            ]
        e = torch.where(tags == ZERO, 0, tags).to(torch.int32)
        grid = ProducerGrid(
            codes, e, (len(locations), channels, 6, 6), group=128, spatial=1, bits=8
        )
        return TaggedProducer(grid, tags)


@torch.inference_mode()
def own(values):
    if (
        values.device.type != "cpu"
        or values.dtype != torch.bfloat16
        or values.ndim != 4
    ):
        raise ValueError("CPU BF16 NCHW writer output required")
    statistics = input_statistics(values)
    tagged = quantize(values)
    return OwnedActivation(
        tagged.grid.codes, tagged.headers, tuple(values.shape), statistics
    )
