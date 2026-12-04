"""Join causally encoded FP32 producer panels into whole POT-scale groups.

Each input is one complete channel panel across rows. The caller collects any
original-value statistics before yielding it. Only encoded cells cross a panel
boundary here; no raw FP32 panel is retained by this adapter. Numerical batching
across rows is a reference implementation, not a lane/port/cycle simulation.
"""

from dataclasses import dataclass
from collections.abc import Iterable, Iterator

import torch

from continuation_codec import EncodedCells, MaximumHeaders, encode, quantize


@dataclass(frozen=True)
class JoinedGroup:
    channel_start: int
    valid_channels: int
    codes: torch.Tensor
    exponents: torch.Tensor
    source_carrier_bytes: int

    @property
    def valid_byte_slot_output_bytes(self):
        # Widths below8 still use byte slots here. Padding is synthesized, not stored.
        return self.codes.shape[0] * (self.valid_channels + 2)


def join_panels(
    panels: Iterable[torch.Tensor],
    *,
    rows: int,
    channels: int,
    bits: int = 8,
    producer: int = 128,
    reduction: int = 256,
) -> Iterator[JoinedGroup]:
    """Consume panel-major input lazily, allowing only whole producer cells.

    The logical channel count is known metadata. A final short receiver group
    gets explicit zero padding; its zero cells must not select the live range.
    Producer cells themselves are complete, positive and byte-packed.
    """
    if (
        type(rows) is not int
        or rows < 1
        or type(channels) is not int
        or type(producer) is not int
        or producer < 8
        or producer % 8
        or channels < 1
        or channels % producer
        or type(reduction) is not int
        or reduction < producer
        or reduction % producer
        or type(bits) is not int
        or not 2 <= bits <= 8
    ):
        raise ValueError(
            "positive rows/channels, complete byte-packed producer cells and aligned receiver groups required"
        )
    iterator = iter(panels)
    for start in range(0, channels, reduction):
        valid = min(reduction, channels - start)
        cells = []
        for _ in range(valid // producer):
            try:
                panel = next(iterator)
            except StopIteration as error:
                raise ValueError("missing producer panel") from error
            if panel.shape != (rows, producer) or panel.dtype != torch.float32:
                raise ValueError("matching rows-by-producer FP32 panels required")
            cells.append(encode(panel, group=producer, header_format="fp32"))
            del panel
        carrier_bytes = sum(cell.payload_bytes for cell in cells)
        codes = torch.cat([cell.codes for cell in cells], dim=-1)
        side = torch.cat([cell.continuation for cell in cells], dim=-1)
        maxima = torch.cat([cell.headers.maximum for cell in cells], dim=-1)
        if valid < reduction:
            pad = reduction - valid
            codes = torch.nn.functional.pad(codes, (0, pad))
            side = torch.nn.functional.pad(side, (0, pad // 8))
            maxima = torch.nn.functional.pad(maxima, (0, pad // producer))
        combined = EncodedCells(codes, side, MaximumHeaders(maxima), producer)
        result, exponent = quantize(combined, bits, block=reduction)
        yield JoinedGroup(start, valid, result, exponent, carrier_bytes)
    try:
        next(iterator)
    except StopIteration:
        return
    raise ValueError("unexpected extra producer panel")
