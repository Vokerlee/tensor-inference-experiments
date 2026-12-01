"""Encode each supplied NCTHW source pixel once before spatial-window reuse.

Codes and continuation bits are channel-contiguous; range headers are packed
globally across pixels. Windows use tap-major K order and complete channel
cells. This oracle preserves matched late RNE candidates, not arbitrary BF16
vector consumers, persistent cross-call cache state or physical SRAM timing.
"""

from dataclasses import dataclass
from contextlib import contextmanager
from contextvars import ContextVar
from math import gcd, prod
from pathlib import Path

import torch
import torch.nn.functional as functional

from continuation_codec import EncodedCells, encode as encode_cells
from range_class_headers import RangeHeaders, classes, gather12, pack12


_ENCODER_BACKEND = ContextVar("producer_source_encoder", default="torch")
_RECEIVER_BACKEND = ContextVar("producer_source_receiver", default="torch")


@contextmanager
def use_source_encoder_backend(backend="torch", library=None):
    if backend not in ("torch", "engine"):
        raise ValueError("source encoder backend must be torch or engine")
    if backend == "engine":
        path = Path(library) if library is not None else (
            Path(__file__).resolve().parents[1] / "deps/tensor-inference-engine/build/libtensor_inference_engine_torch.so")
        torch.ops.load_library(str(path.resolve()))
        if not hasattr(torch.ops.tensor_inference_engine, "dyadic_source_encode"):
            raise RuntimeError("rebuild the pinned engine to provide dyadic_source_encode")
    token = _ENCODER_BACKEND.set(backend)
    try:
        yield
    finally:
        _ENCODER_BACKEND.reset(token)


@contextmanager
def use_source_receiver_backend(backend="torch", library=None):
    if backend not in ("torch", "engine"):
        raise ValueError("source receiver backend must be torch or engine")
    if backend == "engine":
        path = Path(library) if library is not None else (
            Path(__file__).resolve().parents[1] / "deps/tensor-inference-engine/build/libtensor_inference_engine_torch.so")
        torch.ops.load_library(str(path.resolve()))
        if not hasattr(torch.ops.tensor_inference_engine, "dyadic_source_gather"):
            raise RuntimeError("rebuild the pinned engine to provide dyadic_source_gather")
    token = _RECEIVER_BACKEND.set(backend)
    try:
        yield
    finally:
        _RECEIVER_BACKEND.reset(token)


def source_receiver_backend():
    return _RECEIVER_BACKEND.get()


@dataclass(frozen=True)
class ProducerCells:
    codes: torch.Tensor
    continuation: torch.Tensor | None
    headers: torch.Tensor
    shape: tuple[int, ...]
    group: int
    encoder_backend: str = "torch"

    def statistics(self):
        side = 0 if self.continuation is None else self.continuation.numel()
        values = prod(self.shape)
        return {"producer_source_values": values, "producer_observed_cells": values // self.group,
                "producer_cell_channels": self.group, "producer_code_bytes": self.codes.numel(),
                "producer_continuation_bytes": side, "producer_header_bytes": self.headers.numel(),
                "producer_payload_bytes": self.codes.numel() + side + self.headers.numel(),
                "producer_encoder_backend": self.encoder_backend,
                "producer_bf16_bytes_equivalent": values * 2,
                "producer_scope": "one supplied padded native-call source, before window reuse"}

    def pixel_indices(self, positions, *, first_frame, frames, block=256):
        batch, channels, time, height, width = self.shape
        out_height, out_width = height - 2, width - 2
        if (positions.dtype != torch.int64 or positions.ndim != 1 or positions.numel() < 1
                or height < 3 or width < 3
                or positions.device != self.codes.device or (positions < 0).any()
                or (positions >= batch * out_height * out_width).any()
                or frames < 1 or first_frame < 0 or first_frame + frames > time
                or block not in (128, 256) or block % self.group):
            raise ValueError("valid native spatial positions, frames and aligned physical K required")
        example = positions // (out_height * out_width)
        top, left = positions // out_width % out_height, positions % out_width
        offsets = torch.arange(3, device=positions.device)
        temporal = torch.arange(first_frame, first_frame + frames, device=positions.device)
        pixel = ((example[None, :, None, None] * time + temporal[:, None, None, None]) * height
                 + top[None, :, None, None] + offsets[None, None, :, None]) * width
        pixel = pixel + left[None, :, None, None] + offsets[None, None, None, :]
        return pixel

    def receiver_indices(self, positions, *, first_frame, frames, block=256):
        pixel = self.pixel_indices(positions, first_frame=first_frame, frames=frames, block=block)
        cells_per_pixel = self.shape[1] // self.group
        offsets = torch.arange(cells_per_pixel, device=positions.device)
        cells = (pixel[..., None] * cells_per_pixel + offsets).reshape(frames, positions.numel(), -1)
        return functional.pad(cells, (0, (-cells.shape[-1]) % (block // self.group)), value=-1)

    def native_candidates(self, positions, *, first_frame, frames, widths, block=256):
        if self.codes.device.type != "cuda" or self.continuation is None:
            raise ValueError("native receiving requires CUDA continuation source cells")
        indices = self.receiver_indices(positions, first_frame=first_frame, frames=frames, block=block)
        rows = indices.reshape(frames * positions.numel(), -1)
        candidates = {}
        for bits in widths:
            codes, exponents, _ = torch.ops.tensor_inference_engine.dyadic_source_gather(
                self.codes.flatten(), self.continuation.flatten(), self.headers, rows, self.group, block, bits)
            candidates[bits] = (codes.reshape(frames, positions.numel(), -1),
                                exponents.reshape(frames, positions.numel(), -1))
        return candidates, indices.numel() * indices.element_size()

    def windows(self, positions, *, first_frame, frames, block=256):
        pixel = self.pixel_indices(positions, first_frame=first_frame, frames=frames, block=block)
        channels = self.shape[1]
        codes = self.codes[pixel].reshape(frames, positions.numel(), 9 * channels)
        padding = (-codes.shape[-1]) % block
        codes = functional.pad(codes, (0, padding))
        side = None
        if self.continuation is not None:
            side = self.continuation[pixel].reshape(frames, positions.numel(), 9 * channels // 8)
            side = functional.pad(side, (0, padding // 8))
        channel_cells = channels // self.group
        cell = pixel[..., None] * channel_cells + torch.arange(channel_cells, device=pixel.device)
        headers = gather12(self.headers, cell, prod(self.shape) // self.group)
        headers = headers.reshape(frames, positions.numel(), 9 * channel_cells)
        headers = functional.pad(headers, (0, padding // self.group))
        # Repacking gathered headers is oracle materialization. A deployed
        # reader can combine the selected integer headers directly.
        return EncodedCells(codes, side, RangeHeaders(pack12(headers), headers.shape[-1]), self.group)


def encode(source, *, pixel_batch=4096, with_continuation=True, maximum_group=32):
    if (source.dtype != torch.bfloat16 or source.ndim != 5 or min(source.shape) < 1
            or source.shape[1] % 16
            or not isinstance(pixel_batch, int) or pixel_batch < 2 or pixel_batch % 2
            or maximum_group not in (16, 32, 64, 128, 256) or not torch.isfinite(source).all()):
        raise ValueError("finite positive NCTHW BF16, C divisible16 and positive even pixel batch required")
    backend = _ENCODER_BACKEND.get()
    if backend == "engine" and (source.device.type != "cuda" or not with_continuation):
        raise ValueError("native producer encoder requires CUDA and continuation9 representation")
    batch, channels, time, height, width = source.shape
    group = gcd(maximum_group, channels)
    count = batch * time * height * width
    codes = torch.empty(count, channels, device=source.device, dtype=torch.int8)
    side = (torch.empty(count, channels // 8, device=source.device, dtype=torch.uint8)
            if with_continuation else None)
    cell_count = count * channels // group
    headers = torch.empty(3 * ((cell_count + 1) // 2), device=source.device, dtype=torch.uint8)
    for first in range(0, count, pixel_batch):
        last = min(first + pixel_batch, count)
        index = torch.arange(first, last, device=source.device)
        x, y = index % width, index // width % height
        frame, example = index // (width * height) % time, index // (width * height * time)
        values = source[example, :, frame, y, x]
        if backend == "engine":
            current, bits, packed, _ = torch.ops.tensor_inference_engine.dyadic_source_encode(values.contiguous(), group)
            codes[first:last] = current
            side[first:last] = bits.reshape(last - first, channels // 8)
        else:
            encoded = encode_cells(values, group=group, with_continuation=with_continuation)
            codes[first:last] = encoded.codes
            if side is not None:
                side[first:last] = encoded.continuation
            packed = pack12(classes(encoded.headers.maximum).reshape(-1))
        offset = 3 * ((first * channels // group) // 2)
        headers[offset:offset + packed.numel()] = packed
    return ProducerCells(codes, side, headers, tuple(source.shape), group, backend)
