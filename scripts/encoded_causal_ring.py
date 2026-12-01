"""Bounded encoded history with native whole-cell gathering and implicit zeros.

This research ring retains encoded history only. Current BF16 producer outputs
and temporary encoded copies still exist; no fused-write or SRAM-fit claim is
made. Per-layer maximum chunk size and all static capacities are explicit.
"""

from dataclasses import dataclass, field
from math import gcd

import torch
import torch.nn.functional as functional

from continuation_grid import ProducerCells, encode


@dataclass(frozen=True)
class HistoryToken:
    owner: int
    generation: int
    frames: int


@dataclass(frozen=True)
class RingView(ProducerCells):
    frame_slots: tuple = ()
    raw_height: int = 0
    raw_width: int = 0
    ledger: dict = field(default_factory=dict)
    owner: object = field(default=None, repr=False, compare=False)
    view_epoch: int = 0

    @property
    def dtype(self):
        return torch.bfloat16

    @property
    def device(self):
        return self.codes.device

    @property
    def ndim(self):
        return 5

    def statistics(self):
        return dict(self.ledger)

    def pixel_indices(self, positions, *, first_frame, frames, block=256):
        if self.owner is None or self.owner.pending is None or self.owner.view_epoch != self.view_epoch:
            raise ValueError('encoded source view was consumed or invalidated')
        self.owner.check_stream()
        virtual = super().pixel_indices(positions, first_frame=first_frame, frames=frames, block=block)
        padded_height, padded_width = self.raw_height + 2, self.raw_width + 2
        x, y = virtual % padded_width - 1, virtual // padded_width % padded_height - 1
        temporal = virtual // (padded_height * padded_width)
        table = torch.tensor(self.frame_slots, device=virtual.device, dtype=torch.int64)
        slot = table[temporal]
        valid = (slot >= 0) & (x >= 0) & (x < self.raw_width) & (y >= 0) & (y < self.raw_height)
        physical = (slot * self.raw_height + y) * self.raw_width + x
        return torch.where(valid, physical, -1)

    def receiver_indices(self, positions, *, first_frame, frames, block=256):
        pixel = self.pixel_indices(positions, first_frame=first_frame, frames=frames, block=block)
        cells = self.shape[1] // self.group
        offsets = torch.arange(cells, device=pixel.device)
        indices = torch.where(pixel[..., None] >= 0, pixel[..., None] * cells + offsets, -1)
        indices = indices.reshape(frames, positions.numel(), -1)
        return functional.pad(indices, (0, (-indices.shape[-1]) % (block // self.group)), value=-1)

    def windows(self, *args, **kwargs):
        raise ValueError('persistent ring views require the native indexed receiver')


class EncodedCausalRing:
    def __init__(self, maximum_frames, *, maximum_group=128, pixel_batch=4096):
        if not isinstance(maximum_frames, int) or isinstance(maximum_frames, bool) or maximum_frames < 1:
            raise ValueError('positive maximum current-frame count required')
        if maximum_group not in (16, 32, 64, 128):
            raise ValueError('producer transaction-aligned source group16..128 required')
        self.maximum_frames = maximum_frames
        self.maximum_group = maximum_group
        self.pixel_batch = pixel_batch
        self.codes = self.side = self.headers = None
        self.cache_slots = ()
        self.cursor = self.generation = 0
        self.view_epoch = 0
        self.stream = None
        self.pending = None
        self.raw_shape = None

    def reset(self):
        if self.pending is not None:
            raise ValueError('cannot reset an unconsumed source view')
        self.cache_slots = ()
        self.cursor = 0
        self.generation += 1
        self.view_epoch += 1

    def check_stream(self):
        if self.codes is not None and self.codes.is_cuda and torch.cuda.current_stream(self.codes.device).cuda_stream != self.stream:
            raise ValueError('ring v1 requires one CUDA stream for writes and reads')

    def _allocate(self, source):
        batch, channels, _, height, width = source.shape
        group = gcd(self.maximum_group, channels)
        cells = height * width * channels // group
        if batch != 1 or channels % 16 or cells % 2:
            raise ValueError('ring v1 requires B1, C divisible16 and even cells per frame')
        self.raw_shape = batch, channels, height, width
        self.group = group
        slots = self.maximum_frames + 2
        self.codes = torch.zeros(slots, height * width, channels, device=source.device, dtype=torch.int8)
        self.side = torch.zeros(slots, height * width, channels // 8, device=source.device, dtype=torch.uint8)
        self.headers = torch.zeros(slots, 3 * (cells // 2), device=source.device, dtype=torch.uint8)
        self.stream = torch.cuda.current_stream(source.device).cuda_stream if source.is_cuda else None

    def begin(self, source, history):
        if (self.pending is not None or not isinstance(source, torch.Tensor) or source.ndim != 5
                or source.dtype != torch.bfloat16 or min(source.shape) < 1
                or not 1 <= source.shape[2] <= self.maximum_frames):
            raise ValueError('one unconsumed bounded BF16 chunk required')
        if history is None:
            self.reset()
        elif not isinstance(history, HistoryToken) or history != HistoryToken(id(self), self.generation, len(self.cache_slots)):
            raise ValueError('stale or foreign encoded history token')
        if self.codes is None:
            self._allocate(source)
        signature = source.shape[0], source.shape[1], source.shape[3], source.shape[4]
        if signature != self.raw_shape or source.device != self.codes.device:
            raise ValueError('ring geometry and device must remain unchanged')
        self.check_stream()
        encoded = encode(source, maximum_group=self.maximum_group, pixel_batch=self.pixel_batch)
        frames, slots = source.shape[2], []
        while len(slots) < frames:
            candidate = self.cursor
            self.cursor = (self.cursor + 1) % (self.maximum_frames + 2)
            if candidate not in self.cache_slots and candidate not in slots:
                slots.append(candidate)
        codes = encoded.codes.reshape(frames, *self.codes.shape[1:])
        side = encoded.continuation.reshape(frames, *self.side.shape[1:])
        headers = encoded.headers.reshape(frames, self.headers.shape[1])
        for index, slot in enumerate(slots):
            self.codes[slot].copy_(codes[index])
            self.side[slot].copy_(side[index])
            self.headers[slot].copy_(headers[index])
        self.pending = tuple(slots)
        self.view_epoch += 1
        frame_slots = (-1,) * (2 - len(self.cache_slots)) + self.cache_slots + self.pending
        _, channels, height, width = self.raw_shape
        values = source.numel()
        payload = encoded.codes.numel() + encoded.continuation.numel() + encoded.headers.numel()
        capacity = self.codes.numel() + self.side.numel() + self.headers.numel()
        ledger = {'producer_source_values': values, 'producer_observed_cells': values // self.group,
                  'producer_cell_channels': self.group, 'producer_code_bytes': encoded.codes.numel(),
                  'producer_continuation_bytes': encoded.continuation.numel(),
                  'producer_header_bytes': encoded.headers.numel(), 'producer_payload_bytes': payload,
                  'producer_encoder_backend': encoded.encoder_backend, 'producer_bf16_bytes_equivalent': values * 2,
                  'producer_scope': 'unique current unpadded source; persistent encoded causal ring',
                  'encoded_ring_capacity_bytes': capacity, 'encoded_ring_slots': self.maximum_frames + 2,
                  'encoded_ring_copy_write_bytes': payload, 'temporary_encoded_source_bytes': payload,
                  'encoded_history_frames_read': len(self.cache_slots), 'raw_bf16_history_retained_values': 0}
        return RingView(self.codes.flatten(0, 1), self.side.flatten(0, 1), self.headers.flatten(),
                        (1, channels, frames + 2, height + 2, width + 2), self.group, encoded.encoder_backend,
                        frame_slots, height, width, ledger, self, self.view_epoch)

    def commit(self):
        if self.pending is None:
            raise ValueError('no pending source view')
        self.cache_slots = (self.cache_slots + self.pending)[-2:]
        self.pending = None
        self.generation += 1
        self.view_epoch += 1
        return HistoryToken(id(self), self.generation, len(self.cache_slots))

    def abort(self):
        self.pending = None
        self.view_epoch += 1
