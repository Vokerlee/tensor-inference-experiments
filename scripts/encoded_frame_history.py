"""Independently owned encoded frames for persistent causal convolution state.

Each source frame has its own payload allocation. Retaining two frames cannot
keep a larger chunk allocation alive. The existing native gather is called
per frame because receiving scales are frame-local; no source atlas is copied.
Current BF16 producer temporaries are still outside this encoded-state object.
"""

from dataclasses import dataclass, field
from math import gcd

import torch
import torch.nn.functional as functional

from continuation_grid import ProducerCells, encode
from packed_causal_frame import PackedFrame, compress


def payload(frame):
    if isinstance(frame, PackedFrame):
        return frame.payload_bytes
    return frame.codes.numel() + frame.continuation.numel() + frame.headers.numel()


@dataclass(frozen=True)
class FrameHistory:
    frames: tuple
    generation: int


@dataclass(frozen=True)
class FrameSource(ProducerCells):
    frame_sources: tuple = ()
    ledger: dict = field(default_factory=dict)
    owner: object = field(default=None, repr=False, compare=False)
    view_epoch: int = 0

    def statistics(self):
        return dict(self.ledger)

    def windows(self, *args, **kwargs):
        raise ValueError('segmented source frames require native indexed receiving')

    def receiver_indices(self, *args, **kwargs):
        raise ValueError('segmented source frames have separate source bases')

    def native_candidates(self, positions, *, first_frame, frames, widths, block=256):
        if self.owner is None or self.owner.pending is None or self.owner.view_epoch != self.view_epoch:
            raise ValueError('segmented source view was consumed or invalidated')
        self.owner.check_stream()
        virtual = super().pixel_indices(positions, first_frame=first_frame, frames=frames, block=block)
        _, channels, _, padded_height, padded_width = self.shape
        height, width = padded_height - 2, padded_width - 2
        cells = channels // self.group
        offsets = torch.arange(cells, device=positions.device)
        sources = []
        for index in range(frames):
            source = self.frame_sources[first_frame + index]
            y = virtual[index] // padded_width % padded_height - 1
            x = virtual[index] % padded_width - 1
            valid = (y >= 0) & (y < height) & (x >= 0) & (x < width)
            if source is None:
                valid = torch.zeros_like(valid)
                source = self.owner.pending[0]
            indices = torch.where(valid[..., None], ((y * width + x)[..., None] * cells + offsets), -1)
            indices = indices.reshape(positions.numel(), -1)
            indices = functional.pad(indices, (0, (-indices.shape[-1]) % (block // self.group)), value=-1)
            sources.append((source, indices))
        candidates = {}
        for bits in tuple(dict.fromkeys(widths)):
            codes, exponents = [], []
            for source, indices in sources:
                if isinstance(source, PackedFrame):
                    current, scale, _ = torch.ops.tensor_inference_engine.dyadic_integer_gather(
                        source.codes, source.headers, indices, source.bits, self.group, block, bits)
                else:
                    current, scale, _ = torch.ops.tensor_inference_engine.dyadic_source_gather(
                        source.codes.flatten(), source.continuation.flatten(), source.headers,
                        indices, self.group, block, bits)
                codes.append(current)
                exponents.append(scale)
            candidates[bits] = torch.stack(codes), torch.stack(exponents)
        return candidates, sum(indices.numel() * indices.element_size() for _, indices in sources)


class EncodedFrameCache:
    def __init__(self, maximum_frames, *, maximum_group=128, pixel_batch=4096, retained_bits=8, packed_receiver=False, plain_int8=False):
        if not isinstance(maximum_frames, int) or isinstance(maximum_frames, bool) or maximum_frames < 1:
            raise ValueError('positive maximum current-frame count required')
        if maximum_group not in (16, 32, 64, 128):
            raise ValueError('source groups must respect the128-channel producer transaction')
        if not isinstance(retained_bits, int) or isinstance(retained_bits, bool) or retained_bits not in range(2, 9):
            raise ValueError('retained cache width2..8 required')
        if not isinstance(plain_int8, bool) or (plain_int8 and retained_bits != 8):
            raise ValueError('ordinary INT8 cache requires retained width8')
        self.plain_int8 = plain_int8
        if not isinstance(packed_receiver, bool) or (packed_receiver and retained_bits == 8 and not plain_int8):
            raise ValueError('packed receiving requires a lossy integer cache format')
        self.packed_receiver = packed_receiver
        self.retained_bits = retained_bits
        self.maximum_frames, self.maximum_group, self.pixel_batch = maximum_frames, maximum_group, pixel_batch
        self.history = self.pending = None
        self.signature = None
        self.stream = None
        self.view_epoch = self.generation = 0

    def check_stream(self):
        if self.signature is not None and self.signature[-1].type == 'cuda':
            if torch.cuda.current_stream(self.signature[-1]).cuda_stream != self.stream:
                raise ValueError('segmented cache v1 requires one CUDA stream')

    def clear(self):
        if self.pending is not None:
            raise ValueError('cannot clear an unconsumed source view')
        self.history = None
        self.view_epoch += 1
        self.generation += 1

    def begin(self, source, history):
        if (self.pending is not None or not isinstance(source, torch.Tensor) or source.ndim != 5
                or source.dtype != torch.bfloat16 or min(source.shape) < 1
                or source.shape[0] != 1 or source.shape[1] % 16
                or not 1 <= source.shape[2] <= self.maximum_frames):
            raise ValueError('one bounded positive B1 BF16 current chunk with C divisible16 required')
        if history is None:
            self.clear()
        elif not isinstance(history, FrameHistory) or history is not self.history:
            raise ValueError('stale or foreign encoded frame history')
        batch, channels, time, height, width = source.shape
        group = gcd(self.maximum_group, channels)
        if (height * width * channels // group) % 2:
            raise ValueError('even whole-cell count per frame required for independent packed headers')
        signature = batch, channels, height, width, source.device
        if self.signature is None:
            self.signature = signature
            self.stream = torch.cuda.current_stream(source.device).cuda_stream if source.is_cuda else None
        if signature != self.signature:
            raise ValueError('segmented cache geometry and device must remain unchanged')
        self.check_stream()
        # Each encode owns one frame: no view retains another current frame.
        current = tuple(encode(source[:, :, frame:frame + 1], maximum_group=self.maximum_group,
                               pixel_batch=self.pixel_batch) for frame in range(time))
        old = () if history is None else history.frames
        self.pending = current
        self.view_epoch += 1
        # Approximate packed history owns no INT8 parent. Native carriers are
        # temporary source views, released after this convolution is consumed.
        expanded = old if self.packed_receiver else tuple(
            frame.native_carrier() if isinstance(frame, PackedFrame) else frame for frame in old)
        frame_sources = (None,) * (2 - len(old)) + expanded + current
        values, size = source.numel(), sum(payload(frame) for frame in current)
        ledger = {'producer_source_values': values, 'producer_observed_cells': values // group,
                  'producer_cell_channels': group, 'producer_code_bytes': sum(frame.codes.numel() for frame in current),
                  'producer_continuation_bytes': sum(frame.continuation.numel() for frame in current),
                  'producer_header_bytes': sum(frame.headers.numel() for frame in current),
                  'producer_payload_bytes': size, 'producer_encoder_backend': current[0].encoder_backend,
                  'producer_bf16_bytes_equivalent': values * 2,
                  'producer_scope': 'unique current unpadded frames; independently owned encoded causal state',
                  'encoded_history_frames_read': len(old), 'encoded_history_payload_bytes_read': sum(payload(frame) for frame in old),
                  'encoded_current_payload_bytes': size, 'encoded_cache_copy_write_bytes': 0,
                  'raw_bf16_history_retained_values': 0}
        if self.retained_bits != 8 or self.plain_int8:
            ledger.update(encoded_cache_requested_bits=self.retained_bits,
                          encoded_history_packed_frames=sum(isinstance(frame, PackedFrame) for frame in old),
                          encoded_history_receiver='packed-native' if self.packed_receiver else 'expanded-source9',
                          encoded_history_carrier_temporary_bytes=0 if self.packed_receiver else sum(frame.native_carrier_bytes for frame in old if isinstance(frame, PackedFrame)),
                          encoded_history_carrier_scope='temporary expanded codes and continuation; packed headers shared')
        anchor = current[0]
        return FrameSource(anchor.codes, anchor.continuation, anchor.headers,
                           (1, channels, time + 2, height + 2, width + 2), group, anchor.encoder_backend,
                           frame_sources, ledger, self, self.view_epoch)

    def commit(self):
        if self.pending is None:
            raise ValueError('no pending encoded source frames')
        old = () if self.history is None else self.history.frames
        self.generation += 1
        needed = max(0, 2 - len(self.pending))
        kept = old[-needed:] if needed else ()
        fresh = tuple(compress(frame, self.retained_bits, preserve_original_rounding=not self.plain_int8) for frame in self.pending[-2:])
        retained = kept + fresh
        self.history = FrameHistory(retained, self.generation)
        self.pending = None
        self.view_epoch += 1
        return self.history

    def abort(self):
        self.pending = None
        self.view_epoch += 1

    def retained_bytes(self):
        return 0 if self.history is None else sum(payload(frame) for frame in self.history.frames)
