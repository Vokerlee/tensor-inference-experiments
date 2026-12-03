"""Export the actual pinned Diffusers RMS mean without recomputing its norm.

This wrapper observes the original ATen square/mean, then derives a conservative
budget. Domain flags are additional prototype operations over live producer
intermediates; no target fusion or traffic saving is claimed by this wrapper.
"""

from dataclasses import dataclass
import hashlib
import inspect

from diffusers.models.normalization import RMSNorm
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from rms_norm_statistics import (
    RowSquaredNormLower,
    normal_square_domain,
    require_width,
)


SUPPORTED_FORWARD_SHA256 = (
    "fa91ca74b4badaaf916ec4892e2b6ad90b4b904c7b570dba8ed99fd0ec69439b"
)


@dataclass(frozen=True)
class TensorVersion:
    source: torch.Tensor
    version: int
    pointer: int
    shape: tuple
    strides: tuple
    offset: int
    dtype: torch.dtype
    device: torch.device

    @classmethod
    def capture(cls, source):
        if source.is_inference():
            raise ValueError(
                "versioned producer statistics require inference_mode(False)"
            )
        return cls(
            source,
            source._version,
            source.data_ptr(),
            tuple(source.shape),
            tuple(source.stride()),
            source.storage_offset(),
            source.dtype,
            source.device,
        )

    def require_current(self, source):
        # Ordinary Torch mutations increment the shared version counter. Direct
        # .data writes and external pointer writes are outside this contract.
        if (
            source is not self.source
            or source.is_inference()
            or source._version != self.version
            or source.data_ptr() != self.pointer
            or tuple(source.shape) != self.shape
            or tuple(source.stride()) != self.strides
            or source.storage_offset() != self.offset
            or source.dtype != self.dtype
            or source.device != self.device
        ):
            raise ValueError(
                "producer statistic source identity/version/layout changed"
            )


@dataclass
class RmsObservation:
    source: TensorVersion
    statistic: RowSquaredNormLower
    tensors: tuple
    consumed: bool = False

    @classmethod
    def bind(cls, source, statistic):
        return cls(
            source,
            statistic,
            tuple(
                TensorVersion.capture(value)
                for value in (statistic.mean, statistic.lower, statistic.valid)
            ),
        )

    def consume(self, source):
        if self.consumed:
            raise ValueError("producer statistic already consumed")
        self.source.require_current(source)
        for stamp in self.tensors:
            stamp.require_current(stamp.source)
        self.consumed = True
        return self.statistic.flatten()


class ReductionObserver(TorchDispatchMode):
    def __init__(self, source):
        super().__init__()
        self.shape = source.shape
        self.cast = self.squared = self.mean = None
        self.squares_seen = self.means_seen = 0

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        result = function(*args, **(kwargs or {}))
        if function == torch.ops.aten.pow.Tensor_Scalar:
            if (
                args[1] == 2
                and args[0].dtype == torch.float32
                and args[0].shape == self.shape
            ):
                self.cast, self.squared = args[0], result
                self.squares_seen += 1
        elif function == torch.ops.aten.mean.dim and args[0] is self.squared:
            if args[1] == [-1] and len(args) >= 3 and args[2]:
                self.mean = result
                self.means_seen += 1
        return result


def observe(module, source, *, forward=None):
    """Return the unchanged RMSNorm output and a single-use bound observation.

    The supported source's mean kernel is assumed to implement ordinary FP32
    positive reduction/division with at most N+2 rounding operations. Its source
    fingerprint is an implementation guard, not a proof of CUDA arithmetic.
    Caller must retain the source without direct/external writes until consume.
    """
    fingerprint = hashlib.sha256(
        inspect.getsource(RMSNorm.forward).encode()
    ).hexdigest()
    if type(module) is not RMSNorm or fingerprint != SUPPORTED_FORWARD_SHA256:
        raise ValueError("unsupported RMSNorm producer implementation")
    if (
        source.ndim < 2
        or min(source.shape) < 1
        or source.dtype != torch.bfloat16
        or source.device.type not in ("cpu", "cuda")
    ):
        raise ValueError("nonempty CPU/CUDA BF16 RMSNorm input required")
    require_width(source.shape[-1])
    stamp = TensorVersion.capture(source)
    reduction = ReductionObserver(source)
    with reduction:
        output = (module.forward if forward is None else forward)(source)
    stamp.require_current(source)
    if reduction.squares_seen != 1 or reduction.means_seen != 1:
        raise ValueError("producer did not expose exactly one supported square/mean")
    mean = reduction.mean.squeeze(-1)
    domain = normal_square_domain(reduction.cast, reduction.squared)
    statistic = RowSquaredNormLower.from_mean(mean, domain, source.shape[-1])
    return output, RmsObservation.bind(stamp, statistic)
