"""Bounded Torch execution of the current-input projection-risk reference.

This is an experimental wrapper, not a target-device cost model. FP64 policy
statistics retain the NumPy reference contract. Encoding works in bounded row
batches, and source sampling uses a separate explicit RNG stream.
"""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as functional

from block_scale_formats import scales as contained_scales
from rms_norm_statistics import RowSquaredNormLower


@dataclass(frozen=True)
class Geometry:
    frobenius_squared: torch.Tensor
    spectral_squared: torch.Tensor
    reduction_size: int
    output_size: int
    group_size: int = 256
    panel_width: int = 128

    @classmethod
    def from_numpy(cls, geometry, device):
        return cls(
            torch.as_tensor(
                geometry.panel_frobenius_squared, dtype=torch.float64, device=device
            ),
            torch.as_tensor(
                geometry.panel_spectral_squared_upper,
                dtype=torch.float64,
                device=device,
            ),
            geometry.reduction_size,
            geometry.output_size,
            geometry.group_size,
            geometry.panel_width,
        )


@dataclass(frozen=True)
class CurrentGate:
    trace: torch.Tensor
    spectral: torch.Tensor
    log_panel_failure: float


@dataclass(frozen=True)
class CurrentRowGate:
    trace: torch.Tensor
    spectral: torch.Tensor
    log_failure: float


@dataclass(frozen=True)
class Observation:
    scales: torch.Tensor
    active: torch.Tensor
    residual_squared: torch.Tensor
    bound_squared: torch.Tensor
    valid: torch.Tensor | None = None

    def accept(self, tolerance):
        if (
            not isinstance(tolerance, (int, float))
            or isinstance(tolerance, bool)
            or not math.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError("finite nonnegative local tolerance required")
        selected = self.bound_squared <= tolerance**2 * self.residual_squared
        return selected if self.valid is None else selected & self.valid


def current_gate(geometry, gate, *, alpha=2**-10):
    if (
        gate.ndim != 1
        or len(gate) != geometry.output_size
        or gate.device != geometry.spectral_squared.device
        or not torch.isfinite(gate).all()
    ):
        raise ValueError("finite current output gate matching geometry/device required")
    if (
        not isinstance(alpha, (int, float))
        or isinstance(alpha, bool)
        or not 0 < alpha < 1
    ):
        raise ValueError("alpha must be strictly between zero and one")
    squared = functional.pad(
        gate.double().square(), (0, (-len(gate)) % geometry.panel_width)
    )
    maxima = squared.reshape(-1, geometry.panel_width).amax(-1)
    return CurrentGate(
        geometry.frobenius_squared * maxima,
        geometry.spectral_squared * maxima,
        math.log(len(maxima) / alpha),
    )


def current_row_gate(geometry, gate, *, alpha=2**-10):
    """Collapse prepared panel upper bounds once for a whole-row contract.

    For the concatenated gated receiver, traces add and the squared spectral
    norm is at most the sum of panel squared-norm bounds. Hsu's event then
    concerns the complete output row at alpha, without a panel union budget.
    These are FP64 research bounds, not outward-rounded target arithmetic.
    """
    panels = current_gate(geometry, gate, alpha=alpha)
    return CurrentRowGate(
        panels.trace.sum(dim=1), panels.spectral.sum(), math.log(1 / alpha)
    )


def source_grid(source, *, group=256):
    if (
        source.ndim != 2
        or min(source.shape) < 1
        or source.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not isinstance(group, int)
        or isinstance(group, bool)
        or group < 1
        or not torch.isfinite(source).all()
    ):
        raise ValueError(
            "finite nonempty FP16/BF16/FP32[M,K] source and positive K group required"
        )
    padded = functional.pad(source.float(), (0, (-source.shape[1]) % group))
    groups = padded.reshape(len(source), -1, group)
    maxima = groups.abs().amax(-1)
    return contained_scales(maxima, "pot"), maxima > 0


def observe(source, residual, geometry, gate):
    if (
        source.ndim != 2
        or source.shape[1] != geometry.reduction_size
        or residual.shape != (len(source), geometry.output_size)
        or source.device != residual.device
        or source.device != geometry.spectral_squared.device
        or not torch.isfinite(residual).all()
    ):
        raise ValueError(
            "matching finite source/residual rows and geometry/device required"
        )
    scale, active = source_grid(source, group=geometry.group_size)
    proxy = scale.double().square() * 0.25 * active
    v = proxy @ gate.trace
    l = proxy.amax(-1)[:, None] * gate.spectral
    ideal = 2 * v + 3 * gate.log_panel_failure * l
    bias = geometry.reduction_size * l / 2**32
    bound = 1.0625 * ideal + 17 * bias
    padded = functional.pad(
        residual.double(), (0, (-geometry.output_size) % geometry.panel_width)
    )
    norms = padded.reshape(len(source), -1, geometry.panel_width).square().sum(-1)
    if not torch.isfinite(bound).all() or not torch.isfinite(norms).all():
        raise ValueError("FP64 observation overflow")
    return Observation(scale, active, norms, bound)


def observe_row(source, residual, geometry, gate, *, residual_budget=None):
    """Observe ranges; optionally use a producer budget without reading residuals.

    The producer owns the lower-bound validity contract. Supplying an arbitrary
    scalar is not a substitute for that contract. This path validates O(M)
    budget data and residual metadata, while the default still reads O(M*N).
    """
    if (
        source.ndim != 2
        or source.shape[1] != geometry.reduction_size
        or residual.shape != (len(source), geometry.output_size)
        or source.device != residual.device
        or source.device != gate.trace.device
    ):
        raise ValueError(
            "matching finite source/residual rows and row geometry required"
        )
    valid = None
    if residual_budget is None:
        if not torch.isfinite(residual).all():
            raise ValueError("finite residual rows required")
        norms = residual.double().square().sum(dim=1)
    else:
        if (
            not isinstance(residual_budget, RowSquaredNormLower)
            or residual_budget.width != geometry.output_size
            or any(
                t.shape != (len(source),)
                for t in (
                    residual_budget.mean,
                    residual_budget.lower,
                    residual_budget.valid,
                )
            )
            or any(
                t.device != source.device
                for t in (
                    residual_budget.mean,
                    residual_budget.lower,
                    residual_budget.valid,
                )
            )
            or residual_budget.mean.dtype != torch.float32
            or residual_budget.lower.dtype != torch.float32
            or residual_budget.valid.dtype != torch.bool
            or not torch.isfinite(residual_budget.lower).all()
            or (residual_budget.lower < 0).any()
            or residual_budget.lower[~residual_budget.valid].any()
        ):
            raise ValueError(
                "matching finite producer lower budgets and row flags required"
            )
        norms = residual_budget.lower.double()
        valid = residual_budget.valid[:, None]
    scale, active = source_grid(source, group=geometry.group_size)
    proxy = scale.double().square() * 0.25 * active
    v = proxy @ gate.trace
    l = proxy.amax(-1) * gate.spectral
    bound = (
        1.0625 * (2 * v + 3 * gate.log_failure * l)
        + 17 * geometry.reduction_size * l / 2**32
    )
    if not torch.isfinite(bound).all() or not torch.isfinite(norms).all():
        raise ValueError("FP64 whole-row observation overflow")
    return Observation(scale, active, norms[:, None], bound[:, None], valid)


def encode(source, scale, *, generator=None, rounding="sr16", return_codes=False):
    """Quantize one bounded row batch on its already selected contained grid.

    Returned dequantized values retain the source storage dtype. This does not
    implement packed INT8 receiving/accumulation. Separate matching controls are
    needed for integer K partials and final stores. No clipping is performed.
    """
    if (
        rounding not in ("rne", "sr16")
        or source.ndim != 2
        or min(source.shape) < 1
        or scale.ndim != 2
        or min(scale.shape) < 1
        or scale.shape[0] != len(source)
        or scale.device != source.device
    ):
        raise ValueError(
            "known rounding and compatible nonempty source/scales required"
        )
    if (
        scale.dtype != torch.float32
        or not torch.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("positive finite FP32 scales required")
    groups = scale.shape[1]
    # Geometry is fixed to K256 for this initial numerical execution contract.
    if groups != (source.shape[1] + 255) // 256:
        raise ValueError("source scales must use K256 groups")
    group = 256
    padded = functional.pad(source.float(), (0, groups * group - source.shape[1]))
    values = padded.reshape(len(source), groups, group) / scale[..., None]
    if not torch.isfinite(values).all() or (values.abs() > 127).any():
        raise ValueError("contained INT8 source values required, without clipping")
    if rounding == "rne":
        codes = values.round()
    else:
        if generator is None:
            raise ValueError("explicit independent activation RNG required")
        lower = values.floor()
        threshold = ((values - lower) * 65536).round().to(torch.int32)
        random = torch.randint(
            0,
            65536,
            values.shape,
            generator=generator,
            device=source.device,
            dtype=torch.int32,
        )
        codes = lower + (random < threshold)
    reconstructed = (
        (codes * scale[..., None])
        .reshape(len(source), -1)[:, : source.shape[1]]
        .to(source.dtype)
    )
    if return_codes:
        return reconstructed, codes.to(torch.int8)
    return reconstructed
