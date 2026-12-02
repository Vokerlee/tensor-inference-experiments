"""Prospective pre-product risk bounds for independently rounded activations.

Only fixed weights prepare geometry. A live decision uses source-step statistics,
a current residual gate and known carried-residual norms. Hsu et al. (2012) give
established quadratic-tail theory; this module is a numerical research reference,
not an outward-rounded certificate for a device, PRNG or whole-network output.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ProjectionGeometry:
    """Squared norms for fixed weight[K,N], grouped over K and output panels."""

    panel_frobenius_squared: np.ndarray
    panel_spectral_squared_upper: np.ndarray
    reduction_size: int
    output_size: int
    group_size: int
    panel_width: int


@dataclass(frozen=True)
class CurrentGate:
    """Per-invocation gate coefficients, shared over all current source rows."""

    trace_coefficients: np.ndarray
    spectral_coefficients: np.ndarray
    log_panel_failure: float
    reduction_size: int


@dataclass(frozen=True)
class RiskBounds:
    """All quantities refer to squared Euclidean norms before output stores."""

    trace_upper: np.ndarray
    spectral_upper: np.ndarray
    ideal_squared: np.ndarray
    finite_squared: np.ndarray
    bias_squared_upper: np.ndarray


def _positive_integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _finite(values, name, *, ndim, nonnegative=False):
    if np.iscomplexobj(values):
        raise ValueError(f"{name} must be real-valued")
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != ndim or not result.size or not np.isfinite(result).all():
        raise ValueError(f"{name} must be nonempty, finite and have rank {ndim}")
    if nonnegative and np.any(result < 0):
        raise ValueError(f"{name} must be nonnegative")
    return result


def prepare_geometry(weight, *, group_size=256, panel_width=128):
    """Offline fixed-weight norms; Gram products never enter a live decision.

    Uses a standard absolute Gram row-sum bound per output panel. FP64 error
    allowances cover the preparatory dot products and positive reductions;
    scalar evaluation/storage on actual target hardware still needs a contract.
    Supply the fixed dequantized W8 weight model if that is the reference.
    """
    _positive_integer(group_size, "group size")
    _positive_integer(panel_width, "panel width")
    weight = _finite(weight, "weight", ndim=2)
    k, n = weight.shape
    groups = (k + group_size - 1) // group_size
    panels = (n + panel_width - 1) // panel_width
    frobenius = np.empty((groups, panels))
    spectral = np.empty(panels)
    u = np.finfo(np.float64).eps / 2
    for panel, left in enumerate(range(0, n, panel_width)):
        part = weight[:, left : left + panel_width]
        magnitude = np.abs(part)
        gram = part.T @ part
        gamma_k = k * u / (1 - k * u)
        gamma_n = part.shape[1] * u / (1 - part.shape[1] * u)
        error_rows = magnitude.T @ magnitude.sum(axis=1)
        bound = (
            np.abs(gram).sum(axis=1).max()
            + gamma_k * error_rows.max() * (1 + gamma_k + gamma_n)
        ) * (1 + 4 * gamma_n)
        spectral[panel] = np.nextafter(bound, np.inf) if bound else 0
        for group, start in enumerate(range(0, k, group_size)):
            squared = np.square(part[start : start + group_size]).sum()
            count = part[start : start + group_size].size
            gamma = (count + 1) * u / (1 - (count + 1) * u)
            frobenius[group, panel] = (
                np.nextafter(squared * (1 + 4 * gamma), np.inf) if squared else 0
            )
    if not np.isfinite(spectral).all() or not np.isfinite(frobenius).all():
        raise ValueError("fixed-weight FP64 norm preparation overflow")
    return ProjectionGeometry(frobenius, spectral, k, n, group_size, panel_width)


def current_gate(geometry, gate, *, alpha=2.0**-10):
    """Collapse current gate information once; alpha covers a whole output row.

    Dividing alpha among disjoint output panels supports a union bound without
    assuming rounding errors of different output panels are independent.
    """
    gate = _finite(gate, "gate", ndim=1)
    if gate.shape != (geometry.output_size,):
        raise ValueError("gate must cover the fixed output coordinates")
    if (
        not isinstance(alpha, (int, float))
        or isinstance(alpha, bool)
        or not 0 < alpha < 1
    ):
        raise ValueError("alpha must be strictly between zero and one")
    maxima = np.array(
        [
            np.square(gate[left : left + geometry.panel_width]).max()
            for left in range(0, len(gate), geometry.panel_width)
        ]
    )
    trace = geometry.panel_frobenius_squared * maxima
    spectral = geometry.panel_spectral_squared_upper * maxima
    if not np.isfinite(trace).all() or not np.isfinite(spectral).all():
        raise ValueError("current-gate FP64 coefficient overflow")
    return CurrentGate(
        trace, spectral, math.log(len(maxima) / alpha), geometry.reduction_size
    )


def rounding_proxy(steps, active):
    """Independent stochastic error with interval width step has proxy step²/4.

    A zero source group has no noise even if its conventional stored scale is1.
    Steps must already cover the source values without clipping. Active source
    membership and independent RNG are caller obligations, not inferred here.
    """
    steps = _finite(steps, "steps", ndim=2, nonnegative=True)
    active = np.asarray(active)
    if active.dtype != np.bool_ or active.shape != steps.shape or np.any(steps <= 0):
        raise ValueError("positive steps and matching boolean active groups required")
    result = np.square(steps) * 0.25 * active
    if not np.isfinite(result).all():
        raise ValueError("source-proxy FP64 overflow")
    return result


def estimate(proxy, gate, *, random_bits=16):
    """Scalar/vector-only pre-product bound for each current row/output panel.

    V bounds the quadratic-form trace, L its spectral norm. Q=2V+3Lt follows
    from the known quadratic-tail bound and Young's inequality. Finite nearest
    probability thresholds add a conservative mean-bias allowance with fixed
    Young parameter1/16. Ideal independent uniform random bits are assumed.
    """
    _positive_integer(random_bits, "random bits")
    if random_bits > 52:
        raise ValueError("the FP64 reference supports at most52 threshold bits")
    proxy = _finite(proxy, "source proxy", ndim=2, nonnegative=True)
    if proxy.shape[1] != gate.trace_coefficients.shape[0]:
        raise ValueError("source K groups must match fixed geometry")
    v = proxy @ gate.trace_coefficients
    l = proxy.max(axis=1)[:, None] * gate.spectral_coefficients
    ideal = 2 * v + 3 * gate.log_panel_failure * l
    bias = gate.reduction_size * l / 2.0 ** (2 * random_bits)
    finite = 1.0625 * ideal + 17 * bias
    if not np.isfinite(finite).all():
        raise ValueError("FP64 risk estimate overflow")
    return RiskBounds(v, l, ideal, finite, bias)


def deterministic_bound(source_error_squared, gate):
    """Established norm bound for an actual RNE source error, without RNG.

    Source-error norms can be reduced while quantizing, before the receiving
    product. The budget denominator is the known residual, not an unknown output.
    """
    error = _finite(
        source_error_squared, "source error squared norms", ndim=1, nonnegative=True
    )
    result = error[:, None] * gate.spectral_coefficients
    if not np.isfinite(result).all():
        raise ValueError("FP64 deterministic norm estimate overflow")
    return result


def accept(bounds, residual_panel_squared, tolerance):
    """Budget against the known carried residual, never an unknown GEMM output."""
    residual = _finite(
        residual_panel_squared, "residual panel norms", ndim=2, nonnegative=True
    )
    if residual.shape != bounds.finite_squared.shape:
        raise ValueError("residual norms must match current rows/output panels")
    if (
        not isinstance(tolerance, (int, float))
        or isinstance(tolerance, bool)
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("tolerance must be finite and nonnegative")
    budget = tolerance**2 * residual
    if not np.isfinite(budget).all():
        raise ValueError("FP64 residual budget overflow")
    return bounds.finite_squared <= budget
