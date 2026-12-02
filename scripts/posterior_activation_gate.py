"""Local activation-error bounds from a completed low-precision output.

Static receiving-weight preparation may form a Gram matrix. Online observation
uses only vector reductions: it never multiplies an error matrix by weights.
The reference evaluates real-arithmetic bounds in FP64; it is not an outward-
rounded certificate for an arbitrary device's floating-point execution.
"""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class WindowBounds:
    absolute: torch.Tensor
    relative: torch.Tensor
    output_norm: torch.Tensor


def _matrix(values, name):
    if (
        not isinstance(values, torch.Tensor)
        or values.ndim != 2
        or min(values.shape) < 1
        or not values.is_floating_point()
        or not torch.isfinite(values).all()
    ):
        raise ValueError(f"{name} must be a nonempty finite floating-point matrix")


def prepare_norms(weight, *, spectral_oracle=False):
    """Prepare immutable-weight bounds for one physical output window.

    Gram-Gershgorin, Frobenius and induced-norm bounds are standard mathematics.
    `spectral_oracle` exposes a tighter diagnostic eigenvalue, not a cheap online
    statistic or a rigorously upward-rounded spectral bound.
    """
    _matrix(weight, "weight")
    if weight.shape[1] > 128:
        raise ValueError("prepare each physical output window of at most 128 columns")
    value = weight.double()
    magnitude = value.abs()
    gram = value.T @ value
    result = {
        "frobenius": float(torch.linalg.vector_norm(value)),
        "induced": math.sqrt(float(magnitude.sum(0).max() * magnitude.sum(1).max())),
        "gram_gershgorin": math.sqrt(float(gram.abs().sum(1).max())),
    }
    if spectral_oracle:
        result["spectral_oracle"] = math.sqrt(
            max(0.0, float(torch.linalg.eigvalsh(gram)[-1]))
        )
    if any(not math.isfinite(number) for number in result.values()):
        raise ValueError("prepared FP64 norm overflow")
    return result


def source_error_norms(source, approximation):
    """One residual L2 reduction per source row, shareable across N windows."""
    _matrix(source, "source")
    _matrix(approximation, "approximation")
    if source.shape != approximation.shape or source.device != approximation.device:
        raise ValueError("source and approximation must have matching shapes/devices")
    result = torch.linalg.vector_norm(source.double() - approximation.double(), dim=1)
    if not torch.isfinite(result).all():
        raise ValueError("source residual norm overflow")
    return result


def observe(error_norm, weight_norm, low_output, *, arithmetic_allowance=0.0):
    """Bound ||(A-Aq)W|| / ||AW|| using the actual completed AqW output.

    The denominator is bounded from below by ||AqW|| - Delta. If this lower
    bound is not positive, a nonzero-error result cannot be certified. Exact
    equality (Delta=0) is accepted even when both outputs are zero.
    `arithmetic_allowance` must independently bound the absolute combined
    numerical error if a finite-precision rather than real-product claim is made.
    """
    _matrix(low_output, "low output")
    if low_output.shape[1] > 128:
        raise ValueError("one physical output window of at most 128 columns required")
    if (
        not isinstance(error_norm, torch.Tensor)
        or error_norm.shape != low_output.shape[:1]
        or error_norm.device != low_output.device
        or not error_norm.is_floating_point()
        or not torch.isfinite(error_norm).all()
        or (error_norm < 0).any()
    ):
        raise ValueError("matching finite nonnegative row error norms required")
    for value in (weight_norm, arithmetic_allowance):
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(
                "finite nonnegative scalar norm and arithmetic allowance required"
            )
    absolute = error_norm.double() * weight_norm + arithmetic_allowance
    output_norm = torch.linalg.vector_norm(low_output.double(), dim=1)
    if not torch.isfinite(absolute).all() or not torch.isfinite(output_norm).all():
        raise ValueError("FP64 observation overflow")
    denominator = output_norm - absolute
    relative = torch.where(denominator > 0, absolute / denominator, torch.inf)
    relative = torch.where(absolute == 0, 0.0, relative)
    return WindowBounds(absolute, relative, output_norm)


def accept(bounds, tolerance):
    """Select complete row/N-window products under a specified local tolerance."""
    if (
        not isinstance(tolerance, (int, float))
        or isinstance(tolerance, bool)
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError("finite nonnegative local tolerance required")
    return bounds.relative <= tolerance
