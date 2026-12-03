"""Conservative positive FP32 references for a whole-row SR16 risk test.

Provided fixed-weight norm metadata is assumed to be a valid upper bound. This
module encloses its own scalar arithmetic; it does not certify weight preparation,
PRNG independence, receiving arithmetic, a target instruction or final quality.
"""

from dataclasses import dataclass

import numpy as np

from positive_fp32 import Upper, downward_budget
from pot_scale_bits import contained


TIGHT_LOG_UP = np.float32("6.931472301483154296875")


def constant(value):
    return Upper.exact(np.asarray(value, dtype=np.float32))


@dataclass(frozen=True)
class Prepared:
    frobenius: Upper
    maximum_frobenius: Upper
    spectral: Upper
    bias_coefficient: Upper
    reduction_size: int
    output_size: int
    group_size: int
    panel_width: int

    @classmethod
    def from_arrays(
        cls,
        frobenius,
        spectral,
        reduction_size,
        output_size,
        *,
        group_size=256,
        panel_width=128
    ):
        sizes = (reduction_size, output_size, group_size, panel_width)
        if (
            any(not isinstance(x, int) or isinstance(x, bool) or x < 1 for x in sizes)
            or reduction_size > 2**24
        ):
            raise ValueError("positive integer geometry with K<=2^24 required")
        groups = (reduction_size + group_size - 1) // group_size
        panels = (output_size + panel_width - 1) // panel_width
        f = np.asarray(frobenius)
        s = np.asarray(spectral)
        if (
            f.shape != (groups, panels)
            or s.shape != (panels,)
            or not np.isfinite(f).all()
            or not np.isfinite(s).all()
            or (f < 0).any()
            or (s < 0).any()
        ):
            raise ValueError(
                "finite nonnegative matching fixed-weight norm arrays required"
            )
        upper_f = Upper.metadata(f)
        return cls(
            upper_f,
            upper_f.maximum(axis=0),
            Upper.metadata(s),
            Upper.metadata(np.array(17 * reduction_size / 2**32, dtype=np.float64)),
            reduction_size,
            output_size,
            group_size,
            panel_width,
        )


@dataclass(frozen=True)
class Gate:
    trace: Upper
    spectral: Upper
    geometry: Prepared
    compact: bool

    @classmethod
    def prepare(cls, geometry, gate, *, compact=False):
        value = np.asarray(gate)
        if value.dtype != np.float32 or value.shape != (geometry.output_size,):
            raise ValueError(
                "one FP32 broadcast gate matching output coordinates required"
            )
        absolute = Upper.exact(np.abs(value))
        square = absolute.multiply(absolute)
        padding = (-len(value)) % geometry.panel_width
        squares = Upper(
            np.pad(square.value, (0, padding)),
            np.pad(square.valid, (0, padding), constant_values=True),
        )
        panels = Upper(
            squares.value.reshape(-1, geometry.panel_width),
            squares.valid.reshape(-1, geometry.panel_width),
        ).maximum(axis=1)
        trace = (
            geometry.maximum_frobenius.multiply(panels).sum(axis=0)
            if compact
            else geometry.frobenius.multiply(panels).sum(axis=1)
        )
        spectral = geometry.spectral.multiply(panels).sum(axis=0)
        return cls(trace, spectral, geometry, bool(compact))

    @property
    def metadata_values_per_row(self):
        return 2 if self.compact else len(self.trace.value) + 1


@dataclass(frozen=True)
class Observation:
    scales: np.ndarray
    active: np.ndarray
    proxy: np.ndarray
    trace: np.ndarray
    spectral: np.ndarray
    bound: np.ndarray
    budget: np.ndarray
    valid: np.ndarray
    selected: np.ndarray


def observe(
    source, gate, lower_norm, *, lower_valid=None, tolerance=0.05, logarithm="tight"
):
    """Use current POT range statistics, no receiving matrix product.

    Compact mode uses Fmax[p]=max_g F[g,p]. Its trace bound is
    sum_g(proxy[g])*sum_p(gate_max_squared[p]*Fmax[p]), so only two receiver
    coefficients are needed per row. This is a conservative relaxation of the
    weighted trace, not preservation of its original accepted set. Static
    preparation and current gate collapse remain separately priced work.
    """
    value = np.asarray(source)
    geometry = gate.geometry
    if (
        value.dtype != np.float32
        or value.ndim != 2
        or len(value) < 1
        or value.shape[1] != geometry.reduction_size
        or logarithm not in ("tight", "integer")
    ):
        raise ValueError("nonempty FP32 source rows and known log preset required")
    norm = np.asarray(lower_norm)
    if norm.dtype != np.float32 or norm.shape != (len(value),):
        raise ValueError("matching FP32 lower residual norms required")
    flags = (
        np.ones(len(value), dtype=bool)
        if lower_valid is None
        else np.asarray(lower_valid)
    )
    if flags.dtype != np.bool_ or flags.shape != norm.shape:
        raise ValueError("matching boolean lower-budget flags required")
    padded = np.pad(value, ((0, 0), (0, (-value.shape[1]) % geometry.group_size)))
    maximum = np.max(
        np.abs(padded.reshape(len(value), -1, geometry.group_size)), axis=-1
    )
    scales = contained(maximum)
    proxy, domain = scales.proxy()
    proxy_upper = Upper(proxy, domain & np.isfinite(value).all(axis=1)[:, None])
    if gate.compact:
        trace = proxy_upper.sum(axis=1).multiply(gate.trace)
    else:
        trace = proxy_upper.multiply(gate.trace).sum(axis=1)
    spectral = proxy_upper.maximum(axis=1).multiply(gate.spectral)
    multiplier = (
        constant(21)
        if logarithm == "integer"
        else constant(3).multiply(constant(TIGHT_LOG_UP))
    )
    ideal = constant(2).multiply(trace).add(multiplier.multiply(spectral))
    bound = (
        constant(17 / 16)
        .multiply(ideal)
        .add(geometry.bias_coefficient.multiply(spectral))
    )
    budget, budget_valid = downward_budget(tolerance, norm)
    valid = bound.valid & budget_valid & flags
    return Observation(
        scales.step,
        scales.active,
        proxy,
        trace.value,
        spectral.value,
        bound.value,
        budget,
        valid,
        valid & (bound.value <= budget),
    )
