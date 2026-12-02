"""Ordered FP32 linear sums with explicit intermediate storage events.

This numerical experiment materializes contributions and saved states. It is
not a bounded-memory implementation or a hardware schedule. Storage formats
are established controls; model-specific producers live in separate modules.
"""

from dataclasses import dataclass

import numpy as np

from retained_state_formats import PackedState, decode, encode, error_energy


@dataclass(frozen=True)
class RetainedEvent:
    term: int
    output: int
    state: PackedState
    squared_error: np.ndarray


@dataclass(frozen=True)
class SumResult:
    values: np.ndarray
    events: tuple[RetainedEvent, ...]
    scalar_multiplications: int
    scalar_additions: int

    @property
    def code_write_bytes(self):
        return sum(event.state.codes.nbytes for event in self.events)

    @property
    def header_write_bytes(self):
        return sum(event.state.exponents.nbytes for event in self.events)

    @property
    def valid_fp32_write_bytes(self):
        """Unpadded FP32 bytes for exactly the same intermediate store events."""
        return sum(event.state.source_bytes for event in self.events)


def accumulate(contributions, coefficients, format="scaled-int16", *, group=128):
    """Compute coefficient-weighted sums, storing only before a future update.

    `contributions` is finite FP32 [terms,...,channels], and `coefficients` is
    finite FP32 [outputs,terms]. Return [outputs,...,channels]. Each term/output
    update multiplies then adds in FP32. Zero coefficients cause no update;
    an output's final contribution causes no quantized intermediate store.
    FP32 follows the same explicit packing events as other formats, with tail
    padding counted separately from valid FP32 bytes. All event arrays are kept
    for auditing, not offered as a memory-efficient runtime implementation.
    """
    if (
        not isinstance(contributions, np.ndarray)
        or contributions.dtype != np.float32
        or contributions.ndim < 2
        or min(contributions.shape) < 1
        or not isinstance(coefficients, np.ndarray)
        or coefficients.dtype != np.float32
        or coefficients.ndim != 2
        or coefficients.shape[0] < 1
        or coefficients.shape[1] != contributions.shape[0]
        or not np.isfinite(contributions).all()
        or not np.isfinite(coefficients).all()
    ):
        raise ValueError(
            "finite nonempty FP32 contributions and matching output coefficients required"
        )
    # Validate the storage contract even if an output has no intermediate event.
    encode(np.zeros((1, contributions.shape[-1]), np.float32), format, group=group)
    terms = coefficients.shape[1]
    active = coefficients != 0
    final = np.where(active, np.arange(terms), -1).max(axis=1)
    values = np.zeros((coefficients.shape[0], *contributions.shape[1:]), np.float32)
    events = []
    updates = 0
    for term in range(terms):
        for output in np.flatnonzero(active[:, term]):
            with np.errstate(over="ignore", invalid="ignore"):
                contribution = np.multiply(
                    contributions[term], coefficients[output, term], dtype=np.float32
                )
                values[output] = np.add(values[output], contribution, dtype=np.float32)
            if not np.isfinite(values[output]).all():
                raise ValueError("nonfinite FP32 linear update; no hidden fallback")
            updates += 1
            if term != final[output]:
                state = encode(values[output], format, group=group)
                events.append(
                    RetainedEvent(
                        term, int(output), state, error_energy(values[output], state)
                    )
                )
                values[output] = decode(state)
    scalars = contributions[0].size * updates
    return SumResult(values, tuple(events), scalars, scalars)
