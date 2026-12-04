"""Known zero-aware Haar inverse as a bounded vector-operation reference.

Compile from row-presence bits only, without coefficient values or products.
Each2x2 cell removes structural-zero arithmetic and reuses equal expressions
locally. Signed aliases represent wiring, not a free floating-point ALU.
Explicit half operations retain the original arithmetic ordering. This is a
research operation graph, not RTL, an ISA or a target timing/energy claim.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class Operation:
    kind: str
    left: int
    right: int = 0


@dataclass(frozen=True)
class InverseProgram:
    size: int
    mask: int
    operations: tuple[Operation, ...]
    outputs: tuple[int, ...]
    fold_normalization: bool = False

    @property
    def adds(self):
        return sum(op.kind == "add" for op in self.operations)

    @property
    def halves(self):
        return sum(op.kind == "half" for op in self.operations)

    @property
    def register_upper_bound(self):
        # Retaining every intermediate is a constructive, deliberately loose
        # allocation. Output aliases can stream from these registers.
        return self.size**2 + len(self.operations)


def normalization_depths(size):
    """Per-coefficient inverse power-of-two denominator, in stored row order."""
    if size not in (2, 4, 8):
        raise ValueError("a bounded Haar size required")
    depth = np.zeros((size, size), np.int16)
    for level in range(size.bit_length() - 1):
        extent = size >> level
        depth[:extent, :extent] += 1
    return depth


@lru_cache(maxsize=2048)
def compile_inverse(size, mask, fold_normalization=False):
    if size not in (2, 4, 8) or type(mask) is not int or not 0 <= mask < 1 << size**2:
        raise ValueError("a bounded Haar size and its row-presence bitmap required")
    count = size**2
    grid = [
        [i * size + j + 1 if mask & (1 << (i * size + j)) else 0 for j in range(size)]
        for i in range(size)
    ]
    operations = []

    def emit(kind, left, right, cache):
        key = (kind, left, right)
        if key not in cache:
            operations.append(Operation(kind, left, right))
            cache[key] = count + len(operations)
        return cache[key]

    def add(left, right, cache):
        if not left:
            return right
        if not right:
            return left
        if left == -right:
            return 0
        # Addition is commutative and RNE is sign-symmetric for finite values.
        # Canonical signed aliases can change zero signs, which are reported
        # separately in numerical experiments rather than called bit identity.
        left, right = sorted((left, right), key=lambda x: (abs(x), x))
        sign = -1 if left < 0 else 1
        return sign * emit("add", sign * left, sign * right, cache)

    def half(value, cache):
        if fold_normalization:
            return value
        if not value:
            return 0
        return (-1 if value < 0 else 1) * emit("half", abs(value), 0, cache)

    for level in range(1, size.bit_length()):
        extent = 1 << level
        middle = extent // 2
        target = [row.copy() for row in grid]
        for i in range(middle):
            for j in range(middle):
                cache = {}  # No unpriced cross-cell common-expression cache.
                a, b = grid[i][j], grid[i][j + middle]
                c, d = grid[i + middle][j], grid[i + middle][j + middle]
                t0, t1 = add(a, b, cache), add(a, -b, cache)
                t2, t3 = add(c, d, cache), add(c, -d, cache)
                target[2 * i][2 * j] = half(add(t0, t2, cache), cache)
                target[2 * i][2 * j + 1] = half(add(t1, t3, cache), cache)
                target[2 * i + 1][2 * j] = half(add(t0, -t2, cache), cache)
                target[2 * i + 1][2 * j + 1] = half(add(t1, -t3, cache), cache)
        grid = target
    return InverseProgram(
        size,
        mask,
        tuple(operations),
        tuple(x for row in grid for x in row),
        fold_normalization,
    )


def evaluate(program, coefficients, *, require_normal=False):
    """Evaluate supplied vectors, already pre-scaled for a folded program.

    Folded inputs must include2**(-normalization_depths), preferably in the
    existing matrix-partial scale. This routine does not silently rescale them.
    Numerical normal-domain diagnostics are reference checks, not a cheap
    proposed runtime hardware test or a universal bit-preservation theorem.
    """
    source = np.asarray(coefficients)
    size = program.size
    if (
        source.dtype != np.float32
        or source.ndim != 3
        or source.shape[:2] != (size, size)
    ):
        raise ValueError("FP32 square spatial coefficient vectors required")
    if not np.isfinite(source).all():
        raise ValueError("finite coefficients required")
    if require_normal and np.any(
        (source != 0) & (np.abs(source) < np.finfo(np.float32).tiny)
    ):
        raise ValueError("subnormal coefficient outside the checked domain")
    rows = source.reshape(size**2, -1)
    active = np.array([bool(program.mask & (1 << i)) for i in range(size**2)])
    if np.any(rows[~active] != 0):
        raise ValueError("omitted coefficient rows must actually be zero")
    registers = [np.zeros(rows.shape[1], np.float32), *rows]

    def get(signal):
        return registers[signal] if signal >= 0 else -registers[-signal]

    for operation in program.operations:
        left = get(operation.left)
        value = (
            left + get(operation.right)
            if operation.kind == "add"
            else left * np.float32(0.5)
        )
        if not np.isfinite(value).all():
            raise ValueError("nonfinite inverse intermediate")
        if require_normal and np.any(
            (value != 0) & (np.abs(value) < np.finfo(np.float32).tiny)
        ):
            raise ValueError(
                "subnormal inverse intermediate outside the checked domain"
            )
        registers.append(value)
    return np.stack([get(signal) for signal in program.outputs]).reshape(source.shape)
