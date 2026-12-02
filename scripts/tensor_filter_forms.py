"""Exact tensor-product correlation descriptors for numerical experiments.

Tensor products and multidimensional Winograd are established constructions.
A verified identity is not a quantization, buffer, throughput or energy proof.
Axis order follows NumPy C-order flattening throughout each descriptor.
"""

from dataclasses import dataclass
from math import prod

import numpy as np


@dataclass(frozen=True)
class TensorFilter:
    source: np.ndarray
    kernel: np.ndarray
    output: np.ndarray
    tile: tuple[int, ...]
    kernel_shape: tuple[int, ...]
    denominator: int = 1

    def __post_init__(self):
        if (
            not isinstance(self.tile, tuple)
            or not isinstance(self.kernel_shape, tuple)
            or not self.tile
            or len(self.tile) != len(self.kernel_shape)
            or any(
                type(n) is not int or n < 1 for n in (*self.tile, *self.kernel_shape)
            )
            or type(self.denominator) is not int
            or not 1 <= self.denominator <= np.iinfo(np.int64).max
        ):
            raise ValueError(
                "positive matching dimensions and integer denominator required"
            )
        for name in ("source", "kernel", "output"):
            value = np.asarray(getattr(self, name))
            if value.ndim != 2 or not value.size or value.dtype.kind not in "iu":
                raise ValueError("nonempty integer coefficient matrices required")
            if int(value.max()) > np.iinfo(np.int64).max:
                raise ValueError("coefficients must fit signed INT64")
            value = value.astype(np.int64, copy=True)
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        planes = len(self.source)
        if (
            self.source.shape != (planes, prod(self.extent))
            or self.kernel.shape != (planes, prod(self.kernel_shape))
            or self.output.shape != (planes, prod(self.tile))
        ):
            raise ValueError(
                "matrix shapes must match shared planes and flattened axes"
            )

    @property
    def extent(self):
        return tuple(t + k - 1 for t, k in zip(self.tile, self.kernel_shape))

    @property
    def planes(self):
        return len(self.source)

    def verify(self):
        """Check every input/kernel/output basis coefficient in signed INT64."""
        bound = self.planes
        for matrix in (self.source, self.kernel, self.output):
            bound *= max(1, abs(int(matrix.min())), abs(int(matrix.max())))
        if bound > np.iinfo(np.int64).max:
            raise ValueError("conservative contraction bound exceeds signed INT64")
        actual = np.einsum(
            "po,pk,pi->oki", self.output, self.kernel, self.source, optimize=True
        )
        expected = np.zeros_like(actual)
        for output in np.ndindex(*self.tile):
            for kernel in np.ndindex(*self.kernel_shape):
                location = tuple(i + j for i, j in zip(output, kernel))
                expected[
                    np.ravel_multi_index(output, self.tile),
                    np.ravel_multi_index(kernel, self.kernel_shape),
                    np.ravel_multi_index(location, self.extent),
                ] = self.denominator
        if not np.array_equal(actual, expected):
            raise ValueError("exact multidimensional correlation identity failed")
        return actual.size


def tensor_product(first: TensorFilter, second: TensorFilter) -> TensorFilter:
    """Append second's axes; all denominators remain in the output transform."""
    # Python integer products are checked before NumPy can wrap coefficients.
    for name in ("source", "kernel", "output"):
        a, b = getattr(first, name), getattr(second, name)
        bound = max(abs(int(a.min())), abs(int(a.max()))) * max(
            abs(int(b.min())), abs(int(b.max()))
        )
        if bound > np.iinfo(np.int64).max:
            raise ValueError("tensor-product coefficient exceeds signed INT64")
    return TensorFilter(
        *(
            np.kron(getattr(first, name), getattr(second, name))
            for name in ("source", "kernel", "output")
        ),
        tile=first.tile + second.tile,
        kernel_shape=first.kernel_shape + second.kernel_shape,
        denominator=first.denominator * second.denominator
    )


def axis_f2() -> TensorFilter:
    """Established F(2,3) axis with integer weights and output divisor two."""
    return TensorFilter(
        source=np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]]),
        kernel=np.array([[2, 0, 0], [1, 1, 1], [1, -1, 1], [0, 0, 2]]),
        output=np.array([[1, 0], [1, 1], [1, -1], [0, -1]]),
        tile=(2,),
        kernel_shape=(3,),
        denominator=2,
    )


def lift_spatial(forms) -> TensorFilter:
    """Adapt an existing square 2D BilinearForms descriptor without rescaling."""
    return TensorFilter(
        forms.source,
        forms.kernel,
        forms.output,
        (forms.tile, forms.tile),
        (forms.kernel_size, forms.kernel_size),
        forms.denominator,
    )
