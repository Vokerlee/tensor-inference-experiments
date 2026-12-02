"""Exact coefficient descriptors for small nonseparable bilinear filters.

Input/kernel forms are integer numerators; output forms share one denominator.
Verification checks the complete valid-correlation tensor without float math.
"""

from dataclasses import dataclass
from math import isqrt

import numpy as np


def integer_matrix(value):
    array = np.asarray(value)
    if array.ndim != 2 or array.dtype.kind not in "iu" or min(array.shape) < 1:
        raise ValueError("nonempty integer coefficient matrix required")
    if array.dtype.kind == "u" and int(array.max()) > np.iinfo(np.int64).max:
        raise ValueError("coefficient outside signed INT64 domain")
    result = array.astype(np.int64, copy=True)
    result.setflags(write=False)
    return result


def square_extent(count):
    extent = isqrt(count)
    if extent * extent != count:
        raise ValueError("flattened square spatial forms required")
    return extent


@dataclass(frozen=True)
class BilinearForms:
    source: np.ndarray
    kernel: np.ndarray
    output: np.ndarray
    denominator: int = 1

    def __post_init__(self):
        for name in ("source", "kernel", "output"):
            object.__setattr__(self, name, integer_matrix(getattr(self, name)))
        if (
            type(self.denominator) is not int
            or not 1 <= self.denominator <= np.iinfo(np.int64).max
            or len(
                {matrix.shape[0] for matrix in (self.source, self.kernel, self.output)}
            )
            != 1
            or self.tile != self.extent - self.kernel_size + 1
        ):
            raise ValueError(
                "matching valid-filter forms and positive denominator required"
            )

    @property
    def products(self):
        return self.source.shape[0]

    @property
    def extent(self):
        return square_extent(self.source.shape[1])

    @property
    def kernel_size(self):
        return square_extent(self.kernel.shape[1])

    @property
    def tile(self):
        return square_extent(self.output.shape[1])

    def verify(self):
        maximum = self.products
        for matrix in (self.source, self.kernel, self.output):
            maximum *= max(1, max(abs(int(value)) for value in matrix.flat))
        if maximum > np.iinfo(np.int64).max:
            raise ValueError("exact coefficient audit would exceed INT64")
        actual = np.einsum(
            "po,pk,pi->oki", self.output, self.kernel, self.source, optimize=True
        )
        expected = np.zeros_like(actual)
        for y in range(self.tile):
            for x in range(self.tile):
                for r in range(self.kernel_size):
                    for s in range(self.kernel_size):
                        expected[
                            y * self.tile + x,
                            r * self.kernel_size + s,
                            (y + r) * self.extent + x + s,
                        ] = self.denominator
        if not np.array_equal(actual, expected):
            raise ValueError("exact complete valid-correlation identity failed")
        return actual.size

    def torch(self, *, dtype, device="cpu"):
        import torch

        source, kernel, output = (
            torch.tensor(matrix.copy(), dtype=dtype, device=device)
            for matrix in (self.source, self.kernel, self.output)
        )
        return source, kernel, output / self.denominator

    def metadata(self):
        return {
            "exact_identity_entries": self.verify(),
            "real_products": self.products,
            "source_extent": self.extent,
            "output_tile": self.tile,
            "output_denominator": self.denominator,
            "forms": {
                name: getattr(self, name).tolist()
                for name in ("source", "kernel", "output")
            },
            "nonzero_coefficients": {
                name: int(np.count_nonzero(getattr(self, name)))
                for name in ("source", "kernel", "output")
            },
            "scope": "Flat coefficient counts before sharing common subexpressions; no hardware cycle or energy model",
        }
