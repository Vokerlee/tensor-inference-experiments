"""Known Meng complex F4 transform and conjugate orbits, not a new identity.

Sixteen real products and ten complex products use46 real Karatsuba dots.
The complex coefficients below are fixed linear operations, not a proposal
for a complex-valued matrix multiplier or a free hardware transform.
"""

import torch

from winograd_reference import Transforms


def scheme(*, dtype=torch.complex64, device="cpu"):
    if dtype not in (torch.complex64, torch.complex128):
        raise ValueError("a complex numerical reference dtype is required")
    return Transforms(
        input=torch.tensor(
            [
                [1, 0, 0, 0, -1, 0],
                [0, 1, 1, 1, 1, 0],
                [0, -1, 1, -1, 1, 0],
                [0, -1j, -1, 1j, 1, 0],
                [0, 1j, -1, -1j, 1, 0],
                [0, -1, 0, 0, 0, 1],
            ],
            dtype=dtype,
            device=device,
        ),
        weight=torch.tensor(
            [
                [1, 0, 0],
                [0.25, 0.25, 0.25],
                [0.25, -0.25, 0.25],
                [0.25, 0.25j, -0.25],
                [0.25, -0.25j, -0.25],
                [0, 0, 1],
            ],
            dtype=dtype,
            device=device,
        ),
        output=torch.tensor(
            [
                [1, 1, 1, 1, 1, 0],
                [0, 1, -1, 1j, -1j, 0],
                [0, 1, 1, -1, -1, 0],
                [0, 1, -1, -1j, 1j, 1],
            ],
            dtype=dtype,
            device=device,
        ),
    )


def conjugate_index(index):
    if index not in range(6):
        raise ValueError("one of the six transform coordinates is required")
    return 4 if index == 3 else 3 if index == 4 else index


def orbits():
    result, seen = [], set()
    for i in range(6):
        for j in range(6):
            if (i, j) in seen:
                continue
            pair = conjugate_index(i), conjugate_index(j)
            seen.update(((i, j), pair))
            result.append((i, j, pair))
    return tuple(result)


ORBITS = orbits()
