"""Known real F(4,3) construction with a quadratic CRT factor.

M=x(x-1)(x+1)(x²+1)=x^5-x plus the infinity pseudo-point. A local
F(2,2) realizes the quadratic factor with three real products. The resulting
7x7 tensor product uses49 products; conjugate-reuse46 is a stronger distinct
comparison. This is not a new identity or a quantization algorithm.
"""

import torch

from winograd_reference import Transforms, transforms

METHODS = ("classic-f4", "quadratic-f4")


def scheme(method, *, dtype=torch.float32, device="cpu"):
    if method == "classic-f4":
        return transforms(4, dtype=dtype, device=device)
    if method != "quadratic-f4":
        raise ValueError("a declared classic or quadratic F4 construction is required")
    return Transforms(
        input=torch.tensor(
            [
                [1, 0, 0, 0, -1, 0],
                [0, 0.25, 0.25, 0.25, 0.25, 0],
                [0, -0.25, 0.25, -0.25, 0.25, 0],
                [0, 0.5, 0.5, -0.5, -0.5, 0],
                [0, 0.5, 0, -0.5, 0, 0],
                [0, -0.5, 0.5, 0.5, -0.5, 0],
                [0, -1, 0, 0, 0, 1],
            ],
            dtype=dtype,
            device=device,
        ),
        weight=torch.tensor(
            [
                [1, 0, 0],
                [1, 1, 1],
                [1, -1, 1],
                [-1, 0, 1],
                [1, 1, -1],
                [0, 1, 0],
                [0, 0, 1],
            ],
            dtype=dtype,
            device=device,
        ),
        output=torch.tensor(
            [
                [1, 1, 1, 1, 1, 0, 0],
                [0, 1, -1, 0, 1, 1, 0],
                [0, 1, 1, -1, -1, 0, 0],
                [0, 1, -1, 0, -1, -1, 1],
            ],
            dtype=dtype,
            device=device,
        ),
    )


def linear_graph_counts(method):
    """Direct separable nonzero-dot graph, before any stronger CSE or fusion."""
    maps = scheme(method, dtype=torch.float64)

    def row_counts(matrix):
        return (
            int(((matrix != 0).sum(dim=1) - 1).clamp(min=0).sum()),
            int(((matrix != 0) & (matrix.abs() != 1)).sum()),
        )

    input_add, input_scale = row_counts(maps.input)
    inverse_add, inverse_scale = row_counts(maps.output)
    return dict(
        input_scalar_additions_per_channel_region=(6 + maps.rank) * input_add,
        input_constant_products_per_channel_region=(6 + maps.rank) * input_scale,
        inverse_scalar_additions_per_output_region=(maps.rank + 4) * inverse_add,
        inverse_constant_products_per_output_region=(maps.rank + 4) * inverse_scale,
    )
