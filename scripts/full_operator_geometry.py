"""Numerical full-operator controls, not outward-rounded spectral certificates."""

import math

import numpy as np


BUDGETS = (0.01, 0.02, 0.05)


def reconstruct_w8(weight):
    """One shared POT step per K256 group across the COMPLETE output domain."""
    result = np.empty_like(weight)
    exponents = []
    for first in range(0, weight.shape[1], 256):
        block = weight[:, first:first + 256]
        maximum = float(np.abs(block).max())
        if maximum == 0:
            exponent = 0
        else:
            exponent = math.frexp(maximum)[1] - 7
            if maximum > math.ldexp(127.0, exponent):
                exponent += 1
        step = math.ldexp(1.0, exponent)
        codes = np.rint(block / step)
        if np.abs(codes).max() > 127:
            raise ValueError("An unclipped signed eight-bit reconstruction is required")
        result[:, first:first + 256] = codes * step
        exponents.append(exponent)
    return result, exponents


def geometry(weight):
    """Keep every eigenvalue of the smaller Gram and rank-based source limits."""
    outputs, inputs = weight.shape
    source_gram = outputs >= inputs
    gram = weight.T @ weight if source_gram else weight @ weight.T
    if source_gram:
        column_sum = weight.sum(axis=0)
        centered = gram - np.outer(column_sum, column_sum) / outputs
        diagonal = np.diag(gram)
        gershgorin_lower = float((2 * diagonal - np.abs(gram).sum(axis=1)).min())
    else:
        row_mean = gram.mean(axis=1)
        centered = gram - row_mean[:, None] - row_mean[None, :] + gram.mean()
        gershgorin_lower = None
    spectra = {}
    metrics = {"shape": [outputs, inputs], "source_gershgorin_lower": gershgorin_lower}
    for name, matrix, rank_cap in (
        ("linear", gram, min(outputs, inputs)),
        ("centered", centered, min(outputs - 1, inputs)),
    ):
        eigenvalues = np.linalg.eigvalsh(matrix)
        largest = float(eigenvalues[-1])
        smallest = float(eigenvalues[0]) if rank_cap == inputs else 0.0
        resolved = rank_cap == inputs and smallest > largest * 1e-12
        condition = math.sqrt(largest / smallest) if resolved else None
        spectra[name] = eigenvalues
        metrics[name] = dict(
            rank_cap=rank_cap, source_lambda_min=smallest,
            lambda_max=largest, numerically_resolved_injective=resolved,
            condition=condition,
            source_relative_limits={str(eps): eps / condition if resolved else None
                                    for eps in BUDGETS},
            source_angle_degrees={
                str(eps): math.degrees(2 * math.atan(
                    eps / math.sqrt(4 - eps * eps) / condition
                )) if resolved else None for eps in BUDGETS
            },
        )
    return metrics, spectra
