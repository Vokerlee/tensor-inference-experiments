"""Prepared source metrics and numerical candidate search for exact witnesses."""

import math

import numpy as np

from diagonal_metric_certificate import aligned_weight_codes, exact_witness, quantize_witness


METRICS = ("plain", "group256", "coordinate")


def metric_diagonal(gram, kind):
    diagonal = np.diag(gram).copy()
    if (diagonal <= 0).any():
        raise ValueError("Positive column energies required for this comparison")
    if kind == "plain":
        return np.ones(len(diagonal)), 0
    if kind == "coordinate":
        return diagonal, len(diagonal)
    if kind != "group256":
        raise ValueError("Unknown metric")
    for first in range(0, len(diagonal), 256):
        diagonal[first:first + 256] = diagonal[first:first + 256].mean()
    return diagonal, (len(diagonal) + 255) // 256


def profile(weight, exponents):
    gram = weight.T @ weight
    results, arrays = {}, {}
    for kind in METRICS:
        diagonal, count = metric_diagonal(gram, kind)
        inverse_root = 1 / np.sqrt(diagonal)
        normalized = gram * inverse_root[:, None] * inverse_root[None, :]
        spectrum = np.linalg.eigvalsh(normalized)
        if spectrum[0] <= 0:
            raise ValueError("Numerically positive full-source Gram required for candidate search")
        condition = math.sqrt(float(spectrum[-1] / spectrum[0]))
        results[kind] = dict(
            condition=condition, source_lambda_min=float(spectrum[0]),
            source_lambda_max=float(spectrum[-1]), coefficient_count=count,
            research_coefficient_bytes=count * 8,
            additional_weighted_products_per_source_pair=(
                0 if kind == "plain" else 3 * count if kind == "group256"
                else 2 * weight.shape[1]
            ),
            weighted_source_relative_limits={str(eps): eps / condition for eps in (0.01, 0.02, 0.05)},
        )
        arrays[kind + "_diagonal"] = diagonal
        arrays[kind + "_spectrum"] = spectrum
    inverse = np.linalg.inv(gram)
    residual = float(np.linalg.norm(gram @ inverse - np.eye(len(gram)), ord=np.inf))
    invariant = np.diag(gram) * np.diag(inverse)
    index = int(np.argmax(invariant))
    vector, exponent = quantize_witness(inverse[:, index])
    integers, weight_exponent = aligned_weight_codes(weight, exponents)
    certificate, products = exact_witness(integers, weight_exponent, vector, exponent, index)
    arrays.update(inverse_h_diagnostic=invariant, witness_products=products)
    results.update(inverse_residual_infinity=residual,
                   inverse_backward_residual=residual / (np.linalg.norm(gram, ord=np.inf) * np.linalg.norm(inverse, ord=np.inf) + 1),
                   exact_certificate=certificate)
    return results, arrays
