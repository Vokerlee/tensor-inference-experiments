"""Shared-kernel F4-to-F2 product reconstruction, with explicit rounding loss.

Numerical research reference. Canonical kernel evaluations and normalization
in the inverse differ from historical Winograd arithmetic implementations.
No exact quantized-output, hardware schedule or energy guarantee is implied.
"""

import numpy as np

from array_evidence_audit import round_bf16


B2 = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], dtype=np.float64)
B4 = np.array([[4, 0, -5, 0, 1, 0], [0, -4, -4, 1, 1, 0],
               [0, 4, -4, -1, 1, 0], [0, -2, -1, 2, 1, 0],
               [0, 2, -1, -2, 1, 0], [0, 4, 0, -5, 0, 1]], dtype=np.float64)
G4 = np.array([[1, 0, 0], [1, 1, 1], [1, -1, 1], [1, 2, 4],
               [1, -2, 4], [0, 0, 1]], dtype=np.float64)
COMMON = (0, 1, 2, 5)
A = np.array([4, -4, -4, 4], dtype=np.float64)
B = -A / 4
O2 = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], dtype=np.float64) * np.array([1, 0.5, 0.5, 1])
O4 = np.array([[1, 1, 1, 1, 1, 0], [0, 1, -1, 2, -2, 0],
               [0, 1, 1, 4, 4, 0], [0, 1, -1, 8, -8, 1]], dtype=np.float64) * np.array([0.25, -1/6, -1/6, 1/24, 1/24, 1])


def pot(values, axis):
    maximum = np.max(np.abs(values), axis=axis, keepdims=True)
    exponent = np.frexp(maximum)[1] - 7
    exponent += maximum > 127 * np.ldexp(np.ones_like(maximum), exponent)
    step = np.where(maximum == 0, 1.0, np.ldexp(np.ones_like(maximum), exponent))
    codes = np.rint(values / step)
    assert np.abs(codes).max(initial=0) <= 127
    return codes * step


def products(sources, weight, mode):
    """K128/N128 grouped numerical reference; shared prepared right operand."""
    left = np.concatenate(sources)
    result = np.zeros((len(left), weight.shape[1]))
    for k in range(0, weight.shape[0], 128):
        value = left[:, k:k + 128]
        if mode == 'bf16':
            value = round_bf16(value.astype(np.float32)).astype(np.float64)
        elif mode == 'int8':
            value = pot(value, 1)
        elif mode != 'real':
            raise ValueError('unsupported numerical mode')
        for n in range(0, weight.shape[1], 128):
            rhs = weight[k:k + 128, n:n + 128]
            if mode == 'bf16':
                rhs = round_bf16(rhs.astype(np.float32)).astype(np.float64)
            elif mode == 'int8':
                rhs = pot(rhs, None)
            result[:, n:n + 128] += value @ rhs
    assert np.isfinite(result).all()
    return np.split(result, len(sources))


def transform(source, row, column):
    """Ordered FP64 first-axis sums, then second-axis sums, including zeros."""
    partial = np.zeros_like(source[..., 0, :], dtype=np.float64)
    for u, coefficient in enumerate(row):
        partial += coefficient * source[..., u, :]
    result = np.zeros_like(partial[..., 0])
    for v, coefficient in enumerate(column):
        result += coefficient * partial[..., v]
    return result


def inverse(planes, output):
    return np.einsum('ai,ijmn,bj->mnab', output, planes, output, optimize=True)


def assemble(tiles):
    result = np.empty((*tiles.shape[1:3], 4, 4))
    for index, (y, x) in enumerate(((0, 0), (0, 2), (2, 0), (2, 2))):
        result[..., y:y + 2, x:x + 2] = tiles[index]
    return result


def evaluate(patches, weight, *, mode):
    source = patches.astype(np.float64)
    assert source.ndim == 4 and source.shape[-2:] == (6, 6)
    weights = weight.astype(np.float64)
    assert weights.shape[1] == source.shape[1] and weights.shape[-2:] == (3, 3)
    shape = (len(source), len(weights))
    coarse = np.empty((6, 6, *shape))
    fine = np.empty((4, 4, 4, *shape))
    quadrant = [source[..., y:y + 4, x:x + 4] for y, x in ((0, 0), (0, 2), (2, 0), (2, 2))]
    for i in range(6):
        for j in range(6):
            rhs = transform(weights, G4[i], G4[j]).T
            inputs = [transform(source, B4[i], B4[j])]
            shared = i in COMMON and j in COMMON
            if shared:
                p, q = COMMON.index(i), COMMON.index(j)
                inputs.extend(transform(part, B2[p], B2[q]) for part in quadrant)
            received = products(inputs, rhs, mode)
            coarse[i, j] = received[0]
            if shared:
                fine[:, p, q] = received[1:]
    outputs = dict(coarse=inverse(coarse, O4), fine=assemble(np.stack([inverse(fine[t], O2) for t in range(4)])))
    common = coarse[np.ix_(COMMON, COMMON)]
    # coefficient[quadrant, p, q], from the actual embedded input rows.
    coefficients = np.stack([np.outer(y, x) for y, x in ((A, A), (A, B), (B, A), (B, B))])
    ideal_relation_gap = common - np.einsum('tij,tijmn->ijmn', coefficients, fine)
    for missing in range(4):
        updated = fine.copy()
        remainder = common.copy()
        for t in range(4):
            if t != missing:
                remainder -= coefficients[t, :, :, None, None] * fine[t]
        updated[missing] = remainder / coefficients[missing, :, :, None, None]
        reconstructed_error = updated[missing] - fine[missing]
        predicted_error = ideal_relation_gap / coefficients[missing, :, :, None, None]
        magnitude = (np.abs(common) + np.einsum('tij,tijmn->ijmn', np.abs(coefficients), np.abs(fine)))
        magnitude = magnitude / np.abs(coefficients[missing, :, :, None, None]) + np.abs(fine[missing])
        assert np.all(np.abs(reconstructed_error - predicted_error) <= 128 * np.finfo(np.float64).eps * magnitude + np.finfo(np.float64).tiny)
        outputs[f'refine_missing{missing}'] = assemble(np.stack([inverse(updated[t], O2) for t in range(4)]))
    return outputs, dict(
        common_product_gap_sse=float(np.square(ideal_relation_gap).sum()),
        missing_product_gap_sse=[float(np.square(ideal_relation_gap / coefficients[t, :, :, None, None]).sum()) for t in range(4)],
        common_coordinates=16, coarse_coordinates=36, full_fine_coordinates=64,
        additional_refinement_coordinates=48,
    )
