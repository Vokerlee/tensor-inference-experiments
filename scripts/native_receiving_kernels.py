"""Declared BF16/K128 and proposed A8/K256 receiving arithmetic models.

Offline full products establish ground truth only. The runtime controller
observes the old direct residual projection, never an additional full GEMM.
No equivalence to a particular accelerator or energy measurement is claimed.
"""

from fractions import Fraction
import math

import numpy as np

from native_scalar_gate import (ScalarModel, UnsupportedArithmetic, constant,
                                gamma, normal, root_constant)


def bf16_operand(values):
    a = normal(values)
    if not np.array_equal(a.astype(float), values) or np.any(a.view(np.uint32) & 65535):
        raise UnsupportedArithmetic('Exact BF16 operand required')
    return a


def high_product(source, weight):
    """K128 ordered FP32 tile sums, then ordered FP32 merge; exact products."""
    x, w = bf16_operand(source), bf16_operand(weight)
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError('Matching matrix reduction dimensions required')
    nonzero_x, nonzero_w = np.abs(x[x != 0]), np.abs(w[w != 0])
    if len(nonzero_x) and len(nonzero_w):
        # BF16 mantissas have at most eight significant bits. This lattice
        # condition also excludes nonzero subnormal cancellation results.
        qx = int(np.frexp(nonzero_x)[1].min()) - 8
        qw = int(np.frexp(nonzero_w)[1].min()) - 8
        if qx + qw < -126 or float(nonzero_x.max()) * float(nonzero_w.max()) * x.shape[1] >= 2. ** 126:
            raise UnsupportedArithmetic('HIGH normal lattice/overflow contract failed')
    result = np.zeros((len(x), len(w)), dtype=np.float32)
    for first in range(0, x.shape[1], 128):
        partial = np.zeros_like(result)
        for k in range(first, min(first + 128, x.shape[1])):
            partial += x[:, k, None] * w[None, :, k]
        result += partial
    normal(result)
    return result


def source_codes(source):
    """Nearest A8 POT quantizer; same rule as the retained RNE candidate."""
    x = bf16_operand(source)
    codes = np.empty(x.shape, dtype=np.int32)
    exponent = []
    for first in range(0, x.shape[1], 256):
        block = x[:, first:first + 256]
        maximum = np.max(np.abs(block), axis=1)
        e = np.frexp(maximum)[1] - 7
        e += maximum > np.ldexp(np.full(len(x), 127., dtype=np.float32), e)
        e = np.where(maximum == 0, 0, e)
        codes[:, first:first + 256] = np.rint(np.ldexp(block, -e[:, None])).astype(np.int32)
        exponent.append(e)
    if np.abs(codes).max(initial=0) > 127:
        raise UnsupportedArithmetic('Source A8 code overflow')
    return codes, np.stack(exponent, axis=1)


def low_product(codes, source_exponents, weight_codes, weight_exponents):
    """INT32 exact tiles, exact FP32/POT reconstruction, ordered FP32 merge."""
    if (codes.dtype != np.int32 or weight_codes.dtype != np.int32 or
            np.abs(codes.astype(np.int64)).max(initial=0) > 127 or
            np.abs(weight_codes.astype(np.int64)).max(initial=0) > 127):
        raise UnsupportedArithmetic('Signed eight-bit codes in INT32 storage required')
    m, k = codes.shape
    if weight_codes.shape[1] != k or source_exponents.shape != (m, math.ceil(k / 256)):
        raise ValueError('Matching source/weight/scale shapes required')
    result = np.zeros((m, len(weight_codes)), dtype=np.float32)
    for g, first in enumerate(range(0, k, 256)):
        tile = codes[:, first:first + 256] @ weight_codes[:, first:first + 256].T
        # 256*127**2 < 2**24, so all ordered INT32 partials and FP32
        # conversion are exact. No saturation or INT32 overflow is permitted.
        value = np.ldexp(tile.astype(np.float32), source_exponents[:, g, None] + weight_exponents[g])
        if np.any((tile != 0) & (value == 0)):
            raise UnsupportedArithmetic('LOW scaled tile underflow')
        normal(value)
        result += value
        normal(result)
    return result


def reconstructed_source(codes, exponents):
    q = np.empty(codes.shape, dtype=np.float32)
    for g, first in enumerate(range(0, codes.shape[1], 256)):
        q[:, first:first + 256] = np.ldexp(codes[:, first:first + 256].astype(np.float32), exponents[:, g, None])
    return bf16_operand(q)


def weight_norms(weight_codes, exponents, width):
    """OFFLINE exact code-square/POT metadata, upward binary32 square root."""
    result = []
    for first in range(0, weight_codes.shape[1], width):
        codes = weight_codes[:, first:first + width].astype(np.int64)
        # NumPy integer powers can leak bounded scalar types into Fraction
        # internals. Exact offline descriptors require Python integer exponents.
        square = Fraction(int(np.square(codes).sum())) * Fraction(2) ** (2 * int(exponents[first // 256]))
        result.append(root_constant(square))
    return np.array(result, dtype=np.float32)


def receiving_radius(source, candidate, weight_codes, weight_exponents, model):
    """Cheap block Frobenius bridge to both actually emitted native products."""
    k = source.shape[1]
    metadata = {width: weight_norms(weight_codes, weight_exponents, width) for width in (128, 256)}
    sums = []
    source_norm_bounds = []
    for width, values in ((128, source), (256, candidate)):
        total, records = np.float32(0), []
        for i, first in enumerate(range(0, k, width)):
            low, high = model.norm(values[:, first:first + width])
            records.append([float(low), float(high)])
            model.work['weight_norm_metadata_read_bytes'] += 4
            term = model.operation('mul', high, metadata[width][i])
            total = model.operation('add', total, term)
        sums.append(total)
        source_norm_bounds.append(records)
    high_gamma, merge_gamma = gamma(128), gamma(math.ceil(k / 128))
    hfactor = constant(high_gamma + merge_gamma + high_gamma * merge_gamma, True)
    lfactor = constant(gamma(math.ceil(k / 256)), True)
    rh = model.operation('mul', hfactor, sums[0])
    rl = model.operation('mul', lfactor, sums[1])
    return model.operation('add', rh, rl), dict(high=float(rh), low=float(rl),
        source_norm_bounds=source_norm_bounds, weight_norm_up={str(w): v.tolist() for w, v in metadata.items()})


def observation_radius(step_exponents, weight_exponents, magnitude, k, model, count=63, planes=2):
    """Native upper allowance using POT half-step and static digit maxima.

    magnitude[g] is max over current prepared directions and valid K256
    columns of sum_h abs(digit_h)*256**h. The supplied metadata is prepared
    before the current source, not a live receiving matrix multiplication.
    """
    m, groups = step_exponents.shape
    if len(magnitude) != groups or len(weight_exponents) != groups:
        raise ValueError('Matching observation metadata groups required')
    rows = np.zeros(m, dtype=np.float32)
    g = constant(gamma(128 + math.ceil(k / 128) * planes), True)
    for row in range(m):
        total = np.float32(0)
        for block in range(groups):
            columns = min(256, k - 256 * block)
            # Scale selection is already paid by the common A8 quantizer.
            step = np.ldexp(np.float32(.5), int(step_exponents[row, block]) + weight_exponents[block])
            if step == 0:
                raise UnsupportedArithmetic('Observation scale underflow')
            normal(step)
            model.work['observation_metadata_read_bytes'] += 4
            term = model.operation('mul', step, constant(columns * int(magnitude[block]), True))
            total = model.operation('add', total, term)
        rows[row] = model.operation('mul', g, total)
    _, upper = model.norm(rows)
    radius = model.operation('mul', upper, root_constant(count))
    return radius, rows
