"""A deterministic BF16-grid statistic for an integer observation source.

Trailing-zero and lattice arithmetic are established. This module specifies
the proposed paid count, its normal FP32 allowance and finite test domains.
It does not change receiving values or claim a native hardware implementation.
"""

from collections import Counter
import math

import numpy as np

from native_receiving_kernels import bf16_operand
from native_scalar_gate import ScalarModel, UnsupportedArithmetic, normal
from observer_representations import OPERATIONS


CTZ7 = np.array([((128 + f) & -(128 + f)).bit_length() - 1 for f in range(128)], dtype=np.int16)
EXTRA_OPERATIONS = ('lookup_ctz7', 'zero_test', 'integer_compare', 'popcount_128')


def primitive_count(work):
    return sum(work.get(key, 0) for key in OPERATIONS + EXTRA_OPERATIONS)


def off_grid(source, steps):
    x = bf16_operand(source)
    se = np.asarray(steps)
    if x.ndim != 2 or min(x.shape) < 1 or se.shape != (len(x), math.ceil(x.shape[1] / 256)) or se.dtype.kind not in 'iu':
        raise UnsupportedArithmetic('A BF16 matrix and integer row/K256 step exponents are required')
    if np.any((se < -1024) | (se > 1024)):
        raise UnsupportedArithmetic('Step exponent is outside the declared integer metadata range')
    word = x.view(np.uint32) >> 16
    exponent = ((word >> 7) & 255).astype(np.int32)
    trailing = CTZ7[word & 127]
    zero = (word & 32767) == 0
    mask = np.empty(x.shape, dtype=bool)
    counts = []
    for g, first in enumerate(range(0, x.shape[1], 256)):
        block = slice(first, first + 256)
        mask[:, block] = ~zero[:, block] & (exponent[:, block] + trailing[:, block] < se[:, g, None] + 127)
        counts.append(np.count_nonzero(mask[:, block], axis=1).astype(np.uint16))
    work = Counter(integer_bitop=5 * x.size, lookup_ctz7=x.size,
        integer_add=x.size + len(x) * math.ceil(x.shape[1] / 128),
        integer_compare=x.size, zero_test=x.size,
        popcount_128=len(x) * math.ceil(x.shape[1] / 128),
        materialized_extra_bf16_read_bytes=2 * x.size, counter_write_bytes=2 * se.size,
        counter_step_metadata_read_bytes=4 * se.size)
    return mask, np.stack(counts, axis=1), work


def source_radius(counts, steps, weight_norms):
    n, se = np.asarray(counts), np.asarray(steps)
    if n.shape != se.shape or n.ndim != 2 or n.dtype.kind not in 'iu' or np.any((n < 0) | (n > 256)):
        raise UnsupportedArithmetic('Exact counts between0 and256 per row/block required')
    if len(weight_norms) != n.shape[1] or se.dtype.kind not in 'iu':
        raise UnsupportedArithmetic('Compatible integer exponents and prepared weight norms required')
    if np.any((se < -1024) | (se > 1024)):
        raise UnsupportedArithmetic('Step metadata range failed')
    model = ScalarModel()
    rho, blocks = np.float32(0), []
    for g in range(n.shape[1]):
        squared = np.float32(0)
        for row in range(n.shape[0]):
            count = int(n[row, g])
            model.work['convert_fp32'] += 1
            if count:
                with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                    term = np.ldexp(np.float32(count), 2 * (int(se[row, g]) - 8))
                if term == 0:
                    raise UnsupportedArithmetic('Positive source count term underflow')
                normal(term)
                model.work['scale'] += 1
                squared = model.operation('add', squared, term)
        bound = model.operation('sqrt', squared)
        blocks.append(bound)
        rho = model.operation('add', rho, model.operation('mul', bound, weight_norms[g]))
    model.work.update(counter_read_bytes=2 * n.size, allowance_step_metadata_read_bytes=4 * se.size,
                      source_weight_norm_read_bytes=4 * len(weight_norms))
    return rho, np.array(blocks), model.work


def finite_words():
    """All normal BF16 words and both signed zeros, not all native quantizer inputs."""
    words = [0, 32768]
    words += [(sign << 15) | (exponent << 7) | fraction
              for sign in range(2) for exponent in range(1, 255) for fraction in range(128)]
    return np.array(words, dtype=np.uint16)
