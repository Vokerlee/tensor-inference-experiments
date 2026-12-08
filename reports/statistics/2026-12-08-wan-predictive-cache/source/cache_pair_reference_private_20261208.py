"""Shared exact reference functions extracted from the executed pair screen."""

import numpy as np
import torch
from winograd_input_encoding import scale_exponents


def encode(values, bits):
    exponent = scale_exponents(values.abs().amax(-1), bits)
    assert exponent.abs().max() < 32768
    code = torch.round(torch.ldexp(values.double(), -exponent[:, None])).int()
    assert code.abs().max() <= (1 << (bits - 1)) - 1
    decoded = torch.ldexp(code.float(), exponent[:, None])
    return decoded, exponent


def errors(decoded, original):
    error = decoded.double() - original.double()
    return (error * error).sum(-1).numpy()


def storage(cells, bits_a, bits_b, predictive=False, adaptive=None):
    total = 0
    for start in range(0, cells, 16):
        count = min(16, cells - start)
        code = 128 * (bits_a + bits_b) * count // 8 if adaptive is None else sum(128 * (bits_a + int(bits)) // 8 for bits in adaptive[start:start + count])
        metadata = 4 * count if predictive else 3 * count
        if adaptive is not None:
            metadata += (3 * count + 7) // 8 + 4
        total += ((code + metadata + 31) // 32) * 32
    return total
