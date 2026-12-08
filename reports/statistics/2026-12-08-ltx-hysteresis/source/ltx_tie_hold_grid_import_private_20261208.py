"""POT grid helper extracted verbatim from the source screen."""
import numpy as np

def encode_pot(values, width):
    maximum = np.max(np.abs(values), axis=-1)
    limit = (1 << (width - 1)) - 1
    _, exponent = np.frexp(maximum)
    exponent = exponent - (width - 1)
    exponent += maximum > np.ldexp(np.full_like(maximum, limit), exponent)
    exponent = np.where(maximum > 0, exponent, 0).astype(np.int32)
    normalized = np.ldexp(values.astype(np.float64), -exponent[:, None])
    codes = np.rint(normalized).astype(np.int16)
    assert np.abs(codes).max(initial=0) <= limit
    return normalized, codes, exponent

