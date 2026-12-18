"""Reversible four-bit prefix and suffix fields for symmetric INT8."""

import numpy as np


MODES = ('midrise', 'sign', 'sign-centered')
WIDTHS = (4, 5, 6)


def fields(codes, mode, width):
    codes = np.asarray(codes, dtype=np.int32)
    stride = 1 << (8-width)
    sign_bit = 1 << (width-1)
    if mode == 'midrise':
        return (codes//stride+sign_bit).astype(np.uint8), (codes % stride).astype(np.uint8)
    magnitude = np.abs(codes)
    return ((magnitude//stride) | (sign_bit*(codes < 0))).astype(np.uint8), (magnitude % stride).astype(np.uint8)


def operands(prefix, suffix, mode, width):
    high, low = (np.asarray(field, dtype=np.int32) for field in (prefix, suffix))
    stride = 1 << (8-width)
    sign_bit = 1 << (width-1)
    if mode == 'midrise':
        return stride*(high-sign_bit)+stride//2, low-stride//2
    sign = np.where(high & sign_bit, -1, 1)
    magnitude = high & (sign_bit-1)
    center = (stride//2)*(magnitude != 0) if mode == 'sign-centered' else 0
    return sign*(stride*magnitude+center), sign*(low-center)


def controls():
    codes = np.arange(-127, 128, dtype=np.int32)
    for width in WIDTHS:
        stride = 1 << (8-width)
        for mode in MODES:
            high, low = fields(codes, mode, width)
            assert high.max() < (1 << width) and low.max() < stride
            assert len(set(zip(high, low, strict=True))) == len(codes)
            q, r = operands(high, low, mode, width)
            assert np.array_equal(q+r, codes)
            assert np.max(np.abs(codes-q)) == (stride//2 if mode == 'midrise' else stride-1)
            assert q[127] == (stride//2 if mode == 'midrise' else 0)
        # A radius one unit tighter would need too many prefix states.
        assert 1 + 2*((127-(stride-2)+stride-1)//stride) > (1 << width)
    return (len(codes)*len(MODES)+1)*len(WIDTHS)
