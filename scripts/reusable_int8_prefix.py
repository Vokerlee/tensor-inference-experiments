"""Reversible four-bit prefix and suffix fields for symmetric INT8."""

import numpy as np


MODES = ('midrise', 'sign', 'sign-centered')


def fields(codes, mode):
    codes = np.asarray(codes, dtype=np.int32)
    if mode == 'midrise':
        return (codes // 16 + 8).astype(np.uint8), (codes % 16).astype(np.uint8)
    magnitude = np.abs(codes)
    return ((magnitude//16) | (8*(codes < 0))).astype(np.uint8), (magnitude % 16).astype(np.uint8)


def operands(prefix, suffix, mode):
    high, low = (np.asarray(field, dtype=np.int32) for field in (prefix, suffix))
    if mode == 'midrise':
        return 16*(high-8)+8, low-8
    sign = np.where(high & 8, -1, 1)
    magnitude = high & 7
    center = 8*(magnitude != 0) if mode == 'sign-centered' else 0
    return sign*(16*magnitude+center), sign*(low-center)


def controls():
    codes = np.arange(-127, 128, dtype=np.int32)
    for mode in MODES:
        high, low = fields(codes, mode)
        assert high.max() <= 15 and low.max() <= 15
        assert len(set(zip(high, low, strict=True))) == len(codes)
        q, r = operands(high, low, mode)
        assert np.array_equal(q+r, codes)
        assert np.max(np.abs(codes-q)) == (8 if mode == 'midrise' else 15)
        assert q[127] == (8 if mode == 'midrise' else 0)
    # Outside the radius-14 neighborhood of zero: eight 16-child
    # prefixes on each side, plus one prefix representing zero.
    assert 1 + 2*((127-14+15)//16) == 17
    return len(codes)*len(MODES)+1
