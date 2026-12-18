"""Reversible centered INT8 prefixes using a packet-specific unused code."""

import numpy as np

from reusable_int8_prefix import fields, operands


MODES = ('midrise', 'sign-centered', 'endpoint', 'alias')


def decode(prefix, suffix, descriptor, width):
    stride = 1 << (8-width)
    half = stride//2
    sign = 1 << (width-1)
    ordinary = (prefix.astype(np.int16)-sign)*stride
    bound = np.where(prefix == 0, -127, ordinary)
    high = np.where(prefix == descriptor[..., None]-1, 127, bound)
    low = suffix.astype(np.int16)-half
    fallback = descriptor[..., None] < 0
    h, l = operands(prefix, suffix, 'sign-centered', width)
    return np.where(fallback,h,high), np.where(fallback,l,low)


def encode(codes, width, allow_alias):
    """Descriptor 0 is standard, 1..16/64 denote an alias, -1 is fallback."""
    data = np.asarray(codes, dtype=np.int16)
    stride = 1 << (8-width)
    sign = 1 << (width-1)
    centered = (data + stride//2)//stride
    positive = np.any(centered == sign, axis=-1)
    negative = np.any(centered == -sign, axis=-1)
    conflict = positive & negative
    descriptor = np.where(positive, np.where(conflict, -1, 1), 0).astype(np.int16)
    if allow_alias and np.any(conflict):
        used = np.zeros((*descriptor.shape, 2*sign), dtype=bool)
        np.put_along_axis(used, np.minimum(centered+sign, 2*sign-1),
                          np.ones(centered.shape, dtype=bool), axis=-1)
        # Positive extreme uses no interior slot yet. Its placeholder above
        # must not consume the last real slot when that slot is absent.
        used[..., -1] = np.any(centered == sign-1, axis=-1)
        free = np.any(~used, axis=-1)
        missing = np.argmax(~used, axis=-1)
        descriptor = np.where(conflict & free, missing+1, descriptor).astype(np.int16)
    high = np.where(centered == sign, descriptor[..., None]-1, centered+sign)
    # Both exceptional centres fit the signed INT8 physical input.
    decoded = np.clip(centered*stride, -127, 127)
    low = data - decoded + stride//2
    fallback_high, fallback_low = fields(data, 'sign-centered', width)
    high = np.where(descriptor[...,None]<0, fallback_high, high)
    low = np.where(descriptor[...,None]<0, fallback_low, low)
    assert np.all((0 <= high) & (high < 2*sign))
    assert np.all((0 <= low) & (low < stride))
    return high.astype(np.uint8), low.astype(np.uint8), descriptor


def digits(codes, mode, width):
    if mode in ('endpoint', 'alias'):
        prefix, suffix, desc = encode(codes, width, allow_alias=mode == 'alias')
        high, low = decode(prefix, suffix, desc, width)
        return high, low, desc
    high, low = operands(*fields(codes, mode, width), mode, width)
    return high, low, np.zeros(np.asarray(codes).shape[:-1], dtype=np.int16)


def grouped_descriptor_bits(descriptor, width, group=32):
    """Use a group bit to favor either endpoint; escape other descriptors."""
    stream = np.asarray(descriptor).reshape(-1)
    bits = 0
    for offset in range(0, len(stream), group):
        batch = stream[offset:offset+group]
        negative = int(np.count_nonzero(batch == 0))
        positive = int(np.count_nonzero(batch == 1))
        fallback = int(np.count_nonzero(batch < 0))
        alias = int(np.count_nonzero(batch > 1))
        # Header gives the meaning of 0; 10 is the other
        # endpoint, 110 is fallback and 111 carries the alias.
        bits += 1 + negative + positive + min(negative,positive) + 3*fallback + (3+width)*alias
    return bits


def controls():
    cases = 0
    corpus = np.arange(-127,128,dtype=np.int16)
    for width in (4, 5, 6):
        stride = 1 << (8-width)
        for mode in MODES:
            for samples in (corpus, corpus[1:-stride], corpus[stride:], corpus[::stride],
                            np.array([0,127,-127]), np.array([0,-127]), np.array([0,127]),
                            np.zeros(256,dtype=np.int16)):
                high, low, descriptor = digits(samples, mode, width)
                assert np.array_equal(high+low,samples)
                assert np.max(np.abs(high)) <= 127 and np.max(np.abs(low)) < stride
                if mode != 'midrise':
                    assert not np.any(high[samples==0])
                if mode in ('endpoint', 'alias') and descriptor >= 0:
                    assert np.max(np.abs(low)) <= stride//2
                if mode == 'alias' and len(samples)==3:
                    assert descriptor > 1
                cases += 1
    assert grouped_descriptor_bits(np.zeros(32,dtype=int), 4) == 33
    assert grouped_descriptor_bits(np.ones(32,dtype=int), 4) == 33
    assert grouped_descriptor_bits([0,1,-1,2], 4) == 14
    return cases+3
