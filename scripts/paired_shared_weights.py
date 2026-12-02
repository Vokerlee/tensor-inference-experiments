"""Verified shared discrete weights for the existing F2/SFC46 pair.

Exact proportional kernel forms nominate aliases, but only actual code-byte
equality accepts them. Original logical scales and observer factors are kept.
This setup does not fuse source transforms or alter their rounding.
"""

from dataclasses import replace
from functools import lru_cache

import numpy as np

from encoded_weight_bank import share
from shared_encoded_products import prepare as prepare_products
from symbolic_fourier_46 import sfc4_46
from winograd_reference import transforms


@lru_cache(maxsize=1)
def candidates():
    rows = transforms(2).weight.numpy()
    first = np.stack([np.outer(a, b).flatten() for a in rows for b in rows])
    second = np.asarray(sfc4_46().kernel, dtype=np.float64)
    mapping, exponents = [], []
    for row in first:
        matches = [
            (plane, exponent)
            for plane, other in enumerate(second)
            for exponent in range(-4, 5)
            if np.array_equal(other, row * 2.0**exponent)
        ]
        if not matches:
            raise ValueError("the fixed F2/SFC46 forms no longer have a known alias")
        plane, exponent = matches[0]
        mapping.append(plane)
        exponents.append(exponent)
    return tuple(mapping), tuple(exponents)


def prepare(families):
    if set(families) != {"f2", "sfc46"}:
        raise ValueError("the two prepared F2/SFC46 families are required")
    mapping, _ = candidates()
    weights = share(families["f2"].weights, families["sfc46"].weights, mapping)
    views = {
        "f2": replace(families["f2"], weights=weights.first),
        "sfc46": replace(families["sfc46"], weights=weights.second),
    }
    return views, prepare_products(weights)
