"""Literal native matrix stream for a causal-fidelity experiment, not a model.

Every producer consumes its own reconstructed BF16 input. Modes select output
storage only. Matrix operands remain BF16; no native integer MAC is assumed.
"""

from dataclasses import dataclass

import numpy as np

from native_join_arithmetic import (finite_bf16, gamma_upper, upper_add,
                                    upper_product, upper_sum)
from semantic_join_certificates import bf16


@dataclass(frozen=True)
class Recipe:
    identifier: int
    name: str
    weight: float
    bias: float


RECIPES = (
    Recipe(0, "initial", 1.0, 0.0),
    Recipe(1, "settle", 193 / 32768, 0.0),
    Recipe(2, "warm", 1 / 128, 1 / 128),
    Recipe(3, "probe", 53 / 4096, 0.0),
    Recipe(4, "after-probe", 1 / 256, 1 / 4),
    Recipe(5, "identity-value", 1 / 128, 0.0),
)


def program(branch):
    if branch not in ("probe", "coalescence"):
        raise ValueError("one of the two frozen program branches required")
    suffix = [3, 4] + [5] * 30 if branch == "probe" else [5] * 32
    return [0, 1, 2, 2] + suffix


def initial_input():
    result = np.zeros((1, 128), dtype=np.float32)
    result[0, [0, 1, 4, 5, 6]] = [8, 2**-22, -8, 2, 2**-7]
    return result


def word16(value):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != () or not np.isfinite(value) or bf16(value) != value:
        raise ValueError("finite scalar BF16 word required")
    return int(value.view(np.uint32)) >> 16


def from_word16(word):
    if not isinstance(word, int) or not 0 <= word <= 0xFFFF:
        raise ValueError("unsigned BF16 word required")
    result = np.array(word << 16, dtype=np.uint32).view(np.float32)
    if not np.isfinite(result):
        raise ValueError("finite BF16 receipt word required")
    return result


def _products(source, recipe):
    finite_bf16(source)
    if source.shape != (1, 128) or recipe not in RECIPES:
        raise ValueError("frozen M1 K128 recipe required")
    weight = np.float32(recipe.weight)
    finite_bf16(np.array([weight], dtype=np.float32))
    products = np.multiply(source[:, :, None], np.full((1, 128, 128), weight), dtype=np.float32)
    magnitude = products.view(np.uint32) & 0x7FFFFFFF
    if (not np.isfinite(products).all()
            or np.any((source[:, :, None] != 0) & (magnitude < 0x00800000))):
        raise ValueError("inexact/nonnormal nonzero product or overflow")
    return products


def _finish(result, recipe):
    if recipe.bias:
        result = np.add(result, np.float32(recipe.bias), dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("native result overflow")
    return result


def ordered_reference(source, recipe):
    """Actually execute H; no diagnostic reference tensor is consulted."""
    products = _products(source, recipe)
    partial = np.zeros((1, 128), dtype=np.float32)
    for k in range(128):
        partial = np.add(partial, products[:, k, :], dtype=np.float32)
        if not np.isfinite(partial).all():
            raise ValueError("ordered reference intermediate overflow")
    result = np.add(np.zeros_like(partial), partial, dtype=np.float32)
    return _finish(result, recipe)


def four_chain_candidate(source, recipe):
    """Execute only C, without computing H as hidden validation work."""
    products = _products(source, recipe)
    chains = np.zeros((4, 1, 128), dtype=np.float32)
    for k in range(32):
        chains = np.add(chains, products[:, 4 * k:4 * k + 4, :].transpose(1, 0, 2),
                        dtype=np.float32)
        if not np.isfinite(chains).all():
            raise ValueError("candidate chain overflow")
    partial = np.zeros((1, 128), dtype=np.float32)
    for chain in chains:
        partial = np.add(partial, chain, dtype=np.float32)
        if not np.isfinite(partial).all():
            raise ValueError("candidate merge overflow")
    result = np.add(np.zeros_like(partial), partial, dtype=np.float32)
    return _finish(result, recipe)


def weighted_allowance(source, recipe):
    """Direct weighted source allowance including the declared bias addition."""
    finite_bf16(source)
    if source.shape != (1, 128) or recipe not in RECIPES:
        raise ValueError("frozen M1 K128 recipe required")
    # All columns are defined equal by this literal program: prepared beta is
    # the absolute weight. No full absolute-product GEMM is hidden here.
    beta = np.float32(abs(recipe.weight))
    source_sum = upper_sum(upper_product(np.abs(source), beta))[0]
    extra = int(bool(recipe.bias))
    if extra:
        source_sum = upper_add(source_sum, np.float32(abs(recipe.bias)))
    coefficient = upper_add(gamma_upper(129 + extra), gamma_upper(37 + extra))
    radius = upper_product(coefficient, source_sum)
    if not np.isfinite(radius):
        raise ValueError("source allowance overflow")
    return np.full((1, 128), radius, dtype=np.float32), dict(
        source_sum_word=int(np.asarray(source_sum).view(np.uint32)),
        coefficient_word=int(np.asarray(coefficient).view(np.uint32)),
        radius_word=int(np.asarray(radius).view(np.uint32)),
        reference_depth=129 + extra, candidate_depth=37 + extra,
        live_products=128, live_tree_additions=127, bias_allowance_additions=extra,
        constant_weight_summary=True, diagnostic_product_computed=False,
    )


def maximum(values):
    return np.abs(bf16(values)).max()
