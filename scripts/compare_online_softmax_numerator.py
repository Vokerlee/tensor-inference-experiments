"""Finite exact comparison of causal precision for a normalized numerator."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import json


@dataclass(frozen=True)
class Block:
    scores: tuple
    values: tuple


def exp2(exponent):
    return Fraction(2) ** exponent


def block_weights(block):
    top = max(block.scores)
    return tuple(exp2(score - top) for score in block.scores)


def narrow_weights(weights):
    return tuple(Fraction(round(weight * 8), 8) for weight in weights)


def products(weights, values):
    return tuple(sum(w * v for w, v in zip(weights, column, strict=True))
                 for column in zip(*values, strict=True))


def direct(blocks, choices, *, relu):
    """Materialize row weights in the final exponent frame."""
    maximum = max(score for block in blocks for score in block.scores)
    denominator = sum(exp2(score - maximum) for block in blocks for score in block.scores)
    terms = []
    for block, narrowed in zip(blocks, choices, strict=True):
        # Represent the result of quantization in the eventual common frame.
        if narrowed:
            q = narrow_weights(block_weights(block))
            weights = tuple(value * exp2(max(block.scores) - maximum) for value in q)
        else:
            weights = tuple(exp2(score - maximum) for score in block.scores)
        terms.append(products(weights, block.values))
    row = tuple(sum(column) / denominator for column in zip(*terms, strict=True))
    return tuple(max(0, v) for v in row) if relu else row


def residual_box(wide, narrow, values):
    changes = [n - w for w, n in zip(wide, narrow, strict=True)]
    plus = sum(v for v in changes if v > 0)
    minus = sum(v for v in changes if v < 0)
    return tuple((plus * min(col) + minus * max(col), plus * max(col) + minus * min(col))
                 for col in zip(*values, strict=True))


def add(left, right, old_scale, scale):
    return tuple((old_scale * a + scale * c, old_scale * b + scale * d)
                 for (a, b), (c, d) in zip(left, right, strict=True))


def budget(box, denominator, tolerance):
    return all(-tolerance * denominator <= low <= high <= tolerance * denominator
               for low, high in box)


def online(blocks, tolerance, policy):
    width = len(blocks[0].values[0])
    state = ((Fraction(0), Fraction(0)),) * width
    wide_num = low_num = (Fraction(0),) * width
    denominator, maximum = Fraction(0), None
    choices, peaks = [], []
    for block in blocks:
        top = max(block.scores)
        new_max = top if maximum is None else max(top, maximum)
        old_scale = 0 if maximum is None else exp2(maximum - new_max)
        tile_scale = exp2(top - new_max)
        wide = block_weights(block)
        narrow = narrow_weights(wide)
        denominator = old_scale * denominator + tile_scale * sum(wide)
        wide_contribution = products(wide, block.values)
        narrow_contribution = products(narrow, block.values)
        error = residual_box(wide, narrow, block.values)
        proposal = add(state, error, old_scale, tile_scale)
        kept = add(state, ((0, 0),) * width, old_scale, tile_scale)
        wide_num = tuple(old_scale * n + tile_scale * v
                         for n, v in zip(wide_num, wide_contribution, strict=True))
        candidate = tuple(old_scale * n + tile_scale * v
                          for n, v in zip(low_num, narrow_contribution, strict=True))
        if policy == "signed":
            admitted = budget(proposal, denominator, tolerance)
        elif policy == "local":
            admitted = budget(error, sum(wide), tolerance)
        else:
            exact = tuple(n - w for n, w in zip(candidate, wide_num, strict=True))
            assert policy == "exact-causal"
            admitted = budget(tuple((value, value) for value in exact), denominator, tolerance)
        choices.append(admitted)
        state = proposal if admitted else kept
        low_num = candidate if admitted else tuple(
            old_scale * n + tile_scale * v for n, v in zip(low_num, wide_contribution, strict=True)
        )
        maximum = new_max
        if policy == "signed":
            assert budget(state, denominator, tolerance)
        peaks.append(denominator)
    out = tuple(max(0, n / denominator) for n in low_num)
    assert out == direct(blocks, choices, relu=True)
    return choices, out, tuple(peaks)


def error(left, right):
    return max(abs(a - b) for a, b in zip(left, right, strict=True))


def run_suite():
    tolerance = Fraction(1, 32)
    family = tuple(Block((score, score + gap), ((0, sign), (sign, -sign)))
                   for score, gap, sign in product((0, 2), (-4, -5), (-1, 1)))
    rows = tuple(product(family, repeat=3))
    scores = {mode: 0 for mode in ("fixed-wide", "fixed-narrow", "local", "signed", "exact-causal", "offline")}
    unsafe_fixed = 0
    for blocks in rows:
        count = len(blocks)
        reference = direct(blocks, (False,) * count, relu=True)
        best = max(sum(choices) for choices in product((False, True), repeat=count)
                   if error(reference, direct(blocks, choices, relu=True)) <= tolerance)
        scores["offline"] += best
        if error(reference, direct(blocks, (True,) * count, relu=True)) > tolerance:
            unsafe_fixed += 1
        else:
            scores["fixed-narrow"] += count
        for mode in ("local", "signed", "exact-causal"):
            selected, result, _ = online(blocks, tolerance, mode)
            assert error(reference, result) <= tolerance
            assert sum(selected) <= best
            scores[mode] += sum(selected)
    return dict(rows=len(rows), blocks_per_row=3, tolerance=str(tolerance),
                unsafe_fixed_narrow=unsafe_fixed, accepted_blocks=scores)


def witnesses():
    early = Block((0, -4), ((0,), (1,)))
    late = [Block((score,), ((0,),)) for score in (-4, 2)]
    errors = [error(direct((early, block), (True, False), relu=True),
                    direct((early, block), (False, False), relu=True)) for block in late]
    assert errors == [Fraction(1, 18), Fraction(1, 81)]

    hidden = Block((0, -4), ((-1,), (1,)))
    exact = Block((1,), ((1,),))
    assert direct((hidden,), (True,), relu=True) == direct((hidden,), (False,), relu=True)
    visible = error(direct((hidden, exact), (True, False), relu=True),
                    direct((hidden, exact), (False, False), relu=True))
    assert visible == Fraction(1, 49) > Fraction(1, 64)
    return dict(shared_prefix=list(map(str, errors)), hidden_relu_error=str(visible))


def main():
    print(json.dumps(dict(witnesses=witnesses(), suite=run_suite()), indent=2))


if __name__ == "__main__":
    main()
