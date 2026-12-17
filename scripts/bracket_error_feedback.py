"""Conserve signed rounding residuals within streams of equal codebook gaps."""

from bisect import bisect_left
from dataclasses import dataclass

import numpy as np

from contrast_operand_lowering import cover
from dyadic_activation_codebook import E2M1, E4M3FN


@dataclass(frozen=True)
class SignedPath:
    lanes: tuple
    signs: tuple


def packet_brackets(raw, spans, name):
    """Use exactly the covering scales of the usual nearest encoder."""
    if name in ("e2m1", "e4m3"):
        codebook = E2M1 if name == "e2m1" else E4M3FN
        _, shift, scales = codebook.packet_row(raw, spans)
        reference = tuple(value << shift for value in raw)
        brackets = []
        for (start, stop), scale in zip(spans, scales, strict=True):
            positive = tuple(v << (scale-codebook.fraction_bits+shift) for v in codebook.codes)
            grid = tuple(-value for value in reversed(positive[1:])) + positive
            for value in reference[start:stop]:
                i = bisect_left(grid, value)
                brackets.append((value, value) if grid[i] == value else (grid[i-1], grid[i]))
        return reference, tuple(brackets), shift

    reference = tuple(raw)
    capacities = (1 << (int(name[3:])-1))-1
    brackets = []
    for start, stop in spans:
        step = 1 << cover(raw[start:stop], int(name[3:]))
        for value in reference[start:stop]:
            bottom, remainder = divmod(value, step)
            upper = bottom + bool(remainder)
            # Clipped elements carry a fixed error and cannot draw from a gap.
            lower = max(-capacities, min(capacities, bottom)) * step
            higher = max(-capacities, min(capacities, upper)) * step
            brackets.append((lower, higher))
    return reference, tuple(brackets), 0


def block_paths(weights, spans, size, mode):
    """Choose one signed path per small block using fixed weights alone."""
    paths = []
    for start, stop in spans:
        for first in range(start, stop, size):
            lanes = tuple(range(first, min(first + size, stop)))
            if mode == "native":
                paths.append(SignedPath(lanes, (1,) * len(lanes)))
                continue
            block = weights[:, lanes]
            gram = block.T @ block
            energy = np.diag(gram)
            if mode == "sign":
                pivot = int(energy.argmax())
                signs = tuple(1 if value >= 0 else -1 for value in gram[pivot])
                paths.append(SignedPath(lanes, signs))
                continue
            assert mode == "nearest"
            # Start at the largest column. Choose the sign of the next
            # column to minimize its distance from the current signed one.
            current = int(energy.argmax())
            remaining = set(range(len(lanes))) - {current}
            order, signs = [current], [1]
            while remaining:
                costs = energy - 2*np.abs(gram[current])
                next_lane = min(remaining, key=lambda lane: (float(costs[lane]), lane))
                signs.append(signs[-1] if gram[current, next_lane] >= 0 else -signs[-1])
                order.append(next_lane)
                remaining.remove(next_lane)
                current = next_lane
            paths.append(SignedPath(tuple(lanes[i] for i in order), tuple(signs)))
    return tuple(paths)


def feedback(reference, brackets, paths):
    """State is a residual per active gap and is reset at a path boundary."""
    codes = list(reference)
    states = []
    fixed = moved = longest = 0
    for path in paths:
        carry = {}
        chain = {}
        for lane, sign in zip(path.lanes, path.signs, strict=True):
            lower, upper = brackets[lane]
            source = reference[lane]
            gap = upper-lower
            if gap == 0:
                codes[lane] = lower
                fixed += int(source != lower)
                continue
            fraction = source-lower if sign > 0 else upper-source
            assert 0 < fraction < gap
            pending = carry.get(gap, 0) + fraction
            upward = 2*pending >= gap
            carry[gap] = pending - upward*gap
            chain[gap] = chain.get(gap, 0) + 1
            longest = max(longest, chain[gap])
            assert -gap <= 2*carry[gap] < gap
            codes[lane] = upper if upward == (sign > 0) else lower
            moved += 1
        states.append(len(carry))
    return tuple(codes), dict(gap_states=max(states, default=0), active=moved,
                              fixed_error=fixed, longest_gap_chain=longest)


def prefix_states(reference, coded, paths):
    """Signed prefix error in the original code lattice and fixed path order."""
    interior, terminal = [], []
    for path in paths:
        prefix = 0
        for lane, sign in zip(path.lanes, path.signs, strict=True):
            prefix += sign*(coded[lane]-reference[lane])
            interior.append(prefix)
        terminal.append(interior.pop())
    return interior, terminal


def difference_maps(weights, paths):
    """Signed weight differences plus one boundary coefficient for each path."""
    interior = []
    terminal = []
    for path in paths:
        columns = weights[:, path.lanes] * np.asarray(path.signs)
        interior.append(columns[:, :-1]-columns[:, 1:])
        terminal.append(columns[:, -1])
    return np.concatenate(interior, axis=1), np.stack(terminal, axis=1)
