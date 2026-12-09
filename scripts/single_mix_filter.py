"""Narrow-source five-product filtering and explicit source-side controls.

The planner never evaluates a matrix product. These are known bilinear
identities and source opportunities, not a complete hardware cost model.
INT8 K256/N128 is a proposed mode, distinct from existing FP8 arithmetic.
"""

import numpy as np


def validate(codes, exponents):
    codes, exponents = np.asarray(codes), np.asarray(exponents)
    if (
        codes.ndim != 4
        or codes.shape[0] != 4
        or min(codes.shape) < 1
        or codes.shape[-1] not in (128, 256)
        or codes.dtype.kind != "i"
        or exponents.dtype.kind != "i"
        or exponents.shape != codes.shape[:-1]
        or np.any(codes < -127)
        or np.any(codes > 127)
        or np.any(exponents < -50)
        or np.any(exponents > 50)
    ):
        raise ValueError("four signed INT8 source planes, K128/256 and bounded POT scales required")
    return codes.astype(np.int64), exponents.astype(np.int32)


def pair_cost(first, second):
    """Share equal/opposite code vectors even when their scales differ."""
    first_active = np.any(first != 0, axis=-1)
    second_active = np.any(second != 0, axis=-1)
    equivalent = np.all(first == second, axis=-1) | np.all(first == -second, axis=-1)
    return first_active.astype(np.int64) + (second_active & ~equivalent)


def aligned_middle(codes, exponents):
    """Ignore zero-vector metadata when choosing the middle-pair anchor.

    Shifts outside the admitted domain are clamped for bounded temporary
    storage. Only rows with active exponent spread at most one may use them.
    """
    active = np.any(codes != 0, axis=-1)
    anchor = np.min(np.where(active[1:3], exponents[1:3], 1000), axis=0)
    anchor = np.where(np.any(active[1:3], axis=0), anchor, 0)
    shifts = np.where(active[1:3], exponents[1:3] - anchor, 0)
    middle = codes[1:3].astype(np.int64) << np.clip(shifts, 0, 1)[..., None]
    return middle[0], middle[1], anchor


def single_mix_domain(codes, exponents, sign):
    if sign not in (-1, 1):
        raise ValueError("sign must be -1 or +1")
    active = np.any(codes != 0, axis=-1)
    minimum = np.min(np.where(active, exponents, 1000), axis=0)
    maximum = np.max(np.where(active, exponents, -1000), axis=0)
    first, second, anchor = aligned_middle(codes, exponents)
    mixed = first + sign * second
    legal = (maximum - minimum <= 1) & (np.max(np.abs(mixed), axis=-1) <= 127)
    return mixed, anchor, legal


def previous_five_cost(codes, exponents, direct):
    """Both signs/orientations of the existing two-mixed-source construction."""
    best = direct.copy()
    for current, steps in ((codes, exponents), (codes[::-1], exponents[::-1])):
        a, b, c, d = current
        ea, eb, ec, _ = steps
        for sign in (-1, 1):
            anchor_ab, anchor_cb = np.minimum(ea, eb), np.minimum(ec, eb)
            difference_ab = (
                a << np.clip(ea - anchor_ab, 0, 1)[..., None]
            ) - sign * (b << np.clip(eb - anchor_ab, 0, 1)[..., None])
            difference_cb = (
                c << np.clip(ec - anchor_cb, 0, 1)[..., None]
            ) - sign * (b << np.clip(eb - anchor_cb, 0, 1)[..., None])
            legal = (np.abs(ea - eb) <= 1) & (np.abs(ec - eb) <= 1)
            legal &= np.max(np.abs(difference_ab), axis=-1) <= 127
            legal &= np.max(np.abs(difference_cb), axis=-1) <= 127
            cost = (
                np.any(difference_ab != 0, axis=-1).astype(np.int64)
                + np.any(difference_cb != 0, axis=-1)
                + np.any(b != 0, axis=-1)
                + pair_cost(c, d)
            )
            best = np.minimum(best, np.where(legal, cost, direct))
    return best


def optimistic_four_cost(codes, exponents, direct):
    """Source guard only: transformed-weight legality is optimistically free."""
    active = np.any(codes != 0, axis=-1)
    anchor = np.min(np.where(active, exponents, 1000), axis=0)
    anchor = np.where(np.any(active, axis=0), anchor, 0)
    shifts = np.where(active, exponents - anchor, 0)
    aligned = codes << np.clip(shifts, 0, 20)[..., None]
    a, b, c, d = aligned
    transformed = np.stack((a - c, b + c, c - b, b - d))
    legal = np.all(shifts <= 20, axis=0)
    legal &= np.max(np.abs(aligned), axis=(0, -1)) <= 127
    legal &= np.max(np.abs(transformed), axis=(0, -1)) <= 127
    cost = np.sum(np.any(transformed != 0, axis=-1), axis=0)
    return np.where(legal, cost, direct)


def filter_menu(codes, exponents):
    """Return per-row/K costs; setup, ports and statistics remain unpriced."""
    codes, exponents = validate(codes, exponents)
    active = np.any(codes != 0, axis=-1)
    direct = sum(pair_cost(codes[i], codes[i + 1]) for i in range(3))
    previous = previous_five_cost(codes, exponents, direct)
    strongest = np.minimum(previous, optimistic_four_cost(codes, exponents, direct))
    combined, five_only = strongest.copy(), previous.copy()
    eligibility = {}
    for sign in (-1, 1):
        mixed, _, legal = single_mix_domain(codes, exponents, sign)
        cost = active.sum(axis=0) + np.any(mixed != 0, axis=-1)
        combined = np.minimum(combined, np.where(legal, cost, strongest))
        five_only = np.minimum(five_only, np.where(legal, cost, previous))
        eligibility[str(sign)] = legal
    return {
        "signed_direct": direct,
        "previous_five": previous,
        "optimistic_four_or_previous": strongest,
        "single_mix_augmented": combined,
        "five_only_augmented": five_only,
        "single_mix_eligibility": eligibility,
    }


def evaluate(codes, exponents, weights, weight_exponents, *, sign=-1):
    """Execute five numerical products on admitted rows, with FP32 retirement.

    Source shape is [4,M,K], weights [3,K,N], N<=128. Weight codes are W7
    with one POT scale per output, shared across taps. The active source
    exponent spread<=1 gives 8*127*63*256<2**24 for every inverse prefix.
    This oracle is not a native integer kernel or arbitrary MMA certificate.
    """
    codes, exponents = np.asarray(codes), np.asarray(exponents)
    if codes.ndim != 3 or exponents.shape != codes.shape[:-1]:
        raise ValueError("source planes and one exponent per row required")
    grouped, steps = validate(codes[:, :, None], exponents[:, :, None])
    weights, weight_exponents = np.asarray(weights), np.asarray(weight_exponents)
    if (
        weights.ndim != 3
        or weights.shape[:2] != (3, codes.shape[-1])
        or not 1 <= weights.shape[-1] <= 128
        or weights.dtype.kind != "i"
        or np.any(weights < -63)
        or np.any(weights > 63)
        or weight_exponents.shape != (weights.shape[-1],)
        or weight_exponents.dtype.kind != "i"
        or np.any(weight_exponents < -50)
        or np.any(weight_exponents > 50)
    ):
        raise ValueError("W7 K/N weights and shared bounded tap scales required")
    mixed, anchor, legal = single_mix_domain(grouped, steps, sign)
    if not legal.all():
        raise ValueError("source row needs direct fallback")
    a, b, c, d = codes.astype(np.float32)
    u, v, w = weights.astype(np.float32)
    ea, eb, ec, ed = exponents
    shared = np.ldexp(
        mixed[:, 0].astype(np.float32) @ v,
        anchor[:, 0, None] + weight_exponents,
    )
    pa = np.ldexp(a @ u, ea[:, None] + weight_exponents)
    pc = np.ldexp(c @ (w - sign * v), ec[:, None] + weight_exponents)
    pb = np.ldexp(b @ (u - sign * v), eb[:, None] + weight_exponents)
    pd = np.ldexp(d @ w, ed[:, None] + weight_exponents)
    return np.stack(((pa + shared) + pc, (pb + sign * shared) + pd))
