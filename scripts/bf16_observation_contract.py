"""Conservative BF16 observation enclosures; no candidate GEMM is executed."""

import numpy as np


PANEL = 128


def bf16_words(values):
    """FP32 RNE to BF16 words, identifying the two numeric zeros."""
    words = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    rounded = ((words + np.uint32(0x7FFF) + ((words >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where((rounded & 0x7FFF) == 0, np.uint16(0), rounded)


def outward32(values, *, upper):
    """Round a binary64 enclosure endpoint outward to binary32."""
    direction = np.inf if upper else -np.inf
    with np.errstate(over="ignore", invalid="raise"):
        result = values.astype(np.float32)
        inward = result.astype(np.float64) < values if upper else result.astype(np.float64) > values
        return np.where(inward, np.nextafter(result, np.float32(direction)), result)


def endpoint_words(lower, upper):
    low_word, high_word = bf16_words(lower), bf16_words(upper)
    certified = (low_word == high_word) & ((high_word & 0x7F80) != 0x7F80)
    return low_word, high_word, certified


def panel_observations(candidate, error, reference, accepted):
    """Retain every row and real tail, comparing two absmax enclosures."""
    if (candidate.dtype != np.float32 or reference.dtype != np.float32
            or error.dtype != np.float32 or accepted.dtype != np.bool_
            or candidate.ndim != 2 or min(candidate.shape) < 1
            or any(value.shape != candidate.shape for value in (error, reference, accepted))
            or any(not np.isfinite(value).all() for value in (candidate, error, reference))
            or (error < 0).any()):
        raise ValueError("matching nonempty finite FP32 matrices, nonnegative bounds and bool mask required")
    columns = {key: [] for key in (
        "lower", "upper", "uniform_lower", "uniform_upper", "certified",
        "uniform_certified", "legacy_all", "box_all", "candidate_word", "reference_word",
    )}
    for start in range(0, candidate.shape[1], PANEL):
        selection = slice(start, start + PANEL)
        c, e = candidate[:, selection].astype(np.float64), error[:, selection].astype(np.float64)
        absolute = np.abs(c)
        # One binary64 nextafter protects sums even when the operand exponents differ widely.
        element_lower = np.nextafter(absolute - e, -np.inf)
        element_upper = np.nextafter(absolute + e, np.inf)
        lower = outward32(np.maximum(0, element_lower.max(axis=1)), upper=False)
        upper = outward32(element_upper.max(axis=1), upper=True)
        maximum, radius = absolute.max(axis=1), e.max(axis=1)
        uniform_lower = outward32(np.maximum(0, np.nextafter(maximum - radius, -np.inf)), upper=False)
        uniform_upper = outward32(np.nextafter(maximum + radius, np.inf), upper=True)
        cell_low = outward32(np.nextafter(c - e, -np.inf), upper=False)
        cell_high = outward32(np.nextafter(c + e, np.inf), upper=True)
        values = dict(
            lower=lower, upper=upper, uniform_lower=uniform_lower, uniform_upper=uniform_upper,
            certified=endpoint_words(lower, upper)[2],
            uniform_certified=endpoint_words(uniform_lower, uniform_upper)[2],
            legacy_all=accepted[:, selection].all(axis=1),
            box_all=endpoint_words(cell_low, cell_high)[2].all(axis=1),
            candidate_word=bf16_words(np.abs(candidate[:, selection]).max(axis=1)),
            reference_word=bf16_words(np.abs(reference[:, selection]).max(axis=1)),
        )
        for key, value in values.items():
            columns[key].append(value)
    return {key: np.stack(value, axis=1) for key, value in columns.items()}


def counts(arrays):
    return dict(
        panels=int(arrays["certified"].size),
        certified=int(arrays["certified"].sum()),
        uniform_certified=int(arrays["uniform_certified"].sum()),
        legacy_all=int(arrays["legacy_all"].sum()),
        box_all=int(arrays["box_all"].sum()),
        certified_without_legacy=int((arrays["certified"] & ~arrays["legacy_all"]).sum()),
        certified_without_box=int((arrays["certified"] & ~arrays["box_all"]).sum()),
        candidate_amax_mismatches=int((arrays["candidate_word"] != arrays["reference_word"]).sum()),
    )
