"""Numerical controls for probability mass versus the receiving value product.

Prefix rounding and value centering are known techniques, not claimed novel.
FP64 here is a diagnostic oracle, not the proposed hardware accumulator.
"""

import numpy as np

from fp8_reference_audit import round_e4m3


def encode(probabilities, mode):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or min(p.shape) < 1 or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("nonempty finite nonnegative probability rows required")
    if mode not in ("nearest8", "prefix8", "fp8"):
        raise ValueError("unknown probability rounding mode")
    levels = 448 if mode == "fp8" else 255
    maximum = p.max(axis=1, keepdims=True)
    scale = np.where(maximum > 0, maximum / levels, 1)
    normalized = p / scale
    if mode == "nearest8":
        codes = np.rint(normalized).astype(np.int32)
    elif mode == "prefix8":
        # Half-up rounding is translation invariant at integer offsets; even
        # ties could otherwise produce a 256 jump for an exact 255 increment.
        cumulative = np.floor(np.cumsum(normalized, axis=1) + 0.5)
        codes = np.diff(cumulative, axis=1, prepend=0).astype(np.int32)
    else:
        codes = round_e4m3(np.minimum(normalized, 448)).astype(np.float64)
    if np.any(codes < 0) or np.any(codes > levels):
        raise ValueError("rounding exceeded the declared operand range")
    return codes, scale


def controls(probabilities, values, group=64):
    p, v = np.asarray(probabilities, np.float64), np.asarray(values, np.float64)
    if (
        p.ndim != 2
        or v.ndim != 2
        or p.shape[1] != v.shape[0]
        or min(*p.shape, *v.shape) < 1
        or not np.isfinite(v).all()
        or not isinstance(group, int)
        or group < 1
    ):
        raise ValueError(
            "matching probability/value matrices and positive group required"
        )
    outputs = {"native": p @ v, "value8": np.zeros((p.shape[0], v.shape[1]))}
    for mode in ("nearest8", "prefix8", "fp8"):
        for centered in (False, True):
            outputs[mode + ("-centered" if centered else "")] = np.zeros_like(
                outputs["native"]
            )
    masses = {mode: np.zeros(p.shape[0]) for mode in ("nearest8", "prefix8", "fp8")}
    for start in range(0, p.shape[1], group):
        pp, vv = p[:, start : start + group], v[start : start + group]
        maximum = np.max(np.abs(vv), axis=0, keepdims=True)
        vs = np.where(maximum > 0, maximum / 127, 1)
        vq = np.rint(vv / vs).astype(np.int32)
        restored = vq * vs
        outputs["value8"] += pp @ restored
        for mode in masses:
            codes, scale = encode(pp, mode)
            decoded = codes * scale
            mass_error = np.sum(pp - decoded, axis=1)
            masses[mode] += mass_error
            # UINT8 x INT8 partials contain <=group products. FP64 is an
            # offline exact dot oracle, not an asserted hardware requirement.
            product = codes.astype(np.float64) @ vq.astype(np.float64)
            rounded = product * scale * vs
            outputs[mode] += rounded
            outputs[mode + "-centered"] += rounded + mass_error[
                :, None
            ] * restored.mean(axis=0)
    return outputs, masses


def transfer_identity(errors, values):
    """Summation-by-parts identity and a deterministic variation bound."""
    e, v = np.asarray(errors, np.float64), np.asarray(values, np.float64)
    prefix = np.cumsum(e)
    terms = prefix[-1] * v[-1] + prefix[:-1] @ (v[:-1] - v[1:])
    bound = (
        abs(prefix[-1]) * np.linalg.norm(v[-1])
        + np.max(np.abs(prefix[:-1]), initial=0)
        * np.linalg.norm(v[:-1] - v[1:], axis=1).sum()
    )
    return terms, float(bound)
