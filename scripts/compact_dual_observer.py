"""Stored dual formats and explicit normal IEEE FP32 source-only observation.

Output correction and the receiving backend remain exact in this phase.
Only preparation/validation uses rational descriptors; observer steps use FP32.
"""

import math

import numpy as np

from array_evidence_audit import round_bf16
from native_scalar_gate import ScalarModel, constant, gamma, normal


FORMATS = ("fp32", "bf16", "int8")


def compile_format(values, kind):
    values = np.asarray(values, dtype=np.float64)
    if kind not in FORMATS or values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("a nonempty finite vector and declared format are required")
    steps = []
    if kind == "fp32":
        codes = values.astype(np.float32)
        decoded = codes.copy()
    elif kind == "bf16":
        decoded = round_bf16(values)
        codes = (decoded.view(np.uint32) >> 16).astype(np.uint16)
    else:
        codes = np.empty(len(values), dtype=np.int8)
        decoded = np.empty(len(values), dtype=np.float32)
        for start in range(0, len(values), 256):
            block = values[start:start + 256]
            maximum = float(np.abs(block).max())
            exponent = math.frexp(maximum)[1] - 7 if maximum else 0
            exponent += maximum > math.ldexp(127., exponent)
            q = np.rint(np.ldexp(block, -exponent))
            assert np.abs(q).max() <= 127
            codes[start:start + 256] = q.astype(np.int8)
            decoded[start:start + 256] = np.ldexp(q.astype(np.float32), exponent)
            steps.append(exponent)
    normal(decoded)
    errors = []
    radii = []
    for start in range(0, len(values), 256):
        maximum = float(np.abs(values[start:start + 256] - decoded[start:start + 256].astype(float)).max())
        exponent = math.frexp(maximum)[1] - 1 if maximum else -32768
        if maximum and math.ldexp(1., exponent) < maximum:
            exponent += 1
        errors.append(exponent)
        radii.append(np.float32(math.ldexp(1., exponent)) if maximum else np.float32(0))
    normal(radii)
    steps, errors = np.asarray(steps, dtype=np.int16), np.asarray(errors, dtype=np.int16)
    return codes, decoded, steps, errors, np.asarray(radii, dtype=np.float32)


def tree(values, model):
    level = normal(values).reshape(-1).copy()
    if not len(level):
        raise ValueError("nonempty reduction required")
    model.work["reduction_input_read_bytes"] += level.nbytes
    while len(level) > 1:
        pairs = len(level) // 2
        joined = np.float32(level[:2 * pairs:2] + level[1:2 * pairs:2])
        normal(joined)
        model.work["add"] += pairs
        model.work["reduction_scratch_read_bytes"] += level.nbytes
        level = np.r_[joined, level[-1:]] if len(level) % 2 else joined
        model.work["reduction_scratch_write_bytes"] += level.nbytes
    return np.float32(0) if level[0] == 0 else level[0]


def positive_upper(values, model, *, product_depth=0):
    values = normal(values)
    if np.any(values < 0):
        raise ValueError("positive reduction required")
    depth = product_depth + (len(values) - 1).bit_length()
    value = tree(values, model)
    return model.operation("div", value, constant(1 - gamma(depth), False))


def observe(error, decoded, radii, norm_upper):
    error, decoded = normal(error), normal(decoded)
    if error.ndim != 1 or error.shape != decoded.shape or len(radii) != math.ceil(len(error) / 256):
        raise ValueError("matching source, dual and group radii required")
    model = ScalarModel()
    products = np.float32(error * decoded)
    normal(products)
    model.work["mul"] += len(error)
    model.work["source_error_read_bytes"] += error.nbytes
    model.work["decoded_dual_operand_bytes"] += decoded.nbytes
    estimate = tree(products, model)
    absolute = positive_upper(np.abs(products), model, product_depth=1)
    dot_radius = model.operation("mul", constant(gamma(1 + (len(error) - 1).bit_length()), True), absolute)
    metadata_radius = np.float32(0)
    for j, start in enumerate(range(0, len(error), 256)):
        l1 = positive_upper(np.abs(error[start:start + 256]), model)
        term = model.operation("mul", np.float32(radii[j]), l1)
        metadata_radius = model.operation("add", metadata_radius, term)
    radius = model.operation("add", metadata_radius, dot_radius)
    model.work["compare"] += 1
    coefficient = np.float32(0)
    if abs(estimate) > radius and norm_upper > 0:
        margin = np.float32(abs(estimate) - radius)
        normal(margin)
        model.work["sub"] += 1
        model.work["ulp_step"] += 1
        margin = np.nextafter(margin, np.float32(-math.inf))
        normal(margin)
        coefficient = model.operation("div", margin, norm_upper, upward=False)
        coefficient = np.copysign(coefficient, estimate)
    return dict(estimate=float(estimate), radius=float(radius), dot_radius=float(dot_radius),
                metadata_radius=float(metadata_radius), coefficient=float(coefficient), work=dict(model.work))
