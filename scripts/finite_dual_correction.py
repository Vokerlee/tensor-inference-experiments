"""Finite A8 backend allowances and an explicit two-round FP32 correction.

This executable contract uses source/weight metadata and the required candidate
output only. Reference products and exact diagnostics do not enter decisions.
"""

from collections import Counter
from fractions import Fraction as F

import numpy as np

from compact_dual_observer import observe, positive_upper
from native_scalar_gate import ScalarModel, UnsupportedArithmetic, constant, normal


U = F(1, 2 ** 24)
KAPPA = constant(2 * U + U * U, True)


def epilogue(output, direction, coefficient):
    """Two separately rounded FP32 operations; zero is a bitwise bypass."""
    output, direction = normal(output), normal(direction)
    if output.shape != direction.shape:
        raise ValueError("matching output and direction required")
    c = np.float32(coefficient)
    normal(c)
    if c == 0:
        return output.copy()
    product = np.float32(c * direction)
    if np.any((direction != 0) & (product == 0)):
        raise UnsupportedArithmetic("nonzero correction product underflow")
    normal(product)
    return normal(np.float32(output - product))


def correct(error, candidate, decoded, radii, direction, output, metadata):
    error, candidate = normal(error), normal(candidate)
    output, direction = normal(output), normal(direction)
    if error.ndim != 1 or error.shape != candidate.shape or output.ndim != 1 or output.shape != direction.shape:
        raise ValueError("matching source and output vectors required")
    base = observe(error, decoded, radii, metadata["norm_upper"])
    model = ScalarModel()
    source_bound = low_bound = dual_bound = np.float32(0)
    model.work["additional_source_operand_bytes"] += error.nbytes + candidate.nbytes
    for j, first in enumerate(range(0, len(error), 256)):
        e1 = positive_upper(np.abs(error[first:first + 256]), model)
        q1 = positive_upper(np.abs(candidate[first:first + 256]), model)
        beta, alpha = metadata["beta"][j], metadata["alpha"][j]
        model.work["additional_group_metadata_bytes"] += 8
        source_bound = model.operation("add", source_bound, model.operation("mul", beta, e1))
        low_bound = model.operation("add", low_bound, model.operation("mul", beta, q1))
        dual_bound = model.operation("add", dual_bound, model.operation("mul", alpha, q1))
    eta1 = model.operation("mul", metadata["merge_gamma"], low_bound)
    etab = model.operation("mul", metadata["merge_gamma"], dual_bound)
    h1 = model.operation("add", source_bound, eta1)
    radius = model.operation("add", np.float32(base["radius"]), etab)
    estimate = np.float32(base["estimate"])
    model.work["compare"] += 1
    c = margin = np.float32(0)
    if abs(estimate) > radius:
        margin = np.nextafter(np.float32(abs(estimate) - radius), np.float32(-math.inf))
        normal(margin)
        model.work.update(sub=1, ulp_step=1)
        c = np.copysign(model.operation("div", margin, metadata["norm_upper"], upward=False), estimate)
    eta = lhs = rhs = zmax = np.float32(0)
    passed = False
    if c != 0:
        zmax = np.max(np.abs(output))
        model.work["output_max_operand_bytes"] += output.nbytes
        model.work["compare"] += len(output) - 1
        eta = model.operation("add", model.operation("mul", np.float32(U), zmax),
                              model.operation("mul", model.operation("mul", KAPPA, abs(c)), metadata["b_inf_upper"]))
        correction2 = model.operation("mul", model.operation("mul", abs(c), abs(c)), metadata["norm_upper"])
        cross = model.operation("mul", model.operation("mul", np.float32(2), eta),
                                model.operation("add", h1, model.operation("mul", abs(c), metadata["b_l1_upper"])))
        defect2 = model.operation("mul", np.float32(len(output)), model.operation("mul", eta, eta))
        lhs = model.operation("add", model.operation("add", correction2, cross), defect2)
        rhs = model.operation("mul", np.float32(2), model.operation("mul", abs(c), margin, upward=False), upward=False)
        model.work["compare"] += 1
        passed = bool(lhs <= rhs)
    served_c = c if passed else np.float32(0)
    served = epilogue(output, direction, served_c)
    if passed:
        model.work.update(epilogue_mul=len(output), epilogue_sub=len(output),
                          epilogue_output_read_bytes=output.nbytes, epilogue_direction_read_bytes=direction.nbytes,
                          epilogue_output_write_bytes=served.nbytes)
    record = dict(phase1_coefficient=base["coefficient"], estimate=base["estimate"], source_radius=base["radius"],
                  backend_l1_radius=float(eta1), backend_dual_radius=float(etab), error_l1_upper=float(h1),
                  radius=float(radius), margin=float(margin), proposed_coefficient=float(c),
                  coefficient=float(served_c), output_max=float(zmax), epilogue_radius=float(eta),
                  guard_lhs=float(lhs), guard_rhs=float(rhs), status="served" if passed else "backend_zero" if c == 0 else "epilogue_rejected",
                  work=dict(Counter(base["work"]) + model.work), added_work=dict(model.work))
    return served, record
