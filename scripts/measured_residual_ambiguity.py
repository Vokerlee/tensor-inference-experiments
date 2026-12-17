"""Ambient completions with fixed narrow codes and a fixed protected panel."""

import numpy as np

from ltx_norm2_lowering_comparison import compare, energy


def unresolved_direction(weight, head, probes):
    """Choose one high-gain direction in the joint observer kernel offline."""
    restrictions = np.column_stack((probes, head))
    eigen, axes = np.linalg.eigh(restrictions.T @ restrictions)
    active = eigen > 1e-10
    observed = (restrictions @ axes[:, active]) / np.sqrt(eigen[active])
    observed = np.linalg.qr(observed, mode="reduced")[0]
    projected = weight @ observed
    gram = weight @ weight.T - projected @ projected.T
    values, left = np.linalg.eigh(gram)
    top = left[:, -1]
    direction = weight.T @ top - observed @ (projected.T @ top)
    magnitude = np.linalg.norm(direction)
    assert magnitude > 0
    np.testing.assert_allclose(magnitude**2, values[-1], rtol=2e-8, atol=1e-11)
    return observed, direction/magnitude


def compatible_alternatives(source, residual, wide, weights, head, observed, direction, program):
    """Alter raw coordinates while preserving the ambient linear observations.

    The alternative is not required to re-encode to fixed_codes. The
    codes are held fixed in this relaxation of the native input contract.
    """
    protected = wide[head]
    tail_response = program.response[~head]
    correction = tail_response @ (program.basis.T @ residual)
    candidate = wide.copy()
    candidate[~head] += weights[~head] @ residual - correction
    fixed_codes = source+residual
    known_part = observed @ (observed.T @ residual)
    unknown_radius = np.linalg.norm(residual-known_part)
    choices = []
    for sign in (-1, 1):
        error = known_part + sign*unknown_radius*direction
        shifted = fixed_codes-error
        reference = weights @ shifted
        np.testing.assert_allclose(energy(error), energy(residual), rtol=1e-9, atol=1e-15)
        np.testing.assert_allclose(program.basis.T @ error, program.basis.T @ residual,
                                   rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(reference[head], protected, rtol=1e-8, atol=1e-10)
        alternate = weights @ fixed_codes
        alternate[head] = reference[head]
        alternate[~head] -= tail_response @ (program.basis.T @ error)
        np.testing.assert_allclose(alternate, candidate, rtol=1e-8, atol=1e-10)
        distance = compare(reference, candidate)[1] / len(wide)
        choices.append(dict(sign=sign, squared_rms=distance, remaining_energy=float(unknown_radius**2)))
    return choices
