"""Numerical cone containment diagnostics for conditional receiving ellipsoids."""

import numpy as np


def cone_tangent_squared(divisor):
    cosine = 1 - 0.5 / divisor**2
    return ((1 - cosine) * (1 + cosine)) / cosine**2


def quadratic_maximum(matrix, linear, constant, radius_squared):
    """Return a trust-region dual value and the value of a feasible witness."""
    spectrum, vectors = np.linalg.eigh(matrix)
    return diagonal_quadratic_maximum(spectrum, vectors.T @ linear, constant, radius_squared)


def diagonal_quadratic_maximum(spectrum, slopes, constant, radius_squared):
    """Solve the same quadratic when the ascending eigensystem is supplied."""
    if not radius_squared:
        return constant, constant
    scale = max(abs(spectrum[0]), abs(spectrum[-1]), np.linalg.norm(slopes), 1e-280)
    radius = np.sqrt(radius_squared)
    boundary = max(0.0, float(spectrum[-1]))
    lo = boundary + scale * 1e-13
    hi = lo + np.linalg.norm(slopes) / radius
    for _ in range(52):
        middle = (lo + hi) / 2
        unconstrained = slopes / (middle - spectrum)
        if np.dot(unconstrained, unconstrained) > radius_squared:
            lo = middle
        else:
            hi = middle
    denominators = hi - spectrum
    optimal = slopes / denominators
    dual = constant + hi * radius_squared + np.dot(slopes, optimal)
    norm = np.linalg.norm(optimal)
    if norm > radius:
        optimal *= radius / norm
    elif spectrum[-1] > 0:
        # Complete a feasible witness in the nearly singular top direction.
        free = np.sqrt(max(0.0, radius_squared - np.dot(optimal[:-1], optimal[:-1])))
        optimal[-1] = -free if slopes[-1] < 0 else free
    witness = constant + np.dot(spectrum, np.square(optimal)) + 2 * np.dot(slopes, optimal)
    return float(dual), float(witness)


def containment(center, axis, covariance, radius_squared, divisor):
    tangent = cone_tangent_squared(divisor)
    direction = covariance.T @ axis
    axial = np.dot(center, axis)
    variance = max(0.0, np.dot(direction, direction))
    front = axial > np.sqrt(radius_squared * variance)
    matrix = covariance.T @ covariance - (1 + tangent) * np.outer(direction, direction)
    linear = covariance.T @ center - (1 + tangent) * axial * direction
    off_axis = center - axial * axis
    constant = np.dot(off_axis, off_axis) - tangent * axial**2
    dual, witness = quadratic_maximum(matrix, linear, constant, radius_squared)
    return front, dual, witness


def orthonormal_span(vectors):
    basis = []
    for original in vectors:
        norm = np.linalg.norm(original)
        if not norm:
            continue
        candidate = original / norm
        for _ in range(2):
            for known in basis:
                candidate -= np.dot(known, candidate) * known
        remain = np.linalg.norm(candidate)
        if remain > 1e-10:
            basis.append(candidate / remain)
    return np.asarray(basis).T


def envelope(center, axis, spectrum, directions, count):
    """Restrict the rank-count spectral majorant to at most count + 3 dimensions."""
    tail = spectrum[count] if count < len(spectrum) else 0.0
    top = directions[:, :count]
    basis = orthonormal_span([*top.T, axis, center])
    shape = basis.shape[1]
    normal_center = basis.T @ center
    normal_axis = basis.T @ axis
    head = basis.T @ top
    gram = np.eye(shape) * tail + (head * (spectrum[:count] - tail)) @ head.T
    if shape < len(axis):
        extended = np.eye(shape + 1) * tail
        extended[:shape, :shape] = gram
        gram = extended
        normal_center = np.append(normal_center, 0)
        normal_axis = np.append(normal_axis, 0)
    eig, vec = np.linalg.eigh(gram)
    factor = vec * np.sqrt(np.maximum(0, eig))
    return normal_center, normal_axis, factor


def scaled_covariance(operator):
    eigenvalues, vectors = np.linalg.eigh(operator @ operator.T)
    values = np.maximum(0.0, eigenvalues[::-1])
    return values, vectors[:, ::-1]
