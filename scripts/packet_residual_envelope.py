"""Packet energy bounds and explicit adverse residual directions."""

import numpy as np


def partition(scale_groups, width, cap):
    sizes = scale_groups or (width,)
    assert sum(sizes) == width
    return tuple(min(cap, size - start) for size in sizes for start in range(0, size, cap))


def packet_gram(matrix, sizes):
    stops = np.cumsum((0, *sizes))
    output = np.empty((len(sizes), matrix.shape[0], matrix.shape[0]), dtype=matrix.dtype)
    for index, (lo, hi) in enumerate(zip(stops[:-1], stops[1:], strict=True)):
        packet = matrix[:, lo:hi]
        output[index] = packet @ packet.T
    return output


def energy_groups(residuals, sizes):
    return np.add.reduceat(np.square(residuals), np.cumsum((0, *sizes[:-1])), axis=1)


def ceiling(gram, weights):
    """Coefficients of a block-diagonal norm majorant."""
    operator = np.einsum("i,ijk->jk", 1 / weights, gram)
    return max(0.0, np.linalg.eigvalsh(operator)[-1]) * weights


def same_shape_profiles(gram):
    strength = np.maximum(0.0, np.linalg.eigvalsh(gram)[:, -1])
    normal = np.maximum(strength / strength.max(), 2.0**-32) if strength.max() else np.ones_like(strength)
    return {f"power-{exponent:g}": normal**exponent for exponent in (0., .5, 1., 2.)}


def line_search(energies, moments, toward):
    """Maximize the concave square-root sum on the feasible segment."""
    delta = toward - moments

    def derivative(step):
        state = moments + step * delta
        weight = np.sqrt(energies) / np.sqrt(np.maximum(state, np.maximum(moments * 2.0**-48, np.finfo(float).tiny)))
        return np.dot(delta, weight)

    if derivative(1.) >= 0:
        return toward
    low, high = 0., 1.
    for _ in range(24):
        middle = (low + high) / 2
        if derivative(middle) > 0:
            low = middle
        else:
            high = middle
    return moments + (low + high) / 2 * delta


def query(gram, energies, iterations=10):
    """Witness and convex relaxation bounds for one packet-energy message.

    The costly query is an offline diagnostic. The same objective yields
    reusable static coefficients when called on synthetic packet budgets.
    """
    active = (energies > 0) & (np.trace(gram, axis1=1, axis2=2) > 0)
    if not np.any(active):
        return dict(witness=0., lower_relaxation=0., upper=0., weights=np.ones(len(gram)),
                    direction=np.zeros(gram.shape[1]))
    subset, budget = (gram if np.all(active) else gram[active]), energies[active]
    moments = np.trace(subset, axis1=1, axis2=2) / gram.shape[1]
    initial = moments.copy()
    floor = initial * 2.0**-48
    best_upper, best_witness, best_relaxation = float("inf"), 0., 0.
    best_weight = np.ones(len(gram))
    best_direction = np.zeros(gram.shape[1])
    for _ in range(iterations):
        slopes = np.sqrt(budget / np.maximum(moments, floor))
        eig, axes = np.linalg.eigh(np.einsum("i,ijk->jk", slopes, subset))
        axis = axes[:, -1]
        toward = np.maximum(0.0, np.einsum("j,ijk,k->i", axis, subset, axis))
        witness = np.dot(np.sqrt(budget), np.sqrt(toward))**2
        lower = np.dot(np.sqrt(budget), np.sqrt(np.maximum(moments, 0)))**2
        upper = max(0.0, eig[-1]) * np.sum(budget / slopes)
        if witness > best_witness:
            best_witness, best_direction = witness, axis
        best_relaxation = max(best_relaxation, lower)
        if upper < best_upper:
            best_upper = upper
            best_weight[active] = 1 / slopes
        moments = line_search(budget, moments, toward)
    # Unscored packets still need finite coefficients in a reusable profile.
    best_weight[~active] = np.max(best_weight[active])
    return dict(witness=best_witness, lower_relaxation=best_relaxation, upper=best_upper,
                weights=best_weight / np.max(best_weight), direction=best_direction)


def source_witness(matrix, sizes, budget, direction):
    """Construct an error with the requested packet energies from a receiving axis."""
    stops = np.cumsum((0, *sizes))
    packets = []
    for index, (lo, hi) in enumerate(zip(stops[:-1], stops[1:], strict=True)):
        adjoint = matrix[:, lo:hi].T @ direction
        norm = np.linalg.norm(adjoint)
        if norm:
            adjoint *= np.sqrt(budget[index]) / norm
        else:
            adjoint[0] = np.sqrt(budget[index])
        packets.append(adjoint)
    return np.concatenate(packets)


def shift_profiles(gram, sizes):
    floating = same_shape_profiles(gram)
    mass = np.asarray(sizes, dtype=float)
    strength = np.maximum(0.0, np.linalg.eigvalsh(gram)[:, -1])
    uniform = strength / max(np.finfo(float).tiny, float(strength.max()))
    for label, budget in (
        ("balanced", mass),
        ("quiet-strong", mass / np.maximum(.25, uniform)),
        ("loud-strong", mass * np.maximum(.25, uniform)),
    ):
        floating[label] = query(gram, budget, iterations=8)["weights"]
    # Fix shifts before any learned activations are observed. The receiving
    # spectral ceiling is recomputed for the rounded vector of shifts.
    unique = {}
    for name, weights in floating.items():
        scale = np.maximum(weights / weights.max(), 2.0**-24)
        exponents = tuple(map(int, np.ceil(np.log2(scale))))
        unique.setdefault(exponents, name)
    return {name: exponents for exponents, name in unique.items()}
