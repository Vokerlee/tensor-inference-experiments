"""Exact reference intervals from actual residual statistics and useful outputs.

This specification uses classical interval projection, not a new theorem.
Fraction evaluation/reference products are offline. The proposed online path
uses prepared group coefficients, current residual statistics and already
computed projection outputs; no auxiliary receiving GEMM is added.
"""

from fractions import Fraction as F

from covariance_bias_correction import grouped_interval, grouped_metadata


def activate(value, kind):
    if kind == 'identity':
        return value
    if kind == 'relu':
        return max(F(0), value)
    raise ValueError('Only exact identity and ReLU contracts are implemented')


def multiply_intervals(left, right):
    if left[0] > left[1] or right[0] > right[1]:
        raise ValueError('Ordered interval endpoints required')
    corners = [a * b for a in left for b in right]
    return min(corners), max(corners)


def clamp(value, interval):
    lower, upper = interval
    if lower > upper:
        raise ValueError('Ordered interval endpoints required')
    return min(upper, max(lower, value))


def linear_reference_interval(projected, metadata, residual, groups, arithmetic_radius=F(0)):
    if arithmetic_radius < 0:
        raise ValueError('Nonnegative arithmetic allowance required')
    center, radius = grouped_interval(metadata, residual, groups)
    radius += arithmetic_radius
    return (projected - center - radius, projected - center + radius), (center, radius)


def evaluate(source, codes, u, v, groups, activation='identity'):
    x, q = tuple(map(F, source)), tuple(map(F, codes))
    if not x or len(q) != len(x) or len(u) != len(x) or len(v) != len(x):
        raise ValueError('Compatible nonempty source, codes and receiving rows required')
    if sorted(i for group in groups for i in group) != list(range(len(x))) or any(not group for group in groups):
        raise ValueError('Groups must partition the source coordinates')
    residual = tuple(a - b for a, b in zip(q, x, strict=True))
    metadata_u, metadata_v = [grouped_metadata(w, groups) for w in (u, v)]
    # These are the two ordinary useful projections, not extra observer products.
    projected_u = sum(a * b for a, b in zip(u, q, strict=True))
    projected_v = sum(a * b for a, b in zip(v, q, strict=True))
    reference_u, error_u = linear_reference_interval(projected_u, metadata_u, residual, groups)
    reference_v, error_v = linear_reference_interval(projected_v, metadata_v, residual, groups)
    activated_interval = tuple(activate(value, activation) for value in reference_u)
    reference_interval = multiply_intervals(activated_interval, reference_v)
    candidate = activate(projected_u, activation) * projected_v
    corrected = clamp(candidate, reference_interval)
    mean_only = activate(projected_u - error_u[0], activation) * (projected_v - error_v[0])
    separate = activate(clamp(projected_u, reference_u), activation) * clamp(projected_v, reference_v)
    # Full reference products below are offline audit oracles ONLY.
    true_u = sum(a * b for a, b in zip(u, x, strict=True))
    true_v = sum(a * b for a, b in zip(v, x, strict=True))
    reference = activate(true_u, activation) * true_v
    assert reference_interval[0] <= reference <= reference_interval[1]
    squared = {name: (value - reference) ** 2 for name, value in
        (('uncorrected', candidate), ('joint_projection', corrected), ('mean_only', mean_only),
         ('separate_projection', separate), ('reference_oracle', reference))}
    assert squared['joint_projection'] <= squared['uncorrected'] - (corrected - candidate) ** 2
    return dict(source=list(x), codes=list(q), u=list(u), v=list(v), groups=[list(g) for g in groups],
        activation=activation, residual=list(residual), metadata_u=metadata_u, metadata_v=metadata_v,
        group_statistics=[dict(mean=sum(residual[i] for i in group) / len(group),
                               minimum=min(residual[i] for i in group), maximum=max(residual[i] for i in group))
                          for group in groups],
        projected=[projected_u, projected_v], receiving_error_center_radius=[error_u, error_v],
        reference_projections=[reference_u, reference_v], reference_interval=reference_interval,
        candidate=candidate, corrected=corrected, mean_only=mean_only, separate_projection=separate,
        reference=reference, squared_error=squared)


def linear_witness(source, codes, weights, groups):
    x, q = tuple(map(F, source)), tuple(map(F, codes))
    residual = tuple(a - b for a, b in zip(q, x, strict=True))
    metadata = grouped_metadata(weights, groups)
    candidate = sum(a * b for a, b in zip(weights, q, strict=True))
    interval, (center, radius) = linear_reference_interval(candidate, metadata, residual, groups)
    reference = sum(a * b for a, b in zip(weights, x, strict=True))
    assert interval[0] <= reference <= interval[1]
    return dict(metadata=metadata, center=center, radius=radius, reference_interval=interval,
                candidate=candidate, reference=reference, corrected=clamp(candidate, interval))


def witnesses():
    padding = []
    for width in (128, 256):
        for active in (9, 25):
            source = [-F(1, 4)] * active + [F(0)] * (width - active)
            codes = [0] * width
            weights = [1] * active + [0] * (width - active)
            physical = linear_witness(source, codes, weights, (tuple(range(width)),))
            logical = linear_witness(source, codes, weights, (tuple(range(active)), tuple(range(active, width))))
            assert physical['corrected'] == 0
            assert logical['corrected'] == logical['reference'] == -F(active, 4)
            padding.append(dict(width=width, active=active, physical=physical, logical=logical,
                source_only_bytes_if_padding_implicit=dict(bf16=2 * active, int8_plus_12byte_header=active + 12),
                scope='Constructed mask; no assertion that kernel area alone equals native reduction length'))
    permutations = [linear_witness(x, (0, 0), (1, -1), ((0, 1),))
                    for x in ((F(1, 4), -F(1, 4)), (-F(1, 4), F(1, 4)))]
    assert permutations[0]['reference'] == -permutations[1]['reference']
    assert all(record['center'] == record['corrected'] == 0 for record in permutations)
    return dict(padding=padding, linear_permutations=permutations,
        independent_preactivation=dict(reference=F(1), original_product=F(1),
            modified_product=F(3, 4), modified_squared_error=F(1, 16)))
