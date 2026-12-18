"""Support of a common-reference error from energy and signed projections."""

from dataclasses import dataclass
from math import fsum, sqrt


GROUPS = (128, 32, 8, 2)


def dot(left, right):
    return fsum(x*y for x, y in zip(left, right, strict=True))


def projected(values, group):
    if not group:
        return [0.] * len(values)
    projection = []
    for index in range(0, len(values), group):
        part = values[index:index+group]
        projection.extend([fsum(part) / len(part)] * len(part))
    return projection


def difference(left, right):
    return [x-y for x, y in zip(left, right, strict=True)]


@dataclass(frozen=True)
class ObservedError:
    group: int
    known: list
    radial: list
    radial_energy: float
    tail: float

    @classmethod
    def from_moments(cls, group, signed, energy, source, source_energy, reference_energy):
        source_tail = difference(source, projected(source, group))
        radial_energy = dot(source_tail, source_tail)
        remaining = max(0., energy - dot(signed, signed))
        known_dot = dot(signed, source)
        radial_dot = (source_energy - reference_energy + energy) / 2 - known_dot
        if radial_energy <= 1e-24 * source_energy:
            return cls(group, signed, [], 0., remaining)
        coefficient = radial_dot / radial_energy
        consumed = radial_dot * coefficient
        assert consumed <= remaining + 1e-12 * (source_energy + reference_energy + energy)
        return cls(group, [x + coefficient*y for x, y in zip(signed, source_tail, strict=True)],
                   source_tail, radial_energy, max(0., remaining - consumed))

    def cross_interval(self, delta):
        tail = difference(delta, projected(delta, self.group))
        squared = dot(tail, tail)
        if self.radial:
            inner = dot(self.radial, tail)
            squared = max(0., squared - inner**2/self.radial_energy)
        center = dot(delta, self.known)
        radius = sqrt(self.tail * squared)
        return center - radius, center + radius


def error_bounds(original, source, candidates):
    """Bounds on pre-normalization error with the exact native moments supplied."""
    incoming = difference(source, original)
    energy = dot(incoming, incoming)
    x_energy = dot(original, original)
    y_energy = dot(source, source)
    groups = (0, *GROUPS)
    views = {group: ObservedError.from_moments(group, projected(incoming, group), energy,
                                              source, y_energy, x_energy) for group in groups}
    rows = {}
    for mode, candidate in candidates.items():
        delta = difference(candidate, source)
        added = dot(delta, delta)
        true_cross = dot(delta, incoming)
        radius = sqrt(energy * added)
        intervals = {'norm': (-radius, radius)}
        intervals.update({f'radial/{group}': views[group].cross_interval(delta) for group in groups})
        tolerance = 2e-13 * (x_energy + y_energy + added)
        low, high = intervals['norm']
        for key, (left, right) in intervals.items():
            # Intersect the preceding valid bounds. At finite
            # precision a more informative decomposition can round higher.
            low, high = max(low, left), min(high, right)
            assert low - tolerance <= true_cross <= high + tolerance
            intervals[key] = (max(0., energy + added + 2*low - tolerance),
                              max(0., energy + added + 2*high + tolerance))
        residual = difference(candidate, original)
        actual = dot(residual, residual)
        assert all(left - tolerance <= actual <= right + tolerance for left, right in intervals.values())
        rows[mode] = (dot(candidate, candidate), intervals, actual, true_cross)
    return x_energy, rows


def normalized_error(reference, target, distance, channels, epsilon):
    x, z = sqrt(reference), sqrt(target)
    a, b = sqrt(reference / channels + epsilon), sqrt(target / channels + epsilon)
    return (x/a-z/b)**2 + max(0., distance - (x-z)**2)/(a*b)


def controls():
    cases = 0
    # Equal reference and error norms in these two cases. A signed
    # coordinate contrast alone distinguishes reinforcement and cancellation.
    source = (3., 3., 3., 3.)
    candidate = (4., 4., 2., 2.)
    cases_data = [(2., 2., 4., 4.), (4., 4., 2., 2.)]
    results = [error_bounds(x, source, {'candidate': candidate})[1]['candidate'] for x in cases_data]
    assert results[0][1]['norm'] == results[1][1]['norm']
    assert results[0][2] == 16 and results[1][2] == 0
    assert all(abs(bound - 16) < 1e-9 for bound in results[0][1]['radial/2'])
    assert all(bound < 1e-9 for bound in results[1][1]['radial/2'])
    cases += 2
    for incoming in ((0., 0., 0., 0.), (3., -3., 2., -2.), (5., -4., -1., 0.)):
        for source in ((0., 0., 0., 0.), (1., 2., 3., 4.), (2., 2., -2., -2.)):
            reference = difference(source, incoming)
            for delta in ((0., 0., 0., 0.), (4., 2., -4., -2.)):
                error_bounds(reference, source, {'candidate': [x+y for x, y in zip(source, delta)]})
                cases += 1
    return cases
