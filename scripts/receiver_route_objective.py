"""Compile and evaluate route choices for a local output and vector differences."""

from itertools import product

from binary_receiver_cut import cost, interaction, minimize
from receiver_sign_information import screen
from receiver_switch_phase import phase


def square(values):
    return sum(value * value for value in values)


def differences(a, b):
    return square(x - y for x, y in zip(a, b, strict=True))


def compile_receiver(reference, modes, positions, edges):
    residuals = [[x - y for x, y in zip(values, reference, strict=True)] for values in modes]
    unary = tuple(tuple(square(row[idx] for idx in part) for row in residuals) for part in positions)
    pairs = []
    energies = []
    norm = square(reference)
    for i, j, left, right in edges:
        norm += differences((reference[k] for k in left), (reference[k] for k in right))
        values = tuple(differences((residuals[a][k] for k in left), (residuals[b][k] for k in right))
                       for a, b in product(range(2), repeat=2))
        exact = -2 * sum((modes[1][x] - modes[0][x]) * (modes[1][y] - modes[0][y])
                         for x, y in zip(left, right, strict=True))
        assert interaction(values) == exact
        pairs.append((i, j, values))
        energies.append(tuple(square(modes[1][k] - modes[0][k] for k in endpoint) for endpoint in (left, right)))
    assert norm > 0
    return norm, unary, pairs, energies


def check_materialized(reference, modes, positions, edges, receiver):
    for labels in ((0,) * len(positions), (1,) * len(positions), tuple(i % 2 for i in range(len(positions)))):
        hybrid = list(reference)
        for indices, side in zip(positions, labels, strict=True):
            for idx in indices:
                hybrid[idx] = modes[side][idx]
        residuals = [x - y for x, y in zip(hybrid, reference, strict=True)]
        direct = square(residuals)
        for _, _, left, right in edges:
            direct += sum(((hybrid[i] - hybrid[j]) - (reference[i] - reference[j]))**2
                          for i, j in zip(left, right, strict=True))
        _, unary, pairs, _ = receiver
        assert direct == cost(unary, pairs, labels)


def frontier(rows):
    """Keep strictly improving receiver error as the work budget grows."""
    best = None
    result = []
    for work, error, labels in sorted(rows):
        if best is None or error < best:
            result.append((work, error, labels))
            best = error
    return result


def supported(points):
    """Lower convex envelope, retaining collinear points to count ties."""
    result = []
    for point in points:
        c, e, _ = point
        while len(result) > 1:
            a, x, _ = result[-2]
            b, y, _ = result[-1]
            if (b - a) * (e - y) >= (c - b) * (y - x):
                break
            result.pop()
        result.append(point)
    return result


def enumerate_scores(work, unary, pairs, switch):
    for labels in product(range(2), repeat=len(unary)):
        total_work = sum(work[label] for label in labels) + switch * sum(labels[i] != labels[j] for i, j, _ in pairs)
        yield total_work, cost(unary, pairs, labels), labels


def normalized(value, norm):
    return value / norm


def solve(receiver, work, switch):
    norm, unary, pairs, energies = receiver
    samples = list(enumerate_scores(work, unary, pairs, switch))
    feasible = frontier(samples)
    scalarized = supported(feasible)
    fixed_modes = frontier(row for row in samples if len(set(row[2])) == 1)
    by_label = {label: (units, error) for units, error, label in samples}
    cheapest_allowed = []
    for divisor in (32, 64, 128, 256, 512):
        bound = norm // divisor**2
        cheapest = next((p for p in feasible if p[1] <= bound), None)
        fixed = next((p for p in fixed_modes if p[1] <= bound), None)
        # Admission can distinguish an unsupported point from every weighted sum.
        cheapest_allowed.append(dict(divisor=divisor, work=None if cheapest is None else cheapest[0],
                                     fixed=None if fixed is None else fixed[0],
                                     unsupported=cheapest is not None and cheapest not in scalarized))

    prices = []
    for mult in (0, 256, 4096, 65536, 1048576):
        dual = max(work) * mult
        x = tuple(tuple(norm * w + dual * local for w, local in zip(work, row, strict=True)) for row in unary)
        y = [(i, j, tuple(dual * value + norm * switch * int(k in (1, 2)) for k, value in enumerate(row)))
             for i, j, row in pairs]
        chosen, cuts = minimize(x, y)
        assert cost(x, y, chosen) == min(norm * c + dual * e for c, e, _ in samples)
        independent = tuple(int(row[1] < row[0]) for row in x)
        c0, e0 = by_label[independent]
        c1, e1 = by_label[chosen]
        assert c0 * norm + dual * e0 >= c1 * norm + dual * e1
        prices.append(dict(multiplier=mult, cuts=cuts, labels=chosen, independent=independent,
                           score_gap=normalized((c0 - c1) * norm + dual * (e0 - e1), norm),
                           sign_information=screen(len(unary), pairs, energies, norm, switch, dual)))
    return dict(frontier=len(feasible), supported=len(scalarized), constraints=cheapest_allowed, prices=prices,
                points=[dict(work=c, error=normalized(e, norm), labels=lab) for c, e, lab in feasible],
                phases=phase(len(unary), pairs, norm, switch))
