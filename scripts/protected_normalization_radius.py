"""Exact aggregate error radius when normalized pairs share protected coordinates."""

from math import fsum, sqrt


def point_limit(floor_square, error_square):
    """Worst visible squared chord with fixed protected part and epsilon."""
    return error_square / (floor_square + error_square / 4.0)


def radius(norms, squared_chord_budget):
    """Least total error energy needed to reach the given pooled chord budget.

    The inputs are norms of the protected coordinates including augmentation.
    A budget is a sum of per-position squared chords, between zero and 4n.
    Returns the energy and an optimal array of per-position squared chords.
    """
    if not norms or min(norms) <= 0 or not 0 <= squared_chord_budget < 4 * len(norms):
        raise ValueError("positive protected norms and a finite chord budget required")
    if squared_chord_budget == 0:
        return 0.0, [0.0] * len(norms)
    ordered = sorted(norms)
    target = squared_chord_budget / 4
    prefix = 0.0
    for active, value in enumerate(ordered, start=1):
        prefix += value
        if active > target:
            level = prefix / (active - target)
            if active == len(ordered) or level <= ordered[active]:
                break

    allocation = [4.0 * max(0.0, 1.0 - value / level) for value in norms]
    energy = fsum(4.0 * value * max(0.0, level - value) for value in norms)
    return energy, allocation


def dual_radius(norms, squared_chord_budget, level):
    """Any positive level yields a lower bound on the required input energy."""
    penalty = fsum(4.0 * max(0.0, level - value)**2 for value in norms)
    return level * level * squared_chord_budget - penalty


def derive_level(norms, allocation):
    pairs = ((norm, loss) for norm, loss in zip(norms, allocation, strict=True) if loss > 0)
    norm, loss = next(pairs)
    return norm / (1.0 - loss / 4)


def check_controls():
    from math import isclose
    from random import Random

    def chord(a, b):
        a_norm, b_norm = (sqrt(fsum(x*x for x in v)) for v in (a, b))
        return fsum((x/a_norm - y/b_norm)**2 for x, y in zip(a, b, strict=True))

    generator = Random(10757)
    checked = 0
    for count in (1, 2, 4, 8, 32):
        for _ in range(160):
            floor = [2.0**generator.randrange(-6, 6) for _ in range(count)]
            total = 4 * count * generator.choice((1/4096, 1/32, 1/2, 3/4, 63/64))
            energy, target = radius(floor, total)
            level = derive_level(floor, target)
            assert isclose(fsum(target), total, rel_tol=2e-10)
            assert isclose(dual_radius(floor, total, level), energy, rel_tol=2e-10)
            spent = certificate = 0.0
            for value, loss in zip(floor, target, strict=True):
                difference_square = value**2 * loss / (1.0 - loss / 4)
                extent = sqrt(difference_square) / 2
                spent += difference_square
                certificate += chord((value, -extent), (value, extent))
                assert max(0.0, level - value) == 0.0 or loss > 0.0
            assert isclose(spent, energy, rel_tol=2e-10)
            assert isclose(certificate, total, rel_tol=2e-10)
            for _ in range(4):
                weights = [generator.random() for _ in floor]
                another = [total * v / fsum(weights) for v in weights]
                if max(another) < 4:
                    cost = fsum(value**2 * loss / (1.0 - loss / 4)
                                for value, loss in zip(floor, another, strict=True))
                    assert cost >= energy * (1.0 - 1e-10)
            checked += 1
    for _ in range(2048):
        fixed = 2.0**generator.randrange(-4, 5)
        x = tuple(generator.uniform(-4, 4) for _ in range(3))
        y = tuple(generator.uniform(-4, 4) for _ in x)
        delta = fsum((a - b)**2 for a, b in zip(x, y, strict=True))
        assert chord((fixed, *x), (fixed, *y)) <= point_limit(fixed**2, delta) + 1e-14
        checked += 1
    assert radius([1, 2], 0) == (0.0, [0.0, 0.0])
    assert radius([1, 2], 2)[1] == [2.0, 0.0]
    return checked


def capped_chord(norms, total_energy, peak_energy):
    """Enclose the pooled chord when each site also has an energy ceiling."""
    if total_energy < 0 or peak_energy < 0:
        raise ValueError("nonnegative energy bounds required")
    if min(total_energy, peak_energy) == 0:
        return 0.0, [0.0] * len(norms)
    if total_energy >= len(norms) * peak_energy:
        allocation = [peak_energy] * len(norms)
        return fsum(point_limit(a*a, peak_energy) for a in norms), allocation

    def assign(level):
        return [min(peak_energy, max(0.0, 4.0*a*(level-a))) for a in norms]

    lower = min(norms)
    upper = max(a + peak_energy / (4.0*a) for a in norms)
    for _ in range(48):
        level = (lower + upper) / 2.0
        if fsum(assign(level)) > total_energy:
            upper = level
        else:
            lower = level
    allocation = assign(lower)
    multiplier = 1.0 / lower**2
    # Evaluate the weak dual bound at the last feasible level, and keep the
    # feasible energy vector to reconstruct the sharpness witness.
    bound = multiplier*total_energy + fsum(
        point_limit(a*a, e) - multiplier*e for a, e in zip(norms, allocation, strict=True))
    return bound, allocation


def check_capped_controls():
    from math import isclose
    from random import Random

    generator = Random(10758)
    checked = 0
    for count in (1, 2, 4, 8, 32):
        for _ in range(128):
            norms = [2.0**generator.randrange(-5, 6) for _ in range(count)]
            peak = 2.0**generator.randrange(-8, 4)
            total = peak*generator.uniform(0, 1.5*count)
            bound, alloc = capped_chord(norms, total, peak)
            assert all(0 <= e <= peak for e in alloc)
            assert fsum(alloc) <= total * (1.0 + 1e-12)
            realized = fsum(point_limit(a*a, e) for a, e in zip(norms, alloc, strict=True))
            assert isclose(bound, realized, rel_tol=1e-8, abs_tol=1e-12)
            for _ in range(4):
                feasible = [peak*generator.random() for _ in norms]
                factor = min(1.0, total/fsum(feasible))
                trial = fsum(point_limit(a*a, e*factor) for a, e in zip(norms, feasible, strict=True))
                assert trial <= bound + 1e-12
            checked += 1
    return checked
