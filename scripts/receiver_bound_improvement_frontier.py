"""Retrospective two-axis diagnostic for improving a receiver guard."""

from itertools import product

from learned_projected_receiver_floor import RELATIVE, SECTORS, floors
from paired_prefix_bound import add, scaled, subtract
from projected_receiver_floor import loewner_upper, positive


SCALE = 16
REFERENCE_STEPS = (0, 4, 8, 12, 16)


def interpolate(before, after, step):
    return add(scaled(before, SCALE - step), scaled(after, step))


def error_needed(reference, reference_unit, error, actual, divisor, sector):
    """Minimum dyadic tightening of the upper error certificate."""
    def fits(step):
        bound = scaled(interpolate(error, actual, step), reference_unit * divisor**2)
        return positive(subtract(reference, bound), *sector)

    if not fits(SCALE):
        return None
    low, high = 0, SCALE
    while low < high:
        middle = (low + high) // 2
        if fits(middle):
            high = middle
        else:
            low = middle + 1
    assert fits(low) and (low == 0 or not fits(low - 1))
    return low


def frontier(floor, reference, error, actual, divisor, sector):
    lower, lower_unit = floor
    exact_reference = scaled(reference, lower_unit)
    assert loewner_upper(lower, exact_reference) and loewner_upper(actual, error)
    values = [error_needed(interpolate(lower, exact_reference, mix), lower_unit,
                           error, actual, divisor, sector) for mix in REFERENCE_STEPS]
    order = [SCALE + 1 if value is None else value for value in values]
    assert order == sorted(order, reverse=True)
    truth = positive(subtract(reference, scaled(actual, divisor**2)), *sector)
    assert (values[-1] is not None) == truth
    return values


def study(measured):
    _, pairs, _, _ = measured
    records = []
    for pair in pairs:
        choices = floors(pair)
        raw, upper = pair["raw"], pair["error"]
        by_sector = []
        for sector, divisor in product(SECTORS, RELATIVE):
            values = {key: frontier(choices[key][0], raw["reference"], upper, raw["errors"], divisor, sector)
                      for key in ("baseline", "probe16")}
            by_sector.append(dict(sector=sector, divisor=divisor, error_steps=values))
        records.append(dict(left=pair["left"], right=pair["right"], pairing=pair["pairing"], decisions=by_sector))
    return dict(unit=SCALE, reference_steps=REFERENCE_STEPS, rows=records)
