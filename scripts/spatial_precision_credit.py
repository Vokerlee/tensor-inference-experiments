"""Causal spatial-row precision credit for disjoint channel panels."""

from collections import Counter

from ltx_return_codec import codec
from ltx_return_cut_guard import on_grid, squared
from ltx_return_refinement import round_bound


MENU = ('int8', 'int10', 'int12', 'bf16', 'fp32')
OBSERVERS = ('cover', 'bins', 'exact')


def bound_at(bit_length, step):
    if not bit_length:
        return 0
    largest = (1 << bit_length) - 1
    return min(largest, step)**2


def covering_radii(grid, observer):
    peak = max(map(abs, grid))
    if peak >= 1 << 275:
        raise ValueError('carrier outside the supported finite range')
    if not peak:
        return dict.fromkeys(MENU, 0)
    if observer == 'bins':
        bins = Counter(abs(value).bit_length() for value in grid)
    else:
        bins = {peak.bit_length(): len(grid)}
    radii = {}
    for mode in MENU[:-2]:
        limit = (1 << (int(mode[3:]) - 1)) - 1
        required = (peak + limit - 1) // limit
        shift = (required - 1).bit_length()
        # If the selected grid is as fine as the binary32 lattice, the
        # covering code preserves every input bit.
        half = 1 << (shift - 1) if shift else 0
        radii[mode] = sum(count * bound_at(bits, half) for bits, count in bins.items())
    radii['bf16'] = sum(count * bound_at(bits, 1 << max(15, bits - 9))
                        for bits, count in bins.items())
    radii['fp32'] = 0
    return radii


def panel(values):
    grid = on_grid(values)
    initial = squared(grid)
    codes = {mode: codec(values, mode) for mode in MENU}
    actual = {mode: squared(x - y for x, y in zip(grid, on_grid(code), strict=True))
              for mode, code in codes.items()}
    estimates = {'exact': actual}
    for observer in ('cover', 'bins'):
        estimates[observer] = covering_radii(grid, observer)
    assert all(estimates['exact'][mode] <= estimates['bins'][mode] <= estimates['cover'][mode]
               for mode in MENU)
    return initial, estimates, codes


def decide(prior, mass, error, divisor):
    """Spend only certified prefix slack and round the stored state inward."""
    funded = prior + round_bound(mass, False)
    scale = (divisor + 1)**2
    for mode in MENU:
        charge = scale * round_bound(error[mode], True)
        if funded >= charge:
            return mode, round_bound(funded - charge, False)
    raise AssertionError('the exact reference mode always fits')


def controls():
    cases = 0
    for exponent in (-149, -142, -135, -126, -60, -8, 0, 65, 110):
        scale = 2.0**exponent
        for data in ((0, 1, -3, 5), (1, 127, 128, -129), (1, -13, 513, -1025)):
            panel([scale * x for x in data])
            cases += 1
    no_error = dict.fromkeys(MENU, 0)
    uniform = dict.fromkeys(MENU[:-1], 2)
    uniform['fp32'] = 0
    for divisor in (1, 128, 256):
        scale = (divisor + 1)**2
        mode, credit = decide(0, 2 * scale, no_error, divisor)
        assert mode == 'int8' and credit <= 2 * scale
        assert decide(0, scale, uniform, divisor)[0] == 'fp32'
        assert decide(credit, scale, uniform, divisor)[0] == 'int8'
        assert decide(0, 0, no_error, divisor) == ('int8', 0)
        cases += 4
    return cases
