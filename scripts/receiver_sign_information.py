"""Diagnose what endpoint energies can certify about a coupled receiver."""

from itertools import product
from random import Random

from binary_receiver_cut import gauge


def parity_graph(edges):
    return [(i, j, (0, 0, 0, value)) for i, j, value in edges]


def bridges(count, edges):
    """Report bridges of the graph of simultaneously possible interactions."""
    result = set()
    for omitted, (start, end) in enumerate(edges):
        adjacent = [[] for _ in range(count)]
        for index, (i, j) in enumerate(edges):
            if index != omitted:
                adjacent[i].append(j)
                adjacent[j].append(i)
        seen = {start}
        pending = [start]
        while pending:
            for other in adjacent[pending.pop()]:
                if other not in seen:
                    seen.add(other)
                    pending.append(other)
        if end not in seen:
            result.add(omitted)
    return result


def robust_cut(count, choices):
    """Decide whether each signing from independent possible signs has a gauge."""
    possible = [(i, j, tuple(s for s in signs if s)) for i, j, signs in choices if any(signs)]
    fixed = [(i, j, signs[0]) for i, j, signs in possible if len(signs) == 1]
    if gauge(count, parity_graph(fixed))[0] is None:
        return False
    ambiguous = {index for index, (_, _, signs) in enumerate(possible) if len(signs) > 1}
    if not ambiguous:
        return True
    return ambiguous <= bridges(count, [(i, j) for i, j, _ in possible])


def endpoint_signs(scale, switch_cost, left_energy, right_energy):
    """The allowed signs of -2*switch_cost +/- 2*scale*sqrt(A B)."""
    radius2 = scale**2 * left_energy * right_energy
    if not radius2 and not switch_cost:
        return (0,)
    if radius2 < switch_cost**2:
        return (-1,)
    if radius2 == switch_cost**2:
        return (-1, 0)
    return (-1, 0, 1)


def screen(count, pairs, energies, norm, switch, scale):
    choices = [(i, j, endpoint_signs(scale, norm * switch, a, b))
               for (i, j, _), (a, b) in zip(pairs, energies, strict=True)]
    actual = []
    for (i, j, values), (_, _, possible) in zip(pairs, choices, strict=True):
        coefficient = scale * (values[0] + values[3] - values[1] - values[2]) - 2 * norm * switch
        sign = (coefficient > 0) - (coefficient < 0)
        assert sign in possible
        actual.append((i, j, sign))
    regular = gauge(count, parity_graph(actual))[0] is not None
    robust = robust_cut(count, choices)
    assert regular or not robust
    return dict(possible_cut_in_all=robust, actual_cut=regular,
                ambiguous_signs=sum(len(signs) > 1 for _, _, signs in choices),
                ambiguous_polarities=sum(-1 in signs and 1 in signs for _, _, signs in choices))


def sign_controls():
    random = Random(7251)
    checked = 0
    for _ in range(250):
        choices = []
        for i in range(4):
            for j in range(i + 1, 4):
                signs = tuple(sign for sign in (-1, 0, 1) if random.randrange(2)) or (0,)
                choices.append((i, j, signs))
        exact = all(gauge(4, parity_graph(zip((i for i, _, _ in choices), (j for _, j, _ in choices),
                                               assignment, strict=True)))[0] is not None
                    for assignment in product(*(signs for _, _, signs in choices)))
        assert robust_cut(4, choices) == exact
        checked += 1
    return checked
