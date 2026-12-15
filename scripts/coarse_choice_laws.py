"""Structural rank-one precision-order predictions under explicit coarse choices."""

from dataclasses import dataclass
from itertools import product


FORMAT = "coarse-choice-law-v1"
MODES = ("FIXED", "ADJACENT", "FULL", "UNBOUNDED")
CONTEXTS = ("BOUND", "ACTUAL3")


@dataclass(frozen=True)
class Case:
    context: str
    row: tuple[int, ...]
    mode: str


def bound_rows() -> list[tuple[int, ...]]:
    rows = {row for size in range(1, 4)
            for row in product(range(-2, 3), repeat=size)}
    chains = (
        (1, 5, 30, 180, 1080, 6480),
        (1, 1, 10, 60, 360, 2160),
        (1, 6, 42, 294, 2058, 14406),
        (1, 1, 12, 84, 588, 4116),
        (1, -1, 11, -77, 528, -3630),
    )
    for chain in chains:
        for size in range(2, 6):
            for delta in (-1, 0, 1):
                last = chain[size - 1]
                value = (1 if last > 0 else -1) * (abs(last) + delta)
                rows.add(chain[:size - 1] + (value,))
    for value in (8, 9, 16, 39, 40, 41, 47, 48, 49, 64, 128, 1024):
        rows.update(((value, 8), (value, -8)))
    rows.update(((1, -1, 11), (1, 1, 11), (11, -1, 1), (11, 1, 1),
                 (-1, 1, -11), (-1, -1, -11), (0, 1, 0, -1, 11),
                 (0, 1, 0, 1, 11), (1, -1, 11, 0), (1, 1, 11, 0), (3, 1)))
    return sorted(rows, key=lambda row: (len(row), row))


def cases() -> list[Case]:
    actual = sorted(((1, 1, 1), (3, 1), (1, 1), (0, 1, 1), (0, 0)),
                    key=lambda row: (len(row), row))
    return [Case(context, row, mode)
            for context, rows in (("BOUND", bound_rows()), ("ACTUAL3", actual))
            for row in rows for mode in MODES]


def predicted_bound(row: tuple[int, ...], mode: str) -> bool:
    active = sorted((value for value in row if value), key=abs)
    if mode == "FIXED":
        return True
    if mode == "UNBOUNDED":
        return len(active) <= 1 or (len(active) == 2
                                   and abs(active[0]) == abs(active[1]))
    if mode not in ("ADJACENT", "FULL"):
        raise ValueError("unknown action domain")
    for index, value in enumerate(active):
        if index == 0 or (index == 1 and abs(value) == abs(active[0])):
            continue
        lower = active[:index]
        threshold = 5 * sum(abs(coefficient) for coefficient in lower)
        if mode == "FULL":
            positive = sum(abs(coefficient) for coefficient in lower
                           if coefficient * value > 0)
            negative = sum(abs(coefficient) for coefficient in lower
                           if coefficient * value < 0)
            threshold += max(positive, negative)
        if abs(value) < threshold:
            return False
    return True


def predicted_order(case: Case) -> bool | None:
    if case.context == "BOUND":
        return predicted_bound(case.row, case.mode)
    if case.context != "ACTUAL3":
        raise ValueError("unknown source context")
    if case.mode in ("FULL", "UNBOUNDED"):
        return None
    return all(predicted_bound(case.row[:index] + case.row[index + 1:], case.mode)
               for index in range(len(case.row)))
