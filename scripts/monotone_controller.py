"""Finite scalar controller references and a monotone-predicate cut compiler.

Scalar controller work is separate from the unknown expensive producer. The
compiler assumes the declared monotonicity; it is not a monotonicity checker.
"""

from dataclasses import dataclass

import numpy as np


MASK = 0xFFFFFFFF


def order(word):
    return (~word & MASK) if word & 0x80000000 else word ^ 0x80000000


def from_order(index):
    return (~index & MASK) if index < 0x80000000 else index ^ 0x80000000


def value(word):
    return np.uint32(word).view(np.float32)


def word(number):
    return int(np.float32(number).view(np.uint32))


LOW, HIGH = order(0xBE800000), order(0x3F400000)
INTERVALS = (
    ("full", 0xBE800000, 0x3F400000),
    ("negative", 0xBE800000, 0x80000001),
    ("middle", 0x00000000, 0x3E800000),
    ("high", 0x3F000000, 0x3F400000),
    ("finite-to-real", 0x3EFFFFFE, 0x3F000000),
    ("cross-finite", 0x3EFFFFFD, 0x3EFFFFFE),
)


@dataclass(frozen=True)
class Controller:
    increment: int
    threshold: float
    base: int


def families():
    a = Controller(1, 1.5, 3)
    return (
        ("causal", (a, Controller(2, 1.5, 1))),
        ("identical", (a, a)),
        ("zero-feedback", (Controller(0, .5, 3), Controller(0, .5, 1))),
        ("causal-cancellation", (Controller(1, 0, 3), Controller(2, 0, 1))),
    )


def execute(controller, source):
    initial = value(source)
    first = int(initial >= np.float32(0))
    updated = np.add(initial, np.float32(controller.increment * first), dtype=np.float32)
    second = int(updated >= np.float32(controller.threshold))
    return {"states": [source, word(updated)], "guards": [first, second],
            "score": controller.base + first + second}


def cut(controller, step):
    lower, upper = LOW, HIGH + 1
    searches = []
    while lower < upper:
        middle = (lower + upper) // 2
        source = from_order(middle)
        guard = execute(controller, source)["guards"][step]
        searches.append({"index": middle, "word": source, "guard": guard})
        if guard:
            upper = middle
        else:
            lower = middle + 1
    return {"index": lower, "word": None if lower > HIGH else from_order(lower),
            "search": searches}


def paired(controllers, source):
    outcomes = [execute(controller, source) for controller in controllers]
    return {"source_word": source, "controllers": outcomes,
            "gap": outcomes[0]["score"] - outcomes[1]["score"]}


def gap_from_cuts(controllers, cuts, index):
    scores = [controller.base + sum(index >= item["index"] for item in row)
              for controller, row in zip(controllers, cuts)]
    return scores[0] - scores[1]


def cells(controllers, cuts):
    starts = sorted({LOW} | {item["index"] for row in cuts for item in row if LOW <= item["index"] <= HIGH})
    ends = [index - 1 for index in starts[1:]] + [HIGH]
    return [{"first": first, "last": last, "gap": gap_from_cuts(controllers, cuts, first)}
            for first, last in zip(starts, ends)]


def interval_record(controllers, table, name, low_word, high_word):
    low, high = order(low_word), order(high_word)
    pieces = [{"first": max(low, cell["first"]), "last": min(high, cell["last"]), "gap": cell["gap"]}
              for cell in table if max(low, cell["first"]) <= min(high, cell["last"])]
    minimum, maximum = min(cell["gap"] for cell in pieces), max(cell["gap"] for cell in pieces)
    cheap = paired(controllers, low_word)["gap"]
    correction = [minimum - cheap, maximum - cheap]
    winner = "B" if minimum > 0 else "A" if maximum < 0 else "tie" if minimum == maximum == 0 else "undetermined"
    return {"name": name, "source_bounds": [low_word, high_word], "pieces": pieces,
            "gap_range": [minimum, maximum], "cheap_gap": cheap,
            "correction_range": correction, "support_flag": minimum < maximum,
            "correction_bound": max(map(abs, correction)), "winner": winner}


def family_record(name, controllers):
    cuts = [[cut(controller, step) for step in (0, 1)] for controller in controllers]
    table = cells(controllers, cuts)
    indices = {order(raw) for _, lo, hi in INTERVALS for raw in (lo, hi)}
    indices.update((order(0x80000000), order(0)))
    for row in cuts:
        for item in row:
            indices.update(probe["index"] for probe in item["search"])
            indices.update(index for index in (item["index"] - 1, item["index"], item["index"] + 1)
                           if LOW <= index <= HIGH)
    return {"name": name, "cuts": cuts, "cells": table,
            "intervals": [interval_record(controllers, table, *interval) for interval in INTERVALS],
            "probes": [paired(controllers, from_order(index)) for index in sorted(indices)]}


def negative_record(length, index):
    initial = np.float32((2 * index + 1) / 2**(length + 1))
    current = initial
    states, guards = [word(initial)], []
    for _ in range(length):
        guard = int(current >= np.float32(.5))
        current = np.subtract(np.multiply(np.float32(2), current, dtype=np.float32),
                              np.float32(guard), dtype=np.float32)
        states.append(word(current))
        guards.append(guard)
    return {"length": length, "index": index, "source_word": word(initial),
            "states": states, "guards": guards, "gap": [2 * guards[-1] - 1, 2]}
