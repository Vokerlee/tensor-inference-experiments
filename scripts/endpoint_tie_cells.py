"""Exact scalar cells and exhaustive affine minima for small receiver models.

This module implements a producer-side verification oracle. The independent
auditor must not import it or use its receiver-class prediction to prune cells.
All contrasts are integer numerators at the receiver's common weight scale.
"""

from itertools import product
from typing import Iterator

from endpoint_tie_order import (
    MAXIMUM_WORD, Receiver, reconstructions, scalar_codes, source_value,
    source_words,
)


def scalar_records(precision: int, policy: str) -> list[dict]:
    records = []
    for word in source_words(precision):
        coarse, fine = scalar_codes(word, policy)
        records.append({"word": word, "coarse": coarse, "fine": fine})
    return records


def code_cells(records: list[dict]) -> list[dict]:
    cells = []
    for record in records:
        pair = record["coarse"], record["fine"]
        if cells and pair == (cells[-1]["coarse"], cells[-1]["fine"]):
            cells[-1]["upper"] = record["word"]
            cells[-1]["count"] += 1
        else:
            cells.append({"lower": record["word"], "upper": record["word"],
                          "count": 1, "coarse": pair[0], "fine": pair[1]})
    return cells


def dot_error(receiver: Receiver, source: list[int],
              reconstruction: list[int]) -> int:
    return sum(sum(coefficient * (output - original)
                   for coefficient, original, output in
                   zip(row, source, reconstruction, strict=True)) ** 2
               for row in receiver.numerator)


def _quadratic(matrix: tuple[tuple[int, ...], ...], vector: list[int]) -> int:
    return sum(vector[i] * coefficient * vector[j]
               for i, row in enumerate(matrix)
               for j, coefficient in enumerate(row))


def _cell_indices(width: int, count: int, anchor: int | None,
                  maximum_cell: int) -> Iterator[list[int]]:
    varying = [i for i in range(width) if i != anchor]
    for combination in product(range(count), repeat=len(varying)):
        indices = [maximum_cell] * width
        for coordinate, cell in zip(varying, combination, strict=True):
            indices[coordinate] = cell
        yield indices


def exhaustive_minima(receiver: Receiver, cells: list[dict],
                       context: str) -> Iterator[dict]:
    if context not in ("ACTUAL", "BOUND"):
        raise ValueError("unknown maximum contract")
    maximum_cells = [i for i, cell in enumerate(cells)
                     if cell["upper"] == MAXIMUM_WORD]
    if len(maximum_cells) != 1:
        raise ValueError("scalar cells must cover the maximum exactly once")
    gram = receiver.gram_numerator()
    width = receiver.width
    anchors = range(width) if context == "ACTUAL" else (None,)
    for anchor in anchors:
        for indices in _cell_indices(width, len(cells), anchor,
                                     maximum_cells[0]):
            selected = [cells[index] for index in indices]
            pairs = [reconstructions(cell["coarse"], cell["fine"])
                     for cell in selected]
            coarse = [pair[0] for pair in pairs]
            fine = [pair[1] for pair in pairs]
            difference = [c - f for c, f in zip(coarse, fine, strict=True)]
            slope = [sum(coefficient * delta
                         for coefficient, delta in zip(row, difference,
                                                       strict=True))
                     for row in gram]
            words = [MAXIMUM_WORD if i == anchor else
                     cell["upper"] if slope[i] > 0 else cell["lower"]
                     for i, cell in enumerate(selected)]
            source = [source_value(word) for word in words]
            constant = _quadratic(gram, coarse) - _quadratic(gram, fine)
            contrast = constant - 2 * sum(value * coefficient
                                          for value, coefficient in
                                          zip(source, slope, strict=True))
            coarse_error = dot_error(receiver, source, coarse)
            fine_error = dot_error(receiver, source, fine)
            if contrast != coarse_error - fine_error:
                raise ArithmeticError("affine and direct-dot contrasts differ")
            yield {"anchor": anchor, "cells": indices, "source_words": words,
                   "contrast": str(contrast),
                   "coarse_error": str(coarse_error),
                   "fine_error": str(fine_error)}
