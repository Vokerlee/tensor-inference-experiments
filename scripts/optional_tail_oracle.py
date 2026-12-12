"""Exact offline omission ceiling for two constant-cost cohorts.

Reference-error access makes this an oracle, never an available runtime gate.
Only the selected, not-yet-executed correction tail is credited.
"""

from itertools import accumulate
import math


BUDGETS = ((0, 1), (1, 100), (1, 20), (1, 10))
BASES = {"ones": 1, "weight-sign": 1, "principal1": 1,
         "principal2": 2, "principal4": 4}


def squared_tiles(arrays):
    """Integer SSE per N128 panel, on one exact stored-binary64 lattice."""
    shape = next(iter(arrays.values())).shape
    if len(shape) != 3 or shape[:2] != (2, 8) or shape[2] % 128:
        raise ValueError("requires exactly two temporal planes, eight rows, full N128 panels")
    denominator_bits = 0
    for array in arrays.values():
        if array.shape != shape or array.dtype.str != "<f8":
            raise ValueError("matched little-endian binary64 error arrays required")
        for value in array.flat:
            scalar = float(value)
            if not math.isfinite(scalar):
                raise ValueError("nonfinite stored error")
            denominator_bits = max(denominator_bits, scalar.as_integer_ratio()[1].bit_length() - 1)
    energies = {}
    for name, array in arrays.items():
        tiles = []
        for panel in array.reshape(-1, 128):
            total = 0
            for value in panel:
                numerator, denominator = float(value).as_integer_ratio()
                integer = numerator << (denominator_bits - denominator.bit_length() + 1)
                total += integer * integer
            tiles.append(total)
        energies[name] = tiles
    return -2 * denominator_bits, energies


def units(raw, corrected, panels, rank, channel_groups, granularity, mapping):
    """Disjoint output units; costs are explicitly hypothetical issue/FMA units."""
    if granularity not in ("panel", "row") or mapping not in ("array", "vector"):
        raise ValueError("unknown omission granularity or execution mapping")
    result = []
    width = 1 if granularity == "panel" else panels
    for first in range(0, len(raw), width):
        temporal = first // (8 * panels)
        reduction = (18 if temporal == 0 else 9) * channel_groups * rank
        cost = (math.ceil(reduction / 128) if mapping == "array" else reduction) * width
        delta = sum(raw[first:first + width]) - sum(corrected[first:first + width])
        result.append((temporal, cost, delta))
    return result


def prefix_candidates(items):
    """All two-cohort prefix pairs; minimum delta at each pair of counts."""
    cohorts = []
    for temporal in (0, 1):
        entries = sorted((delta, index, cost) for index, (t, cost, delta) in enumerate(items)
                         if t == temporal)
        if not entries or len({entry[2] for entry in entries}) != 1:
            raise ValueError("two nonempty constant-cost cohorts required")
        deltas = [0, *accumulate(entry[0] for entry in entries)]
        masks = [0, *accumulate((1 << entry[1] for entry in entries), lambda a, b: a | b)]
        cohorts.append((entries[0][2], deltas, masks))
    ca, da, ma = cohorts[0]
    cb, db, mb = cohorts[1]
    return [(a * ca + b * cb, da[a] + db[b], ma[a] | mb[b])
            for a in range(len(da)) for b in range(len(db))]


def select(candidates, baseline, budget):
    numerator, denominator = budget
    feasible = (entry for entry in candidates if entry[1] * denominator <= numerator * baseline)
    saved, delta, mask = min(feasible, key=lambda entry: (-entry[0], entry[1], entry[2]))
    return {"saved": saved, "delta": delta, "mask": hex(mask)}
