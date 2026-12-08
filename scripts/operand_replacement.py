"""Equal-size demand-fetch operand-cache baselines, with explicit slot traces.

MIN uses a known future reference sequence. It is an established comparison
bound, not an activation predictor, new replacement algorithm or cycle model.
The bound applies to misses/equal-size padded fills, not unequal useful-tail
payload costs. A weighted-transfer objective needs a different optimum.
All policies start cold. Dirty data, prefetch and variable-cost transfers are
outside this read-only operand contract.
"""

from collections import OrderedDict

import numpy as np


def replacement_trace(references, capacity, *, policy, protected=()):
    references = np.asarray(references)
    if (
        references.ndim != 1
        or references.dtype.kind not in "iu"
        or len(references) > 1_000_000
        or np.any(references < 0)
        or np.any(references >= 1 << 31)
        or type(capacity) is not int
        or not 0 <= capacity <= 4096
        or policy not in ("min", "lru", "mru", "pinned", "cold")
    ):
        raise ValueError(
            "bounded integer references, capacity and known policy required"
        )
    protected = set(protected)
    if protected and (policy != "pinned" or len(protected) >= capacity):
        raise ValueError("protected operands must leave a demand-fetch slot")
    count = len(references)
    next_use = np.full(count, count + 1, dtype=np.int64)
    following = {}
    for position in range(count - 1, -1, -1):
        block = int(references[position])
        next_use[position] = following.get(block, count + 1)
        following[block] = position
    contents = OrderedDict()  # block -> physical slot, least recent first
    future = {}
    free = list(range(capacity))
    trace = np.empty((count, 4), dtype=np.int32)
    last_cold = -1
    for position, raw in enumerate(references):
        block = int(raw)
        if capacity == 0:
            trace[position] = (block, 0, -1, -1)
            continue
        if policy == "cold":
            trace[position] = (block, 0, last_cold, 0)
            last_cold = block
            continue
        hit, victim = block in contents, -1
        if hit:
            slot = contents.pop(block)
        else:
            if free:
                slot = free.pop(0)
            else:
                if policy == "min":
                    victim = max(contents, key=lambda value: (future[value], value))
                elif policy == "pinned":
                    victim = next(value for value in contents if value not in protected)
                elif policy == "mru":
                    victim = next(reversed(contents))
                else:
                    victim = next(iter(contents))
                slot = contents.pop(victim)
                future.pop(victim)
        contents[block] = slot
        future[block] = int(next_use[position])
        trace[position] = (block, int(hit), victim, slot)
    return trace


def audit_slots(references, capacity, trace, *, allow_cold_miss=False):
    """Independent physical-slot replay; false hits and silent evictions reject."""
    if trace.shape != (len(references), 4) or trace.dtype != np.int32:
        raise ValueError("INT32 block/hit/victim/slot trace required")
    slots = [-1] * capacity
    misses = 0
    for reference, row in zip(references, trace, strict=True):
        block, hit, victim, slot = (int(value) for value in row)
        if block != reference or hit not in (0, 1):
            raise ValueError("reference or hit flag changed")
        if not capacity:
            if (hit, victim, slot) != (0, -1, -1):
                raise ValueError("zero-capacity trace cannot retain operands")
        else:
            if not 0 <= slot < capacity:
                raise ValueError("slot outside declared capacity")
            if hit:
                if slots[slot] != block or victim != -1:
                    raise ValueError("false operand hit or unexpected hit eviction")
            else:
                if slots[slot] != victim or (block in slots and not allow_cold_miss):
                    raise ValueError("unreported eviction or unnecessary operand miss")
                slots[slot] = block
        misses += 1 - hit
    return misses
