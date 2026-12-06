"""Conditional, cold-cache work ledgers for exact sparse HIGH patterns.

A pattern is an ordered tuple of (K index, signed coefficient) pairs. Its dot
with one fixed W8/N128 bank is independent of the activation's quantizer scale.
Only required miss results are admitted; no speculative dot products are added.
This module counts transactions, not hardware time or energy.
"""

from collections import OrderedDict


def row_order(rows, order):
    if rows < 1 or rows % 4:
        raise ValueError("four F2 subtiles per original sampled window required")
    if order == "subtile-major":
        return tuple(range(rows))
    if order == "window-major":
        return tuple(s * (rows // 4) + r for r in range(rows // 4) for s in range(4))
    raise ValueError("unknown sampled-window order")


def simulate(patterns, *, cohort, lines, replacement, kind):
    """One fixed plane/K/N bank; flush after each cohort including rejected rows.

    None means a row using ordinary A8, with no HIGH correction. Result entries
    hold 128 FP32 integers (512B); row entries hold 128 I8 weights (128B). Both
    caches are fully associative and use write allocation on every miss. The
    tags reserve 16B/result or 2B/weight row, with full equality comparisons.
    Bypass is the strong no-cache control and incurs no local traffic.
    """
    if cohort < 1 or lines < 0 or replacement not in ("lru", "fifo"):
        raise ValueError("positive cohort and supported replacement required")
    if kind not in ("result", "weight-row"):
        raise ValueError("unknown cache kind")
    line_bytes, tag_bytes = (512, 16) if kind == "result" else (128, 2)
    ledger = dict(
        rows=len(patterns),
        correction_rows=0,
        baseline_vector_steps=0,
        remaining_vector_steps=0,
        rhs_read_bytes=0,
        lookups=0,
        hits=0,
        misses=0,
        evictions=0,
        valid_tag_comparisons=0,
        allocated_tag_comparisons=0,
        local_value_read_bytes=0,
        local_value_write_bytes=0,
        maximum_live_lines=0,
        state_bytes=lines * (line_bytes + tag_bytes),
        cohort_flushes=(len(patterns) + cohort - 1) // cohort,
    )
    cache = OrderedDict()

    def access(key):
        ledger["lookups"] += 1
        ledger["valid_tag_comparisons"] += len(cache)
        ledger["allocated_tag_comparisons"] += lines
        if key in cache:
            ledger["hits"] += 1
            ledger["local_value_read_bytes"] += line_bytes
            if replacement == "lru":
                cache.move_to_end(key)
            return True
        ledger["misses"] += 1
        if len(cache) == lines:
            cache.popitem(last=False)
            ledger["evictions"] += 1
        cache[key] = None
        ledger["local_value_write_bytes"] += line_bytes
        ledger["maximum_live_lines"] = max(ledger["maximum_live_lines"], len(cache))
        return False

    for row, pattern in enumerate(patterns):
        if row % cohort == 0:
            cache.clear()
        if pattern is None:
            continue
        if not 1 <= len(pattern) <= 8:
            raise ValueError("one to eight signed carry entries required")
        positions = [pair[0] for pair in pattern]
        if positions != sorted(set(positions)) or any(
            not 0 <= k < 256 or value not in (-1, 1) for k, value in pattern
        ):
            raise ValueError("canonical K256 signed-unit carry pattern required")
        ledger["correction_rows"] += 1
        ledger["baseline_vector_steps"] += len(pattern)
        if lines == 0:
            ledger["remaining_vector_steps"] += len(pattern)
            ledger["rhs_read_bytes"] += 128 * len(pattern)
        elif kind == "result":
            if not access(pattern):
                ledger["remaining_vector_steps"] += len(pattern)
                ledger["rhs_read_bytes"] += 128 * len(pattern)
        else:
            ledger["remaining_vector_steps"] += len(pattern)
            for position in positions:
                if not access(position):
                    ledger["rhs_read_bytes"] += 128
    ledger["saved_vector_steps"] = (
        ledger["baseline_vector_steps"] - ledger["remaining_vector_steps"]
    )
    return ledger
