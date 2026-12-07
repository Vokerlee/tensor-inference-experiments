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


def simulate(
    patterns,
    *,
    cohort,
    lines,
    replacement,
    kind,
    result_bits=32,
    minimum_result_degree=1,
    maximum_coefficient=1
):
    """One fixed plane/K/N bank; flush after each cohort including rejected rows.

    None means a row using ordinary A8, with no HIGH correction. Result entries
    hold 128 FP32 integers (512B); row entries hold 128 I8 weights (128B). Both
    caches are fully associative and use write allocation on every miss. The
    tags reserve 16B/result or 2B/weight row, with full equality comparisons.
    Optional INT16 results are exact under the bounded degree/coefficient rule.
    A minimum result degree bypasses unprofitable patterns without allocation;
    it does not omit their direct computation, weight reads or final merging.
    Bypass is the strong no-cache control and incurs no local traffic.
    """
    if cohort < 1 or lines < 0 or replacement not in ("lru", "fifo"):
        raise ValueError("positive cohort and supported replacement required")
    if kind not in ("result", "weight-row"):
        raise ValueError("unknown cache kind")
    if result_bits not in (16, 32) or not 1 <= minimum_result_degree <= 8:
        raise ValueError("16/32-bit result and minimum degree1..8 required")
    if maximum_coefficient not in (1, 2):
        raise ValueError("bounded signed-unit or magnitude-two coefficients required")
    if kind != "result" and (result_bits != 32 or minimum_result_degree != 1):
        raise ValueError("result width/admission options apply only to result caches")
    # At most eight coefficients of magnitude two times signed W8 values:
    # |sum| <= 8*2*128 = 2048, exactly representable in signed INT16.
    line_bytes, tag_bytes = (
        (128 * result_bits // 8, 16) if kind == "result" else (128, 2)
    )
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
            not 0 <= k < 256
            or value not in (-maximum_coefficient, -1, 1, maximum_coefficient)
            for k, value in pattern
        ):
            raise ValueError("canonical K256 signed-unit carry pattern required")
        ledger["correction_rows"] += 1
        ledger["baseline_vector_steps"] += len(pattern)
        if lines == 0 or (kind == "result" and len(pattern) < minimum_result_degree):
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
