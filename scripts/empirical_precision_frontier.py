"""Exhaustive threshold families on saved empirical errors, not a learned policy.

Equal-score events enter together. Scores and squared error labels need not be
monotone in precision. All arithmetic here is exact on the supplied values;
this does not certify how those empirical values were originally computed.
"""

from fractions import Fraction
from itertools import groupby


BITS = (4, 6, 8, 16)


def enumerate_thresholds(scores, targets, widths, budgets):
    """Return every threshold state, including a separate pure-BF16 control.

The smallest admitted mode index wins. A row changes mode at most three times,
but states for thresholds with no action change are retained as well.
"""
    scores = [[Fraction(value) for value in row] for row in scores]
    targets = [[Fraction(value) for value in row] for row in targets]
    budgets = [Fraction(value) for value in budgets]
    widths = list(widths)
    size = len(scores)
    if not size or len(targets) != size or len(widths) != size:
        raise ValueError("Nonempty aligned rows are required")
    if any(len(row) != 3 for matrix in (scores, targets) for row in matrix):
        raise ValueError("Each row needs three candidate values")
    if any(value < 0 for matrix in (scores, targets) for row in matrix for value in row):
        raise ValueError("Scores and squared errors must be nonnegative")
    if not budgets or any(value <= 0 for value in budgets):
        raise ValueError("Positive relative error budgets are required")
    if any(isinstance(value, bool) or int(value) != value or value <= 0 for value in widths):
        raise ValueError("Positive integer row widths are required")
    widths = [int(value) for value in widths]
    limits = [value * value for value in budgets]
    violations = [
        [[int(value > limit) for limit in limits] for value in row] + [[0] * len(limits)]
        for row in targets
    ]
    actions = [3] * size
    counts = [0, 0, 0, size]
    unsafe = [0] * len(limits)
    payload = sum(widths) * 16
    states, decisions = [], []

    def retain(threshold, entered, tied):
        states.append({
            "threshold": None if threshold is None else str(threshold),
            "entered_events": entered,
            "tied_events": tied,
            "action_counts": counts.copy(),
            "payload_bits": payload,
            "unsafe_rows": unsafe.copy(),
        })
        decisions.append(actions.copy())

    retain(None, 0, 0)
    events = sorted((value, row, mode) for row, values in enumerate(scores)
                    for mode, value in enumerate(values))
    entered = 0
    for threshold, group in groupby(events, key=lambda event: event[0]):
        tied = list(group)
        for _, row, mode in tied:
            previous = actions[row]
            if mode >= previous:
                continue
            counts[previous] -= 1
            counts[mode] += 1
            payload += widths[row] * (BITS[mode] - BITS[previous])
            for budget in range(len(limits)):
                unsafe[budget] += violations[row][mode][budget] - violations[row][previous][budget]
            actions[row] = mode
        entered += len(tied)
        retain(threshold, entered, len(tied))
    return states, decisions


def matched_frontiers(source, diagonal, rows, budget):
    """Retain both directions of the discrete cost/violation comparison."""
    families = {"source": source, "diagonal": diagonal}
    by_risk = []
    for allowance in range(rows + 1):
        record = {"allowed_unsafe_rows": allowance}
        for name, states in families.items():
            record[name] = min(state["payload_bits"] for state in states
                               if state["unsafe_rows"][budget] <= allowance)
        by_risk.append(record)
    by_cost = []
    for payload in sorted({state["payload_bits"] for states in families.values() for state in states}):
        record = {"allowed_payload_bits": payload}
        for name, states in families.items():
            admitted = [state["unsafe_rows"][budget] for state in states if state["payload_bits"] <= payload]
            record[name] = min(admitted) if admitted else None
        by_cost.append(record)
    return {"by_risk": by_risk, "by_cost": by_cost}
