"""Conditional exact action acquisition and a declared enabled-work ledger."""

from itertools import islice

from action_observations import ActionState, _state, _tolerance
from floating_observations import E4, _failure, covering, precision_error, require_source


def acquire(values, epsilon, *, chunk_size=128):
    """Retain current chunks and enable only unresolved precision reductions.

    Python source-type validation is separate from the modeled field ledger.
    The caller's source storage, encoding pass, enables and physical reductions
    are not priced by these counts. No claim of an optimal acquisition policy.
    """
    _tolerance(epsilon)
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("a positive chunk size is required")
    iterator = iter(values)
    state = ActionState(epsilon, 0, 62)
    c, failure, bad3, bad4 = None, None, False, False
    offset, trace = 0, []
    while chunk := tuple(islice(iterator, chunk_size)):
        for value in chunk:
            require_source(value)
        prior = state
        range_count = grid_count = checks3 = checks4 = 0
        if prior.kind != "refuse":
            range_count = grid_count = len(chunk)
            for value in chunk:
                if value:
                    current = covering(abs(value), E4)
                    c = current if c is None else max(c, current)
                current = _failure(value, epsilon)
                if current is not None:
                    failure = current if failure is None else min(failure, current)
            upper = None if failure is None else failure + 8
            range_refused = (upper is not None and c is not None
                             and (upper + 14 < c or (bad3 and upper < c)))
            if range_refused:
                state = ActionState(epsilon, 0, 63)
            else:
                wide3 = c is None or failure is None or failure > c + 6
                wide4 = c is None or failure is None or failure > c + 5
                if not bad3 and not wide3:
                    checks3 = len(chunk)
                    bad3 = max(precision_error(x, 3) for x in chunk) > epsilon
                if bad3 and not wide4 and prior.kind != "e5_only":
                    checks4 = len(chunk)
                    bad4 = max(precision_error(x, 4) for x in chunk) > epsilon
                state = _state(epsilon, c, failure, bad3, bad4)
        trace.append(dict(start=offset, stop=offset + len(chunk), state=[state.c, state.shape],
                          range_values=range_count, grid_values=grid_count,
                          precision3_values=checks3, precision4_values=checks4,
                          complete_precision_values=0 if prior.kind == "refuse" else 2 * len(chunk),
                          current_chunk_values=len(chunk)))
        offset += len(chunk)
    return state, trace
