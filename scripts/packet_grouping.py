"""Finite current-input grouping controls; no hardware timing model."""


def checked_choices(choices):
    """Require sorted, fitting options with an always-legal unit fallback."""
    if not isinstance(choices, (list, tuple)):
        raise ValueError("choices must be a finite list or tuple")
    count = len(choices)
    result = []
    for position, row in enumerate(choices):
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError("each position needs an explicit fallback")
        if any(type(length) is not int or length < 1 for length in row):
            raise ValueError("packet lengths must be positive integers")
        if tuple(sorted(set(row))) != tuple(row) or row[0] != 1:
            raise ValueError("choices must be unique, sorted and contain length one")
        if position + row[-1] > count:
            raise ValueError("an option extends past the source boundary")
        result.append(tuple(row))
    return tuple(result)


def greedy_plan(choices):
    """Choose the longest currently admissible packet at each visited start."""
    choices = checked_choices(choices)
    plan = []
    position = 0
    while position < len(choices):
        length = choices[position][-1]
        plan.append((position, length))
        position += length
    return tuple(plan)


def optimal_plan(choices):
    """Return a full-lookahead minimum-count plan and every suffix value."""
    choices = checked_choices(choices)
    count = len(choices)
    values = [0] * (count + 1)
    selected = [0] * count
    for position in range(count - 1, -1, -1):
        cost, negative_length = min(
            (1 + values[position + length], -length)
            for length in choices[position]
        )
        values[position] = cost
        selected[position] = -negative_length
    plan = []
    position = 0
    while position < count:
        length = selected[position]
        plan.append((position, length))
        position += length
    return tuple(plan), tuple(values)


def panel_plan(choices, width):
    """Pay for lookahead within public panels; forbid cross-panel packets."""
    choices = checked_choices(choices)
    if type(width) is not int or width < 1:
        raise ValueError("panel width must be a positive integer")
    plan = []
    for start in range(0, len(choices), width):
        end = min(start + width, len(choices))
        local = [
            tuple(length for length in choices[position] if position + length <= end)
            for position in range(start, end)
        ]
        selected, _ = optimal_plan(local)
        plan.extend((start + position, length) for position, length in selected)
    return tuple(plan)
