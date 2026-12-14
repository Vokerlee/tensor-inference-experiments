"""Classical finite word graphs and signed diagnostic path bounds."""


def dwell_graph(lower_power):
    if lower_power < 3:
        raise ValueError("The stated minimum recognizer contract requires h >= 3")
    reject = lower_power
    edges = [[0, 1]]
    edges.extend([reject, age + 1] for age in range(1, lower_power - 1))
    edges.extend([[0, lower_power - 1], [reject, reject]])
    return edges


def prefix_transition(prefix, bit, forbidden):
    if prefix == len(forbidden):
        return prefix
    text = forbidden[:prefix] + [bit]
    return next(length for length in reversed(range(min(len(text), len(forbidden)) + 1))
                if text[-length:] == forbidden[:length] or length == 0)


def hamming_bounds(target, *, lower_power=3, forbidden=None, initial_mode=0):
    edges = dwell_graph(lower_power)
    prefix = prefix_transition(0, initial_mode, forbidden) if forbidden else 0
    initial = (0 if initial_mode == 0 else lower_power - 1, prefix)
    low, high = {initial: (0, [])}, {initial: (0, [])}
    for wanted in target:
        next_low, next_high = {}, {}
        for table, result, choose in ((low, next_low, min), (high, next_high, max)):
            for (state, prefix), (cost, path) in table.items():
                for bit in (0, 1):
                    following = edges[state][bit]
                    next_prefix = prefix_transition(prefix, bit, forbidden) if forbidden else 0
                    if following == lower_power or (forbidden and next_prefix == len(forbidden)):
                        continue
                    key = following, next_prefix
                    value = cost + int(bit != wanted), path + [bit]
                    result[key] = choose(result[key], value) if key in result else value
        low, high = next_low, next_high
    if not low:
        raise ValueError("No admissible mode word remains")
    lower, upper = min(low.values()), max(high.values())
    return dict(metric_kind="Hamming diagnostic", minimum=lower[0], maximum=upper[0],
                minimum_word=lower[1], maximum_word=upper[1],
                initial_mode=initial_mode, forbidden=forbidden, target=target)
