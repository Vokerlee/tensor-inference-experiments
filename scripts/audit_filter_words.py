"""Independent integer verification of complete finite-word preimage proofs."""

from audit_binary_filter_observer import IntegerNative, require
from ratio_native_reference import RatioNative, dyadic_source


def source_values(record):
    source = RatioNative(record["source_precision"], record["source_bias"], record["lower_power"])
    words = [source.source(record["count"], index, record["encoder"])
             for index in range(record["count"] + 1)]
    require(record["source_words"] == words, "Source encoding or count-letter coverage mismatch")
    return source, sorted(set(words))


def canonical_text(native, word):
    from math import gcd

    numerator, denominator = dyadic_source(native, word)
    divisor = gcd(numerator, denominator)
    numerator, denominator = numerator // divisor, denominator // divisor
    return str(numerator) if denominator == 1 else f"{numerator}/{denominator}"


def interval_union(intervals):
    changes = {}
    for first, last in intervals:
        changes[first] = changes.get(first, 0) + 1
        changes[last + 1] = changes.get(last + 1, 0) - 1
    result, active, beginning = [], 0, None
    for position in sorted(changes):
        following = active + changes[position]
        if active == 0 and following > 0:
            beginning = position
        elif active > 0 and following == 0:
            result.append([beginning, position - 1])
        active = following
    require(active == 0, "Unbalanced preimage interval union")
    return result


def audit_word(record):
    if record["status"] == "inconclusive":
        require("cap reached" in record["reason"], "Unexplained incomplete word proof")
        require(0 <= record["queries"] <= 300_000, "Incomplete word exceeds query cap")
        return dict(status="inconclusive", reason=record["reason"])
    require(record["status"] == "complete", "Incomplete construction cannot certify feasibility")
    require(0 <= record["queries"] <= 300_000 and record["total_queries"] <= 1_000_000,
            "Native query cap violation")
    source, source_words = source_values(record)
    alphabet = [source.decode(word) for word in source_words]
    require(record["alphabet"] == [canonical_text(source, word) for word in source_words],
            "Word proof has an incomplete or substituted alphabet")
    native = IntegerNative(record["precision"], record["bias"], record["lower_power"])
    domains = [(0, native.upper - 1), (native.lower + 1, native.unit)]
    modes, initial = record["modes"], record["initial"]
    require(all(type(mode) is int and mode in (0, 1) for mode in modes), "Invalid mode word")
    require(len(initial) == 2 and initial[1] in (0, 1) and
            domains[initial[1]][0] <= initial[0] <= domains[initial[1]][1], "Improper disclosed initial state")
    layers, steps = record["layers"], record["steps"]
    require(len(layers) == len(modes) + 1 and len(steps) == len(modes), "Missing backward layers")
    terminal_mode = modes[-1] if modes else initial[1]
    require(layers[-1] == [list(domains[terminal_mode])], "Wrong full terminal domain")
    endpoint_checks = 0
    for time in reversed(range(len(modes))):
        previous = initial[1] if time == 0 else modes[time - 1]
        following = modes[time]
        first_domain, last_domain = domains[previous]
        targets, rows = layers[time + 1], steps[time]
        require(len(rows) == len(targets) * len(alphabet), "Missing preimage rows")
        intervals = []
        for row_index, row in enumerate(rows):
            target_index, symbol = divmod(row_index, len(alphabet))
            require(len(row) == 6 and row[:2] == [target_index, symbol], "Reordered preimage row")
            low, high = targets[target_index]
            if previous == 0 and following == 1:
                low = max(low, native.upper)
            elif previous == 1 and following == 0:
                high = min(high, native.lower)
            require(row[2:4] == [low, high], "Incorrect transition-guard clipping")
            if low > high:
                require(row[4:] == [None, None], "A clipped-empty target has a fabricated preimage")
                continue
            first, stop = row[4:]
            require(type(first) is int and type(stop) is int and
                    first_domain <= first <= stop <= last_domain + 1, "Invalid preimage bounds")

            def value(word):
                nonlocal endpoint_checks
                endpoint_checks += 1
                return native.step(word, previous, alphabet[symbol])

            if first <= last_domain:
                require(value(first)[0] >= low, "Preimage lower endpoint is too small")
            if first > first_domain:
                require(value(first - 1)[0] < low, "Preimage lower neighbor was omitted")
            if stop <= last_domain:
                require(value(stop)[0] > high, "Preimage upper outside endpoint is included")
            if stop > first_domain:
                require(value(stop - 1)[0] <= high, "Preimage upper neighbor was omitted")
            if first < stop:
                require(value(first)[1] == value(stop - 1)[1] == following, "Wrong mode inside preimage")
                intervals.append([first, stop - 1])
        expected = interval_union(intervals)
        require(len(expected) <= 256 and layers[time] == expected, "Wrong or excessive backward interval union")
    feasible = any(low <= initial[0] <= high for low, high in layers[0])
    require(record["feasible"] == feasible, "Wrong complete-word feasibility verdict")
    path, symbols = record["witness_path"], record["witness_symbols"]
    if feasible:
        require(len(symbols) == len(modes) and len(path) == len(modes) + 1 and path[0] == initial,
                "Missing forward feasibility witness")
        state = tuple(initial)
        for time, symbol in enumerate(symbols):
            require(type(symbol) is int and 0 <= symbol < len(alphabet), "Invalid witness source letter")
            state = native.step(*state, alphabet[symbol])
            require(path[time + 1] == list(state) and state[1] == modes[time], "Wrong native forward witness")
    else:
        require(path == [] and symbols == [], "An impossible word has a fabricated witness")
    return dict(status="complete", feasible=feasible, endpoint_checks=endpoint_checks,
                layer_intervals=[len(layer) for layer in layers])
