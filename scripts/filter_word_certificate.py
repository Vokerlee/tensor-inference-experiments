"""Finite-word backward certificates for a disclosed rounded-filter contract.

This specializes classical monotone backward reachability; it does not compute
a full all-future observer or infer a network's unobserved source values.
"""

from fractions import Fraction

from filter_fraction_reference import Format, power
from filter_interval_observer import ConstructionLimit, QueryBudget


def merged_intervals(intervals):
    result = []
    for low, high in sorted(intervals):
        if low > high:
            continue
        if result and low <= result[-1][1] + 1:
            result[-1][1] = max(result[-1][1], high)
        else:
            result.append([low, high])
    return result


def counted_step(native, word, mode, source, lower_power, budget):
    if budget.used >= budget.limit:
        raise ConstructionLimit("Total native transition query cap reached")
    budget.used += 1
    return native.step(word, mode, source, lower_power)


class WordCertificate:
    def __init__(self, precision, bias, lower_power, alphabet, *, budget=None,
                 query_limit=300_000, interval_limit=256):
        if precision < lower_power or lower_power < 3 or bias < precision + 2:
            raise ValueError("The declared normal-range precision contract is required")
        self.native = Format(precision, bias)
        self.lower_power = lower_power
        self.alphabet = tuple(sorted(set(Fraction(value) for value in alphabet)))
        if not self.alphabet:
            raise ValueError("A disclosed nonempty native source alphabet is required")
        for value in self.alphabet:
            if not 0 <= value <= 1 or self.native.value(self.native.rounded(value)) != value:
                raise ValueError("Every source must be native and in [0, 1]")
        self.lower = (bias - lower_power) << (precision - 1)
        self.upper = (bias - 1) << (precision - 1)
        self.domains = [(0, self.upper - 1), (self.lower + 1, self.native.unit)]
        self.budget = budget if budget is not None else QueryBudget()
        self.query_limit, self.interval_limit = query_limit, interval_limit
        self.queries = 0
        self.layers, self.steps = [], []

    def step(self, word, mode, symbol):
        if self.queries >= self.query_limit:
            raise ConstructionLimit("Per-word native transition query cap reached")
        if self.budget.used >= self.budget.limit:
            raise ConstructionLimit("Total native transition query cap reached")
        self.queries += 1
        return counted_step(self.native, word, mode, self.alphabet[symbol],
                            self.lower_power, self.budget)

    def first_at_least(self, value, mode, symbol):
        low, last = self.domains[mode]
        high = last + 1
        while low < high:
            middle = (low + high) // 2
            if self.step(middle, mode, symbol)[0] >= value:
                high = middle
            else:
                low = middle + 1
        return low

    def clipped_target(self, target, previous, following):
        low, high = target
        if previous == 0 and following == 1:
            low = max(low, self.upper)
        elif previous == 1 and following == 0:
            high = min(high, self.lower)
        return low, high

    def partial(self, reason):
        return dict(status="inconclusive", reason=reason, layers=self.layers,
                    steps=self.steps, queries=self.queries, total_queries=self.budget.used)

    def construct(self, modes, initial=(0, 0)):
        modes = list(modes)
        if any(type(mode) is not int or mode not in (0, 1) for mode in modes):
            raise ValueError("A binary mode word is required")
        word, initial_mode = initial
        if initial_mode not in (0, 1) or not self.domains[initial_mode][0] <= word <= self.domains[initial_mode][1]:
            raise ValueError("Initial state must be proper and disclosed")
        size = len(modes)
        self.layers, self.steps = [None] * (size + 1), [None] * size
        final_mode = modes[-1] if modes else initial_mode
        self.layers[size] = [list(self.domains[final_mode])]
        for time in reversed(range(size)):
            previous = initial_mode if time == 0 else modes[time - 1]
            following = modes[time]
            rows, intervals = [], []
            self.steps[time] = rows
            for index, target in enumerate(self.layers[time + 1]):
                low, high = self.clipped_target(target, previous, following)
                for symbol in range(len(self.alphabet)):
                    if low > high:
                        rows.append([index, symbol, low, high, None, None])
                        continue
                    first = self.first_at_least(low, previous, symbol)
                    stop = self.first_at_least(high + 1, previous, symbol)
                    rows.append([index, symbol, low, high, first, stop])
                    if first < stop:
                        intervals.append([first, stop - 1])
            merged = merged_intervals(intervals)
            if len(merged) > self.interval_limit:
                raise ConstructionLimit("Merged interval layer cap reached")
            self.layers[time] = merged
        feasible = any(low <= word <= high for low, high in self.layers[0])
        symbols, path = [], [[word, initial_mode]]
        if feasible:
            for time, following in enumerate(modes):
                for symbol in range(len(self.alphabet)):
                    candidate = self.step(*path[-1], symbol)
                    if candidate[1] == following and any(
                            low <= candidate[0] <= high for low, high in self.layers[time + 1]):
                        symbols.append(symbol)
                        path.append(list(candidate))
                        break
                else:
                    raise ValueError("A backward-positive state had no forward witness")
        return dict(status="complete", modes=modes, initial=list(initial),
                    alphabet=[str(value) for value in self.alphabet],
                    layers=self.layers, steps=self.steps, feasible=feasible,
                    witness_symbols=symbols, witness_path=path if feasible else [],
                    queries=self.queries, total_queries=self.budget.used)


def count_sources(native, count, encoder="division"):
    if type(count) is not int or count < 1:
        raise ValueError("A positive valid-lane count is required")
    if encoder not in ("division", "reciprocal"):
        raise ValueError("Unknown statistic encoding graph")
    reciprocal = native.value(native.rounded(Fraction(1, count))) if encoder == "reciprocal" else None
    words = []
    for index in range(count + 1):
        value = Fraction(index, count) if reciprocal is None else min(Fraction(1), index * reciprocal)
        words.append(native.rounded(value))
    return words


def rational_preimage(precision, source_precision, lower_power):
    if not precision >= source_precision > lower_power:
        raise ValueError("This shortcut excludes the source-parity boundary r=h")
    centre = 1 - power(-lower_power)
    half_step = power(-source_precision - 1)
    if precision == source_precision:
        return centre - half_step, centre + 3 * half_step, False
    return centre - half_step, centre + half_step, True
