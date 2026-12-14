"""Exact interval observers for a declared monotone rounded-filter contract.

The boundary worklist is classical partition refinement. Whole-domain coverage
depends on the stated native monotonicity theorem, not on interior sampling.
"""

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
from fractions import Fraction

from filter_fraction_reference import Format


class ConstructionLimit(RuntimeError):
    """The bounded construction is inconclusive, never an exact upper bound."""


@dataclass
class QueryBudget:
    used: int = 0
    limit: int = 1_000_000


def refinement_history(outputs, edges):
    labels = list(outputs)
    history = [labels]
    while True:
        codes = {}
        refined = []
        for index, successors in enumerate(edges):
            signature = (labels[index], *(labels[target] for target in successors))
            refined.append(codes.setdefault(signature, len(codes)))
        if len(codes) == len(set(labels)):
            return history
        labels = refined
        history.append(labels)


def distinguishing_word(left, right, outputs, edges, history=None):
    """Find a common-input suffix through the quotient's refinement history."""
    history = refinement_history(outputs, edges) if history is None else history
    depth = next((index for index, labels in enumerate(history)
                  if labels[left] != labels[right]), None)
    if depth is None:
        raise ValueError("Two claimed cells are observationally equivalent")
    word = []
    for previous in reversed(history[:depth]):
        symbol = next(symbol for symbol, (a, b) in enumerate(zip(edges[left], edges[right]))
                      if previous[a] != previous[b])
        word.append(symbol)
        left, right = edges[left][symbol], edges[right][symbol]
    if outputs[left] == outputs[right]:
        raise ValueError("Distinguishing suffix did not separate the current outputs")
    return word


class IntervalObserverBuilder:
    """Native words are ordered unsigned encodings from positive zero to one."""

    def __init__(self, precision, bias, alphabet, *, budget=None,
                 cell_limit=2048, query_limit=500_000):
        if precision < 3 or bias < precision + 2:
            raise ValueError("The declared normal-range precision contract is required")
        self.native = Format(precision, bias)
        self.alphabet = tuple(Fraction(value) for value in alphabet)
        if not self.alphabet or len(set(self.alphabet)) != len(self.alphabet):
            raise ValueError("A nonempty alphabet with unique symbols is required")
        for value in self.alphabet:
            if not 0 <= value <= 1 or self.native.value(self.native.rounded(value)) != value:
                raise ValueError("Every source symbol must be native and in [0, 1]")
        self.bounds = [(0, (bias - 1) << (precision - 1)),
                       (((bias - 3) << (precision - 1)) + 1, self.native.unit + 1)]
        self.cuts = [{self.bounds[mode][0]} for mode in (0, 1)]
        self.pending = deque([(1, self.bounds[1][0])])
        self.processed = []
        self.budget = budget if budget is not None else QueryBudget()
        self.queries = 0
        self.cell_limit, self.query_limit = cell_limit, query_limit
        if cell_limit < 2 or query_limit < 1:
            raise ValueError("Limits cannot exclude the initial two mode cells")

    def step(self, word, mode, symbol):
        if self.queries >= self.query_limit or self.budget.used >= self.budget.limit:
            raise ConstructionLimit("Native transition query cap reached")
        self.queries += 1
        self.budget.used += 1
        return self.native.step(word, mode, self.alphabet[symbol], 3)

    def pullback(self, boundary, mode, symbol):
        low, high = self.bounds[mode]
        while low < high:
            middle = (low + high) // 2
            word, next_mode = self.step(middle, mode, symbol)
            if (next_mode, word) >= boundary:
                high = middle
            else:
                low = middle + 1
        return low

    def partial(self, reason):
        return dict(status="inconclusive", reason=reason,
                    cuts=[sorted(lane) for lane in self.cuts],
                    pending=[list(boundary) for boundary in self.pending],
                    processed=[list(boundary) for boundary in self.processed],
                    queries=self.queries, total_queries=self.budget.used)

    def trace(self, word, mode, symbols):
        path = [[word, mode]]
        for symbol in symbols:
            word, mode = self.step(word, mode, symbol)
            path.append([word, mode])
        return path

    def construct(self):
        while self.pending:
            boundary = self.pending[0]
            for mode in (0, 1):
                for symbol in range(len(self.alphabet)):
                    cut = self.pullback(boundary, mode, symbol)
                    low, high = self.bounds[mode]
                    if low < cut < high and cut not in self.cuts[mode]:
                        if sum(map(len, self.cuts)) >= self.cell_limit:
                            raise ConstructionLimit("Observer cell cap reached")
                        self.cuts[mode].add(cut)
                        self.pending.append((mode, cut))
            self.processed.append(self.pending.popleft())
        starts = [sorted(lane) for lane in self.cuts]
        cells = []
        for mode in (0, 1):
            ends = starts[mode][1:] + [self.bounds[mode][1]]
            cells.extend([mode, low, high - 1] for low, high in zip(starts[mode], ends))

        def locate(word, mode):
            low, high = self.bounds[mode]
            if not low <= word < high:
                raise ValueError("Transition leaves the proper native domain")
            return (len(starts[0]) if mode else 0) + bisect_right(starts[mode], word) - 1

        edges = []
        for mode, low, high in cells:
            targets = []
            for symbol in range(len(self.alphabet)):
                left = locate(*self.step(low, mode, symbol))
                right = locate(*self.step(high, mode, symbol))
                if left != right:
                    raise ValueError("Worklist ended before endpoint stability")
                targets.append(left)
            edges.append(targets)
        witnesses = []
        outputs = [cell[0] for cell in cells]
        history = refinement_history(outputs, edges)
        if len(set(history[-1])) != len(cells):
            raise ValueError("The constructed stable partition is not minimum")
        for right in range(1, len(cells)):
            left = right - 1
            if outputs[left] != outputs[right]:
                continue
            symbols = distinguishing_word(left, right, outputs, edges, history)
            witnesses.append(dict(left=left, right=right, symbols=symbols,
                                  left_path=self.trace(cells[left][2], outputs[left], symbols),
                                  right_path=self.trace(cells[right][1], outputs[right], symbols)))
        initial = locate(0, 0)
        reachable, pending = {initial}, deque([initial])
        while pending:
            for target in edges[pending.popleft()]:
                if target not in reachable:
                    reachable.add(target)
                    pending.append(target)
        return dict(status="complete", cells=cells, edges=edges,
                    boundary_words=witnesses, initial=initial, reachable=sorted(reachable),
                    queries=self.queries, processed_boundaries=len(self.processed))
