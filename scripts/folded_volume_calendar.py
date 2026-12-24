"""Event checker for a partially factored three-axis integer inverse."""
from collections import Counter
from itertools import product

from inverse_fanout import A, CODES, inverse_columns


def stream_order():
    """Each quartet consists of two medium faces, a heavy face and a light face."""
    by_size = {n: [] for n in (1, 2, 4)}
    for j, k in product(range(4), repeat=2):
        targets = {2*y+x: A[y][j]*A[x][k] for y, x in product(range(2), repeat=2)
                   if A[y][j] and A[x][k]}
        by_size[len(targets)].append((j, k, targets))
    for _ in range(4):
        for size in (2, 2, 4, 1):
            yield by_size[size].pop()


class Calendar:
    """Propagate signed products, one formal independent symbol per plane and tile."""

    def __init__(self, n):
        assert n % 2 == 0
        self.n = n
        self.slots = [None, None]
        self.chunks = [[], []]
        self.pending = [0, 0]
        self.results = [[{} for _ in range(n)] for _ in range(8)]
        self.counts = Counter()
        self.frame = 0
        self.loaded = []
        self.end = [-384, -384]
        self.hold = None

    def accumulate(self, target, tile, terms):
        assert target not in self.busy
        self.busy.add(target)
        word = self.results[target][tile]
        for plane, value in terms.items():
            assert plane not in word
            word[plane] = value
        self.counts["final_writes"] += 1

    def emit(self, side, destinations):
        assert self.pending[side] == 0
        pairs = list(destinations.items())
        for start in range(0, self.n, self.n//2):
            for i in range(0, len(pairs), 2):
                block = []
                for tile in range(start, start + self.n//2):
                    for bank, coeff in pairs[i:i+2]:
                        block.append((tile, 4*side + bank, coeff))
                assert len(block) == self.n
                self.chunks[side].append(block)
                self.pending[side] += len(block)

    def serve(self, side, count):
        """One scratch read, two final banks in a load gap or one beside a return."""
        if self.chunks[side] and self.chunks[side][-1]:
            transfers = self.chunks[side][-1]
            sources = set()
            for _ in range(count):
                tile, bank, coeff = transfers.pop()
                sources.add(tile)
                self.accumulate(bank, tile, {p: v*coeff for p, v in self.slots[side][tile].items()})
            assert len(sources) == 1
            self.counts["scratch_reads"] += 1
            self.pending[side] -= count
            if not transfers:
                self.chunks[side].pop()

    def auxiliary(self, size, i, loading):
        # Endpoints contribute to just one temporary or one final bank.
        if size == 1:
            if loading:
                return 0 if i == 3 else 1
            return {0: 1, 3: 0}.get(i)
        if i in (0, 3):
            return 1 if i == 0 else 0
        return None

    def panel(self, i, j, k, destinations, durations):
        plane = CODES.index((i, j, k))
        size = len(destinations)
        slot = len(self.loaded) % 2
        if len(self.loaded) >= 2:
            age = self.frame - self.end[slot]
            assert age >= 384
            self.hold = age if self.hold is None else min(age, self.hold)
        self.loaded.append(plane)
        for _ in range(self.n//2):
            self.busy = set()
            side = self.auxiliary(size, i, True)
            if side is not None:
                self.serve(side, 2)
            self.frame += 1

        if size > 1 and i in (0, 1):
            side = i
            assert not self.pending[side]
            self.slots[side] = [{} for _ in range(self.n)]

        for tile, length in enumerate(durations[plane]):
            assert length in (1, 2)
            self.busy = set()
            updating = set()
            for side in range(2):
                if not A[side][i]:
                    continue
                if size == 1:
                    bank, scale = next(iter(destinations.items()))
                    self.accumulate(4*side + bank, tile, {plane: A[side][i] * scale})
                else:
                    assert self.pending[side] == 0
                    updating.add(side)
                    self.slots[side][tile][plane] = A[side][i]
                    self.counts["scratch_writes"] += 1
            idle_side = self.auxiliary(size, i, False)
            if idle_side is not None:
                assert idle_side not in updating
                self.serve(idle_side, 1)
            assert len(self.busy) + len(updating) <= 2
            self.frame += length
        self.end[slot] = self.frame
        if size > 1 and i >= 2:
            self.emit(i-2, destinations)

    def check(self, durations):
        for j, k, targets in stream_order():
            for i in range(4):
                self.panel(i, j, k, targets, durations)
        assert sorted(self.loaded) == list(range(64)) and not any(self.pending)
        matrix = inverse_columns()
        for bank, outputs in enumerate(self.results):
            expected = {p: col[bank] for p, col in enumerate(matrix) if col[bank]}
            assert len(outputs) == self.n
            assert all(row == expected for row in outputs)
        assert self.frame == sum(map(sum, durations)) + 64*self.n//2
        return dict(frames=self.frame, minimum_hold=self.hold, **self.counts)
