"""Static allocation across one global event, in independently movable units."""
from dataclasses import dataclass
from itertools import accumulate


@dataclass(frozen=True)
class Trace:
    """Records are numbered by birth. Releases are in last-reader order.

    At prefix i, input[i] units require argument access, and i records
    exist. At suffix j, sums[j] units require result access, and the
    first j releases have happened. Neither load includes the records.
    """
    sizes: tuple[int, ...]
    release: tuple[int, ...]
    inputs: tuple[int, ...]
    sums: tuple[int, ...]

    def __post_init__(self):
        n = len(self.sizes)
        if not n or sorted(self.release) != list(range(n)):
            raise ValueError("the last readers must permute all records")
        if len(self.inputs) != n + 1 or len(self.sums) != n + 1:
            raise ValueError("include the empty and complete cuts")
        if self.inputs[-1] or self.sums[0] or min(self.sizes) <= 0:
            raise ValueError("expected a common event and positive records")
        if min(self.inputs) < 0 or min(self.sums) < 0:
            raise ValueError("negative load")


@dataclass(frozen=True)
class Bounds:
    peak: int
    joint: int
    witness: tuple[int, int]
    private: int


class PrefixMax:
    """Maintain the maximum and a witness under prefix additions."""

    def __init__(self, values):
        self.base = 1 << (len(values) - 1).bit_length()
        self.total = [0] * (2 * self.base)
        self.best = [(float("-inf"), -1)] * (2 * self.base)
        previous = 0
        for index, value in enumerate(values):
            leaf = self.base + index
            self.total[leaf] = value - previous
            self.best[leaf] = (self.total[leaf], index)
            previous = value
        for node in range(self.base - 1, 0, -1):
            self._combine(node)

    def _combine(self, node):
        left = node * 2
        head, index = self.best[left + 1]
        self.total[node] = self.total[left] + self.total[left + 1]
        self.best[node] = max(self.best[left], (self.total[left] + head, index))

    def subtract_suffix(self, start, amount):
        leaf = self.base + start
        self.total[leaf] -= amount
        self.best[leaf] = (self.total[leaf], start)
        while leaf > 1:
            leaf //= 2
            self._combine(leaf)


def bounds(trace):
    """Sweep births. A point update on differences marks each last read."""
    mass = sum(trace.sizes)
    peak = joint = -1
    remaining = mass
    ends = [0] * len(trace.sizes)
    peak = max(peak, remaining + trace.sums[0])
    for j, index in enumerate(trace.release, 1):
        ends[index] = j
        remaining -= trace.sizes[index]
        peak = max(peak, remaining + trace.sums[j])
    tree = PrefixMax(trace.sums)
    born = 0
    for i, load in enumerate(trace.inputs):
        if i:
            size = trace.sizes[i - 1]
            born += size
            tree.subtract_suffix(ends[i - 1], size)
        peak = max(peak, born + load)
        extra, j = tree.best[1]
        if born + load + extra > joint:
            joint, witness = born + load + extra, (i, j)
    return Bounds(peak, joint, witness, max(trace.inputs) + max(trace.sums))


class FreeSlots:
    """Latest compatible slot first, batched over identical deadlines."""

    def __init__(self, deadlines):
        points = sorted({0, *deadlines})
        self.index = {point: i for i, point in enumerate(points)}
        self.remaining = [0] + [b - a for a, b in zip(points, points[1:])]
        self.parent = list(range(len(points)))

    def find(self, group):
        while self.parent[group] != group:
            self.parent[group] = self.parent[self.parent[group]]
            group = self.parent[group]
        return group

    def assign(self, deadline, count):
        group = self.find(self.index[deadline])
        left = count
        while group and left:
            take = min(self.remaining[group], left)
            left -= take
            self.remaining[group] -= take
            if not self.remaining[group]:
                self.parent[group] = group = self.find(group - 1)
        return count - left


@dataclass(frozen=True)
class Placement:
    initial_args: int
    switches: int
    early_args: tuple[int, ...]
    late_results: tuple[int, ...]


def allocate(trace, capacity, flexible, limits=None):
    """Allocate divisible records. The two sets use opposite record ends."""
    if not 0 <= flexible <= capacity:
        raise ValueError("invalid number of configurable units")
    limits = limits or bounds(trace)
    if capacity < limits.peak or capacity + flexible < limits.private:
        return None

    args = max(trace.inputs)
    moved = min(flexible, max(0, limits.joint - capacity))
    results = capacity - args + moved
    mass = sum(trace.sizes)
    min_args = max(0, mass - (capacity - args))
    min_results = max(0, mass - (args - moved))

    latest = list(accumulate(reversed(trace.inputs), max))[::-1]
    a = [args - value for value in latest[1:]]
    b = [0] * len(trace.sizes)
    for i, peak in zip(trace.release, accumulate(trace.sums[:-1], max), strict=True):
        b[i] = results - peak

    left, right = FreeSlots(a), FreeSlots(b)
    early = [0] * len(a)
    late = [0] * len(a)
    # First protect jobs with the fewest options on the result side.
    order = sorted(range(len(a)), key=b.__getitem__)
    for i in order:
        early[i] = left.assign(a[i], trace.sizes[i])
        late[i] = right.assign(b[i], trace.sizes[i] - early[i])

    # The complement must fit in the other store at both sides of the event.
    surplus = sum(early) - min_args
    missing = min_results - sum(late)
    assert surplus >= 0
    for i in order:
        if missing <= 0:
            break
        extra = right.assign(b[i], min(early[i], missing))
        missing -= extra
        late[i] += extra
        drop = min(extra, surplus)
        early[i] -= drop
        surplus -= drop
    assert missing <= 0
    return Placement(args, moved, tuple(early), tuple(late))
