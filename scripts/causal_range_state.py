"""Exact streaming group-code prototype; logical accesses are explicitly traced.

This correctness model has no native packing or device timing interpretation.
Only fixed, announced groups and monotonically growing prefix ranges apply.
"""

from dyadic_continuation import Carrier, encode, integer, query, recode


ZERO = (None, None)
WORD_BITS = 32


def source(word):
    integer(word, minimum=0)
    if word > 65535 or (word & 0x7F80) == 0x7F80:
        raise ValueError("a finite BF16 word is required")
    exponent, fraction = (word >> 7) & 255, word & 127
    mantissa = fraction + (128 if exponent else 0)
    return (-mantissa if word & 0x8000 else mantissa,
            exponent - 134 if exponent else -133)


def ratio(word, exponent):
    mantissa, power = source(word)
    shift = power - exponent
    return mantissa << max(shift, 0), 1 << max(-shift, 0)


def steps(magnitude):
    mantissa, power = source(magnitude)
    if magnitude & 0x8000:
        raise ValueError("a magnitude word is required")
    if not mantissa:
        return ZERO
    result = []
    for limit in (127, 7):
        exponent = power + mantissa.bit_length() - limit.bit_length()
        numerator, denominator = ratio(magnitude, exponent)
        result.append(exponent + int(numerator > limit * denominator))
    return tuple(result)


def merge(first, second):
    if first == ZERO:
        return second
    if second == ZERO:
        return first
    return max(first[0], second[0]), max(first[1], second[1])


class Layout:
    """Immutable program structure, whose description is priced separately."""

    def __init__(self, size, groups, order, capacity=32):
        integer(size, minimum=1)
        integer(capacity, minimum=1)
        if capacity > WORD_BITS:
            raise ValueError("the prototype uses at most one bitmap word per atom")
        self.size = size
        self.groups = tuple(tuple(group) for group in groups)
        self.order = tuple(order)
        if (not self.groups or len(set(self.groups)) != len(self.groups)
                or any(not group or tuple(sorted(set(group))) != group
                       or any(type(i) is not int or i < 0 or i >= size for i in group)
                       for group in self.groups)
                or any(type(i) is not int for i in self.order)
                or sorted(self.order) != list(range(size))):
            raise ValueError("nonempty distinct sorted groups and an arrival permutation are required")
        self.incident = tuple(tuple(c for c, group in enumerate(self.groups) if i in group)
                              for i in range(size))
        if any(not groups for groups in self.incident):
            raise ValueError("every coordinate must be covered")
        buckets = {}
        for i, groups in enumerate(self.incident):
            buckets.setdefault(groups, []).append(i)
        self.atoms = tuple(tuple(values[first:first + capacity])
                           for values in buckets.values()
                           for first in range(0, len(values), capacity))
        self.atom_groups = tuple(self.incident[atom[0]] for atom in self.atoms)
        locations = [None] * size
        for a, atom in enumerate(self.atoms):
            for bit, i in enumerate(atom):
                locations[i] = a, bit
        self.locations = tuple(locations)
        self.arrival_rank = tuple(self.order.index(i) for i in range(size))


class Stream:
    """No original values, per-value exponents or persistent owners are retained."""

    __slots__ = ("layout", "indexed", "position", "headers", "states", "masks",
                 "next", "heads", "operations")

    def __init__(self, layout, *, indexed=True):
        self.layout, self.indexed, self.position = layout, indexed, 0
        self.headers = [ZERO] * len(layout.groups)
        self.states = [Carrier(0, 0)] * layout.size
        self.masks = [0] * len(layout.atoms) if indexed else []
        self.next = [-1] * len(layout.atoms) if indexed else []
        self.heads = [-1] * len(layout.groups) if indexed else []
        self.operations = []

    def read(self, field, index, tag):
        value = getattr(self, field)[index]
        self.operations.append((tag, index, value))
        return value

    def write(self, field, index, value, tag):
        getattr(self, field)[index] = value
        self.operations.append((tag, index, value))

    def state_read(self, i):
        value = self.states[i]
        self.operations.append(("sr", i, value.code, value.bit))
        return value

    def state_write(self, i, value):
        self.states[i] = value
        self.operations.append(("sw", i, value.code, value.bit))

    def minimum(self, groups, *, old_group=None, old_header=ZERO):
        current = previous = None
        for c in groups:
            header = self.read("headers", c, "mr")
            if header != ZERO:
                candidate = (header[0], c)
                current = candidate if current is None else min(current, candidate)
            earlier = old_header if c == old_group else header
            if earlier != ZERO:
                candidate = (earlier[0], c)
                previous = candidate if previous is None else min(previous, candidate)
        # A nonzero source has updated every incident group before encoding.
        return (current if current is not None else (None, groups[0]),
                previous if previous is not None else (None, groups[0]))

    def link(self, a, owner):
        head = self.read("heads", owner, "pr")
        self.write("next", a, head, "nw")
        self.write("heads", owner, a, "pw")

    def update_owned(self, c, old):
        a = self.read("heads", c, "pr")
        self.write("heads", c, -1, "pw")
        while a != -1:
            following = self.read("next", a, "nr")
            self.write("next", a, -1, "nw")
            (new_base, owner), _ = self.minimum(self.layout.atom_groups[a])
            self.operations.append(("owner", a, c, old[0], new_base))
            mask = self.read("masks", a, "br")
            if new_base > old[0]:
                self.operations.append(("bitmap_scan", a))
                changed = mask
                for bit, i in enumerate(self.layout.atoms[a]):
                    if mask & (1 << bit):
                        value = self.state_read(i)
                        self.operations.append(("recode", i, new_base - old[0]))
                        value = recode(value, new_base - old[0])
                        self.state_write(i, value)
                        if not value.code:
                            changed &= ~(1 << bit)
                self.write("masks", a, changed, "bw")
                mask = changed
            if mask:
                self.link(a, owner)
            a = following

    def update_scanning(self, c, old):
        for i in self.layout.groups[c]:
            self.operations.append(("scan", i))
            if self.layout.arrival_rank[i] >= self.position:
                continue
            state = self.state_read(i)
            if not state.code:
                continue
            (new_base, _), (old_base, _) = self.minimum(
                self.layout.incident[i], old_group=c, old_header=old
            )
            if new_base > old_base:
                self.operations.append(("recode", i, new_base - old_base))
                self.state_write(i, recode(state, new_base - old_base))

    def snapshot(self):
        value = dict(position=self.position, headers=list(self.headers),
                     states=[(s.code, s.bit) for s in self.states],
                     masks=list(self.masks), next=list(self.next), heads=list(self.heads),
                     operations=self.operations)
        self.operations = []
        return value

    def arrive(self, word):
        if self.position >= self.layout.size:
            raise ValueError("the fixed source stream is already complete")
        source(word)
        pair = steps(word & 0x7FFF)
        i = self.layout.order[self.position]
        self.operations.append(("source_pair", i))
        stages = []
        for c in self.layout.incident[i]:
            old = self.read("headers", c, "hr")
            changed = merge(old, pair)
            self.operations.append(("incoming", c))
            if changed != old:
                self.write("headers", c, changed, "hw")
                if old[0] is not None and changed[0] > old[0]:
                    if self.indexed:
                        self.update_owned(c, old)
                    else:
                        self.update_scanning(c, old)
            stages.append(("header", c, self.snapshot()))
        (base, owner), _ = self.minimum(self.layout.incident[i])
        self.operations.append(("encode", i, base))
        value = encode(*ratio(word, base)) if base is not None else Carrier(0, 0)
        self.state_write(i, value)
        if self.indexed:
            a, bit = self.layout.locations[i]
            old_mask = self.read("masks", a, "br")
            if value.code:
                self.write("masks", a, old_mask | (1 << bit), "bw")
                if not old_mask:
                    self.link(a, owner)
        self.position += 1
        stages.append(("arrival", i, self.snapshot()))
        return stages

    def consume(self, *, version=0):
        if type(version) is not int or version != 0:
            raise ValueError("only the fixed original source version is retained")
        if self.position != self.layout.size:
            raise ValueError("only completed announced groups may be consumed")
        outputs = []
        for c, group in enumerate(self.layout.groups):
            pair = self.read("headers", c, "hr")
            codes = []
            for i in group:
                value = self.state_read(i)
                if value.code:
                    (base, _), _ = self.minimum(self.layout.incident[i])
                    codes.append((query(value, pair[0] - base, 127),
                                  query(value, pair[1] - base, 7)))
                    self.operations.append(("query_pair", i, c))
                else:
                    codes.append((0, 0))
                    self.operations.append(("zero_pair", i, c))
            outputs.append(codes)
        return outputs, self.snapshot()
