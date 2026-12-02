"""Conditional SRAM read schedules, not chip timing or energy.

A bank supplies one fixed-size word per read phase. All banks have independent
addresses; a separate aggregate bus limits words per phase. A whole-window
reorder buffer and arbitrary bank-to-buffer routing are assumed for the
reordered lower bound. Read/write overlap and metadata are outside this model.
Kernel-dependent rotation is an established addressing baseline.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil, prod


@dataclass(frozen=True)
class FeederGeometry:
    channels_words: int
    width: int
    height: int
    banks: int = 128
    bus_words: int = 128
    kernel: tuple[int, int, int] = (1, 3, 3)
    dilation: tuple[int, int, int] = (1, 1, 1)

    def __post_init__(self):
        dimensions = (
            self.channels_words,
            self.width,
            self.height,
            self.banks,
            self.bus_words,
        )
        if any(type(n) is not int or n < 1 for n in dimensions):
            raise ValueError("positive integer geometry and interface sizes required")
        if (
            len(self.kernel) != 3
            or len(self.dilation) != 3
            or any(type(n) is not int or n < 1 for n in (*self.kernel, *self.dilation))
        ):
            raise ValueError("positive three-dimensional kernel and dilation required")
        if (self.kernel[2] - 1) * self.dilation[2] >= self.width or (
            self.kernel[1] - 1
        ) * self.dilation[1] >= self.height:
            raise ValueError("the full spatial window must fit in the source")

    @property
    def row_words(self):
        return ceil(self.width * self.channels_words / self.banks) * self.banks

    @property
    def window_words(self):
        return prod(self.kernel) * self.channels_words

    def address(self, z, y, x, channel_word, *, layout):
        if (
            any(type(n) is not int for n in (z, y, x, channel_word))
            or z < 0
            or not 0 <= y < self.height
            or not 0 <= x < self.width
            or not 0 <= channel_word < self.channels_words
        ):
            raise ValueError("source coordinates outside the declared geometry")
        linear = (
            (z * self.height + y) * self.row_words
            + x * self.channels_words
            + channel_word
        )
        if layout == "linear":
            return linear % self.banks, linear // self.banks
        if layout not in ("fixed-skew", "kernel-skew"):
            raise ValueError("unknown bank layout")
        _, ky, kx = self.kernel
        a, b = (kx, kx * ky) if layout == "kernel-skew" else (3, 9)
        bank = (channel_word + self.channels_words * (x + a * y + b * z)) % self.banks
        return bank, linear // self.banks

    def requests(self, *, layout, origin=(0, 0, 0)):
        """Return tap-major word requests; no simultaneous producer writes."""
        if len(origin) != 3 or any(type(n) is not int or n < 0 for n in origin):
            raise ValueError("nonnegative integer window origin required")
        bz, by, bx = origin
        kz, ky, kx = self.kernel
        dz, dy, dx = self.dilation
        return tuple(
            self.address(bz + z * dz, by + y * dy, bx + x * dx, c, layout=layout)
            for z in range(kz)
            for y in range(ky)
            for x in range(kx)
            for c in range(self.channels_words)
        )


def read_phase_counts(requests, *, banks, bus_words):
    """Report strongest reorder bound and fixed bus-chunk phase count.

    Reordering permits each bank to send to any free buffer slot. Its bound is
    max(maximum requests to one bank, ceil(total requests / bus_words)).
    Fixed chunks cannot mix words across successive bus-sized K chunks.
    Neither number establishes a sustained consumer or shared-port schedule.
    """
    _validate_requests(requests, banks=banks, bus_words=bus_words)
    counts = Counter(bank for bank, _ in requests)
    reorder = max(max(counts.values()), ceil(len(requests) / bus_words))
    fixed = sum(
        max(Counter(b for b, _ in requests[first : first + bus_words]).values())
        for first in range(0, len(requests), bus_words)
    )
    return dict(
        reordered=reorder,
        fixed_chunks=fixed,
        bus_lower_bound=ceil(len(requests) / bus_words),
    )


def reordered_schedule(requests, *, banks, bus_words):
    """Construct an address-only witness reaching the read-phase bound.

    Entries are (request_index, bank, row). A buffer must restore original
    request order; this is not an output bus sequence for the matmul array.
    """
    phases = read_phase_counts(requests, banks=banks, bus_words=bus_words)["reordered"]
    pending = defaultdict(list)
    for i, (bank, row) in enumerate(requests):
        pending[bank].append((i, bank, row))
    loads, schedule = [0] * phases, [[] for _ in range(phases)]
    for items in sorted(pending.values(), key=len, reverse=True):
        slots = sorted(range(phases), key=lambda slot: (loads[slot], slot))[
            : len(items)
        ]
        for entry, slot in zip(items, slots):
            schedule[slot].append(entry)
            loads[slot] += 1
    assert max(loads) <= bus_words
    return tuple(tuple(phase) for phase in schedule)


def _validate_requests(requests, *, banks, bus_words):
    if (
        type(banks) is not int
        or banks < 1
        or type(bus_words) is not int
        or bus_words < 1
        or not len(requests)
        or any(
            len(r) != 2
            or type(r[0]) is not int
            or type(r[1]) is not int
            or not 0 <= r[0] < banks
            or r[1] < 0
            for r in requests
        )
    ):
        raise ValueError(
            "nonempty valid bank/row requests and positive interface sizes required"
        )
