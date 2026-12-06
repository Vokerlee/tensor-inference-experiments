"""Finite, already-available source requests in receiving-context order.

This is an ordered word inventory with an associative LRU control, not a physical
cache/producer schedule. Source packing and receiving reduction width are separate.
No quantization, matrix product, tensor values, model loading or energy pricing.
"""

from collections import Counter, OrderedDict
from dataclasses import dataclass
import hashlib
import struct

from finite_window_feeder import Geometry


@dataclass(frozen=True)
class Plan:
    height: int
    width: int
    channels: int
    packing: int
    output_panels: int
    reduction_channels: int = 256
    order: str = "weight-context"

    def __post_init__(self):
        if (
            any(
                type(x) is not int or x < 1
                for x in (
                    self.height,
                    self.width,
                    self.channels,
                    self.packing,
                    self.output_panels,
                    self.reduction_channels,
                )
            )
            or self.channels % 128
            or self.reduction_channels not in (128, 256)
            or self.order not in ("weight-context", "window")
        ):
            raise ValueError(
                "aligned positive source and explicit receiving K/order required"
            )
        self.layout()  # Validate spatial extent and packing independently.

    def layout(self):
        return Geometry(
            self.height,
            self.width,
            self.channels,
            tile=2,
            packing=self.packing,
            bank_depth=1024,
        )

    @property
    def windows(self):
        return tuple(
            (y, x)
            for y in range(0, self.height - 2, 2)
            for x in range(0, self.width - 2, 2)
        )

    @property
    def groups(self):
        return (self.channels + self.reduction_channels - 1) // self.reduction_channels


@dataclass(frozen=True)
class Request:
    panel: int
    group: int
    window: int
    plane: int  # -1 is common-header acquisition, not a weight context.
    words: tuple[int, ...]

    @property
    def context(self):
        return None if self.plane < 0 else (self.panel, self.group, self.plane)


def requests(plan):
    layout = plan.layout()
    supports = ((0, 2), (1, 2), (1, 2), (1, 3))
    payloads = {}
    for group in range(plan.groups):
        first = group * plan.reduction_channels // 128
        last = min(first + plan.reduction_channels // 128, layout.groups)
        for window, (y, x) in enumerate(plan.windows):
            cells = tuple(
                (
                    iy,
                    ix,
                    g,
                    ((iy * plan.width + ix) * layout.groups + g) * layout.cell_words,
                )
                for iy in range(y, min(y + 4, plan.height))
                for ix in range(x, min(x + 4, plan.width))
                for g in range(first, last)
            )
            if plan.packing == 2:
                payloads[group, window, -1] = tuple(
                    base + layout.cell_words - 1 for _, _, _, base in cells
                )
            for column in range(4):
                for coordinate in range(4):
                    # Each tap also supplies its own alignment exponent when coded.
                    payloads[group, window, 4 * coordinate + column] = tuple(
                        base + lane
                        for iy, ix, _, base in cells
                        if iy - y in supports[coordinate] and ix - x in supports[column]
                        for lane in range(layout.cell_words)
                    )
    for panel in range(plan.output_panels):
        for group in range(plan.groups):
            if plan.order == "weight-context":
                if plan.packing == 2:
                    for window in range(len(plan.windows)):
                        yield Request(
                            panel, group, window, -1, payloads[group, window, -1]
                        )
                for column in range(4):
                    for coordinate in range(4):
                        plane = 4 * coordinate + column
                        for window in range(len(plan.windows)):
                            yield Request(
                                panel,
                                group,
                                window,
                                plane,
                                payloads[group, window, plane],
                            )
            else:
                for window in range(len(plan.windows)):
                    if plan.packing == 2:
                        yield Request(
                            panel, group, window, -1, payloads[group, window, -1]
                        )
                    for column in range(4):
                        for coordinate in range(4):
                            plane = 4 * coordinate + column
                            yield Request(
                                panel,
                                group,
                                window,
                                plane,
                                payloads[group, window, plane],
                            )


def update_identity(hasher, request):
    hasher.update(
        struct.pack(
            "<5i",
            request.panel,
            request.group,
            request.window,
            request.plane,
            len(request.words),
        )
    )
    hasher.update(struct.pack("<" + "I" * len(request.words), *request.words))


def replay(plan, cache_words, *, banks=128, bus_words=128):
    if any(type(x) is not int or x < 1 for x in (cache_words, banks, bus_words)):
        raise ValueError("positive finite cache and declared delivery widths required")
    cache = OrderedDict()
    seen = set()
    identity = hashlib.sha256()
    misses = hits = deliveries = metadata = contexts = tasks = header_tasks = 0
    per_request_bus = per_request_bank = maximum = 0
    previous_context = None
    layout = plan.layout()
    for request in requests(plan):
        update_identity(identity, request)
        tasks += 1
        header_tasks += int(request.plane < 0)
        if request.context is not None and request.context != previous_context:
            contexts += 1
            previous_context = request.context
        count = len(request.words)
        deliveries += count
        maximum = max(maximum, count)
        per_request_bus += (count + bus_words - 1) // bus_words
        per_request_bank += max(
            (count + bus_words - 1) // bus_words,
            max(Counter(w % banks for w in request.words).values()),
        )
        for word in request.words:
            seen.add(word)
            metadata += int(layout.metadata(word))
            if word in cache:
                hits += 1
                cache.move_to_end(word)
            else:
                misses += 1
                if len(cache) == cache_words:
                    cache.popitem(last=False)
                cache[word] = None
    return dict(
        request_sha256=identity.hexdigest(),
        requests=tasks,
        common_header_requests=header_tasks,
        coordinate_requests=tasks - header_tasks,
        weight_context_actions=contexts,
        source_words=layout.words,
        unique_requested_words=len(seen),
        source_read_words=misses,
        cache_hit_words=hits,
        delivery_words=deliveries,
        delivery_metadata_words=metadata,
        maximum_request_words=maximum,
        global_bus_steps_lower_bound=(deliveries + bus_words - 1) // bus_words,
        serial_request_bus_steps_lower_bound=per_request_bus,
        serial_source_bank_steps_lower_bound=per_request_bank,
        common_header_state_bytes=(
            (2 * len(plan.windows) if plan.order == "weight-context" else 2)
            if plan.packing == 2
            else 0
        ),
        contains_hardware_timing_or_energy=False,
    )
