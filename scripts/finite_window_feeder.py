"""Finite source SRAM/cache schedule for valid3x3 convolution windows.

Phases are declared service units, not chip clocks. A prepared producer cell
contains128 values and optional INT16 exponent; INT8 pairs occupy16-bit words.
Each source word has a bijective interleaved bank/row address. Source storage
holds this finite cohort; rolling reuse across cohorts is not implemented.
The sink consumes window descriptors, not complete matmul/vector instructions.
"""

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Geometry:
    height: int
    width: int
    channels: int
    tile: int = 1
    packing: int = 1
    banks: int = 128
    bank_depth: int = 512
    request_mode: str = "window"
    loop_order: str = "window"

    def __post_init__(self):
        if any(
            type(x) is not int or x < 1
            for x in (
                self.height,
                self.width,
                self.channels,
                self.banks,
                self.bank_depth,
            )
        ):
            raise ValueError("positive integer geometry and bank sizes required")
        if (
            min(self.height, self.width) < 3
            or self.tile not in (1, 2)
            or self.packing not in (1, 2)
        ):
            raise ValueError(
                "nonempty valid3x3 output, direct/F2 tile and BF16/INT8 packing required"
            )
        if (
            self.request_mode not in ("window", "reduction", "coordinate")
            or (self.request_mode != "window" and self.channels % 128)
            or (self.request_mode == "coordinate" and self.tile != 2)
        ):
            raise ValueError(
                "aligned128 channels and a supported window/reduction/F2-coordinate mode required"
            )

        if self.loop_order not in ("window", "channel") or (
            self.loop_order == "channel" and self.request_mode == "window"
        ):
            raise ValueError("channel-major order requires streaming requests")

    @property
    def groups(self):
        return ceil(self.channels / 128)

    @property
    def cell_words(self):
        return 128 // self.packing + (1 if self.packing == 2 else 0)

    @property
    def cells(self):
        return self.height * self.width * self.groups

    @property
    def words(self):
        return self.cells * self.cell_words

    def address(self, word):
        if not 0 <= word < self.words:
            raise ValueError("source word outside cohort")
        return word % self.banks, word // self.banks

    def metadata(self, word):
        return self.packing == 2 and word % self.cell_words == self.cell_words - 1

    def windows(self):
        result = []
        for y in range(0, self.height - 2, self.tile):
            for x in range(0, self.width - 2, self.tile):
                # Final F2 edge windows use virtual exact zero padding; source
                # memory stores only actual pixels, including channel tails.
                words = tuple(
                    ((iy * self.width + ix) * self.groups + group) * self.cell_words
                    + lane
                    for iy in range(y, min(y + self.tile + 2, self.height))
                    for ix in range(x, min(x + self.tile + 2, self.width))
                    for group in range(self.groups)
                    for lane in range(self.cell_words)
                )
                result.append(
                    dict(
                        y=y,
                        x=x,
                        words=words,
                        output_height=min(self.tile, self.height - 2 - y),
                        output_width=min(self.tile, self.width - 2 - x),
                    )
                )
        return result

    def work_items(self):
        """Strong streaming controls avoid pinning an entire full-C window.

        Direct reduction groups pack128/256 values across taps, including the
        C128 case. F2 reduction groups fetch one K128/K256 slice. Coordinate
        gathers fetch four taps plus all available scale cells for that K slice;
        they recompute the first stage instead of assuming free separable reuse.
        This specifies required source data; transform/scaler execution is outside
        the service model and these tasks are not matmul issue instructions.
        """
        if self.request_mode == "window":
            return self.windows()
        result = []
        for index, window in enumerate(self.windows()):
            cells = list(
                dict.fromkeys(word // self.cell_words for word in window["words"])
            )
            if self.tile == 1:
                for first in range(0, len(cells), self.packing):
                    result.append(
                        dict(
                            window=index,
                            words=tuple(
                                cell * self.cell_words + lane
                                for cell in cells[first : first + self.packing]
                                for lane in range(self.cell_words)
                            ),
                        )
                    )
                continue
            for first in range(0, self.groups, self.packing):
                selected = [
                    cell
                    for cell in cells
                    if first <= cell % self.groups < first + self.packing
                ]
                if self.request_mode == "reduction":
                    result.append(
                        dict(
                            window=index,
                            words=tuple(
                                cell * self.cell_words + lane
                                for cell in selected
                                for lane in range(self.cell_words)
                            ),
                        )
                    )
                    continue
                supports = ((0, 2), (1, 2), (1, 2), (1, 3))
                metadata = (
                    tuple(
                        cell * self.cell_words + self.cell_words - 1
                        for cell in selected
                    )
                    if self.packing == 2
                    else ()
                )
                for i in range(4):
                    for j in range(4):
                        taps = {
                            (window["y"] + dy, window["x"] + dx)
                            for dy in supports[i]
                            for dx in supports[j]
                        }
                        chosen = [
                            cell
                            for cell in selected
                            if divmod(cell // self.groups, self.width) in taps
                        ]
                        code = tuple(
                            cell * self.cell_words + lane
                            for cell in chosen
                            for lane in range(128 // self.packing)
                        )
                        result.append(
                            dict(window=index, plane=i * 4 + j, words=metadata + code)
                        )
        if self.loop_order == "channel":
            # Keep each128/256-channel source slice resident across windows.
            # This changes the downstream partial-sum order/lifetimes; neither
            # numerical equivalence nor free result/weight storage is assumed.
            result.sort(
                key=lambda item: (item["words"][0] // self.cell_words) % self.groups
            )
        return result


@dataclass(frozen=True)
class Contract:
    cache_words: int
    read_words: int = 128
    write_words: int = 128
    input_cells: int = 2
    ready_windows: int = 2
    producer_period: int = 1
    sink_period: int = 1
    port: str = "1r1w"

    def __post_init__(self):
        if any(
            type(x) is not int or x < 1
            for x in (
                self.cache_words,
                self.read_words,
                self.write_words,
                self.input_cells,
                self.ready_windows,
                self.producer_period,
                self.sink_period,
            )
        ):
            raise ValueError("positive finite buffers and service rates required")
        if self.port not in ("1r1w", "1rw"):
            raise ValueError(
                "separate read/write or shared single-port bank contract required"
            )


def schedule(geometry, contract, *, keep_trace=True):
    g, c = geometry, contract
    windows = g.work_items()
    largest = max(len(w["words"]) for w in windows)
    if g.words > g.banks * g.bank_depth or largest > c.cache_words:
        return dict(
            feasible=False,
            reason="source SRAM or pinned-window cache capacity",
            source_words=g.words,
            source_capacity_words=g.banks * g.bank_depth,
            required_window_words=largest,
            cache_capacity_words=c.cache_words,
        )
    cache, pins, ingress, ready = OrderedDict(), Counter(), deque(), deque()
    produced = committed = next_window = consumed = 0
    next_producer = next_sink = 0
    current = None
    phase = 0
    trace, completion = [], []
    reads = writes = hits = evictions = metadata_reads = metadata_writes = 0
    peak_cache = peak_ingress = peak_ready = 0
    blocked_producer = blocked_cache = 0
    # A serial schedule of all writes, misses and sink periods is a loose bound.
    limit = (
        g.cells * (g.cell_words + c.producer_period + 2)
        + sum(len(w["words"]) for w in windows) * 2
        + len(windows) * (c.sink_period + 4)
        + 10
    )
    while consumed < len(windows):
        event = dict(
            phase=phase,
            captured=None,
            started=None,
            completed=None,
            consumed=None,
            writes=[],
            reads=[],
            evicted=[],
        )
        # All bank reads see words committed before this phase; no same-phase
        # write-to-read forwarding is assumed, including on separate ports.
        old_committed = committed
        if ready and ready[0][1] < phase and phase >= next_sink:
            index, finished = ready.popleft()
            for word in windows[index]["words"]:
                pins[word] -= 1
                if pins[word] == 0:
                    del pins[word]
            event["consumed"] = index
            completion.append(
                dict(index=index, ready_phase=finished, consumed_phase=phase)
            )
            consumed += 1
            next_sink = phase + c.sink_period
        if produced < g.cells and phase >= next_producer:
            if len(ingress) < c.input_cells:
                ingress.append([produced, 0, phase])
                event["captured"] = produced
                produced += 1
                next_producer = phase + c.producer_period
            else:
                blocked_producer += 1
        peak_ingress = max(peak_ingress, len(ingress))
        occupied = set()
        if ingress and ingress[0][2] < phase:
            cell, offset, _ = ingress[0]
            for lane in range(offset, min(offset + c.write_words, g.cell_words)):
                word = cell * g.cell_words + lane
                bank, _ = g.address(word)
                if bank in occupied:
                    break
                occupied.add(bank)
                event["writes"].append(word)
                assert word == committed
                committed += 1
                ingress[0][1] += 1
            if ingress[0][1] == g.cell_words:
                ingress.popleft()
        if (
            current is None
            and next_window < len(windows)
            and len(ready) < c.ready_windows
        ):
            index = next_window
            next_window += 1
            pending = deque()
            for word in windows[index]["words"]:
                if word in cache:
                    hits += 1
                    pins[word] += 1
                    cache.move_to_end(word)
                else:
                    pending.append(word)
            current = (index, pending)
            event["started"] = index
        if current is not None:
            index, pending = current
            # One request per bank; retain ordered nonserviceable requests.
            used = set()
            deferred = deque()
            while pending:
                word = pending.popleft()
                bank, _ = g.address(word)
                allowed = (
                    word < old_committed
                    and bank not in used
                    and (c.port == "1r1w" or bank not in occupied)
                    and len(event["reads"]) < c.read_words
                )
                if not allowed:
                    deferred.append(word)
                    continue
                if len(cache) == c.cache_words:
                    # Preserve FIFO-window ownership. A queued descriptor may
                    # pin shared words; only unpinned cache entries are evicted.
                    if len(pins) == len(cache):
                        blocked_cache += 1
                        deferred.appendleft(word)
                        deferred.extend(pending)
                        pending.clear()
                        break
                    while next(iter(cache)) in pins:
                        cache.move_to_end(next(iter(cache)))
                    victim, _ = cache.popitem(last=False)
                    event["evicted"].append(victim)
                assert word not in cache
                cache[word] = None
                pins[word] += 1
                used.add(bank)
                event["reads"].append(word)
            current = (index, deferred)
            if not deferred:
                ready.append((index, phase))
                event["completed"] = index
                current = None
        peak_cache = max(peak_cache, len(cache))
        peak_ready = max(peak_ready, len(ready))
        for kind in ("reads", "writes"):
            assert len({g.address(w)[0] for w in event[kind]}) == len(event[kind])
        if c.port == "1rw":
            assert {g.address(w)[0] for w in event["reads"]}.isdisjoint(occupied)
        reads += len(event["reads"])
        writes += len(event["writes"])
        evictions += len(event["evicted"])
        metadata_reads += sum(g.metadata(word) for word in event["reads"])
        metadata_writes += sum(g.metadata(word) for word in event["writes"])
        if keep_trace:
            trace.append(event)
        phase += 1
        if phase > limit:
            raise RuntimeError(
                "finite source/window service made no bounded completion"
            )
    assert committed == g.words and not ingress and not ready and current is None
    return dict(
        feasible=True,
        phases=phase,
        source_words=g.words,
        source_sram_bytes=2 * g.words,
        source_capacity_bytes=2 * g.banks * g.bank_depth,
        windows=len(g.windows()),
        work_items=len(windows),
        output_points=(g.height - 2) * (g.width - 2),
        source_read_words=reads,
        source_write_words=writes,
        cache_hit_words=hits,
        cache_evictions=evictions,
        metadata_read_words=metadata_reads,
        metadata_write_words=metadata_writes,
        peak_cache_words=peak_cache,
        peak_input_cells=peak_ingress,
        peak_ready_windows=peak_ready,
        producer_backpressure_phases=blocked_producer,
        cache_blocked_attempts=blocked_cache,
        completion=completion,
        trace=trace,
        contains_hardware_timing_or_energy=False,
    )
