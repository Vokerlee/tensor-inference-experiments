"""Bank, transform and array schedules for matched horizontal contrast tiles."""

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from itertools import product

from contrast_operand_lowering import INPUT, MODES, RIGHT_MINUS_LEFT
from conv_register_read_tradeoff import earliest, shift, validate_trace
from window_read_retention import Word, latest_schedule


ATOMS = 16
WRITE_WORDS = 128 // ATOMS
RESULT_BYTES = 128 * 4
RHS_BYTES = 128 * 256
DEPTH = 512


@dataclass(frozen=True)
class Packet:
    output: tuple[int, int]
    rhs: tuple[int, int]
    values: tuple


@dataclass(frozen=True)
class Grid:
    channels: int
    width: int
    groups: int = 2
    shared_banks: bool = True
    write_gap: int = 1
    row_pitch: int = 24


@dataclass(frozen=True)
class Pipe:
    prep: int
    issue: int
    rhs_slots: int
    weight_bytes_per_tick: int = 4096
    inverse: int = 4
    returns: int = 2


class Prep:
    def __init__(self):
        self.parents = []
        self.edges = {}

    def add(self, left, right, signs):
        key = (left, right, signs)
        if key not in self.edges:
            self.edges[key] = len(self.parents)
            self.parents.append((left, right))
        return self.edges[key]


def compile_tiles(grid, route):
    assert grid.channels % ATOMS == grid.width % ATOMS == 0
    channels, width = grid.channels // ATOMS, grid.width // ATOMS
    packets = []
    prep = Prep()

    def emit(output, plane, values):
        for start in range(0, len(values), width):
            packets.append(Packet(output, (plane, start // width), tuple(values[start:start + width])))

    support = tuple(tuple((i, value) for i, value in enumerate(row) if value) for row in INPUT)
    for tile, x in enumerate((0, 2)):
        if route == "winograd":
            for y_plane, x_plane in product(range(4), range(4)):
                if not RIGHT_MINUS_LEFT[x_plane]:
                    continue
                operands = []
                for chunk in range(channels):
                    horizontal = [
                        prep.add((row, x + first, chunk), (row, x + second, chunk), (a, b))
                        for row, _ in support[y_plane]
                        for ((first, a), (second, b)) in (support[x_plane],)
                    ]
                    signs = tuple(sign for _, sign in support[y_plane])
                    operands.append(prep.add(*horizontal, signs))
                plane = 4 * y_plane + x_plane
                emit((tile, plane), plane, operands)
        else:
            assert route in ("full", "input-difference", "filter-difference")
            for y, column in product(range(2), range(2) if route == "full" else (0,)):
                count = 4 if route == "filter-difference" else 3
                operands = []
                for i, j, chunk in product(range(3), range(count), range(channels)):
                    left = y + i, x + column + j, chunk
                    if route == "input-difference":
                        right = y + i, x + column + j + 1, chunk
                        operands.append(prep.add(left, right, (-1, 1)))
                    else:
                        operands.append(left)
                emit((tile, 2 * y + column if route == "full" else y), 0, operands)
    return tuple(packets), tuple(prep.parents)


def array_schedule(packets, pipe, order, warm=False):
    if order == "rhs-major":
        packets = sorted(packets, key=lambda packet: packet.rhs)
    elif order != "output-major":
        raise ValueError(order)
    clock = loads = 0
    cache = OrderedDict()
    if warm:
        # After a full traversal the resident keys are its last distinct
        # RHS identities in LRU order, independent of the prior state.
        resident = OrderedDict()
        for packet in packets:
            resident[packet.rhs] = True
            resident.move_to_end(packet.rhs)
        for key in list(resident)[-pipe.rhs_slots:]:
            cache[key] = True
    table = []
    refill = -(-RHS_BYTES // pipe.weight_bytes_per_tick)
    previous = {}
    for packet in packets:
        if packet.rhs not in cache:
            loads += 1
            clock += refill
            if len(cache) == pipe.rhs_slots:
                cache.popitem(last=False)
            cache[packet.rhs] = True
        cache.move_to_end(packet.rhs)
        fragment = packet.rhs[1]
        assert fragment == previous.get(packet.output, -1) + 1
        previous[packet.output] = fragment
        table.append((packet, clock))
        clock += pipe.issue
    return tuple(table), clock, loads


def schedule_preparation(ordered, parents, lanes):
    needs = defaultdict(list)
    for packet, stamp in ordered:
        for value in packet.values:
            needs[value].append(stamp)
    remaining = Counter()
    produced = {}
    # Stable node order is a feasible backward list policy. The raw read
    # feasibility for its declared deadlines is solved separately below.
    for node in range(len(parents) - 1, -1, -1):
        assert needs[node]
        stamp = min(needs[node]) - 1
        while remaining[stamp] == lanes:
            stamp -= 1
        remaining[stamp] += 1
        produced[node] = stamp
        for parent in parents[node]:
            needs[parent].append(stamp)
    return produced, needs


def raw_windows(grid, needs):
    channels = grid.channels // ATOMS
    jobs = []
    keys = sorted(key for key in needs if isinstance(key, tuple))
    assert len(keys) == 4 * 6 * channels
    for row, col, chunk in keys:
        packet, column = divmod((row * grid.row_pitch + col) * channels + chunk, WRITE_WORDS)
        group = packet % grid.groups
        # The row for an individual group advances each time it is written.
        end = (packet + DEPTH * grid.groups) * grid.write_gap
        jobs.append(Word(group * WRITE_WORDS + column, packet * grid.write_gap + 1, end,
                         tuple(sorted(set(needs[row, col, chunk])))))
    calendar = []
    horizon = max(job.expiry for job in jobs)
    for group in range(grid.groups):
        read_slots = tuple(t for t in range(horizon)
                           if not grid.shared_banks or t % grid.write_gap or t // grid.write_gap % grid.groups != group)
        calendar.extend([read_slots] * WRITE_WORDS)
    return tuple(jobs), tuple(calendar)


def peak(intervals):
    events = Counter()
    for start, stop, count in intervals:
        assert start <= stop and count >= 0
        events[start] += count
        events[stop] -= count
    live = most = 0
    for time in sorted(events):
        live += events[time]
        most = max(live, most)
    assert live == 0
    return most


def output_tail(ordered, pipe, route):
    begin, end = {}, {}
    for packet, tick in ordered:
        begin.setdefault(packet.output, tick)
        end[packet.output] = tick + pipe.issue

    intervals = []
    return_inputs = []
    vector = count = 0
    if route in ("full", "winograd"):
        per_tile = 16 if route == "winograd" else 2
        for tile in sorted({key[0] for key in begin}, key=lambda t: max(v for k, v in end.items() if k[0] == t)):
            needed = [key for key in end if key[0] == tile]
            vector = max(vector, max(end[key] for key in needed)) + -(-per_tile // pipe.inverse)
            intervals.extend((begin[key], vector, RESULT_BYTES) for key in needed)
            return_inputs.extend([vector] * 2)
            count += per_tile
    else:
        return_inputs.extend(end.values())
    returned = 0
    for stamp in sorted(return_inputs):
        returned = max(stamp, returned) + pipe.returns
        intervals.append((stamp, returned, RESULT_BYTES))
    if route in ("input-difference", "filter-difference"):
        intervals.extend((begin[key], end[key], RESULT_BYTES) for key in end)
    assert len(return_inputs) == 4
    return returned, peak(intervals), count


def schedule(grid, pipe, route, order, *, warm=False):
    packets, parents = compile_tiles(grid, route)
    ordered, clock, loads = array_schedule(packets, pipe, order, warm=warm)
    produced, needs = schedule_preparation(ordered, parents, pipe.prep)
    words, slots = raw_windows(grid, needs)
    launch = earliest(words, slots)
    result = dict(issues=len(packets), lhs_bytes=256 * len(packets), weight_loads=loads,
                  rhs_bytes=RHS_BYTES * loads, weight_blocks=len({packet.rhs for packet in packets}),
                  raw_read_words=len(words) * ATOMS, preparation_vectors=len(parents))
    if launch is None:
        return dict(**result, feasible=False)
    placed = shift(words, launch)
    trace = latest_schedule(placed, slots, ((),) * len(placed))
    validate_trace(placed, slots, trace)
    intervals = [(tick + 1, stop, ATOMS * 2) for _, tick, stop in trace]
    intervals.extend((at + launch + 1, max(needs[node]) + launch, ATOMS * 2) for node, at in produced.items())
    finish, result_bytes, inverse_ops = output_tail(ordered, pipe, route)
    return dict(**result, feasible=True, launch=launch, matrix_finish=clock + launch, finish=finish + launch,
                no_bank_clock=finish, source_cache_bytes=peak(intervals),
                inverse_vectors=inverse_ops, result_bytes=result_bytes,
                returns_bytes=4 * RESULT_BYTES)


def study():
    records = []
    for channels, width, prep, issue, residency, shared in product(
            (32, 64, 128, 256), (128, 256), (2, 8, 32), (1, 4), (8, 64), (False, True)):
        grid = Grid(channels, width, shared_banks=shared)
        pipe = Pipe(prep, issue, residency)
        options = {route: {order: schedule(grid, pipe, route, order)
                           for order in ("output-major", "rhs-major")} for route in MODES}
        assert len({row["raw_read_words"] for modes in options.values() for row in modes.values()}) == 1
        direct = options["input-difference"]["output-major"]["issues"]
        assert direct == 4 * -(-9 * channels // width)
        assert options["filter-difference"]["rhs-major"]["issues"] == 4 * -(-12 * channels // width)
        assert options["winograd"]["output-major"]["issues"] == 24 * -(-channels // width)
        records.append(dict(grid=vars(grid), pipe=vars(pipe), modes=options))
    return records
