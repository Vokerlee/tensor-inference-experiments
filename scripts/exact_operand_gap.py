"""Capacity and service contracts for retaining exact operands between uses."""

from dataclasses import dataclass
from itertools import product


RAW_BYTES = 512
OPERATIONS = ("encode", "decode", "refill")


@dataclass(frozen=True)
class Gap:
    first: int
    next_use: int
    packed_bytes: int | None
    backing_end: int | None
    raw_bytes: int = RAW_BYTES


@dataclass(frozen=True)
class Service:
    encode: int = 1
    decode: int = 2
    refill: int = 2
    scratch: int = 1024
    shared: bool = False
    lanes: tuple[int, int, int] = (1, 1, 1)
    codec_cost: int = 3
    refill_cost: int = 8


@dataclass(frozen=True)
class Option:
    name: str
    resident: tuple[int, ...]
    temporary: tuple[int, ...]
    leases: tuple[int, ...]
    cost: int


def option(gap, horizon, service, kind, decode_at=None, read_at=None):
    raw = gap.raw_bytes
    begin, end = gap.first, gap.next_use
    resident = [raw if begin <= tick < end else 0 for tick in range(horizon)]
    temporary = [0] * horizon
    leases = [0, 0, 0]
    cost = 0

    def reserve(unit, start, stop, space):
        leases[unit] = ((1 << (stop - start)) - 1) << start
        temporary[start:stop] = [space] * (stop - start)

    if kind == "codec":
        encoded = begin + service.encode
        restored = decode_at + service.decode
        assert encoded <= decode_at < restored <= end and gap.packed_bytes is not None
        resident[encoded:restored] = [gap.packed_bytes] * (restored - encoded)
        reserve(0, begin, encoded, gap.packed_bytes)
        reserve(1, decode_at, restored, raw)
        cost = service.codec_cost
    elif kind == "refill":
        restored = read_at + service.refill
        assert begin <= read_at < restored <= min(gap.backing_end, end)
        resident[begin:restored] = [0] * (restored - begin)
        reserve(2, read_at, restored, raw)
        cost = service.refill_cost
    else:
        assert kind == "raw"

    if service.shared:
        resident = [a + b for a, b in zip(resident, temporary, strict=True)]
        temporary = [0] * horizon
    return Option(kind, tuple(resident), tuple(temporary), tuple(leases), cost)


def menus(gaps, service, mode):
    assert gaps and all(0 <= g.first < g.next_use for g in gaps)
    assert min(service.encode, service.decode, service.refill) > 0
    assert min(service.codec_cost, service.refill_cost, service.scratch, *service.lanes) >= 0
    assert mode in ("raw", "codec", "refill", "both")
    horizon = max(gap.next_use for gap in gaps)
    result = []
    for gap in gaps:
        choices = [option(gap, horizon, service, "raw")]
        if mode in ("codec", "both") and gap.packed_bytes is not None:
            for start in range(gap.first + service.encode, gap.next_use - service.decode + 1):
                choices.append(option(gap, horizon, service, "codec", decode_at=start))
        if mode in ("refill", "both") and gap.backing_end is not None:
            for start in range(gap.first, min(gap.next_use, gap.backing_end) - service.refill + 1):
                choices.append(option(gap, horizon, service, "refill", read_at=start))
        result.append(tuple(choices))
    return tuple(result)


def ticks(mask):
    while mask:
        lowest = mask & -mask
        yield lowest.bit_length() - 1
        mask ^= lowest


def amounts(choices):
    horizon = len(choices[0].resident)
    resident = [sum(choice.resident[t] for choice in choices) for t in range(horizon)]
    temporary = [sum(choice.temporary[t] for choice in choices) for t in range(horizon)]
    use = [tuple(sum((choice.leases[i] >> t) & 1 for choice in choices) for t in range(horizon))
           for i in range(len(OPERATIONS))]
    return resident, temporary, use


def valid(choices, capacity, service):
    resident, temporary, utilization = amounts(choices)
    return (max(resident) <= capacity and max(temporary) <= service.scratch
            and all(max(used) <= lane for lane, used in zip(service.lanes, utilization, strict=True)))


def exhaustive(candidates, capacity, service):
    return min((sum(choice.cost for choice in selection) for selection in product(*candidates)
                if valid(selection, capacity, service)), default=None)


def minimum(candidates, capacity, service):
    """Solve the finite menu exactly by bounding every remaining memory cut."""
    layers = sorted(enumerate(candidates), key=lambda row: len(row[1]))
    horizon = len(layers[0][1][0].resident)
    suffix = [[0] * horizon for _ in range(len(layers) + 1)]
    for depth in range(len(layers) - 1, -1, -1):
        for tick in range(horizon):
            suffix[depth][tick] = suffix[depth + 1][tick] + min(
                choice.resident[tick] for choice in layers[depth][1])
    live = [0] * horizon
    workspace = [0] * horizon
    utilization = [[0] * horizon for _ in OPERATIONS]
    incumbent = None
    selected = []
    visited = 0

    def search(depth, cost):
        nonlocal incumbent, visited
        visited += 1
        if incumbent is not None and cost >= incumbent[0]:
            return
        if any(used + floor > capacity for used, floor in zip(live, suffix[depth], strict=True)):
            return
        if depth == len(layers):
            incumbent = cost, tuple(selected)
            return
        operand, options = layers[depth]
        for index, choice in enumerate(options):
            if any(a + b > service.scratch for a, b in zip(workspace, choice.temporary, strict=True)):
                continue
            if any(utilization[i][tick] >= service.lanes[i]
                   for i, mask in enumerate(choice.leases) for tick in ticks(mask)):
                continue
            for tick in range(horizon):
                live[tick] += choice.resident[tick]
                workspace[tick] += choice.temporary[tick]
            for i, mask in enumerate(choice.leases):
                for tick in ticks(mask):
                    utilization[i][tick] += 1
            selected.append((operand, index))
            search(depth + 1, cost + choice.cost)
            selected.pop()
            for i, mask in enumerate(choice.leases):
                for tick in ticks(mask):
                    utilization[i][tick] -= 1
            for tick in range(horizon):
                live[tick] -= choice.resident[tick]
                workspace[tick] -= choice.temporary[tick]

    search(0, 0)
    if incumbent is None:
        return dict(cost=None, visited=visited)
    cost, assignments = incumbent
    choices = tuple(candidates[operand][index] for operand, index in sorted(assignments))
    assert valid(choices, capacity, service) and sum(choice.cost for choice in choices) == cost
    resident, temporary, utilization = amounts(choices)
    return dict(cost=cost, visited=visited, modes=[choice.name for choice in choices],
                slots=[list(choice.leases) for choice in choices], resident=resident,
                scratch=temporary, utilization=utilization)
