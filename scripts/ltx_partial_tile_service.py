"""Banked 3D convolution tile service under a fixed LTX-width mapping."""

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from receiver_bank_service import (
    Operand, Ring, bank_reads, output_dependencies, preparation_cost, retime_reads, winograd_operands,
)
from receiver_winograd_pipeline import schedule_input, schedule_outputs
from spatial_receiver_issue_floor import ceil_ratio


K = 256
N = 128
LHS_PACKET_BYTES = K + 4
RHS_PACKET_BYTES = N * (K + 4)
OPERAND_BYTES = RESULT_BYTES = 2**21
RHS_BYTES_PER_TICK = 4096
FRAME_ROWS = 6
ROUTES = ("direct", "winograd")
ORDERS = (("raster", "interleave"), ("raster", "receiver"))
PORTS = {"split128": (128, 1, False), "shared128": (128, 2, True), "alternate256": (256, 1, True)}
RHS_STATES = ("preloaded-ideal", "warm-fit", "cold-stream", "cold-prefetch")
ADD_RATES = (512, 2048)


@dataclass(frozen=True)
class TemporalRing(Ring):
    def position(self, word):
        y, x, virtual = word
        frame, lane = divmod(virtual, self.channels)
        return super().position((frame * FRAME_ROWS + y, x, lane))


def direct_plan(sites, channels, order):
    """Preserve the archive's temporal, row, column, channel flattening."""
    commands = []
    for y, x in sites:
        words = tuple((y + dy, x + dx, z * channels + c)
                      for z, dy, dx, c in product(range(3), range(3), range(3), range(channels)))
        for start in range(0, len(words), K):
            fragment = words[start:start + K]
            commands.append(((0, start // K), Operand(fragment, (y, x), len(fragment))))
    if order == "interleave":
        commands.sort(key=lambda item: (item[0][1], item[1].coordinate))
    keys, ops = zip(*commands, strict=True)
    return keys, ops


def transformed_plan(sites, channels, order):
    ops = winograd_operands(sites, 3 * channels, K, order)
    keys = [(4 * op.coordinate[0] + op.coordinate[1], op.words[0][2] // K) for op in ops]
    return keys, ops


def direct_prepare(ops, reads):
    starts, ends = [], []
    tick = 0
    for op in ops:
        tick = max(tick, 1 + max(reads[word] for word in op.words))
        starts.append(tick)
        tick += preparation_cost(op, "direct", 0, K)
        ends.append(tick)
    return ends, ops, dict(prepare_starts=starts, prepare_ends=ends), 0


def issue_trace(keys, ready, slots, state):
    distinct = len(set(keys))
    cold = state.startswith("cold-")
    if (state == "warm-fit" and distinct > slots) or (cold and not slots):
        return None
    cache = OrderedDict()
    issues = []
    previous, misses, backing_free = -1, 0, 0
    fill = ceil_ratio(RHS_PACKET_BYTES, RHS_BYTES_PER_TICK)
    for key, stamp in zip(keys, ready, strict=True):
        next_issue = previous + 1
        if cold:
            if key in cache:
                cache.move_to_end(key)
            else:
                misses += 1
                free = 0
                if len(cache) == slots:
                    _, last_use = cache.popitem(last=False)
                    free = last_use + 1
                if state == "cold-stream":
                    free = max(free, next_issue)
                backing_free = max(backing_free, free) + fill
                next_issue = max(next_issue, backing_free)
        previous = max(next_issue, stamp)
        issues.append(previous)
        if cold:
            cache[key] = previous
    return issues, misses


def output_trace(sites, route, ops, issues, add_rate):
    returns = [tick + 4 for tick in issues]
    if route == "direct":
        uses = output_dependencies(sites, route, ops)
        return {site: returns[indices[-1]] for site, indices in uses.items()}, 0
    return schedule_outputs(sites, ops, returns, add_rate, downstream_ticks=0, output_lanes=N)


def device_receiver(outputs, vectors, relu=False, contrast=False):
    """Serve the common requested vectors in order of available inputs."""
    ready = sorted((max(outputs[site] for site in operands), operands) for operands in vectors)
    tick = 0
    stamps = []
    for time, _ in ready:
        tick = max(tick, time) + max(1, int(relu) + int(contrast))
        stamps.append(tick)
    return stamps[0], stamps[-1]


def tile_schedules(sites, channels, pitch, port, add_rate):
    return tile_rate_schedules(sites, channels, pitch, port)[add_rate]


@lru_cache(maxsize=256)
def tile_rate_schedules(sites, channels, pitch, port):
    banks, gap, shared = PORTS[port]
    ring = TemporalRing(pitch, channels, 512, banks, 128, gap, shared)
    result = {rate: {} for rate in ADD_RATES}
    raw_union = None
    for route, orders in zip(ROUTES, ORDERS, strict=True):
        for order in orders:
            factory = direct_plan if route == "direct" else transformed_plan
            keys, ops = factory(sites, channels, order)
            reads = bank_reads(ops, ring)
            if reads is None:
                continue
            if raw_union is None:
                raw_union = set(reads)
            assert raw_union == set(reads)
            for add_rate in ADD_RATES:
                if route == "direct":
                    ready, raw, anchors, input_scratch = direct_prepare(ops, reads)
                else:
                    ready, raw, anchors, input_scratch = schedule_input(ops, reads, add_rate, K)
                assert set(reads) == {word for operand in raw for word in operand.words}
                raw_words = retime_reads(raw, ring, anchors)
                # Charge a full tile's cast packets and transform-to-cast queue.
                # The latter fits even when the array waits for cold RHS fills.
                reserves = dict(raw_bytes=2 * raw_words, input_scratch_bytes=4 * input_scratch,
                                cast_packet_bytes=len(ops) * LHS_PACKET_BYTES,
                                bridge_bytes=4 * sum(op.lanes for op in ops) if route == "winograd" else 0)
                slots = (OPERAND_BYTES - sum(reserves.values())) // RHS_PACKET_BYTES
                assert slots >= 0
                info = {}
                issue_times = {}
                for state in RHS_STATES:
                    trace = issue_trace(keys, ready, slots, state)
                    if trace is None:
                        continue
                    issues, misses = trace
                    issue_times[state] = issues
                    outputs, inverse_scratch = output_trace(sites, route, ops, issues, add_rate)
                    result_planes = len({op.coordinate for op in ops})
                    if route == "winograd":
                        result_planes += len(sites)
                    result_reserve = 4 * (result_planes * N + inverse_scratch)
                    assert result_reserve <= RESULT_BYTES
                    info[state] = dict(outputs=outputs, issue_count=len(issues), rhs_blocks=len(set(keys)),
                                       rhs_slots=slots, rhs_refill_bytes=misses * RHS_PACKET_BYTES,
                                       raw_words=len(reads), result_reserve=result_reserve, **reserves)
                prefetch = info["cold-prefetch"]
                serial = info["cold-stream"]
                assert prefetch["rhs_refill_bytes"] == serial["rhs_refill_bytes"]
                assert all(a <= b for a, b in zip(issue_times["cold-prefetch"], issue_times["cold-stream"], strict=True))
                if route == "winograd" or order == "interleave":
                    assert prefetch["rhs_refill_bytes"] == RHS_PACKET_BYTES * len(set(keys))
                result[add_rate][f"{route}/{order}"] = info
    return result
