"""Exact common-prefix search on two prescribed pairs of attention routes."""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
import json
from math import ceil

from compare_attention_protected_path import TIMING, archive, plans


RATE = 128
SCAN = 16


@dataclass(frozen=True)
class State:
    issued: tuple = (0, 0)
    resident: object = None
    prepared: int = 0
    matrix: int = 0
    returns: tuple = ()
    retired: int = 0
    recycled: tuple = (0, 0)
    peak: int = 0
    lookahead_used: bool = False


def arrival(key, row, ingress=RATE):
    return 1 + (4 * key + 2 * row) // ingress


def counts_at(tick, limit, ingress=RATE):
    return tuple(min(limit, max(0, (ingress * tick + 3 - 2 * row) // 4))
                 for row in (0, 1))


@dataclass(frozen=True)
class SourceLayout:
    pinned: tuple = (False, False)
    tail_lanes: int = 0
    tail_rate: int = 0
    exact_read_rate: int = 128

    def live_bytes(self, state, tick, limit, ingress):
        admitted = counts_at(tick, limit, ingress)
        split = limit - self.tail_lanes
        return 2 * sum(max(0, min(seen, split) - (0 if pinned else consumed))
                       for seen, consumed, pinned in zip(admitted, state.recycled, self.pinned, strict=True))

    def bridge(self, start, end, limit):
        overlaps = end > max(start, limit - self.tail_lanes)
        return ceil(2 * self.tail_lanes / self.tail_rate) if overlaps else 0

    def exact_read_ticks(self, limit):
        native = 2 * (limit - self.tail_lanes)
        return sum(self.pinned) * (ceil(native / self.exact_read_rate) + self.bridge(0, limit, limit))


def observer(path, ingress=RATE):
    ready_times = sorted(arrival(key, row, ingress) for row in (0, 1)
                         for start, end, mode in path if mode == "direct"
                         for key in range(start, end))
    service = 0
    for ready in ready_times:
        service = max(service, ready * SCAN) + 1
    return ceil(service / SCAN)


def future_panels(family, state):
    return {packet for row, path in enumerate(family) for packet in path[state.issued[row]:]}


def successors(family, state, ticks, cap, gate, limit, ingress, source, *, lookahead=False, panels=None):
    if lookahead and not state.lookahead_used:
        future = future_panels(family, state) if panels is None else panels
        for packet in sorted(future - {state.resident}):
            end = max(state.prepared, gate) + TIMING["panel_ticks"]
            used = source.live_bytes(state, end, limit, ingress)
            if used <= cap:
                yield ("F", packet), replace(state, resident=packet, prepared=end,
                                             peak=max(state.peak, used), lookahead_used=True)
    for row, path in enumerate(family):
        index = state.issued[row]
        if index == len(path):
            continue
        packet = path[index]
        miss = packet != state.resident
        start = max(state.prepared, state.matrix, arrival(packet[1] - 1, row, ingress), gate)
        end = start + TIMING["lhs_ticks"] + miss * TIMING["panel_ticks"] + source.bridge(*packet[:2], limit)
        used = source.live_bytes(state, end, limit, ingress)
        if used > cap:
            continue
        issued = tuple(value + int(i == row) for i, value in enumerate(state.issued))
        matrix = max(end, state.matrix + ticks)
        returns = (*state.returns, (row, matrix + ticks)) if index + 1 == len(path) else state.returns
        recycled = tuple(packet[1] if i == row else offset for i, offset in enumerate(state.recycled))
        options = (packet,) if not miss or state.resident == packet else (packet, state.resident)
        for kept in options:
            yield ("P", row, packet, kept), State(
                issued, kept, end, matrix, returns, state.retired, recycled, max(state.peak, used), state.lookahead_used
            )
    if state.returns:
        (row, release), *rest = state.returns
        end = max(state.prepared, release, gate) + TIMING["return_ticks"]
        used = source.live_bytes(state, end, limit, ingress)
        if used <= cap:
            yield ("R", row), replace(
                state, prepared=end, returns=tuple(rest), retired=state.retired + 1,
                peak=max(state.peak, used)
            )


def continuation_search(ticks, cap, limit, ingress, source, *, lookahead=False):
    """Return a cache-scoped completion search for fixed or protected plans."""
    @lru_cache(maxsize=None)
    def finish(family, state, gate=0):
        if state.retired == 2:
            return state.prepared + source.exact_read_ticks(limit), state.peak, ()
        best = None
        for action, after in successors(family, state, ticks, cap, gate, limit, ingress, source, lookahead=lookahead):
            continuation = finish(family, after)
            if continuation is not None:
                end, peak, suffix = continuation
                candidate = (end, peak, (action, *suffix))
                if best is None or candidate[:2] < best[:2]:
                    best = candidate
        return best
    return finish


def solve(fast, slow, ticks, cap, *, ingress=RATE, resident=None, prepared=0,
          fallback_deadline=None, source=SourceLayout(), observation_ready=None,
          lookahead=False, common_lookahead=True, speculative_panel=False):
    limit = fast[0][-1][1]
    ready = observer(fast[0], ingress) if observation_ready is None else observation_ready

    finish = continuation_search(ticks, cap, limit, ingress, source, lookahead=lookahead)
    initial = State(matrix=-ticks, resident=resident, prepared=prepared)
    fixed = finish(slow, initial)
    ideal = finish(fast, initial)
    if fixed is None or ideal is None:
        return dict(ready=ready, fallback=fixed, candidate=ideal, protected=None)

    deadline = fixed[0] if fallback_deadline is None else fallback_deadline

    @lru_cache(maxsize=None)
    def shared(left, right):
        accepted, rejected = finish(fast, left, ready), finish(slow, right, ready)
        best = None
        if accepted is not None and rejected is not None and rejected[0] <= deadline:
            best = accepted, rejected, ()
        panels = future_panels(fast, left) | future_panels(slow, right) if speculative_panel else None
        prefix_options = dict(lookahead=lookahead and common_lookahead, panels=panels)
        rejected_next = dict(successors(slow, right, ticks, cap, 0, limit, ingress, source, **prefix_options))
        for action, next_left in successors(fast, left, ticks, cap, 0, limit, ingress, source, **prefix_options):
            if action not in rejected_next:
                continue
            next_right = rejected_next[action]
            assert next_left.prepared == next_right.prepared and next_left.recycled == next_right.recycled
            result = shared(next_left, next_right)
            if result is None:
                continue
            a, b, prefix = result
            trial = a, b, (action, *prefix)
            if best is None or (a[0], a[1], b[1]) < (best[0][0], best[0][1], best[1][1]):
                best = trial
        return best

    protected = shared(initial, initial)
    count = shared.cache_info().currsize
    finish.cache_clear()
    shared.cache_clear()
    if protected is not None:
        assert protected[0][0] >= ideal[0] and protected[1][0] <= deadline
    return dict(ready=ready, fallback=fixed, candidate=ideal, protected=protected, common_states=count)


def main():
    grouped = archive("attention-common-path-guard")["cases"]
    originals = archive("attention-joint-packets")["high_resolution"]
    key = lambda row: (tuple(row["head"]), tuple(row["pair"]), row["k"], row["ticks"])
    source = {key(row): row for row in originals}
    results = []
    for case_number, cap in product((12, 21), (2048, 4096, 4352)):
        case = grouped[case_number]
        origin = source[key(case)]
        restricted = origin["restricted"]
        paths = [[], []]
        for kind, row, *ids in restricted["actions"]:
            if kind == "P":
                paths[row].append(tuple(restricted["catalog"][ids[0]]))
        candidates = plans(case, restricted)
        narrow = min((entry for entry in candidates if entry["rate"] == 16), key=lambda x: x["nominal"])
        path = tuple(map(tuple, narrow["path"]))
        assert narrow["nominal"] == 804
        response = solve((path, path), tuple(map(tuple, paths)), case["ticks"], cap)
        results.append(dict(case=case_number, head=case["head"], cap=cap,
                            prior=narrow, **response))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
