"""Audit 512-byte result lines and their 256-byte sectors on frozen schedules."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import Shape
from residual_layer_placement import BANK_WORD, FP32_WORD, ceil_div
from sana_cohort_qkv_release import RATES, ChainedCalendar, ChainedProjection, actor, phased_tail, realize_fit
from sana_feedback_exception_budget import ARCHIVE, DEADLINES, QUOTA, TaggedCalendar, TaggedProjection, tagged_plan
from sana_feedback_resource_sensitivity import FEEDBACK
from sana_ordered_consumer import REPORTS
from wan_inverse_shared_state import StateModel
from wan_subframe_last_read import CHUNK, PARTS, Scenario
from wan_window_reader_calendar import SCRATCH


WAN = REPORTS / "2026-12-20-wan-inverse-shared-state/result.json"
SANA = REPORTS / "2026-12-20-sana-feedback-exception-budget/result.json"
GEOMETRY = REPORTS / "2026-12-20-sana-feedback-resource-sensitivity/result.json"
SECTOR = BANK_WORD
LINE = FP32_WORD
MODES = ("sectors", "lines", "group_lines")


def placement(count, words, distribution):
    wide = [i < count if distribution == "clustered" else (i+1)*count//words > i*count//words
            for i in range(words)]
    assert sum(wide) == count
    addresses = []
    left, right = 0, 2 * count
    for full in wide:
        if full:
            addresses.append((left, left+1))
            left += 2
        else:
            addresses.append((right,))
            right += 1
    assert left == 2*count and right == words+count
    assert len({sector for record in addresses for sector in record}) == words+count
    return addresses


def aligned_groups(addresses, subgroup=128):
    kept = []
    offset = 0
    for start in range(0, len(addresses), subgroup):
        wide = [len(record) == 2 for record in addresses[start:start+subgroup]]
        first, half = offset, offset + 2*sum(wide)
        for full in wide:
            if full:
                kept.append((first, first+1))
                first += 2
            else:
                kept.append((half,))
                half += 1
        offset = ceil_div(half, 2)*2
    assert len({i for slot in kept for i in slot}) == sum(map(len, addresses))
    return kept


def group_charges(addresses, subgroup=128):
    """Count actual line accesses and preservation of another live sector."""
    operations = {}
    progress = {}  # owner versions currently in each sector
    for phase in range(3):
        for start in range(0, len(addresses), subgroup):
            batch = tuple(addresses[start:start+subgroup])
            payload = {a for record in batch for a in record}
            lines = {a // 2 for a in payload}
            assert all(len(record) == 1 or record[0] % 2 == 0 for record in batch)
            read = len(lines) * LINE if phase else 0
            if phase:
                assert all(progress.pop(a) == phase-1 for a in payload)
            preserve = sum(any(a in progress and a not in payload for a in (2*i, 2*i+1)) for i in lines)
            write = (len(lines) + preserve) * LINE if phase < 2 else 0
            if phase < 2:
                for a in payload:
                    progress[a] = phase
            operations[phase, start] = (len(payload) * SECTOR, read, write, preserve if phase < 2 else 0)
    assert not progress
    return operations


class PhysicalTags(TaggedCalendar):
    """Price payload and physical actions under one result port."""

    def __init__(self, wide, mode, distribution, operations):
        super().__init__(wide, "local", 1, distribution)
        self.mode = mode
        self.operations = operations
        self.coordinate = None

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        add = super(ChainedCalendar, self).add
        if kind not in FEEDBACK:
            return add(resource, amount, kind, *dependencies, ticks=ticks)
        assert not self.external_words and resource == "result"
        vectors = amount // LINE
        size, reread, rewritten, _ = self.operations[self.coordinate]
        assert size == (vectors + self.wide_words) * SECTOR
        tag = SECTOR if self.mode == "sectors" else LINE

        if kind == "fp32_read":
            gate = add("result", tag, "feedback_tag_read", *dependencies)
            excess = reread - size if self.mode != "sectors" else 0
        else:
            gate = add("result", 0, "fp16_range_check", *dependencies, ticks=vectors)
            excess = rewritten - size if self.mode != "sectors" else 0
        assert excess >= 0
        lift = add("result", excess, "feedback_line_overhead", gate)
        data = add("result", size, kind, lift, ticks=2*vectors)
        return add("result", tag, "feedback_tag_write", data) if kind == "fp32_write" else data


class AddressProjection(TaggedProjection):
    def chunk(self, panel, first, last, start_k, stop_k, lhs, backing, rhs_load, *, reuse_weights=False):
        rows = self.plan["rows"]
        index = panel * rows + (first % rows)
        self.cal.coordinate = (start_k // self.plan["span"], index)
        return super().chunk(panel, first, last, start_k, stop_k, lhs, backing, rhs_load,
                             reuse_weights=reuse_weights)


def sana_fit(shape, raw, count, mode):
    plan, _, _ = tagged_plan(shape, raw, count, "local")
    words = raw.rows * shape.panels
    tag_old = ceil_div(ceil_div(words, 8), SECTOR) * SECTOR
    tag_new = (words // 128) * (SECTOR if mode == "sectors" else LINE)
    # A medium-width record can share a line with a different context. Round
    # the whole payload arena to a line, preserving the tag/staging inventory.
    payload = (words + count) * SECTOR
    extra = ceil_div(payload, LINE) * LINE - payload if mode == "lines" else 0
    if mode == "group_lines":
        # Provision for either mask distribution even when parity differs.
        spread = [min(i*count//words, count) for i in range(0, words+1, 128)]
        clustered = [min(i, count) for i in range(0, words+1, 128)]
        need = lambda ends: sum((b-a) % 2 for a, b in zip(ends, ends[1:]))
        extra = max(need(spread), need(clustered)) * SECTOR
    return replace(plan, result_bytes=plan.result_bytes - tag_old + tag_new + extra), None, 0


def sana_cases(cohort, resource, parent):
    shape = Shape(**resource["shape"])
    raw = actor(next(x["plan"] for x in cohort["cases"] if x["label"] == "paid_512"))
    words = raw.rows * shape.panels
    assert shape.rows % raw.rows == 0 and words % 128 == 0 and ceil_div(shape.k_blocks, raw.span) == 3
    spare = cohort["capacity"] - QUOTA * shape.panels * SECTOR
    tail = phased_tail(shape, cohort["receivers"], dict(zip(("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES)))
    maxima = {}
    for mode in MODES:
        maxima[mode] = max(i for i in range(words+1) if sana_fit(shape, raw, i, mode)[0].result_bytes <= spare)

    rounds = []
    for mode in MODES:
        for count in dict.fromkeys((0, 64, 512, 1024, min(maxima.values()), maxima[mode])):
            fit = sana_fit(shape, raw, count, mode)
            assert fit[0].result_bytes <= spare
            for distribution in ("spread", "clustered"):
                packed = placement(count, words, distribution)
                if mode == "group_lines":
                    packed = aligned_groups(packed)
                charges = group_charges(packed)
                if mode == "group_lines":
                    assert all(record[-1] == 0 for record in charges.values())
                for early in (False, True):
                    cal = PhysicalTags(count, mode, distribution, charges)
                    recycle = early and fit[0].result_bytes < spare - shape.panels * SECTOR
                    observed = realize_fit(shape, fit, "paid_512", True, QUOTA, True, early, tail,
                                           cal, AddressProjection, recycle=recycle)
                    rounds.append(dict(mode=mode, count=count, distribution=distribution, **observed))
                print("SANA", mode, count, distribution, flush=True)
    records = []
    for deadline in DEADLINES:
        comparison = next(x for x in parent["first_tile_deadlines"] if x["deadline"] == deadline)
        by_mode = {}
        for mode in MODES:
            choices = [dict(count=c["count"], distribution=c["distribution"], **s)
                       for c in rounds if c["mode"] == mode for s in c["schedules"]
                       if deadline is None or s["first_qkv_tile"] <= deadline]
            by_mode[mode] = min(choices, key=lambda x: x["qk_export"], default=None)
        records.append(dict(deadline=deadline, exact=comparison["exact"], **by_mode))
    return dict(max_exceptions=maxima, full_slots_bytes=raw.result_bytes + words * SECTOR, profiles=records, rounds=rounds)


class Arena:
    def __init__(self, capacity, compressed, order="low"):
        self.used = [None] * (capacity // SECTOR)
        self.alloc = {}
        self.compressed = compressed
        self.order = order
        self.put("scratch", SCRATCH)

    def put(self, name, size, scatter=False):
        assert name not in self.alloc and size % SECTOR == 0
        logical = size // SECTOR
        width = logical if self.compressed else ceil_div(logical, 2)*2
        step = 2 if width > 1 else 1
        if scatter:
            candidates = [(i, i+1) for i in range(0, len(self.used), 2)
                          if self.used[i] is None and self.used[i+1] is None]
            address = tuple(i for line in candidates[:width//2] for i in line)
        else:
            indices = range(0, len(self.used)-width+1, step)
            if self.order == "raw_low" and isinstance(name, int):
                indices = reversed(indices)
            address = next((tuple(range(i, i+width)) for i in indices
                            if all(x is None for x in self.used[i:i+width])), ())
        if len(address) != width:
            return False
        for i in address:
            assert self.used[i] is None
            self.used[i] = name
        self.alloc[name] = address
        return True

    def release(self, name):
        for i in self.alloc.pop(name):
            self.used[i] = None

    def rename(self, old, new):
        assert new not in self.alloc
        self.alloc[new] = self.alloc.pop(old)
        for i in self.alloc[new]:
            self.used[i] = new

    def shrink(self, name, size):
        if not self.compressed:
            return 0
        # The input line remains reserved through the dispatch that reads it.
        old = self.alloc[name]
        count = size // SECTOR
        assert 0 < count <= len(old)
        self.alloc[name] = old[:count]
        for i in old[count:]:
            self.used[i] = None
        return len(old) - count

    def occupied(self):
        return sum(x is not None for x in self.used) * SECTOR


def wan_replay(model, witness, capacity, mode, scatter, whole_access, gather_ticks, order, *, arena=None):
    if arena is None:
        arena = Arena(capacity, mode == "sectors", order)
    index = {x.name: i for i, x in enumerate(model.jobs)}
    done = [0] * len(model.jobs)
    now = peak = extra_reads = extra_writes = preserve_reads = gather = reclaimed = 0
    for start, finish, name, span, _ in witness["calendar"]:
        if name == "intake":
            if now > start:
                return dict(feasible=False, failed_at=name, time=now, fixed_intake=start)
            raw = span[0] * PARTS + span[1]
            if not arena.put(("raw", raw), CHUNK, scatter=scatter):
                return dict(feasible=False, failed_at=name, row=raw, time=start, used=arena.occupied())
            now = finish
            peak = max(peak, arena.occupied())
            continue

        job = model.jobs[index[name]]
        idx = index[name]
        begin, end = span
        assert done[idx] == begin
        reads = (idx,) if begin else job.parents
        charged_reads = sum(model.jobs[j].bytes_out == SECTOR for j in reads) if whole_access else 0
        extra_reads += charged_reads
        address_ticks = 0
        for frame in job.frames:
            for part in range(begin, end):
                address = arena.alloc["raw", frame * PARTS + part]
                address_ticks += gather_ticks * sum(1 for a, b in zip(address, address[1:]) if b != a+1)
        gather += address_ticks
        if not begin and job.bytes_out:
            recycle = next((p for p in job.parents if p in arena.alloc and model.jobs[p].bytes_out >= job.bytes_out
                            and all(j == idx or done[j] for j in model.children[p])), None)
            if recycle is not None:
                arena.rename(recycle, idx)
            elif not arena.put(idx, job.bytes_out):
                return dict(feasible=False, failed_at=name, time=now, used=arena.occupied())
        peak = max(peak, arena.occupied())
        done[idx] = end
        for key in list(arena.alloc):
            if key == "scratch":
                continue
            if isinstance(key, tuple):
                part = key[1]
                dead = all(done[j] > part % PARTS for j in model.readers[part // PARTS])
            else:
                dead = all(done[j] for j in model.children[key])
            if dead and key != idx:
                arena.release(key)
        charge_write = int(whole_access and job.bytes_out == SECTOR)
        extra_writes += charge_write
        mate = arena.used[arena.alloc[idx][0] ^ 1] if charge_write else None
        preserve = 2 if mate not in (None, idx) else 0
        preserve_reads += preserve
        if idx in arena.alloc:
            if model.children[idx]:
                reclaimed += arena.shrink(idx, job.bytes_out)
            else:
                arena.release(idx)
        now += finish - start + charged_reads + charge_write + preserve + address_ticks
    assert tuple(done) == model.sizes and arena.occupied() == SCRATCH
    return dict(feasible=True, finish=now, peak=peak, padded_reads=extra_reads,
                padded_writes=extra_writes, preserve_read_ticks=preserve_reads,
                gather_ticks=gather, reclaimed_sectors=reclaimed)


class TracedArena(Arena):
    """Extract fixed lifetimes independently of their final physical placement."""

    def __init__(self):
        self.trace = []
        self.objects = {}
        self.tick = 0
        super().__init__(65536, True)

    def put(self, name, size, scatter=False):
        if not super().put(name, size, scatter):
            raise ValueError("the trace arena must accommodate all original lifetimes")
        self.objects[name] = len(self.trace)
        self.trace.append([(self.tick, None, size // SECTOR)])
        self.tick += 1
        return True

    def close(self, name):
        lines = self.trace[self.objects[name]]
        start, _, size = lines[-1]
        lines[-1] = (start, self.tick, size)
        return lines

    def release(self, name):
        self.close(name)
        self.objects.pop(name)
        self.tick += 1
        super().release(name)

    def rename(self, old, new):
        self.objects[new] = self.objects.pop(old)
        super().rename(old, new)

    def shrink(self, name, size):
        freed = super().shrink(name, size)
        if freed:
            self.close(name).append((self.tick, None, size // SECTOR))
            self.tick += 1
        return freed


class FixedArena(Arena):
    """Replay the compiler's aligned addresses without reallocating."""

    def __init__(self, capacity, offsets):
        self.offsets = iter(offsets)
        super().__init__(capacity, True)

    def put(self, name, size, scatter=False):
        assert not scatter and name not in self.alloc and size % SECTOR == 0
        start = next(self.offsets)
        width = size // SECTOR
        assert width == 1 or start % 2 == 0
        address = tuple(range(start, start+width))
        assert start >= 0 and start+width <= len(self.used)
        assert all(self.used[i] is None for i in address)
        for i in address:
            self.used[i] = name
        self.alloc[name] = address
        return True


def solve_contiguous(trace, capacity, *, limit=100000):
    """Search static aligned intervals. The node cap preserves an unresolved case."""
    n = len(trace)
    cells = capacity // SECTOR
    domains = {}
    neighbors = [dict() for _ in trace]
    for i, segments in enumerate(trace):
        width = segments[0][2]
        domains[i] = (0,) if i == 0 else tuple(range(0, cells-width+1, 2 if width > 1 else 1))
        for j in range(i):
            active = [(w, z) for a, b, w in segments for c, d, z in trace[j] if a < d and c < b]
            if active:
                left = max(w for w, _ in active)
                right = max(z for _, z in active)
                neighbors[i][j] = left, right
                neighbors[j][i] = right, left

    visited = 0

    def visit(options, selected):
        nonlocal visited
        if not options:
            return selected
        if visited == limit:
            return None
        visited += 1
        i = min(options, key=lambda x: (len(options[x]), -len(neighbors[x]), x))
        for start in options[i]:
            rest = {j: v for j, v in options.items() if j != i}
            for neighbor, (left, right) in neighbors[i].items():
                if neighbor in rest:
                    rest[neighbor] = tuple(x for x in rest[neighbor] if start+left <= x or x+right <= start)
                    if not rest[neighbor]:
                        break
            else:
                result = visit(rest, {**selected, i: start})
                if result is not None:
                    return result
            if visited == limit:
                return None
        return None

    offsets = visit(domains, {})
    if offsets is None:
        return dict(status="unresolved" if visited == limit else "infeasible", visited=visited)
    assert len(offsets) == n
    for cut in {start for segments in trace for start, _, _ in segments}:
        used = set()
        for i, segments in enumerate(trace):
            for start, stop, width in segments:
                if start <= cut < stop:
                    location = set(range(offsets[i], offsets[i] + width))
                    assert used.isdisjoint(location)
                    assert max(location) < cells
                    used.update(location)
    return dict(status="feasible", visited=visited, offsets=[offsets[i] for i in range(n)], trace=trace)


def wan_contiguous(archive):
    cases = []
    example = next(x for x in archive["schedules"]
                   if x["scenario"]["capacity"] == 12288 and x["scenario"]["read"] == 128)
    scenario = Scenario(**example["scenario"])
    for path in example["paths"]:
        if not path["feasible"] or path["overhead"] != 1:
            continue
        model = StateModel(path["route"], scenario, path["overhead"])
        arena = TracedArena()
        trace = wan_replay(model, path, scenario.capacity, "sectors", False, False, 0, "low", arena=arena)
        assert trace["feasible"] and trace["finish"] == path["finish"]
        arena.close("scratch")
        result = solve_contiguous(arena.trace, scenario.capacity)
        if result["status"] == "feasible":
            priced = {}
            for mode in ("sectors", "lines"):
                fixed = FixedArena(scenario.capacity, result["offsets"])
                priced[mode] = wan_replay(model, path, scenario.capacity, "sectors", False,
                                          mode == "lines", 0, "low", arena=fixed)
            assert priced["sectors"]["feasible"] and priced["sectors"]["finish"] == path["finish"]
            result["priced"] = priced
        cases.append(dict(route=path["route"], archival_finish=path["finish"], **result))
        print("contiguous", path["route"], result["status"], result["visited"], flush=True)
    return cases


def wan_cases(archive):
    profiles = []
    for item in archive["schedules"]:
        scenario = Scenario(**item["scenario"])
        if scenario.read != 128:
            continue
        for path in item["paths"]:
            if not path["feasible"] or path["overhead"] != (0 if path["route"] == "original" else 1):
                continue
            model = StateModel(path["route"], scenario, path["overhead"])
            for cap in sorted({scenario.capacity, 12800}):
                for mode in ("full_slots", *MODES):
                    for scatter, gather_ticks, order in ((False, 0, "low"), (False, 0, "raw_low"),
                                                         (True, 0, "raw_low"), (True, 1, "raw_low")):
                        result = wan_replay(model, path, cap, "sectors" if mode == "lines" else mode,
                                            scatter, mode != "sectors", gather_ticks, order)
                        profiles.append(dict(route=path["route"], scenario=vars(scenario), cap=cap,
                                             mode=mode, scatter=scatter, gather_cost=gather_ticks, order=order,
                                             archived=path["finish"], **result))
    return profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = (ARCHIVE, GEOMETRY, SANA, WAN)
    data = [path.read_bytes() for path in inputs]
    decoded = list(map(json.loads, data))
    pair = group_charges(placement(0, 8, "spread"), subgroup=1)
    assert [sum(v[-1] for (phase, _), v in pair.items() if phase == p) for p in range(3)] == [4, 8, 0]
    result = dict(inputs={path.parent.name: sha256(blob).hexdigest() for path, blob in zip(inputs, data, strict=True)},
                  sana=sana_cases(*decoded[:3]), wan=wan_cases(decoded[3]),
                  wan_contiguous=wan_contiguous(decoded[3]))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
