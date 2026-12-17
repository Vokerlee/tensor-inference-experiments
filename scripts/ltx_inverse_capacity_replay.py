"""Price inverse-state schedules under bank, RHS and result-capacity limits."""

from collections import Counter, OrderedDict, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import product
import json
from math import ceil

from conv_bank_deadlines import bounds, latest
from inverse_state_schedule import expression, identity
from ltx_banked_lowering_schedule import LHS_BYTES, MODES, OPERAND_BYTES, RHS_BYTES, overload, windows
from ltx_sparse_result_frontier import NATIVE_REPORT, sample_origin
from ltx_static_padding_bank import bypassed_source, preparation_packets, spatial_mask


VEC = 512
CAPS = (2**14, 2**15, 2**16, 2**21)


def result_record(kind, program, narrow=False):
    """Count complete result-cell lifetimes with a full-width incoming sum."""
    nodes, sinks = expression(kind)
    uses = Counter(identity(ref) for parents in nodes for ref in parents)
    uses.update(sinks)
    live = {}
    high = 0
    for step in program["steps"]:
        if step < 16:
            high = max(high, sum(live.values()) + VEC)
        else:
            for parent in map(identity, nodes[step - 16]):
                uses[parent] -= 1
                if uses[parent] == 0:
                    del live[parent]
        live[step] = VEC if not narrow or step in sinks else VEC // 2
        high = max(high, sum(live.values()))
    assert live == {sink: VEC for sink in sinks}
    if not narrow:
        assert high == program["peak"] * VEC
    return high


def variants(programs, mixed, contrast_plan):
    vertical = programs["vertical"]["hold"]
    horizontal = programs["horizontal"]["hold"]
    spatial = programs["spatial"]["hold"]
    candidates = {
        "im2col": dict(mode=MODES[0], record=2048, order=(0,), actions={0: 0}, adds=0, conversions=0),
        "planes32": dict(mode=MODES[1], record=20*VEC, order=tuple(range(16)),
                         actions={plane: (24 if plane == 15 else 0) for plane in range(16)}, adds=24, conversions=0),
        "vertical_columns32": compact("vertical", vertical["columns"]),
        "vertical_best32": compact("vertical", vertical["optimal"]),
        "horizontal_raster32": compact("horizontal", horizontal["raster"]),
        "spatial_raster32": compact("spatial", spatial["raster"]),
        "vertical_columns_bf16": compact("vertical", vertical["columns"], narrow=True),
    }
    for name, plan in (("spatial_mixed_state", mixed), ("contrast_mixed_state", contrast_plan)):
        compressed = frozenset(plan["compressed"])
        actions = {step["leaf"]: len(step["operations"]) + sum(key in compressed for key in
                   (step["leaf"], *step["operations"])) for step in plan["program"]["milestones"]}
        candidates[name] = dict(mode=MODES[1], record=plan["record"], order=plan["order"],
                                actions=actions, adds=32, conversions=plan["conversions"])
    return candidates


def compact(kind, program, narrow=False):
    nodes, sinks = expression(kind)
    actions = {}
    conversion = 0
    for step in program["milestones"]:
        work = step["operations"]
        # Expand storage operands at the vector input. Charge one additional
        # vector issue for each physical round-to-BF16 state write.
        quantize = sum(key not in sinks for key in work) + 1 if narrow else 0
        conversion += quantize
        actions[step["leaf"]] = len(work) + quantize
    return dict(mode=MODES[1], record=result_record(kind, program, narrow),
                order=program["order"], actions=actions, adds=len(nodes), conversions=conversion)


@lru_cache(maxsize=256)
def feeder(mode, channels, mask, plane_order, shared):
    chunks = channels // 16
    assert chunks * 16 == channels
    entries = preparation_packets(mode, chunks, mask)
    ranks = {plane: position for position, plane in enumerate(plane_order)}
    active = sorted(((tile, weight, index, words) for index, tile, weight, words in entries if words),
                    key=lambda entry: (entry[0], ranks[entry[1][0]], entry[2]))
    pitch = 1 if mode == MODES[0] else 4
    first, _ = bounds([words for _, _, _, words in active], pitch)
    birth, overwrite, writes = bypassed_source(chunks, "aligned", 1, first.keys())
    occupied = writes if shared else [set() for _ in writes]
    ceiling = max(birth.values()) + max(map(len, writes))

    def solve(start):
        jobs = windows(birth, overwrite, first, start, "aligned")
        return latest(jobs, occupied, 0, shared)

    if solve(ceiling) is None:
        assert overload(windows(birth, overwrite, first, ceiling, "aligned"), occupied) is not None
        return None
    low, high = 0, ceiling
    while low < high:
        middle = (low + high) // 2
        if solve(middle) is None:
            low = middle + 1
        else:
            high = middle
    assert overload(windows(birth, overwrite, first, low, "aligned"), occupied) is None
    assert overload(windows(birth, overwrite, first, low - 1, "aligned"), occupied) is not None
    latency = 2 if mode == MODES[0] else 6
    ready = {(tile, weight, index): low + slot*pitch + latency
             for slot, (tile, weight, index, _) in enumerate(active)}
    requests = defaultdict(list)
    for (tile, weight, index), time in ready.items():
        requests[weight].append((tile, index, time))
    assert set(tile for tile, _, _ in ready) == set(range(8))
    return dict(ready=ready, requests=requests, first_prep=low, last_prep=max(ready.values()),
                raw_read_words=len(birth), lhs_packets=len(ready))


@lru_cache(maxsize=512)
def matrix_phases(mode, channels, panels, mask, plane_order, shared, batch, matrix_ticks):
    plan = feeder(mode, channels, mask, plane_order, shared)
    if plan is None:
        return None
    max_rhs = (OPERAND_BYTES - plan["lhs_packets"] * LHS_BYTES) // RHS_BYTES
    assert max_rhs >= 1
    cache = OrderedDict()
    loads = issues = 0
    cohorts = []
    phase_weights = {plane: sorted(weight for weight in plan["requests"] if weight[0] == plane)
                     for plane in plane_order}
    for panel, first in product(range(panels), range(0, 8, batch)):
        tiles = range(first, min(8, first + batch))
        phases = []
        for plane in plane_order:
            earliest = duration = 0
            for weight in phase_weights[plane]:
                refs = [entry for entry in plan["requests"][weight] if entry[0] in tiles]
                if not refs:
                    continue
                cache_key = (panel, weight)
                load = 0
                if cache_key not in cache:
                    loads += 1
                    load = ceil(RHS_BYTES / 4096)
                    if len(cache) == max_rhs:
                        cache.popitem(last=False)
                    cache[cache_key] = None
                cache.move_to_end(cache_key)
                refs.sort()
                for index, (_, _, time) in enumerate(refs):
                    cost = matrix_ticks + (load if index == 0 else 0)
                    earliest = max(time, earliest) + cost
                    duration += cost
                issues += len(refs)
            phases.append((earliest, duration))
        cohorts.append((len(tiles), tuple(phases)))
    assert issues == plan["lhs_packets"] * panels
    return cohorts, loads, issues, plan["first_prep"], plan["last_prep"], max_rhs


def service(candidate, channels, panels, mask, shared, batch, matrix_ticks, vector_ops, return_ticks):
    phase_trace = matrix_phases(candidate["mode"], channels, panels, mask,
                                candidate["order"], shared, batch, matrix_ticks)
    if phase_trace is None:
        return None
    cohorts, loads, issues, first, last, rhs_slots = phase_trace
    tick = 0
    first_output = None
    for tiles, phases in cohorts:
        for plane, (earliest, duration) in zip(candidate["order"], phases, strict=True):
            tick = max(tick + duration, earliest)
            tick += ceil(tiles * candidate["actions"][plane] / vector_ops)
        # Hold the batch's output slots through ordered spatial writeback.
        tick += return_ticks * 4 * tiles
        if first_output is None:
            first_output = tick
    return dict(first_batch=first_output, last_spatial=tick, matrix_issues=issues,
                rhs_loads=loads, rhs_bytes=RHS_BYTES*loads, rhs_slots=rhs_slots,
                first_prep=first, last_prep=last, reserved_result=batch*candidate["record"],
                vector_adds=candidate["adds"]*8*panels, conversions=candidate["conversions"]*8*panels)


def anchors(ledger):
    archive = gzip.decompress(NATIVE_REPORT.read_bytes())
    assert sha256(archive).hexdigest() == ledger["capture_report_sha256"]
    native = json.loads(archive)
    picked = {}
    for row in ledger["operators"]:
        shape = (row["channels"], row["outputs"])
        if shape not in picked:
            picked[shape] = row
        elif row["layer"].endswith(".conv1.conv") and not picked[shape]["layer"].endswith(".conv1.conv"):
            picked[shape] = row
    for (channels, outputs), row in sorted(picked.items()):
        call = native["calls"][row["operator"]]
        for region in sorted({0, row["samples"] - 1}):
            mask = spatial_mask(sample_origin(call, region), call["input_shape"][2:], call["module_padding"])
            yield row["operator"], region, channels, ceil(outputs / 128), mask


def replay(ledger, schedules, precision, mixed, contrast_plan):
    variants_by_name = variants(schedules, mixed, contrast_plan)
    measured = {(entry["operator"], entry["region"]): entry for entry in precision["records"]}
    accuracy = dict(im2col="direct", planes32="vertical32", vertical_columns32="vertical32",
                    vertical_best32="vertical32", horizontal_raster32="horizontal32",
                    spatial_raster32="spatial32", vertical_columns_bf16="vertical_bf16_state",
                    spatial_mixed_state="spatial_mixed_state", contrast_mixed_state="contrast_mixed_state")
    results = []
    for operator, region, channels, panels, mask in anchors(ledger):
        quality = measured[operator, region]
        for shared, matrix_ticks, vector_ops in product((False, True), (1, 4), (1, 4)):
            profile = dict(operator=operator, region=region, channels=channels, panels=panels,
                           shared_ports=shared, matrix_ticks=matrix_ticks, vector_ops=vector_ops,
                           records={}, choices={})
            for name, candidate in variants_by_name.items():
                profile["records"][name] = {
                    batch: service(candidate, channels, panels, mask, shared, batch, matrix_ticks, vector_ops, 4)
                    for batch in range(1, 9) if batch * candidate["record"] <= CAPS[-1]
                }
            for cap, cut, denominator in product(CAPS, quality["reference"], (64, 128, 256)):
                allowed = [(timing["last_spatial"], name, batch)
                           for name, options in profile["records"].items()
                           if quality["errors"][accuracy[name]][cut] * denominator**2 <= quality["reference"][cut]
                           for batch, timing in options.items()
                           if timing is not None and timing["reserved_result"] <= cap]
                profile["choices"][f"{cap}/{cut}/{denominator}"] = min(allowed) if allowed else None
            results.append(profile)
    return dict(candidates=variants_by_name, profiles=results)
