"""Certify partial RHS loads and inspect preserved learned GEMM schedules."""

import argparse
from collections import defaultdict
import gzip
import io
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from audit_learned_gemm_scan_order import ownership
from learned_column_observer_inputs import ROOT, captured, checked, PROTOCOL as CAPTURE
from learned_gemm_scan_order import program_for, timing, sources as scan_sources
from native_cohort_work import matching_certificate


PROTOCOL = ROOT / "data/partial-rhs-recourse-20261216/protocol.json"


def minimum_middle(left, right, demands, initial):
    remaining = defaultdict(list)
    for u, v, last_slots in demands:
        missing_requirement = max(0, 1 + right[v] - last_slots)
        remaining[v].append((u, missing_requirement))
    forced = set()
    residual = []
    floors = [0] * len(right)
    after_floor = list(initial[left:])
    for v, edges in remaining.items():
        highest = max(h for _, h in edges)
        least = max(0, highest - 1)
        floors[v] = least
        after_floor[v] = max(initial[left + v], least)
        if after_floor[v] >= highest:
            continue
        for u, needed in edges:
            if initial[u] or needed < highest:
                continue
            if highest > right[v]:
                forced.add(u)
            else:
                residual.append((u, left + v, 1))
    residual = [edge for edge in residual if edge[0] not in forced]
    cert = matching_certificate(left + len(right), residual)
    assert cert["bipartite"] and len(cert["matching"]) == len(cert["cover"])
    after = list(initial[:left]) + after_floor
    for v in [*sorted(forced), *cert["cover"]]:
        after[v] += 1
    additions = [a - b for a, b in zip(after, initial, strict=True)]
    return dict(middle=additions, floors=floors, forced=sorted(forced), matching=cert["matching"])


def controls(spec):
    left = 2
    right = spec["small_right_tokens"]
    universe = tuple(product(range(left), range(len(right))))
    for mask, a, b in product(range(1 << len(universe)), range(4), range(9)):
        base = [a & 1, (a >> 1) & 1, b % 3, b // 3]
        for flavor in range(4):
            demands = [(u, v, (u + v + flavor) % 4) for j, (u, v) in enumerate(universe) if mask & (1 << j)]
            yield left, right, demands, base


def fixtures(spec):
    native = json.loads(CAPTURE.read_bytes())
    weights, _, _, _, info = captured(native)
    outputs = len(weights)
    width = native["physical_k"]
    assert len(weights[0]) == width * 3 and outputs == 128 and width == 256
    panel_bytes = width * outputs * spec["saved_weight_bytes_per_element"]
    size = spec["transfer_bytes"]
    assert panel_bytes % size == 0
    study, prior_spec, _ = scan_sources()
    archive = checked(spec["scan_order_archive"], spec["scan_order_sha256"])
    with ZipFile(io.BytesIO(archive)) as source:
        cases = json.loads(gzip.decompress(source.read("summary.json.gz")))["cases"]
    _, live = timing(prior_spec, study)
    return prior_spec, live, cases, dict(layer=info["layer"], panel_bytes=panel_bytes, panel_tokens=panel_bytes // size)


def timeline(p, timing_spec, certificate):
    count = certificate["patterns"] * timing_spec["tiles_per_input_pattern"]
    end = certificate["end_tile"]
    begin, stop = p.tile_boundaries[end - count], p.tile_boundaries[end]
    ticks = timing_spec["token_ticks"]
    period = certificate["period"]
    starts = certificate["starts"]
    assert len(starts) == stop - begin and period % ticks == 0
    occupied = {(starts[i] // ticks) % (period // ticks) for i in range(len(starts))
                if p.events[begin + i].kind in ("F", "R")}
    return end - count, end, begin, ticks, period, starts, occupied


def windows(p, setup, masks, timing_spec, certificate):
    first, end, begin, ticks, period, starts, occupied = timeline(p, timing_spec, certificate)
    rows, _ = ownership(p)
    length = timing_spec["tiles_per_input_pattern"]
    slot_period = period // ticks

    def start(index):
        periods, offset = divmod(index - begin, len(starts))
        return starts[offset] + periods * period

    values = []
    for i in range(first, end):
        row = rows[i]
        obs, = (node for node in row if p.events[node].kind == "observe")
        observed = start(obs) + p.events[obs].duration
        forward = iter(node for node in row if p.events[node].kind == "F")
        mask = masks[i % length]
        for panel in range(3):
            narrow = bool(mask & (1 << panel))
            slot = next(forward)
            if not narrow:
                next(forward)
                continue
            send = start(slot)
            assert send >= observed and send % ticks == 0
            idle = sum(t % slot_period not in occupied for t in range(-(-observed // ticks), send // ticks))
            values.append([setup["rows"][i % length], panel, i - first, send - observed, idle])
        assert next(forward, None) is None
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    spec = json.loads(PROTOCOL.read_bytes())
    samples = [minimum_middle(*case) for case in controls(spec)]
    prior, live, cases, identity = fixtures(spec)
    traces = []
    for case in cases:
        setup, masks, order = (case[k] for k in ("setup", "masks", "order"))
        p = program_for(setup, masks, prior, order)
        schedules = {}
        for calendar, item in case["schedules"].items():
            witness = item["witness"]
            if witness is not None:
                schedules[calendar] = windows(p, setup, masks, live, witness)
        traces.append(dict(setup=setup, order=order, schedules=schedules))
    output.mkdir(parents=True, exist_ok=False)
    payload = dict(identity=identity, controls=samples, traces=traces)
    (output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
    print(json.dumps({"controls": len(samples), "graphs": len(traces)}), flush=True)


if __name__ == "__main__":
    main()
