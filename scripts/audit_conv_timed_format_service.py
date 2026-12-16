"""Verify fixed converter-credit schedules with an independent dependency graph."""

import argparse
from collections import Counter, defaultdict, deque
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

from audit_conv_format_lifetimes import feasible_optimum, pinned, reconstruct, trace, unpack
from audit_conv_joint_mask_residence import archives


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-timed-format-service-20261216/protocol.json"


def verified_json(spec, field):
    return json.loads(pinned(spec, field).read_text())


def expected(spec):
    frontier = verified_json(spec, "frontier_protocol")
    frontier_rows = unpack(spec, "frontier_evidence", spec["frontier_protocol_sha256"])
    joint = verified_json(frontier, "joint_protocol")
    joint_rows = unpack(frontier, "joint_evidence", frontier["joint_protocol_sha256"])
    _, direct, _, owners, independent, _ = archives(joint)
    residence = verified_json(joint, "residence_protocol")
    window = verified_json(residence, "window_protocol")
    owner = verified_json(window, "owner_protocol")
    spatial = verified_json(owner, "spatial_protocol")
    choices = unpack(owner, "spatial_evidence", owner["spatial_protocol_sha256"])
    spatial_box = verified_json(spatial, "box_protocol")
    previous = verified_json(spatial_box, "joint_protocol")
    with zipfile.ZipFile(pinned(previous, "parent")) as box:
        numeric = json.loads(gzip.decompress(box.read("cases.json.gz")))["cases"]
    winograd = {(tuple(row["key"]), row["family"]): row for row in choices
                if row["path"] == "winograd" and row["bits"] == 8}
    order = {(tuple(row["key"]), row["family"]): row["order"] for row in numeric
             if row["path"] == "winograd" and row["bits"] == 8}
    cases = [row for row in zip(direct, owners, independent, strict=True) if row[0]["bits"] == 8]
    return cases, joint_rows, frontier_rows, winograd, order


def inspect_plan(plan, repeated, mask, capacity):
    events = trace(repeated, mask, "site-major")
    baseline, intervals, calls, _ = reconstruct(events, "first-use", 512, 258, 16)
    assert plan["duration"] == [1 if bit else 2 for _, bit in events]
    assert plan["targets"] == [8, 17, 26, 35]
    original = {}
    requirements = set()
    for owner in range(16):
        uses = [index for index, (source, _) in enumerate(events) if source == owner]
        native = [index for index in uses if not events[index][1]]
        narrow = [index for index in uses if events[index][1]]
        first = min(uses)
        original[str(first)] = owner
        if not native:
            requirements.add((first, first, 1, owner))
        elif narrow:
            last = native[-1]
            before = [index for index in narrow if index < last]
            requirements.update((index, first, 2, owner) for index in before)
            after = any(index > last for index in narrow)
            if after:
                requirements.add((last + 1, first, 0, owner))
    assert plan["reads"] == original and plan["jobs"] == sorted(plan["jobs"])
    jobs = {tuple(job) for job in plan["jobs"]}
    assert len(jobs) == len(plan["jobs"]) and jobs <= requirements
    selected = []
    for missing in requirements - jobs:
        cutoff, _, kind, owner = missing
        assert kind != 1
        end = cutoff + (kind == 2)
        matches = [index for index, (_, pos, source) in enumerate(intervals)
                   if pos == end and source == owner]
        assert len(matches) == 1
        selected.extend(matches)
    assert calls - len(selected) == len(jobs)
    limits = [(capacity - used) // 258 for used in baseline]
    occupancy = feasible_optimum(intervals, limits, selected)
    assert plan["peak"] == max(used + 258 * addon for used, addon in zip(baseline, occupancy, strict=True))


def bank(time, owner, mode):
    if mode == "warm":
        return time + 1
    time = max(time, 2 * owner + 1)
    if mode == "stream-1p":
        busy = range(0, 31, 2)
        while time in busy:
            time += 1
    return time + 1


def timed(plan, parameters, spec, winograd):
    latency, interval, slots, matrix, mode, prepare, inverse = parameters
    parents, edges = Counter(), defaultdict(list)
    values = {}
    process = {}

    def add(key, operation, incoming):
        process[key] = operation
        parents[key] = len(incoming)
        for previous, offset in incoming:
            edges[previous].append((key, offset))
        values[key] = 0

    def transform_ready(value):
        for owner in range(16):
            value = bank(value, owner, mode)
        return value + prepare

    def plain(time):
        return time

    matrix_jobs = defaultdict(list)
    for i, job in enumerate(plan["jobs"]):
        matrix_jobs[job[0]].append(i)
    for cut, issues in enumerate(plan["duration"]):
        arrival = ("arrival", cut)
        own = plan["reads"].get(str(cut))
        if own is not None:
            op = lambda time, obj=own: bank(time, obj, mode)
        elif winograd and not cut:
            op = transform_ready
        else:
            op = plain
        add(arrival, op, [(("matrix", cut - 1), 0)] if cut else [])
        add(("matrix", cut), plain, [(arrival, issues * matrix)] + [
            (("commit", index), issues * matrix) for index in matrix_jobs[cut]
        ])
    for index, (deadline, release, _, _) in enumerate(plan["jobs"]):
        upstream = [(("arrival", release), 0)]
        exposing = [(("start", index), latency), (("arrival", deadline), 0)]
        if index:
            upstream.append((("start", index - 1), interval))
            exposing.append((("commit", index - 1), 0))
        if index >= slots:
            upstream.append((("commit", index - slots), 0))
        add(("start", index), plain, upstream)
        add(("commit", index), plain, exposing)

    ret, receiver = spec["return_service"], spec["receiver_service"]
    for index, target in enumerate(plan["targets"]):
        dependencies = [(("matrix", target), ret)]
        if index:
            dependencies.append((("out", index - 1), ret))
        add(("out", index), plain, dependencies)
        if not winograd:
            parent = [(("out", index), receiver)]
            if index:
                parent.append((("receiver", index - 1), receiver))
            add(("receiver", index), plain, parent)
    if winograd:
        add(("receiver", 0), plain, [(("out", 15), inverse + receiver)])
        add(("receiver", 3), plain, [(("receiver", 0), 3 * receiver)])
    queue = deque(node for node in process if not parents[node])
    visited = 0
    while queue:
        node = queue.popleft()
        values[node] = process[node](values[node])
        visited += 1
        for successor, lag in edges[node]:
            values[successor] = max(values[successor], values[node] + lag)
            parents[successor] -= 1
            if not parents[successor]:
                queue.append(successor)
    assert visited == len(process)
    return dict(first=values["receiver", 0], last=values["receiver", 3],
                matrix=values["matrix", len(plan["duration"]) - 1],
                issues=sum(plan["duration"]), conversions=len(plan["jobs"]))


def evaluate(cases, joint, frontier, winograd, order, report, spec):
    performance = {}
    examples = {}
    counters = Counter()
    grid = list(product(spec["quantizer_latency_interval"], spec["quantizer_slots"],
                        spec["matrix_slots_per_issue"], spec["bank_modes"],
                        spec["winograd_prepare_inverse_slots"]))
    for (numeric, owner, old), together, curve, record in zip(cases, joint, frontier, report["cases"], strict=True):
        identity = ("key", "family", "bits")
        assert all(record[name] == numeric[name] == together[name] == curve[name] for name in identity)
        key = tuple(numeric["key"]), numeric["family"]
        scope = "relu/64"
        masks = [(together["joint"]["mask"] >> (9 * index)) & 511 for index in range(4)]
        candidates = {"shared": (None, owner["selected"][scope]["safe"]["mask"]),
                      "independent": (old["choices"][scope]["safe"]["masks"], None),
                      "joint": (masks, None)}
        candidates.update({f"frontier/{i}": (option["masks"], None)
                           for i, option in enumerate(curve["frontier"])})
        for name, (repeated, shared) in candidates.items():
            inspect_plan(record["plans"][name], repeated, shared, curve["capacity"])
        admitted = winograd[key]["selected"][scope]["either"]
        selected = set(order[key][:admitted])
        assert record["plans"]["winograd"] == dict(
            reads={}, jobs=[[plane, 0, 2, plane] for plane in range(16) if plane in selected],
            duration=[2 - (plane in selected) for plane in range(16)], peak=8192,
            targets=list(range(16))
        )
        for grid_item, row in zip(grid, record["rows"], strict=True):
            (latency, interval), slots, matrix, bank, (prepare, inverse) = grid_item
            params = [latency, interval, slots, matrix, bank, prepare, inverse]
            assert row["parameters"] == params
            durations = {name: timed(plan, params, spec, name == "winograd")
                         for name, plan in record["plans"].items()}
            assert row["choices"] == durations
            best_direct = min(result["last"] for name, result in durations.items() if name != "winograd")
            w = durations["winograd"]
            strict = durations["independent"]
            base = durations["shared"]
            other = durations["joint"]
            counts = performance.setdefault(f"{latency}/{interval}/H{slots}/M{matrix}/{bank}/{prepare}/{inverse}", Counter())
            for count in (counts, counters):
                count["comparisons"] += 1
                count["im2col_faster"] += best_direct < w["last"]
                count["winograd_faster"] += best_direct > w["last"]
                count["path_ties"] += best_direct == w["last"]
                count["shared_faster_than_independent"] += base["last"] < strict["last"]
                count["shared_faster_despite_more_issues"] += (
                    base["last"] < strict["last"] and base["issues"] > strict["issues"])
                count["joint_faster_than_shared"] += other["last"] < base["last"]
                count["joint_slower_than_shared"] += other["last"] > base["last"]
                count["joint_slower_despite_fewer_issues"] += (
                    other["last"] > base["last"] and other["issues"] < base["issues"])
                count["frontier_reverses_path"] += best_direct < w["last"] < strict["last"]
            if base["issues"] > strict["issues"] and base["last"] < strict["last"]:
                gap = strict["last"] - base["last"]
                if gap > examples.get("shared", {}).get("gap", 0):
                    examples["shared"] = dict(key=numeric["key"], family=numeric["family"],
                                              params=params, gap=gap, choices=durations)
            if best_direct < w["last"] < strict["last"] and "path" not in examples:
                examples["path"] = dict(key=numeric["key"], family=numeric["family"],
                                        params=params, choices=durations)
    return dict(aggregate=counters, settings=performance, examples=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    result = evaluate(*expected(spec), report, spec)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"aggregate": result["aggregate"], "examples": result["examples"]}, sort_keys=True),
          flush=True)


if __name__ == "__main__":
    main()
