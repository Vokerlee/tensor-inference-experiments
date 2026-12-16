"""Compose frozen numeric choices, residency, and converter deadlines."""

import argparse
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile

from conv_format_lifetimes import frozen, lifetime, records, requests, retain
from conv_joint_mask_residence import archives


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-timed-format-service-20261216/protocol.json"


def snapshots(spec):
    frontier_spec = json.loads(frozen(spec, "frontier_protocol"))
    frontier = records(frozen(spec, "frontier_evidence"))
    assert frontier["protocol_sha256"] == spec["frontier_protocol_sha256"]
    joint_spec = json.loads(frozen(frontier_spec, "joint_protocol"))
    joint = records(frozen(frontier_spec, "joint_evidence"))
    _, numeric, shared, windows, _ = archives(joint_spec)
    residence = json.loads(frozen(joint_spec, "residence_protocol"))
    window = json.loads(frozen(residence, "window_protocol"))
    owner = json.loads(frozen(window, "owner_protocol"))
    spatial_spec = json.loads(frozen(owner, "spatial_protocol"))
    spatial = records(frozen(owner, "spatial_evidence"))["cases"]
    box = json.loads(frozen(spatial_spec, "box_protocol"))
    joint_relu = json.loads(frozen(box, "joint_protocol"))
    source_path = ROOT / joint_relu["parent"]
    assert sha256(source_path.read_bytes()).hexdigest() == joint_relu["parent_sha256"]
    with zipfile.ZipFile(source_path) as archive:
        source = json.loads(gzip.decompress(archive.read("cases.json.gz")))["cases"]
    winograd = {(tuple(item["key"]), item["family"]): item
               for item in spatial if item["path"] == "winograd" and item["bits"] == 8}
    orders = {(tuple(item["key"]), item["family"]): item["order"]
              for item in source if item["path"] == "winograd" and item["bits"] == 8}
    direct = [(case, orig, chosen) for case, orig, chosen in zip(numeric, shared, windows, strict=True)
              if case["bits"] == 8]
    return direct, joint["cases"], frontier["cases"], winograd, orders


def converter_jobs(sequence, retained):
    """Return (commit cut, raw release cut, ordering kind) for each required call."""
    jobs = []
    for owner, uses in enumerate(sequence):
        release = uses[0][0]
        wide = [time for time, narrow in uses if not narrow]
        narrow = [time for time, reduced in uses if reduced]
        if not wide:
            jobs.append((release, release, 1, owner))
            continue
        last = wide[-1]
        previous = None
        for use in narrow:
            if use > last:
                if (owner, previous, last + 1) not in retained:
                    jobs.append((last + 1, release, 0, owner))
                break
            if (owner, previous, use + 1) not in retained:
                jobs.append((use, release, 2, owner))
            previous = use + 1
    return sorted(jobs)


def direct_plan(masks, shared_mask, capacity):
    sequence = requests("site-major", masks, shared_mask)
    facts = lifetime(sequence, "first-use", 512, 258)
    selected = retain(facts["optional"], [(capacity - used) // 258 for used in facts["baseline"]])
    intervals = {(owner, start, end) for index in selected
                 for start, end, owner in (facts["optional"][index],)}
    jobs = converter_jobs(sequence, intervals)
    assert len(jobs) == facts["conversions"] - len(selected)
    reads = {uses[0][0]: owner for owner, uses in enumerate(sequence)}
    durations = [0] * 36
    for uses in sequence:
        for index, narrow in uses:
            durations[index] = 2 - narrow
    return dict(reads=reads, jobs=jobs, duration=durations, peak=max(
        occupied + 258 * sum(start <= cut < end for _, start, end in intervals)
        for cut, occupied in enumerate(facts["baseline"])
    ), targets=[8, 17, 26, 35])


def winograd_plan(order, admitted):
    rounded = set(order[:admitted])
    return dict(reads={}, jobs=[(plane, 0, 2, plane) for plane in range(16) if plane in rounded],
                duration=[2 - (plane in rounded) for plane in range(16)],
                peak=8192, targets=list(range(16)))


def bank_arrival(time, owner, mode):
    if mode == "warm":
        return time + 1
    start = max(time, 2 * owner + 1)
    if mode == "stream-1p" and start <= 30 and start % 2 == 0:
        start += 1
    return start + 1


def time_trace(plan, mode, interval, latency, slots, matrix, ret, vec, prepare, inverse, wino):
    time = 0
    if wino:
        for owner in range(16):
            time = bank_arrival(time, owner, mode)
        time += prepare
    arrived, start, commit, matrix_done = [], [], [], []
    target = 0
    for cut, issues in enumerate(plan["duration"]):
        if cut in plan["reads"]:
            time = bank_arrival(time, plan["reads"][cut], mode)
        arrived.append(time)
        while target < len(plan["jobs"]) and plan["jobs"][target][0] == cut:
            _, release, _, _ = plan["jobs"][target]
            earliest = arrived[release]
            if target:
                earliest = max(earliest, start[-1] + interval)
            if target >= slots:
                earliest = max(earliest, commit[target - slots])
            finish = max(time, earliest + latency, commit[-1] if commit else 0)
            start.append(earliest)
            commit.append(finish)
            target += 1
        if target:
            time = max(time, commit[-1])
        time += matrix * issues
        matrix_done.append(time)
    assert target == len(plan["jobs"])
    returned, completed = 0, []
    for index in plan["targets"]:
        returned = max(returned, matrix_done[index]) + ret
        if not wino:
            completed.append(max(returned, completed[-1] if completed else 0) + vec)
    if wino:
        completed = [returned + inverse + vec * n for n in range(1, 5)]
    return dict(last=completed[-1], first=completed[0], matrix=matrix_done[-1], conversions=len(start),
                issues=sum(plan["duration"]))


def evaluate(bundle, spec):
    direct, joint, frontier, winograd, order = bundle
    case, owner, independent = direct
    fields = ("key", "family", "bits")
    assert all(case[field] == joint[field] == frontier[field] == winograd[field] for field in fields)
    scope, capacity = "relu/64", frontier["capacity"]
    joint_masks = [(joint["joint"]["mask"] >> (9 * index)) & 511 for index in range(4)]
    plans = {
        "shared": direct_plan(None, owner["selected"][scope]["safe"]["mask"], capacity),
        "independent": direct_plan(independent["choices"][scope]["safe"]["masks"], None, capacity),
        "joint": direct_plan(joint_masks, None, capacity),
    }
    plans.update({f"frontier/{index}": direct_plan(option["masks"], None, capacity)
                  for index, option in enumerate(frontier["frontier"])})
    plans["winograd"] = winograd_plan(order, winograd["selected"][scope]["either"])
    assert all(plan["peak"] <= capacity for key, plan in plans.items() if key != "winograd")
    rows = []
    for (latency, interval), slots, matrix, bank, (prepare, inverse) in product(
        spec["quantizer_latency_interval"], spec["quantizer_slots"], spec["matrix_slots_per_issue"],
        spec["bank_modes"], spec["winograd_prepare_inverse_slots"]
    ):
        choices = {name: time_trace(plan, bank, interval, latency, slots, matrix,
                                    spec["return_service"], spec["receiver_service"],
                                    prepare, inverse, name == "winograd")
                   for name, plan in plans.items()}
        rows.append(dict(parameters=[latency, interval, slots, matrix, bank, prepare, inverse],
                         choices=choices))
    return dict(**{key: case[key] for key in fields}, plans=plans, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    direct, joint, frontier, winograd, orders = snapshots(spec)
    result = []
    for triplet, together, edge in zip(direct, joint, frontier, strict=True):
        case = triplet[0]
        key = tuple(case["key"]), case["family"]
        result.append(evaluate((triplet, together, edge, winograd[key], orders[key]), spec))
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cases=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print(f"Timed converter and receiving service for {len(result)} matched tiles", flush=True)


if __name__ == "__main__":
    main()
