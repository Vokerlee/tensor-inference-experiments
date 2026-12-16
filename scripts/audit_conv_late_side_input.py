"""Enumerate every pre-label order and replay each selected service plan."""

import argparse
from collections import Counter, defaultdict
from functools import cache
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import zipfile

from audit_conv_composed_service import components


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-late-side-input-20261216/protocol.json"
MODES = ("direct", "winograd_external", "winograd_local")


def load(protocol):
    documents = {}
    for name, digest in protocol["inputs"].items():
        raw = (ROOT / name).read_bytes()
        assert sha256(raw).hexdigest() == digest
        key = Path(name).parent.name
        if name.endswith("protocol.json"):
            documents[key] = json.loads(raw)
        else:
            with zipfile.ZipFile(BytesIO(raw)) as archive:
                payload = "audit.json" if key.endswith("receiver-choice") else "schedule.json"
                documents[key] = json.loads(archive.read(payload))
    return documents


def simulate_pre(order, readiness, costs):
    seen = [0, 0]
    time = 0
    for choice in order:
        assert choice in (0, 1)
        time = max(time, readiness[seen[choice]]) + costs[choice]
        seen[choice] += 1
    return tuple(seen), time


def all_prefixes(ready, costs):
    result = {}
    evaluated = 0
    for length in range(2 * len(ready) + 1):
        for order in product((0, 1), repeat=length):
            if order.count(0) > len(ready) or order.count(1) > len(ready):
                continue
            prefix, time = simulate_pre(order, ready, costs)
            result[prefix] = min(time, result.get(prefix, time))
            evaluated += 1
    return result, evaluated


def post_ready(ready, label, prefix, stages, resources):
    queues = defaultdict(list)
    for tile in range(len(ready)):
        for phase, duration in enumerate(stages):
            if duration > 0 and not (phase == 0 and tile < prefix):
                queues[resources[phase]].append((tile, phase))
    predecessor = {}
    for tasks in queues.values():
        tasks.sort(key=lambda task: (task[0] + task[1], task[1]))
        predecessor.update(zip(tasks[1:], tasks[:-1]))

    @cache
    def end(tile, phase):
        if phase == 0 and tile < prefix:
            return label
        if phase:
            start = end(tile, phase - 1)
        else:
            start = max(ready[tile], label)
        if (tile, phase) in predecessor:
            start = max(start, end(*predecessor[tile, phase]))
        return start + stages[phase]

    return max(end(tile, len(stages) - 1) for tile in range(len(ready)))


def stage_validation(case, archived, settings):
    assert case["condition"] == archived["condition"]
    ready = case["source_ready"]
    assert ready == archived["ready"]
    condition = archived["condition"]
    specs = [components(condition, mode, settings) for mode in MODES]
    costs = (specs[0][1][0], specs[2][1][0])
    sizes = 256 * specs[0][0], 256 * specs[2][0]
    assert list(costs) == case["prepare_duration"]
    assert list(sizes) == case["prepared_bytes"]
    size, channels, *_ = condition
    both = specs[0][3] + specs[2][3]
    sources = size**2 * channels * 4
    scratch = 128 * channels
    reserve = both + sources + scratch
    assert reserve == case["conservative_base_bytes"]
    for index, (issues, _, _, _) in enumerate(specs):
        extra = scratch // 2 if not index else scratch
        assert both + sources + len(ready) * (256 * issues + extra) <= settings["argument_bytes"]
        assert len(ready) * (2048, 8192, 10240)[index] <= settings["result_bytes"]
    return ready, specs, costs, sizes, reserve


def choices_for_arrival(ready, specs, earliest, label, costs, sizes, reserve, settings):
    by_mode = [{k: post_ready(ready, label, k, duration, resource)
                for k in range(len(ready) + 1)}
               for _, duration, resource, _ in specs]
    choices = {}
    for (count_direct, count_winograd), time in earliest.items():
        held = count_direct * sizes[0] + count_winograd * sizes[1]
        if time <= label and held + reserve <= settings["argument_bytes"]:
            times = (by_mode[0][count_direct],
                     min(by_mode[1][count_winograd], by_mode[2][count_winograd]))
            losses = (count_winograd * costs[1], count_direct * costs[0])
            choices[count_direct, count_winograd] = (times, losses, held)
    return choices


def rank(prefix, data):
    times, losses, held = data
    return max(times), sum(times), max(losses), sum(losses), held, prefix


def verify_row(row, choices, earliest, ready, costs):
    prefix = tuple(row["prefix"])
    assert prefix in choices
    executed, end = simulate_pre(row["order"], ready, costs)
    assert executed == prefix and end == row["prepare_end"] == earliest[prefix] <= row["label"]
    times, losses, held = choices[prefix]
    assert (times, losses, held) == (tuple(row["finishes"]), tuple(row["discarded"]), row["bytes"])
    cards = {p: data for p, data in choices.items()
             if max(data[1]) <= row["max_discarded"] and data[2] <= row["operand_cap"]}
    assert prefix == min(cards, key=lambda p: rank(p, cards[p]))
    assert tuple(row["wait_finish"]) == choices[0, 0][0]
    assert tuple(row["oracle"]) == tuple(min(data[0][j] for data in choices.values()) for j in (0, 1))
    assert all(value <= baseline for value, baseline in zip(times, row["wait_finish"], strict=True))


def audit_case(case, archived, protocol, settings, counts, witnesses):
    ready, specs, costs, sizes, reserve = stage_validation(case, archived, settings)
    earliest, evaluated = all_prefixes(ready, costs)
    expected = set(product(protocol["receiver_wait_slots"], protocol["discarded_prepare_limits"],
                           protocol["prepared_operand_limits"]))
    keys = {(row["wait"], row["max_discarded"], row["operand_cap"]) for row in case["rows"]}
    assert keys == expected and len(case["rows"]) == len(expected)
    choices = {}
    for row in case["rows"]:
        label = ready[0] + row["wait"]
        assert label == row["label"]
        if label not in choices:
            choices[label] = choices_for_arrival(ready, specs, earliest, label,
                                                 costs, sizes, reserve, settings)
        verify_row(row, choices[label], earliest, ready, costs)
        before, after = row["wait_finish"], row["finishes"]
        name = f'{row["wait"]}/{row["max_discarded"]}/{row["operand_cap"]}'
        counts[name + "/cases"] += 1
        if max(after) < max(before):
            counts[name + "/worst_improves"] += 1
            counts[name + "/worst_saved"] += max(before) - max(after)
            if all(a < b for a, b in zip(after, before, strict=True)):
                counts[name + "/both_improve"] += 1
                witnesses.setdefault("both_branches_improve", dict(condition=case["condition"], **row))
            if all(row["prefix"]):
                counts[name + "/dual_prefix"] += 1
        if tuple(after) == tuple(row["oracle"]):
            counts[name + "/matches_branch_oracles"] += 1
    return evaluated


def require_rejection(row, choices, earliest, ready, costs, edits):
    try:
        verify_row(row | edits, choices, earliest, ready, costs)
    except AssertionError:
        return
    raise AssertionError(f"Corrupted plan accepted: {tuple(edits)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    documents = load(protocol)
    witness = documents["2026-12-16-conv-receiver-choice"]["witnesses"]["dense_side_input_disjoint"]
    settings = documents["conv-composed-service-20261216"]
    service = {tuple(case["condition"]): case for case in documents["2026-12-16-conv-composed-service"]["cases"]
               if case["condition"][0] == witness["numeric"]["size"]}
    report = json.loads(gzip.decompress((args.directory / "schedules.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(raw).hexdigest() and report["dense_witness"] == witness
    assert [endpoint["allowed"] for endpoint in witness["endpoints"]] == [[0], [1]]
    cases = report["cases"]
    assert {tuple(case["condition"]) for case in cases} == service.keys()
    assert len(cases) == len(service)
    counts, witnesses = Counter(), {}
    evaluated_orders = sum(audit_case(case, service[tuple(case["condition"])], protocol,
                                      settings, counts, witnesses) for case in cases)
    first = cases[0]
    ready, specs, costs, sizes, reserve = stage_validation(first, service[tuple(first["condition"])], settings)
    earliest, _ = all_prefixes(ready, costs)
    row = first["rows"][0]
    local = choices_for_arrival(ready, specs, earliest, row["label"], costs, sizes, reserve, settings)
    require_rejection(row, local, earliest, ready, costs, {"prepare_end": row["prepare_end"] + 1})
    require_rejection(row, local, earliest, ready, costs, {"discarded": [1, 0]})
    require_rejection(row, local, earliest, ready, costs, {"finishes": [0, 0]})
    audit = dict(settings=len(cases), checked_plans=sum(len(case["rows"]) for case in cases),
                 enumerated_orders=evaluated_orders, rejected_corruptions=3,
                 witnesses=witnesses, counts=dict(sorted(counts.items())))
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Verified {audit['checked_plans']} optimal plans against {evaluated_orders} prefix orders", flush=True)


if __name__ == "__main__":
    main()
