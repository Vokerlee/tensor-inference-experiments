"""Replay causal probe choices with forward scheduling and bank checks."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import zipfile

from audit_conv_bank_deadlines import max_in_suffix
from audit_conv_composed_service import bank_prefix, components, max_overlap


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-observation-service-20261216/protocol.json"
STRATEGIES = ("late_pair", "promoted_pair", "promoted_adaptive")
MODES = ("direct", "winograd_external", "winograd_local")


def load(protocol):
    documents = {}
    for location, digest in protocol["inputs"].items():
        raw = (ROOT / location).read_bytes()
        assert sha256(raw).hexdigest() == digest
        key = Path(location).parent.name
        if location.endswith("protocol.json"):
            documents[key] = json.loads(raw)
        else:
            with zipfile.ZipFile(BytesIO(raw)) as archive:
                member = "audit.json" if key.endswith("receiver-choice") else "schedule.json"
                documents[key] = json.loads(archive.read(member))
    return documents


def forward(ready, resources, durations, decision=0, external_release=0):
    finish = {}
    available = {"shared": external_release}
    for epoch in range(len(ready) + len(durations) - 1):
        for phase, duration in enumerate(durations):
            tile = epoch - phase
            if not 0 <= tile < len(ready):
                continue
            start = finish[tile, phase - 1] if phase else ready[tile]
            if tile == phase == 0:
                start = max(start, decision)
            if duration > 0:
                resource = resources[phase]
                start = max(start, available.get(resource, 0))
                available[resource] = start + duration
            finish[tile, phase] = start + duration
    return max(finish[tile, len(durations) - 1] for tile in range(len(ready)))


def bank_checks(model, case, protocol, model_protocol):
    ready, words, writes = bank_prefix(case["condition"][:4], model_protocol)
    assert model["ready"] == ready
    probes = [tuple(word) for word in protocol["probe_words"]]
    normal_slots = dict(zip(sorted(words), case["paths"][0]["read_slots"], strict=True))
    assert model["late"] == [normal_slots[word] + 1 for word in probes]
    last_read = {}
    earliest = []
    for word in probes:
        bank, release, tile, _ = words[word]
        assert tile == 0
        slot = max(release, last_read.get(bank, -1) + 1)
        while slot in writes[bank]:
            slot += 1
        earliest.append(slot + 1)
        last_read[bank] = slot
    assert model["promoted"] == earliest
    promoted = dict(zip(probes, earliest, strict=True))
    assert max(earliest) <= ready[0]
    starts = [visit[0][0] for visit in case["paths"][0]["timeline"]]
    new_slots = dict(zip(sorted(words), model["promoted_read_slots"], strict=True))
    intervals = []
    used = [set() for _ in writes]
    windows = [[] for _ in writes]
    for word, (bank, release, first, last) in words.items():
        slot = new_slots[word]
        deadline = min(starts[first], promoted.get(word, starts[first])) - 1
        assert release <= slot <= deadline
        assert slot not in used[bank] and slot not in writes[bank]
        used[bank].add(slot)
        windows[bank].append((release, deadline))
        intervals.append((slot + 1, starts[last], 1))
    for bank, slots in enumerate(used):
        for cut in {0, *earliest, starts[0], starts[-1]}:
            assert sum(slot >= cut for slot in slots) == max_in_suffix(windows[bank], writes[bank], cut)
    assert tuple(new_slots[word] + 1 for word in probes) == tuple(earliest)
    assert model["base_source_peak"] == case["paths"][0]["source_words"]
    assert model["promoted_source_peak"] == max_overlap(intervals)


def validate(model, case, protocol, model_protocol):
    assert model["condition"] == case["condition"]
    bank_checks(model, case, protocol, model_protocol)
    specs = {}
    shift = 100000
    for row in case["paths"]:
        mode = row["mode"]
        issues, durations, resources, weights = components(case["condition"], mode, model_protocol)
        specs[mode] = (resources, durations)
        path = model["paths"][mode]
        ready = model["ready"]
        assert forward(ready, resources, durations) == row["last"] == path["base"]
        assert forward(ready, resources, durations, decision=shift) - shift == path["prep_tail"]
        assert forward(ready, resources, durations, external_release=shift) - shift == path["link_tail"]
        other_weight = case["paths"][2 if mode == "direct" else 0]["resident_rhs_bytes"]
        scratch = (64 if mode == "direct" else 128) * case["condition"][1]
        argument = weights + other_weight + len(ready) * (256 * issues + scratch)
        raw = 512 * {"direct": 4, "winograd_external": 16, "winograd_local": 20}[mode]
        result = len(ready) * raw
        assert path["argument_upper"] == argument <= model_protocol["argument_bytes"]
        assert path["result_upper"] == result <= model_protocol["result_bytes"]
    return specs


def evaluate(models, cases, protocol, archived, history):
    formats = history["lowbit-convolution-vector-contract-20261216"]["source_row"]
    model_protocol = history["conv-composed-service-20261216"]
    errors = archived["phase_errors"]
    allowed = [[mode for mode in MODES if row[mode != "direct"] == "0"] for row in errors]
    assert [len(paths) for paths in allowed] == [1, 3, 1, 3]
    assert formats == ["0", "9/16", "79/64", "0"]
    # One fixed coordinate aliases opposite route parities; adjacent
    # probe values separate them. Static tests use exact serialized dyadics.
    for offset in range(4):
        zero_phases = [phase for phase in range(4) if formats[(phase + offset) % 4] == "0"]
        assert len({len(allowed[phase]) for phase in zero_phases}) == 2
    for phase in range(4):
        first, second = formats[phase], formats[(phase + 1) % 4]
        choose_winograd = first == formats[1] or (first == "0" and second == "0")
        assert choose_winograd == (len(allowed[phase]) == 3)
    counts, witnesses = Counter(), {}
    anchors = []
    for model in models:
        condition = tuple(model["condition"])
        case = cases[condition]
        specs = validate(model, case, protocol, model_protocol)
        ready = model["ready"]
        direct = model["paths"]["direct"]
        deadline = direct["base"] - direct["prep_tail"]
        assert forward(ready, *specs["direct"], decision=deadline) == direct["base"]
        assert forward(ready, *specs["direct"], decision=deadline + 1) == direct["base"] + 1
        for strategy, delay, missing, phase in product(
                STRATEGIES, protocol["comparator_slots"], protocol["missing_winograd_tokens"],
                range(len(errors))):
            key = f"{strategy}/{delay}/{missing}"
            if strategy == "promoted_adaptive" and formats[phase] != "0":
                received = model["promoted"][0]
            else:
                received = max(model["late" if strategy == "late_pair" else "promoted"])
            decision = received + delay
            counts[key + "/tested"] += 1
            if decision <= deadline:
                times = []
                for mode in allowed[phase]:
                    late_load = missing if mode != "direct" else 0
                    actual = forward(ready, *specs[mode], decision, decision + late_load)
                    path = model["paths"][mode]
                    assert actual == max(path["base"], decision + path["prep_tail"],
                                         decision + late_load + path["link_tail"])
                    times.append((actual, mode))
                finish, winner = min(times)
                assert finish <= direct["base"]
                if finish < direct["base"]:
                    counts[key + "/improves"] += 1
                    counts[key + "/saved"] += direct["base"] - finish
                    witnesses.setdefault(key, dict(
                        condition=model["condition"], phase=phase, decision=decision, deadline=deadline,
                        baseline=direct["base"], finish=finish, winner=winner,
                    ))
            else:
                counts[key + "/fallback"] += 1
                finish, winner = direct["base"], "direct"
            if list(condition) == archived["service"] and phase == 1 and missing in (0, 128):
                anchors.append(dict(strategy=strategy, delay=delay, missing=missing,
                                    decision=decision, deadline=deadline, finish=finish, winner=winner))
    return dict(counts=dict(sorted(counts.items())), witnesses=witnesses), anchors


def require_rejection(model, case, protocol, model_protocol, edits):
    try:
        validate(model | edits, case, protocol, model_protocol)
    except AssertionError:
        return
    raise AssertionError(f"Corrupted witness accepted: {tuple(edits)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    history = load(protocol)
    archived = history["2026-12-16-conv-receiver-choice"]["witnesses"]["same_histogram_different_optimum"]
    model_protocol = history["conv-composed-service-20261216"]
    cases = {tuple(case["condition"]): case for case in history["2026-12-16-conv-composed-service"]["cases"]
             if case["condition"][0] == archived["numeric"]["size"]}
    report = json.loads((args.directory / "models.json").read_bytes())
    choices = json.loads((args.directory / "decisions.json").read_bytes())
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    models = report["models"]
    assert {tuple(model["condition"]) for model in models} == cases.keys()
    assert len(models) == len(cases)
    independently, anchors = evaluate(models, cases, protocol, archived, history)
    assert independently == choices
    first = models[0]
    case = cases[tuple(first["condition"])]
    require_rejection(first, case, protocol, model_protocol, {"promoted": [0, 0]})
    require_rejection(first, case, protocol, model_protocol, {"promoted_source_peak": 0})
    invalid_paths = first["paths"] | {"direct": first["paths"]["direct"] | {"prep_tail": 0}}
    require_rejection(first, case, protocol, model_protocol, {"paths": invalid_paths})
    witness = models[[item["condition"] for item in models].index(archived["service"])]
    result = dict(settings=len(models), tested=sum(value for key, value in choices["counts"].items()
                                                    if key.endswith("/tested")),
                  rejected_corruptions=3, witness={
                      k: v for k, v in witness.items() if k != "promoted_read_slots"
                  }, anchors=anchors,
                  max_extra_source_words=max(item["promoted_source_peak"] - item["base_source_peak"]
                                             for item in models))
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified {result['tested']} timing choices, {result['settings']} schedules, and three corruptions", flush=True)


if __name__ == "__main__":
    main()
