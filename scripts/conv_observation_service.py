"""Price a finite source probe on a fixed convolution stage graph."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import zipfile

from conv_bank_deadlines import cache_peak, latest
from conv_composed_service import recipe, source


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-observation-service-20261216/protocol.json"
STRATEGIES = ("late_pair", "promoted_pair", "promoted_adaptive")
MODES = ("direct", "winograd_external", "winograd_local")


def inputs(protocol):
    documents = {}
    for location, digest in protocol["inputs"].items():
        name = Path(location).parent.name
        data = (ROOT / location).read_bytes()
        assert sha256(data).hexdigest() == digest
        if location.endswith("protocol.json"):
            documents[name] = json.loads(data)
        else:
            with zipfile.ZipFile(BytesIO(data)) as archive:
                member = "audit.json" if name.endswith("receiver-choice") else "schedule.json"
                documents[name] = json.loads(archive.read(member))
    return documents


def early_probe(jobs, occupied, port, probes):
    priority = {word: order for order, word in enumerate(probes)}
    result = {}
    for bank, items in enumerate(jobs):
        pending = set(items)
        slot = min(release for _, release, _ in items) if items else 0
        while pending:
            available = [item for item in pending if item[1] <= slot]
            if available and (port == "1r1w" or slot not in occupied[bank]):
                item = min(available, key=lambda job: (job[0], priority.get(job[2], len(probes)), job[2]))
                pending.remove(item)
                result[item[2]] = slot
            slot += 1
    return tuple(result[word] + 1 for word in probes)


def tail_lengths(stages, tiles):
    nodes = sorted(product(range(tiles), range(len(stages))),
                   key=lambda node: (sum(node), node[1]))
    following = defaultdict(list)
    previous = {}
    for tile, index in nodes:
        if index:
            following[tile, index - 1].append((tile, index))
        resource, duration = stages[index]
        if duration:
            if resource in previous:
                following[previous[resource]].append((tile, index))
            previous[resource] = (tile, index)
    tails = {}
    for tile, index in reversed(nodes):
        tails[tile, index] = stages[index][1] + max(
            (tails[next_node] for next_node in following[tile, index]), default=0,
        )
    return tails[0, 0], tails[0, 1]


def upper_memory(condition, mode, path, other_weights, tiles):
    _, channels, *_ = condition
    issues = path["issues_per_tile"]
    rhs = path["resident_rhs_bytes"] + other_weights
    capture = 16 * channels * 4 * (1 if mode == "direct" else 2)
    result_slab = 512 * {"direct": 4, "winograd_external": 16, "winograd_local": 20}[mode]
    return rhs + tiles * (capture + 256 * issues), tiles * result_slab


def model(setting, protocol, model_protocol):
    condition = setting["condition"]
    size, channels, layout, port, width, engine, transform, vector = condition
    chunks = channels // model_protocol["values_per_word"]
    ready, jobs, last, writes = source(size, chunks, model_protocol["bank_bundles"], layout, port)
    assert ready == setting["ready"]
    probes = tuple(tuple(word) for word in protocol["probe_words"])
    direct, external, local = setting["paths"]
    mapping = sorted(last)
    before = tuple(direct["read_slots"][mapping.index(word)] + 1 for word in probes)
    after = early_probe(jobs, writes, port, probes)
    assert max(after) <= ready[0]
    starts = [visit[0][0] for visit in direct["timeline"]]
    promoted_deadline = dict(zip(probes, after, strict=True))
    jobs_with_probes = [[(min(starts[tile], promoted_deadline.get(word, starts[tile])), release, word)
                         for tile, release, word in bank] for bank in jobs]
    read_slots = latest(jobs_with_probes, writes, 0, port == "1p")
    assert read_slots is not None
    peak = cache_peak(read_slots, {word: starts[tile] for word, tile in last.items()}, 0)
    assert tuple(read_slots[word] + 1 for word in probes) == after
    paths = {}
    for mode, path in zip(MODES, setting["paths"], strict=True):
        _, stages = recipe(channels, chunks, width, engine, transform, vector, mode)
        prep_tail, link_tail = tail_lengths(stages, len(ready))
        alternative_weights = direct["resident_rhs_bytes"] if mode != "direct" else local["resident_rhs_bytes"]
        capacity = upper_memory(condition, mode, path, alternative_weights, len(ready))
        assert capacity[0] <= model_protocol["argument_bytes"]
        assert capacity[1] <= model_protocol["result_bytes"]
        paths[mode] = dict(base=path["last"], prep_tail=prep_tail, link_tail=link_tail,
                           argument_upper=capacity[0], result_upper=capacity[1])
    return dict(condition=condition, ready=ready, late=before, promoted=after,
                base_source_peak=direct["source_words"], promoted_source_peak=peak,
                promoted_read_slots=[read_slots[word] for word in mapping],
                paths=paths)


def decide_time(model, strategy, phase, comparator, source_row):
    if strategy == "late_pair":
        return max(model["late"]) + comparator
    first, second = model["promoted"]
    if strategy == "promoted_adaptive" and source_row[phase] != "0":
        return first + comparator
    return max(first, second) + comparator


def completion(path, decision, load):
    return max(path["base"], decision + path["prep_tail"], decision + load + path["link_tail"])


def simulate(models, settings, source_row, phase_errors):
    counters = Counter()
    witnesses = {}
    for model in models:
        paths = model["paths"]
        base = paths["direct"]["base"]
        deadline = base - paths["direct"]["prep_tail"]
        for strategy, delay, missing, phase in product(
                STRATEGIES, settings["comparator_slots"], settings["missing_winograd_tokens"],
                range(len(phase_errors))):
            key = f"{strategy}/{delay}/{missing}"
            decision = decide_time(model, strategy, phase, delay, source_row)
            counters[key + "/tested"] += 1
            if decision > deadline:
                counters[key + "/fallback"] += 1
                continue
            candidates = [(completion(path, decision, missing if mode != "direct" else 0), mode)
                          for mode, path in paths.items()
                          if phase_errors[phase][0 if mode == "direct" else 1] == "0"]
            finish, winner = min(candidates)
            assert finish <= base
            if finish < base:
                counters[key + "/improves"] += 1
                counters[key + "/saved"] += base - finish
                witnesses.setdefault(key, dict(condition=model["condition"], phase=phase,
                                               decision=decision, deadline=deadline,
                                               baseline=base, finish=finish, winner=winner))
    return dict(counts=dict(sorted(counters.items())), witnesses=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    documents = inputs(protocol)
    witness = documents["2026-12-16-conv-receiver-choice"]["witnesses"]["same_histogram_different_optimum"]
    settings = documents["2026-12-16-conv-composed-service"]["cases"]
    model_protocol = documents["conv-composed-service-20261216"]
    source_row = documents["lowbit-convolution-vector-contract-20261216"]["source_row"]
    assert witness["budget"] == "0"
    models = [model(case, protocol, model_protocol) for case in settings
              if case["condition"][0] == witness["numeric"]["size"]]
    result = simulate(models, protocol, source_row, witness["phase_errors"])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "models.json").write_text(json.dumps({
        "protocol_sha256": sha256(raw).hexdigest(), "models": models,
    }, separators=(",", ":")) + "\n")
    (args.output / "decisions.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Evaluated {len(models)} source-to-receiver models and their observation cutoffs", flush=True)


if __name__ == "__main__":
    main()
