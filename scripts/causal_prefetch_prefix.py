"""Synthesize a minimal shared speculative prefix before a convolution decision."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from conv_composed_service import ROOT, recipe


PROTOCOL = ROOT / "data/causal-prefetch-prefix-20261216/protocol.json"
MODES = ("direct", "winograd_external", "winograd_local")


def frozen(spec, key, member):
    payload = (ROOT / spec[key + "_archive"]).read_bytes()
    assert sha256(payload).hexdigest() == spec[key + "_sha256"]
    with ZipFile(io.BytesIO(payload)) as archive:
        return json.loads(archive.read(member))


def sources():
    spec = json.loads(PROTOCOL.read_bytes())
    observation = frozen(spec, "observation", "models.json")["models"]
    services = frozen(spec, "composed", "schedule.json")["cases"]
    by_condition = {tuple(row["condition"]): row for row in services}
    numerical = frozen(spec, "receiver", "audit.json")["witnesses"]["same_histogram_different_optimum"]
    assert numerical["budget"] == "0"
    accepted = [win == "0" for direct, win in numerical["phase_errors"] if direct == "0"]
    assert accepted == [False, True, False, True]
    return spec, [(row, by_condition[tuple(row["condition"])]) for row in observation], accepted


def recipe_for(condition, mode):
    _, channels, _, _, width, engine, transform, vector = condition
    _, stages = recipe(channels, channels // 32, width, engine, transform, vector, mode)
    return stages


def tails(stages, tiles):
    nodes = sorted(product(range(tiles), range(len(stages))), key=lambda node: (sum(node), node[1]))
    parents = {}
    last = {}
    for tile, step in nodes:
        resource, duration = stages[step]
        dependencies = [(tile, step - 1)] if step else []
        if duration and resource in last:
            dependencies.append(last[resource])
        if duration:
            last[resource] = (tile, step)
        parents[tile, step] = dependencies
    paths = []
    for root in ((0, 0), (0, 1)):
        elapsed = {}
        for node in nodes:
            prior = [elapsed[p] for p in parents[node] if p in elapsed]
            if node == root or prior:
                elapsed[node] = max(prior, default=0) + stages[node[1]][1]
        paths.append((elapsed[0, len(stages) - 1], max(elapsed.values())))
    return paths


def profiles(model, schedule):
    profiles = {}
    for mode, record in zip(MODES, schedule["paths"], strict=True):
        assert mode == record["mode"]
        prep, link = tails(recipe_for(model["condition"], mode), len(model["ready"]))
        original = model["paths"][mode]
        assert (record["last"], prep[1], link[1]) == (original["base"], original["prep_tail"], original["link_tail"])
        profiles[mode] = (record["first"], record["last"]), prep, link
    return profiles


def demand(path, decided, deadlines, count):
    base, prep, link = path
    if any(max(warm, decided + tail) > target for warm, tail, target in zip(base, prep, deadlines, strict=True)):
        return None
    room = min(target - decided - tail for target, tail in zip(deadlines, link, strict=True))
    return max(0, count - room) if room >= 0 else None


def context(model, paths, safe, delay, release, slack, target, count):
    direct, prep, _ = paths["direct"]
    cutoff = min(limit - span for limit, span in zip(direct, prep, strict=True))
    first, second = model["promoted"]
    split = first + delay
    full = max(first, second) + delay
    observed = [full, split, split, full]
    stopped = [min(read, cutoff) for read in observed]
    warm = [path[0][1] for mode, path in paths.items() if mode != "direct"
            and path[0][0] <= direct[0] + slack and path[0][1] < direct[1]]
    last = min(warm, default=direct[1] - 1) if target == "warm" else direct[1] - 1
    deadlines = direct[0] + slack, last
    need = []
    for valid, ready, stop in zip(safe, observed, stopped, strict=True):
        requirements = [value for mode, path in paths.items() if mode != "direct"
                        and (value := demand(path, ready, deadlines, count)) is not None]
        minimum = min(requirements, default=None)
        limit = max(0, stop - release)
        need.append(minimum if valid and ready <= cutoff and minimum is not None and minimum <= limit else None)
    return stopped, split, need, deadlines


def latest_prefix(stopped, split, need, release):
    sent = [[] for _ in stopped]
    if all(req is None or req == 0 for req in need):
        return sent
    for slot in range(release, max(stopped)):
        cells = defaultdict(list)
        for i, stop in enumerate(stopped):
            if slot < stop:
                # The first nonzero scalar resolves phases one and two.
                # Active phases after that report have the same zero prefix.
                cells[slot >= split].append(i)
        for phases in cells.values():
            lengths = {len(sent[i]) for i in phases}
            already, = lengths
            required = max((need[i] - (stopped[i] - slot - 1)
                            for i in phases if need[i] is not None), default=0)
            if required > already:
                assert required == already + 1
                for i in phases:
                    sent[i].append(slot)
    return sent


def settings(spec, models):
    for index, (model, _) in enumerate(models):
        for delay, release, slack, target in product(spec["comparator_ticks"], spec["prefetch_release"],
                                                      spec["first_output_slack"], spec["targets"]):
            yield index, model["condition"], delay, release, slack, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    spec, models, safe = sources()
    paths = [profiles(model, schedule) for model, schedule in models]
    cases = []
    for index, condition, delay, release, slack, target in settings(spec, models):
        model, _ = models[index]
        count = spec["missing_weight_tokens"]
        stopped, split, need, deadlines = context(model, paths[index], safe, delay, release, slack, target, count)
        sent = latest_prefix(stopped, split, need, release)
        cases.append([condition, delay, release, slack, target, stopped, need, deadlines, sent])
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json.gz").write_bytes(gzip.compress(json.dumps({"cases": cases}).encode(), mtime=0))
    print(json.dumps({"cases": len(cases)}), flush=True)


if __name__ == "__main__":
    main()
