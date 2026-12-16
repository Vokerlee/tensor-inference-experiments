"""Independently verify cohort optima with resource and memory dependency graphs."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict, deque
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-cohort-service-20261216/protocol.json"


def frozen_root(spec):
    for name in ("tile_protocol", "tile_evidence"):
        path = ROOT / spec[name]
        assert sha256(path.read_bytes()).hexdigest() == spec[name + "_sha256"]
    with zipfile.ZipFile(ROOT / spec["tile_evidence"]) as archive:
        data = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert data["protocol_sha256"] == spec["tile_protocol_sha256"]
    return data["cases"]


def graph(sequence, limits, rate, capture=(), initial=None):
    count, capacity, layout = limits
    latency, interval, credit, matrix, prepare, inverse = rate
    edges = defaultdict(list)
    values, parents = [], []

    def node(dependencies):
        current = len(values)
        values.append(0)
        parents.append(len(dependencies))
        for predecessor, lag in dependencies:
            edges[predecessor].append((current, lag))
        return current

    read = transform = previous_matrix = previous_return = previous_vector = None
    launches, commits, frees, release = [], [], [], []
    byte_prefix = [0]
    if initial is not None:
        prep, next_launch, held, matrix_end, link_end, vector_end, inputs, outputs = initial

        def constant(value):
            marker = node([])
            values[marker] = value
            return marker

        read, transform = constant(0), constant(prep)
        launches.append(constant(next_launch - interval))
        commits.extend(constant(value) for value in held)
        previous_matrix = constant(matrix_end)
        previous_return = constant(link_end)
        previous_vector = constant(vector_end)
        frees.extend(constant(value) for value in inputs)
        for finish, amount in outputs:
            release.append(constant(finish))
            byte_prefix.append(byte_prefix[-1] + amount)
    endpoints = []
    checkpoints = {}
    for tile, (mode, plan) in enumerate(sequence):
        upstream = []
        if read is not None:
            upstream.append((read, 16))
        if len(frees) >= count:
            upstream.append((frees[-count], 16))
        if not upstream:
            origin = node([])
            upstream.append((origin, 16))
        read = node(upstream)
        if mode == "winograd":
            waits = [(read, prepare)]
            if transform is not None:
                waits.append((transform, prepare))
            transform = node(waits)
            available = transform
        else:
            available = read

        size = 10240 if mode == "winograd" or layout == "fixed" else 2048
        byte_prefix.append(byte_prefix[-1] + size)
        expired = bisect_left(byte_prefix, byte_prefix[-1] - capacity)
        pending = defaultdict(int)
        for deadline, _, _, _ in plan["jobs"]:
            pending[deadline] += 1
        matrix_nodes = []
        for cut, issues in enumerate(plan["duration"]):
            upstream = [(available, 0)]
            if previous_matrix is not None:
                upstream.append((previous_matrix, 0))
            if not cut and expired:
                upstream.append((release[expired - 1], 0))
            gate = node(upstream)
            ready = [(gate, issues * matrix)]
            for _ in range(pending[cut]):
                upstream = [(available, 0)]
                if launches:
                    upstream.append((launches[-1], interval))
                if len(commits) >= credit:
                    upstream.append((commits[-credit], 0))
                launches.append(node(upstream))
                expose = [(launches[-1], latency), (gate, 0)]
                if commits:
                    expose.append((commits[-1], 0))
                commits.append(node(expose))
                ready.append((commits[-1], issues * matrix))
            previous_matrix = node(ready)
            matrix_nodes.append(previous_matrix)
        frees.append(previous_matrix)

        first = None
        for index in plan["targets"]:
            upstream = [(matrix_nodes[index], 2)]
            if previous_return is not None:
                upstream.append((previous_return, 2))
            previous_return = node(upstream)
            if mode != "winograd":
                upstream = [(previous_return, 1)]
                if previous_vector is not None:
                    upstream.append((previous_vector, 1))
                previous_vector = node(upstream)
                if first is None:
                    first = previous_vector
        if mode == "winograd":
            upstream = [(previous_return, inverse + 1)]
            if previous_vector is not None:
                upstream.append((previous_vector, inverse + 1))
            first = node(upstream)
            previous_vector = node([(first, 3)])
        release.append(previous_vector)
        endpoints.append((first, previous_vector))
        if tile + 1 in capture:
            checkpoints[tile + 1] = (read, transform, launches[-1] if launches else None,
                                     tuple(commits[-credit:]), previous_matrix, previous_return,
                                     previous_vector, tuple(frees[-count:]),
                                     tuple(zip(release, (b - a for a, b in
                                                        zip(byte_prefix, byte_prefix[1:])))))

    queue = deque(i for i, count in enumerate(parents) if not count)
    processed = 0
    while queue:
        current = queue.popleft()
        processed += 1
        for successor, lag in edges[current]:
            values[successor] = max(values[successor], values[current] + lag)
            parents[successor] -= 1
            if not parents[successor]:
                queue.append(successor)
    assert processed == len(values)
    timeline = [[values[a], values[b]] for a, b in endpoints]
    if not capture:
        return timeline

    def times(record):
        a, t, q, pending, m, o, v, inputs, outputs = record
        return (values[a], values[t] if t is not None else 0, values[q] if q is not None else -1,
                tuple(values[j] for j in pending), values[m], values[o], values[v],
                tuple(values[j] for j in inputs), tuple((values[j], size) for j, size in outputs))

    return timeline, {index: times(record) for index, record in checkpoints.items()}


def reduced_modes(tile, choices):
    groups = {}
    for mode in choices:
        spec = tile["plans"][mode]
        key = (mode == "winograd", tuple(spec["duration"]), tuple(job[0] for job in spec["jobs"]),
               tuple(spec["targets"]))
        groups.setdefault(key, mode)
    return tuple(groups.values())


def rebuild_cohorts(cases, maximum):
    groups = defaultdict(list)
    for entry in cases:
        key = entry["key"][0], entry["family"]
        if not groups[key] or len(groups[key][-1]) == maximum:
            groups[key].append([])
        groups[key][-1].append(entry)
    return [chunk for archive in groups.values() for chunk in archive]


def audit_setting(group, setting, modes):
    limits, rate, result = setting["limits"], setting["rate"], setting["result"]
    plans = [{mode: (mode, tile["plans"][mode]) for mode in modes} for tile in group]

    def evaluate(names):
        return graph([row[mode] for row, mode in zip(plans, names, strict=True)], limits, rate)

    reference = []
    for row in plans:
        reference.append(min(modes, key=lambda mode: (graph([row[mode]], limits, rate)[-1][-1], mode)))
    cached = {}

    def fetch(names):
        names = tuple(names)
        if names not in cached:
            cached[names] = evaluate(names)
        return cached[names]

    assert reference == result["greedy"]["modes"]
    assert fetch(reference) == result["greedy"]["times"]
    assert result["greedy"]["last"] == result["greedy"]["times"][-1][-1]
    expected_pure = {mode: fetch([mode] * len(group))[-1][-1] for mode in modes}
    assert result["pure"] == expected_pure
    chosen = result["exact"]
    assert fetch(chosen["modes"]) == chosen["times"]
    assert chosen["last"] == chosen["times"][-1][-1]

    available = [reduced_modes(tile, modes) for tile in group]
    # The independent graph is solved for each distinct mode sequence.
    count = 0
    for sequence in product(*available):
        assert fetch(sequence)[-1][-1] >= chosen["last"]
        count += 1
    assert count == result["distinct_leaves"]

    return dict(
        settings=1, combos=count,
        saves_over_isolated=int(chosen["last"] < result["greedy"]["last"]),
        saves_over_pure=int(chosen["last"] < min(result["pure"].values())),
        slots_over_isolated=result["greedy"]["last"] - chosen["last"],
        slots_over_pure=min(result["pure"].values()) - chosen["last"],
        mixed=len(set(chosen["modes"])) > 1,
        winograd_pure_best=result["pure"]["winograd"] == min(result["pure"].values())
    )


def compare(report, cases, spec):
    counts, by_layout, witnesses = Counter(), defaultdict(Counter), {}
    groups = rebuild_cohorts(cases, spec["cohort_size"])
    grid = list(product(spec["input_slots"], spec["result_budget_bytes"], spec["result_layouts"],
                        spec["rates"]))
    for record, group in zip(report["cohorts"], groups, strict=True):
        assert record["keys"] == [item["key"] for item in group] and record["family"] == group[0]["family"]
        for setting, (inputs, cap, layout, rate) in zip(record["tested"], grid, strict=True):
            assert [inputs, cap, layout] == setting["limits"] and rate == setting["rate"]
            value = audit_setting(group, setting, spec["choices"])
            counts.update(value)
            by_layout[layout].update(value)
            for name in ("slots_over_isolated", "slots_over_pure"):
                if value[name] and value[name] > witnesses.get(name, {}).get("difference", 0):
                    witnesses[name] = dict(keys=record["keys"], family=record["family"], limits=setting["limits"],
                                           rate=rate, result=setting["result"], difference=value[name])
    return dict(cohorts=len(groups), tiles=len(cases), counts=counts, layouts=by_layout,
                witnesses=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    result = compare(report, frozen_root(spec), spec)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
