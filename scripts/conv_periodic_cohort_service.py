"""Prove eventual periodic tile service by a normalized residual state."""

import argparse
import gzip
from hashlib import sha256
import json
from io import BytesIO
import zipfile
from pathlib import Path

from conv_cohort_service import EMPTY, advance, cohorts, prepared_plan
from conv_format_lifetimes import frozen, records


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-periodic-cohort-service-20261216/protocol.json"


def signature(state, inputs, credit, interval):
    bank, transform, launch, commits, matrix, returned, receiver, matrices, results = state

    def residual(timestamp):
        return max(0, timestamp - bank)

    next_launch = bank if launch < 0 else launch + interval
    held = (0,) * (credit - len(commits)) + tuple(map(residual, commits))
    released = (0,) * (inputs - min(inputs, len(matrices))) + tuple(map(residual, matrices[-inputs:]))
    occupied = tuple((time - bank, size) for time, size in results if time > bank)
    return (residual(transform), residual(next_launch), held, residual(matrix), residual(returned),
            residual(receiver), released, occupied)


def work_lower(sequence, rate):
    _, interval, _, matrix, prepare, inverse = rate
    tiles = len(sequence)
    return max(16 * tiles, prepare * sum(plan[0] == "winograd" for plan in sequence),
               interval * sum(len(plan[2]) for plan in sequence),
               matrix * sum(sum(plan[1]) for plan in sequence),
               2 * sum(len(plan[3]) for plan in sequence),
               4 * tiles + inverse * sum(plan[0] == "winograd" for plan in sequence))


def cycle(sequence, limits, rate, cap):
    state = EMPTY
    reference = {}
    endpoints = []
    lower = work_lower(sequence, rate)
    for count in range(1, cap + 1):
        for plan in sequence:
            state, _ = advance(state, plan, limits, rate)
        endpoints.append(state[6])
        key = signature(state, limits[0], rate[2], rate[1])
        if key in reference:
            earlier, bank, last = reference[key]
            drift = state[0] - bank
            assert drift == state[6] - last
            assert drift >= (count - earlier) * lower
            return dict(start=earlier, end=count, drift=drift, endpoints=endpoints, lower=lower)
        reference[key] = count, state[0], state[6]
    return dict(start=None, end=None, drift=None, endpoints=endpoints, lower=lower)


def evaluate(tiles, prior, source, spec):
    assert prior["keys"] == [tile["key"] for tile in tiles] and prior["family"] == tiles[0]["family"]
    rows = []
    for condition in prior["tested"]:
        limits, rate, result = (condition[key] for key in ("limits", "rate", "result"))
        sequences = dict(isolated=result["greedy"]["modes"], finite=result["exact"]["modes"])
        sequences.update({mode: [mode] * len(tiles) for mode in source["choices"]})
        cache = {}
        outcomes = {}
        for name, modes in sequences.items():
            label = tuple(modes)
            if label not in cache:
                sequence = [prepared_plan(tile, mode) for tile, mode in zip(tiles, modes, strict=True)]
                cache[label] = cycle(sequence, limits, rate, spec["max_periods"])
            outcomes[name] = dict(modes=modes, **cache[label])
        rows.append(dict(limits=limits, rate=rate, policies=outcomes))
    return dict(keys=prior["keys"], family=prior["family"], rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    source = json.loads(frozen(spec, "cohort_protocol"))
    # The cohort capsule reports schedules rather than numeric cases.
    with zipfile.ZipFile(BytesIO(frozen(spec, "cohort_evidence"))) as box:
        previous = json.loads(gzip.decompress(box.read("summary.json.gz")))
    assert previous["protocol_sha256"] == spec["cohort_protocol_sha256"]
    timed = records(frozen(source, "tile_evidence"))
    assert timed["protocol_sha256"] == source["tile_protocol_sha256"]
    groups = cohorts(timed["cases"], source["cohort_size"])
    result = [evaluate(group, saved, source, spec)
              for group, saved in zip(groups, previous["cohorts"], strict=True)]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print("Computed periodic pipeline state on", len(result), "cohorts", flush=True)


if __name__ == "__main__":
    main()
