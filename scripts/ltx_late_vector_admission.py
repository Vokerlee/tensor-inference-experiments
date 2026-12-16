"""Compose prefix-certified numerator formats with fixed-order vector service."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/ltx-late-vector-admission-20261216/protocol.json"
PAYLOAD = (65, 129, 256)
FULL = 7 * PAYLOAD[-1]
EXACT = (2,) * 7
MODES = ("exact", "static", "refund", "announced")


def frozen(spec, field):
    payload = (ROOT / spec[field]).read_bytes()
    assert sha256(payload).hexdigest() == spec[f"{field}_sha256"]
    return payload


def source_rows(spec):
    numerical = frozen(spec, "numerical_protocol")
    with zipfile.ZipFile(BytesIO(frozen(spec, "numerical_evidence"))) as box:
        assert box.read("protocol.txt").decode().strip() == sha256(numerical).hexdigest()
        assert json.loads(box.read("audit.json"))["cases"] == 960
        return [json.loads(row) for row in box.read("cases.jsonl").splitlines()]


def cohorts(rows, length):
    origins = defaultdict(list)
    for row in rows:
        resolution, call, region, _ = row["labels"]
        origins[resolution, call, region, row["fixture"]].append(row)
    return [vectors[offset:offset + length] for vectors in origins.values()
            for offset in range(0, len(vectors), length)]


def row_profile(choices, rate, policy):
    output, vector, enc4, enc8, dec4, dec8 = rate
    size = sum(PAYLOAD[c] for c in choices)
    request = size if policy == "announced" else FULL
    live = FULL if policy == "static" else size
    produce = 8 * output + sum((enc4, enc8, 0)[code] for code in choices)
    receive = 1 + 8 * vector + sum((dec4, dec8, 0)[code] for code in choices)
    return request, live, produce, receive


def schedule(rows, capacity, rate, modes):
    producer, receiver = 0, 0
    outstanding, timeline = [], []
    for choices, mode in zip(rows, modes, strict=True):
        profile = row_profile(EXACT if mode == "exact" else choices, rate, mode)
        request, live, produce, receive = profile
        if request > capacity:
            return None
        required, delay = request, 0
        for release, weight in reversed(outstanding):
            if required + weight > capacity:
                delay = release
                break
            required += weight
        start = max(producer, delay)
        producer = start + produce
        receive_start = max(receiver, producer)
        receiver = receive_start + receive
        outstanding.append((receiver, live))
        timeline.append([start, producer, receive_start, receiver])
    return dict(last=receiver, timeline=timeline)


def evaluate(cohort, spec):
    settings = []
    for budget, capacity, rate in product(spec["tolerance_keys"], spec["payload_capacity_bytes"],
                                          spec["service_profiles"]):
        choices = [tuple(row["policies"][budget]["prefix"]["choices"]) for row in cohort]
        counts = [sum(PAYLOAD[code] for code in row) for row in choices]
        assert all(size == record["policies"][budget]["prefix"]["payload"]
                   for size, record in zip(counts, cohort, strict=True))
        fixed = {name: schedule(choices, capacity, rate, (name,) * len(cohort)) for name in MODES}
        oracle = None
        for modes in product(("exact", "refund"), repeat=len(cohort)):
            replay = schedule(choices, capacity, rate, modes)
            if oracle is None or replay["last"] < oracle["last"]:
                oracle = dict(modes=modes, **replay)
        settings.append(dict(budget=budget, capacity=capacity, rate=rate, fixed=fixed, oracle=oracle))
    return dict(keys=[row["labels"] for row in cohort], fixture=cohort[0]["fixture"], settings=settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    groups = cohorts(source_rows(spec), spec["cohort_size"])
    result = [evaluate(group, spec) for group in groups]
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), cohorts=result)
    (args.output / "summary.json.gz").write_bytes(gzip.compress(
        json.dumps(report, separators=(",", ":")).encode() + b"\n", mtime=0))
    print("Composed late-vector admission on", len(result), "cohorts", flush=True)


if __name__ == "__main__":
    main()
