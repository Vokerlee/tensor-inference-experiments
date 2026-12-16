"""Check receiver-buffer admission via independent prefix-release indexing."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/ltx-late-vector-admission-20261216/protocol.json"
PAYLOAD_WIDTHS = {0: 65, 1: 129, 2: 256}
FULL = 1792
FIXED = ("exact", "static", "refund", "announced")


def prior_rows(spec):
    for key in ("numerical_protocol", "numerical_evidence"):
        payload = (ROOT / spec[key]).read_bytes()
        assert sha256(payload).hexdigest() == spec[f"{key}_sha256"]
    with zipfile.ZipFile(ROOT / spec["numerical_evidence"]) as archive:
        assert archive.read("protocol.txt").decode().strip() == spec["numerical_protocol_sha256"]
        prior = json.loads(archive.read("audit.json"))
        assert prior["cases"] == 960 and prior["corruptions_rejected"] == 2
        return [json.loads(line) for line in archive.read("cases.jsonl").splitlines()]


def regroup(records, limit):
    grouped = defaultdict(list)
    for record in records:
        label = (*record["labels"][:3], record["fixture"])
        if not grouped[label] or len(grouped[label][-1]) == limit:
            grouped[label].append([])
        grouped[label][-1].append(record)
    return [chunk for archive in grouped.values() for chunk in archive]


def options(cohort, budget, rate):
    delivery, processing, e4, e8, d4, d8 = rate
    result = []
    for row in cohort:
        observed = row["policies"][budget]["prefix"]
        modes = observed["choices"]
        sizes = Counter(modes)
        assert len(modes) == 7
        amount = sum(PAYLOAD_WIDTHS[code] * frequency for code, frequency in sizes.items())
        assert amount == observed["payload"] and observed["observed_rms"] * int(budget) <= 1
        producer = 8 * delivery + sizes[0] * e4 + sizes[1] * e8
        vector = 8 * processing + sizes[0] * d4 + sizes[1] * d8 + 1
        result.append({
            "exact": (FULL, FULL, 8 * delivery, 8 * processing + 1),
            "static": (FULL, FULL, producer, vector),
            "refund": (FULL, amount, producer, vector),
            "announced": (amount, amount, producer, vector)
        })
    return result


def graph(facts, capacity):
    arrivals, vector, allocation = [], [0], [0]
    producer = 0
    for request, retained, samples, replay in facts:
        assert request <= capacity
        threshold = allocation[-1] + request - capacity
        release_count = bisect_left(allocation, threshold)
        available = max(producer, vector[release_count])
        producer = available + samples
        receiving = max(producer, vector[-1])
        ended = receiving + replay
        vector.append(ended)
        allocation.append(allocation[-1] + retained)
        arrivals.append([available, producer, receiving, ended])
    return dict(last=vector[-1], timeline=arrivals)


def assess(cohort, record, spec, counts, metrics, witnesses):
    assert record["keys"] == [r["labels"] for r in cohort] and record["fixture"] == cohort[0]["fixture"]
    grid = product(spec["tolerance_keys"], spec["payload_capacity_bytes"], spec["service_profiles"])
    for item, (budget, capacity, rate) in zip(record["settings"], grid, strict=True):
        assert (item["budget"], item["capacity"], item["rate"]) == (budget, capacity, rate)
        profiles = options(cohort, budget, rate)
        fixed = {name: graph([row[name] for row in profiles], capacity) for name in FIXED}
        assert fixed == item["fixed"]
        reported = item["oracle"]
        choice = reported["modes"]
        assert len(choice) == len(cohort) and set(choice) <= {"exact", "refund"}
        assert graph([row[name] for row, name in zip(profiles, choice, strict=True)], capacity) == {
            key: reported[key] for key in ("last", "timeline")
        }
        lists = [tuple(dict.fromkeys((row["exact"], row["refund"]))) for row in profiles]
        optimum = min(graph(candidate, capacity)["last"] for candidate in product(*lists))
        assert optimum == reported["last"]
        exact, static, refund, announced = (fixed[name]["last"] for name in FIXED)
        assert announced <= refund <= static
        for accumulator in (counts, metrics[f"{budget}/{capacity}/" + ",".join(map(str, rate))]):
            accumulator["settings"] += 1
            accumulator["refund_beats_static"] += refund < static
            accumulator["refund_beats_exact"] += refund < exact
            accumulator["refund_loses_to_exact"] += refund > exact
            accumulator["announced_beats_refund"] += announced < refund
            accumulator["oracle_improves_both"] += optimum < min(refund, exact)
            accumulator["refund_saves_slots_vs_static"] += static - refund
        for name, gain in (("refund_vs_static", static - refund),
                           ("announced_vs_refund", refund - announced),
                           ("oracle_vs_both", min(refund, exact) - optimum)):
            if gain > witnesses.get(name, {}).get("gain", 0):
                witnesses[name] = dict(gain=gain, fixture=record["fixture"], keys=record["keys"],
                                       budget=budget, capacity=capacity, rate=rate,
                                       exact=exact, refunded=refund, static=static, announced=announced,
                                       oracle=optimum, oracle_modes=choice,
                                       payloads=[row["refund"][1] for row in profiles])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    prior = prior_rows(spec)
    groups = regroup(prior, spec["cohort_size"])
    counts, metrics, witnesses = Counter(), defaultdict(Counter), {}
    for cohort, record in zip(groups, report["cohorts"], strict=True):
        assess(cohort, record, spec, counts, metrics, witnesses)
    result = dict(counts=counts, settings=metrics, witnesses=witnesses,
                  rows=len(prior), cohorts=len(groups))
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "settings"}, sort_keys=True),
          flush=True)


if __name__ == "__main__":
    main()
