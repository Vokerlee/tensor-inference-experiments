"""Reconstruct resource checkpoints on periodic convolution pipelines."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from audit_conv_cohort_service import frozen_root, graph, rebuild_cohorts


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-periodic-cohort-service-20261216/protocol.json"


def frozen(spec, field):
    path = ROOT / spec[field]
    assert sha256(path.read_bytes()).hexdigest() == spec[f"{field}_sha256"]
    return path


def canonical(state, credit, sources, initiation):
    bank, transform, start, pending, matrix, link, receiver, inputs, outputs = state
    free = [max(value - bank, 0) for value in (transform, start + initiation, matrix, link, receiver)]
    prior_jobs = [max(0, value - bank) for value in pending]
    prior_inputs = [max(0, value - bank) for value in inputs]
    live_results = [(finish - bank, weight) for finish, weight in outputs if finish > bank]
    return (tuple(free), tuple([0] * (credit - len(prior_jobs)) + prior_jobs),
            tuple([0] * (sources - len(prior_inputs)) + prior_inputs), tuple(live_results))


def cycle_verify(sequence, limits, rate, row):
    length = len(sequence)
    n = len(row["endpoints"])
    indices = set(range(length, length * n + 1, length))
    timeline, states = graph(sequence * n, limits, rate, capture=indices)
    assert [timeline[index - 1][-1] for index in sorted(indices)] == row["endpoints"]
    _, interval, credit, matrix, prep, inverse = rate
    lower_bound = max(
        length * 16,
        sum(prep for name, _ in sequence if name == "winograd"),
        sum(len(plan["jobs"]) * interval for _, plan in sequence),
        sum(sum(plan["duration"]) * matrix for _, plan in sequence),
        sum(len(plan["targets"]) * 2 for _, plan in sequence),
        sum(4 + (inverse if name == "winograd" else 0) for name, _ in sequence)
    )
    assert row["lower"] == lower_bound
    seen = {}
    for step, index in enumerate(sorted(indices), 1):
        state = states[index]
        signature = canonical(state, credit, limits[0], interval)
        if signature in seen:
            first, previous = seen[signature]
            shift = state[0] - previous[0]
            assert shift == state[6] - previous[6]
            assert (first, step, shift) == (row["start"], row["end"], row["drift"])
            assert n == step and shift >= (step - first) * lower_bound
            return Fraction(shift, step - first)
        seen[signature] = step, state
    assert row["start"] is None and row["end"] is None and row["drift"] is None
    return None


def audit(report, previous, tiles, source, spec):
    counts, witness = Counter(), None
    groups = rebuild_cohorts(tiles, source["cohort_size"])
    for row, original, group in zip(report["cohorts"], previous["cohorts"], groups, strict=True):
        assert row["keys"] == original["keys"] == [item["key"] for item in group]
        assert row["family"] == original["family"] == group[0]["family"]
        for condition, fixed in zip(row["rows"], original["tested"], strict=True):
            limits, rate = condition["limits"], condition["rate"]
            assert limits == fixed["limits"] and rate == fixed["rate"]
            policies = condition["policies"]
            targets = dict(isolated=fixed["result"]["greedy"]["modes"], finite=fixed["result"]["exact"]["modes"])
            targets.update({mode: [mode] * len(group) for mode in source["choices"]})
            assert set(policies) == set(targets)
            answers = {}
            cache = {}
            for name, option in policies.items():
                assert targets[name] == option["modes"]
                sequence = tuple(option["modes"])
                if sequence not in cache:
                    concrete = [(mode, item["plans"][mode]) for item, mode in zip(group, sequence, strict=True)]
                    cache[sequence] = cycle_verify(concrete, limits, rate, option), option
                result, other = cache[sequence]
                assert option == other
                answers[name] = result
                counts["policy_settings"] += 1
                if result is None:
                    assert len(option["endpoints"]) == spec["max_periods"]
                    counts["unresolved"] += 1
                    continue
                counts["multi_period_cycle"] += option["end"] - option["start"] > 1
                counts["hits_aggregate_work_bound"] += result == option["lower"]
                counts["max_periods_to_certificate"] = max(counts["max_periods_to_certificate"], option["end"])
            counts["settings"] += 1
            if any(answer is None for answer in answers.values()):
                continue
            best = min(answers.values())
            chosen = [name for name, value in answers.items() if value == best]
            gap = answers["finite"] - best
            counts["finite_worse_than_periodic_candidate"] += gap > 0
            counts["isolated_worse_than_periodic_candidate"] += answers["isolated"] > best
            counts["winograd_is_periodic_best"] += "winograd" in chosen
            counts["periodic_mixture_beats_pure"] += best < min(answers[mode] for mode in source["choices"])
            if gap and (witness is None or gap > Fraction(witness["gap"])):
                witness = dict(gap=str(gap), keys=row["keys"], family=row["family"], limits=limits,
                               rate=rate, periods={key: str(value) for key, value in answers.items()},
                               best=chosen, finite=policies["finite"]["modes"])
    return dict(counts=dict(counts), witness=witness)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    source = json.loads(frozen(spec, "cohort_protocol").read_text())
    with zipfile.ZipFile(frozen(spec, "cohort_evidence")) as archive:
        old = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert old["protocol_sha256"] == spec["cohort_protocol_sha256"]
    checked = audit(report, old, frozen_root(source), source, spec)
    (args.directory / "audit.json").write_text(json.dumps(checked, indent=2, sort_keys=True) + "\n")
    print(json.dumps(checked, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
