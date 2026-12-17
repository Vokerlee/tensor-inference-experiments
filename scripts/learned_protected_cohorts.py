"""Use learned guarded row pairs to replay work-conserving matrix cohorts."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from learned_gemm_causal_scales import PROTOCOL, captured, compile_kernel, dot, tail_kernel
from learned_paired_prefix import sources
from ltx_resident_context_replay import ROOT, parent
from paired_prefix_bound import pair_energy, prefix_dyadic
from parametric_receiver_admission import budget_coefficients, covered
from protected_cohort_schedule import Profile, controls, resident_lower_bound, simulate


PARENT = ROOT / "reports/statistics/2026-12-17-paired-prefix-bound"
DIVISORS = (32, 64, 128)
RANGES = ((-1, 1), (-1, 0), (0, 1))
ARRIVALS = ("resident", "split", "shared")


def captured_pairs():
    past, checksum = parent(PARENT, "report.json.gz")
    protocol = PROTOCOL.read_bytes()
    weights, inputs, bias, _, source = captured(json.loads(protocol))
    assert len(inputs) == 48
    full = compile_kernel(weights, "lane")
    prefix = 2
    raw = sources(inputs, bias, full, tail_kernel(full, prefix), prefix, 22)
    reference = next(row for row in past["gemm"]["cases"] if row["prefix"] == prefix)
    cap = reference["spectral_window"]["upper"]
    pairs = []
    for inherited in reference["pairs"]:
        left, right = raw[inherited["left"]], raw[inherited["right"]]
        energy = pair_energy(left["reference"], right["reference"])
        assert tuple(inherited["energy"]["reference"]) == energy
        # Replace the first partial anchor by its real wide completion.
        anchor = pair_energy(left["reference"], right["anchor"])
        tail = (cap * dot(right["input"], right["input"]), 0, 0)
        error = (cap * dot(right["residual"], right["residual"]), 0, 0)
        assert tuple(inherited["protected_first"]["error_bound"]) == error
        actual = tuple(inherited["protected_first"]["exact_error"])
        verdicts = []
        for (low, high), div in product(RANGES, DIVISORS):
            exact = covered((budget_coefficients(energy, actual, div),), low, high)
            decision = prefix_dyadic(anchor, tail, error, div, low, high, 4, payload_bits=30)
            assert not decision or exact
            verdicts.append(dict(low=low, high=high, divisor=div, accepted=decision, oracle=exact))
        pairs.append(dict(left=inherited["left"], right=inherited["right"], pairing=inherited["pairing"],
                          anchor=anchor, reference=energy, tail_bound=tail, error_bound=error, verdicts=verdicts))
    assert len(pairs) == 48
    return dict(parent=checksum, protocol=sha256(protocol).hexdigest(),
                layer=source["layer"], selected=source["selected"], pairs=pairs)


def releases(pairs, arrival, lead=0):
    if arrival == "resident":
        return [(0,) * 48 for _ in range(2 * pairs)]
    # Eight words per tick. Split read/write ports can immediately read
    # a preceding write; the shared case reserves separate six-slot
    # write and read windows for each row.
    stride, latency = (6, 2) if arrival == "split" else (12, 7)
    return [tuple(max(0, row * stride + latency + i // 8 - lead) for i in range(48)) for row in range(2 * pairs)]


def brief(trace):
    return {key: value for key, value in trace.items() if key != "trace"}


def profile_cases(data, arrival, group, profile, lead=0):
    row_releases = releases(group, arrival, lead)
    baseline = simulate(row_releases, [False] * group, profile, priority="fifo", observe=False)
    assert baseline["matrix"] == resident_lower_bound(row_releases, profile.matrix_ticks)
    control = simulate(row_releases, [False] * group, profile)
    assert control["matrix"] == baseline["matrix"]
    settings = list(product(RANGES, DIVISORS))
    scenarios = []
    cache = {tuple([False] * group): control}
    for start in range(0, len(data["pairs"]), group):
        cohort = data["pairs"][start:start + group]
        for (low, high), k in settings:
            verdicts = [next(v for v in pair["verdicts"] if (v["low"], v["high"], v["divisor"]) == (low, high, k))
                        for pair in cohort]
            mask = tuple(v["accepted"] for v in verdicts)
            if mask not in cache:
                cache[mask] = simulate(row_releases, mask, profile)
            candidate = cache[mask]
            assert all(verdicts[index]["oracle"] for index in candidate["switches"])
            assert candidate["issues"] + len(candidate["switches"]) == baseline["issues"]
            scenarios.append(dict(cohort=start // group, low=low, high=high, divisor=k, admitted=list(mask),
                                  **brief(candidate)))
    return dict(arrivals=arrival, group=group, profile=profile.__dict__, baseline=brief(baseline),
                protected_wide=brief(control), scenarios=scenarios)


def compare(data):
    profiles = []
    for arrival, group, rate, ticks in product(ARRIVALS, (1, 2, 4, 8), (128, 512), (1, 4)):
        profile = Profile(matrix_ticks=ticks, observer_rate=rate)
        profiles.append(profile_cases(data, arrival, group, profile))
    assert len(profiles) == 48
    return profiles



def prefetch_study(data):
    profiles = []
    services = (
        ("fused", Profile()),
        ("separate-read", Profile(result_read_ticks=2)),
        ("shared-read-write", Profile(result_read_ticks=2, result_calendar="WWWR")),
    )
    for lead, group, (port, profile) in product((0, 1, 2, 4, 8, 12, 18, 24, 36, 48), (2, 4, 8), services):
        result = profile_cases(data, "split", group, profile, lead)
        release = releases(group, "split", lead)
        result["lead"] = lead
        result["port"] = port
        result["preloaded_bytes"] = sum(32 for row in release for at in row if at == 0)
        # Compare with the identical wide port profile at zero prefetch.
        cold = simulate(releases(group, "split"), [False] * group, profile, priority="fifo", observe=False)
        result["cold_wide_last"] = cold["last"]
        profiles.append(result)
    assert len(profiles) == 90
    return profiles


def capacity_envelopes():
    """Enumerate admission masks before treating a cohort footprint as safe."""
    records = []
    port_modes = (
        ("fused", Profile()),
        ("separate-read", Profile(result_read_ticks=2)),
        ("shared-read-write", Profile(result_read_ticks=2, result_calendar="WWWR")),
    )
    for size, setting, (port, profile) in product((2, 4, 8), (0, 4, 8, 12, 24, "resident"), port_modes):
        lead = 0 if setting == "resident" else setting
        arrival = "resident" if setting == "resident" else "split"
        row_releases = releases(size, arrival, lead)
        wide = simulate(row_releases, [False] * size, profile, priority="fifo", observe=False)
        metrics = ("last", "matrix", "argument_peak", "result_peak") if port == "fused" else (
            "last", "matrix", "argument_peak", "result_peak", "result_with_copy_peak")
        worst = {}
        endpoints = {}
        slower = 0
        for mask in product((False, True), repeat=size):
            replay = simulate(row_releases, mask, profile)
            slower += replay["last"] > wide["last"]
            for field in metrics:
                if field not in worst or replay[field] > worst[field]["value"]:
                    worst[field] = dict(value=replay[field], mask=list(mask))
                if not any(mask) or all(mask):
                    endpoints[field] = max(replay[field], endpoints.get(field, 0))
        assert worst["matrix"]["value"] <= wide["matrix"]
        assert worst["argument_peak"]["value"] <= 2 * size * 1536 + size * 260
        assert worst["result_peak"]["value"] <= 2 * size * 512
        records.append(dict(group=size, arrivals=arrival, lead=lead, port=port, masks=1 << size, wide=brief(wide),
                            slower=slower, worst=worst, endpoints=endpoints))
    assert len(records) == 54
    return records


def readiness_controls(data):
    """Distinguish a missing ready wide-half from observer latency."""
    limits = []
    port_modes = (
        ("fused", Profile()),
        ("separate-read", Profile(result_read_ticks=2)),
        ("shared-read-write", Profile(result_read_ticks=2, result_calendar="WWWR")),
    )
    for size, (port, profile) in product((2, 4, 8), port_modes):
        cold = releases(size, "split")
        ref = simulate(cold, [False] * size, profile, priority="fifo", observe=False)
        oracle = simulate(cold, [True] * size, profile, oracle=True)
        assert not oracle["switches"] and oracle["last"] == ref["last"]
        # Also sweep single-tick lead increments with the held-out
        # coefficient interval and measured guard rather than impose the
        # favorable all-admitted mask.
        source_verdicts = [next(v for v in pair["verdicts"]
                                if (v["low"], v["high"], v["divisor"]) == (0, 1, 64))["accepted"]
                           for pair in data["pairs"]]
        slots = []
        for lead in range(13):
            rows = releases(size, "split", lead)
            baseline = simulate(rows, [False] * size, profile, priority="fifo", observe=False)
            candidates = [simulate(rows, source_verdicts[i:i+size], profile)
                          for i in range(0, len(source_verdicts), size)]
            slots.append(dict(lead=lead, preloaded_bytes=sum(32 for row in rows for at in row if at == 0),
                              baseline=baseline["last"], raw_peak=baseline["raw_peak"],
                              finishes=[row["last"] for row in candidates],
                              arguments=[row["argument_peak"] for row in candidates],
                              results=[row.get("result_with_copy_peak", row["result_peak"]) for row in candidates]))
        limits.append(dict(group=size, port=port, cold_wide=brief(ref), cold_oracle=brief(oracle), leads=slots))
    return limits

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    data = captured_pairs()
    result = dict(controls=checks, source=data, profiles=compare(data), prefetch=prefetch_study(data), capacity_envelopes=capacity_envelopes(),
                  readiness=readiness_controls(data))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(result, allow_nan=False).encode(), mtime=0))
    print(f"Verified {checks} schedule controls and {len(result['profiles'])} learned cohort profiles.")


if __name__ == "__main__":
    main()
