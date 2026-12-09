"""Saved-geometry GLU residency screen, with small exact cache controls."""

import argparse
from array import array
from functools import lru_cache
import hashlib
from itertools import permutations
import json
from pathlib import Path
import sys

from experiment_evidence import source_provenance
from glu_residency import LINE, Trace, build_trace, simulate


ROOT = Path(__file__).resolve().parents[1]
PROFILE = "reports/statistics/2026-12-02-sana-causal-projection-risk/checks/pipeline-profile.json"
POLICIES = ("lru", "mru", "reuse_credit", "future_distance")


def tiny_optimum(events):
    """Independent exact one-line cache cost, unit read/write prices.

    Source0 is initially backed. Generated lines1/2 have one write, then reads.
    A written line may bypass; dirty dead lines need not be written back.
    """
    @lru_cache(None)
    def solve(index, cached, backing):
        if index == len(events):
            return 0
        event = events[index]
        item = abs(event) - 1
        later = {abs(value) - 1 for value in events[index + 1:]}
        if event > 0:
            if cached == item:
                return solve(index + 1, cached if item in later else -1, backing)
            if not (backing & (1 << item)):
                return 10**9
            service = 1
        else:
            service = 0
        if item not in later:
            return service + solve(index + 1, cached, backing)
        bypass = int(event < 0)
        alternatives = [service + bypass + solve(index + 1, cached, backing | ((1 << item) if bypass else 0))]
        eviction = int(cached >= 0 and not (backing & (1 << cached)) and cached in later)
        new_backing = backing | ((1 << cached) if eviction else 0)
        alternatives.append(service + eviction + solve(index + 1, item, new_backing))
        return min(alternatives)

    return solve(0, -1, 1)


def small_controls():
    records = []
    fixtures = ((1, -2, 1, 1, 2),)
    for events in fixtures:
        trace = Trace(array("i", events), bytes((0, 1)), (("fixture", 0, len(events)),),
                      1, 128, 64, 16, 1, {})
        for capacity in (0, 1, 2):
            for policy in POLICIES:
                result = simulate(trace, policy, capacity)
                expected = (4, 1) if capacity == 0 else (1, 0) if capacity == 2 else (
                    (2, 1) if policy in ("reuse_credit", "future_distance") else (3, 1)
                )
                assert (result["general_read_bytes"] // LINE,
                        result["general_write_bytes"] // LINE) == expected
                records.append(dict(kind="fixture", events=list(events), capacity=capacity,
                                    policy=policy, reads=expected[0], writes=expected[1]))
    # Complete tiny legal traces; minimum cache misses is not a dirty-I/O proof.
    for events in sorted(set(permutations((1, 1, -2, 2, -3, 3)))):
        if events.index(-2) > events.index(2) or events.index(-3) > events.index(3):
            continue
        optimum = tiny_optimum(events)
        trace = Trace(array("i", events), bytes((0, 1, 1)), (("tiny", 0, len(events)),),
                      1, 128, 128, 16, 1, {})
        costs = {}
        for policy in POLICIES:
            result = simulate(trace, policy, 1)
            cost = (result["general_read_bytes"] + result["general_write_bytes"]) // LINE
            assert cost >= optimum
            costs[policy] = cost
        records.append(dict(kind="exhaustive", events=list(events), capacity=1,
                            optimum=optimum, costs=costs))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, "glu_residency.py",
                                          "experiment_evidence.py", "array_evidence_audit.py"))
    raw = (ROOT / PROFILE).read_bytes()
    profile = json.loads(raw)
    matrices = profile["components"]["denoiser"]["matrix_shapes"]
    expand = [item for item in matrices if item["name"].endswith(".ff.conv_inverted")]
    project = [item for item in matrices if item["name"].endswith(".ff.conv_point")]
    assert len(expand) == len(project) == 28
    assert all((item["M"], item["K"], item["N"]) == (1024, 1152, 5760) for item in expand)
    assert all((item["M"], item["K"], item["N"]) == (1024, 2880, 1152) for item in project)
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    tests = small_controls()
    report = dict(status="running", **provenance, input_sha256={PROFILE: hashlib.sha256(raw).hexdigest()},
                  small_controls=tests, cases=[], scope=__doc__,
                  limitations=[
                      "One declared serialized producer/consumer schedule; not optimal fusion or actual bank service",
                      "General memory is on-chip; no measured energy or target cycle model",
                      "Every mode retains BF16K128/N128 matrix geometry and fixed FP32 returns",
                      "Storage width and POT metadata are representation scenarios, not measured neural quality",
                      "Replacement uses explicit liveness hints; future-distance is not a dirty-I/O energy oracle",
                      "Quantization, decode, SiLU/DW, coefficient layout and controller service cost remain unpriced",
                  ])
    for rows, width in ((64, 8), (1024, 32)):
        for bits in (16, 8, 6, 4):
            trace = build_trace(rows, width, bits=bits)
            encoded = array("i", trace.events)
            if sys.byteorder != "little":
                encoded.byteswap()
            record = dict(rows=rows, spatial_width=width, bits=bits,
                          event_count=len(trace.events), objects=len(trace.kinds),
                          event_sha256=hashlib.sha256(encoded.tobytes()).hexdigest(),
                          kind_sha256=hashlib.sha256(trace.kinds).hexdigest(),
                          cache_lines=trace.cache_lines, reservations=trace.reservations,
                          encoded_code_lines=trace.kinds.count(1), scale_lines=trace.kinds.count(2),
                          source_lines=trace.kinds.count(0), policies=[])
            for policy in POLICIES:
                record["policies"].append(simulate(trace, policy))
            for name, capacity in (("no_cache", 0), ("unbounded", len(trace.kinds))):
                result = simulate(trace, "lru", capacity)
                result["policy"] = name
                record["policies"].append(result)
            low, high = record["policies"][-2:]
            assert high["general_read_bytes"] == record["source_lines"] * LINE
            assert high["general_write_bytes"] == 0
            assert low["general_read_bytes"] == LINE * (
                45 * record["source_lines"] + 9 * (record["encoded_code_lines"] + record["scale_lines"]))
            record["fixed_matrix_vectors"] = rows * (45 * 9 + 23 * 9)
            record["fixed_lhs_capacity_bytes"] = 256 * record["fixed_matrix_vectors"]
            record["fixed_fp32_return_capacity_bytes"] = 512 * record["fixed_matrix_vectors"]
            report["cases"].append(record)
            (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(dict(rows=rows, bits=bits, cache_lines=trace.cache_lines,
                                  traffic={item["policy"]: item["general_read_bytes"] + item["general_write_bytes"]
                                           for item in record["policies"]})), flush=True)
    report["status"] = "complete"
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(status="complete", cases=len(report["cases"]), small_controls=len(tests))), flush=True)


if __name__ == "__main__":
    main()
