"""Screen an alternate tensor route with unavoidable service and live-state bounds."""

import argparse
import gzip
from itertools import product
import json
from pathlib import Path

from array_evidence_audit import digest
from grn_aligned_tail import HEAD, HEAD_BYTES, ISSUE, LINE, WIDE_PAIR
from grn_shared_producer_service import LANES
from wan_port_separated_readiness import CHUNK, PARTS, PortCalendar, Scenario, evaluate
from wan_subframe_last_read import RESULT_PORT, SCRATCH


ROOT = Path(__file__).resolve().parents[1] / "reports/statistics"
GRN = ROOT / "2026-12-20-grn-aligned-tail/result.json.gz"
LTX = ROOT / "2026-12-20-ltx-causal-mask-observer/result.json"
SANA = ROOT / "2026-12-20-sana-joint-skip-feedback/service.json"
WINDOW = ROOT / "2026-12-20-sana-skip-prefix-window/timing.json"
WAN = ROOT / "2026-12-20-wan-port-readiness/result.json.gz"


def bound(released_work):
    """Serial completion lower bound with releases and arbitrary interleaving."""
    end = 0
    for released, duration in sorted(released_work):
        end = max(end, released) + duration
    return end


def classify(limit, floor, witness):
    if floor > limit:
        assert witness is None or witness > limit
        return "exclude"
    if witness is not None and witness <= limit:
        return "witness"
    return "abstain"


def calibration_grn():
    rows = json.loads(gzip.decompress(GRN.read_bytes()))["blocks"]
    one = HEAD // LANES + 4 * ISSUE + (2 * HEAD_BYTES + WIDE_PAIR) // LINE
    result = []
    for block in rows:
        for case in block["cases"]:
            if not case["charge"] or case["copied"] or case["plan"] not in (["wide"], ["wide", "wide"]):
                continue
            window = {2: 73, 8: 19}[case["roots"]]
            count = len(case["plan"])
            work = [(0, one + case["switch"]), *((0, one) for _ in range(count - 1))]
            floor = bound(work)
            actual = sum(kind == "fp32+fp32" for kind in case["committed"]) == count
            decision = classify(window, floor, None)
            assert decision != "exclude" or not actual
            result.append(dict(block=block["block"], switch=case["switch"], commits=count, window=window,
                               floor=floor, screen=decision, oracle=actual))
    return result


def calibration_ltx():
    records = json.loads(LTX.read_bytes())
    outcomes = []
    for pair in records["studies"]:
        for label in ("training", "holdout"):
            row = pair[label]
            profile = row["experiment"]
            outcomes.append(dict(cut=row["cut"], resolution=row["resolution"],
                                 same_write_future="exclude",
                                 reason="receiver observation depends on this irreversible write",
                                 local_exact_fallback_floor=8 * 256,
                                 local_exact_fallback_capacity=1536,
                                 local_exact_fallback=classify(1536, 8 * 256, None),
                                 early_score="abstain",
                                 evidence=profile["outcomes"]["weighted"]["paid"]["receiver_fail"]))
    return outcomes


def holdout_sana():
    records = json.loads(SANA.read_bytes())["cases"]
    windows = json.loads(WINDOW.read_bytes())["profiles"]
    expected = records[0]["original_skip_peak"]
    out = []
    for profile in windows.values():
        assert profile["min_after_landing"] >= 0
    for selector in (0, 1):
        raw = next(item for item in records[1:] if item["selector"] == selector and item["placement"] == "raw")
        late = next(item for item in records[1:] if item["selector"] == selector and item["placement"] == "late")
        prep = next(item for item in records[1:] if item["selector"] == selector and item["placement"] == "optimistic")
        # This objective is peak backing, not settled or result SRAM.
        # The same initial skip writer is compulsory on a late route.
        floor = expected
        goal = expected - 1
        decision = classify(goal, floor, None)
        assert late["original_skip_peak"] >= floor
        out.append(dict(selector=selector, window_min=min(p["min_after_landing"] for p in windows.values()),
                        backing_goal=goal, backing_floor=floor, screen=decision,
                        original_peak=late["original_skip_peak"], settled=late["settled_skip_bytes"],
                        raw_final=raw["final"], late_final=late["final"], free_placement_oracle=prep["final"],
                        timing="abstain"))
    return out


def quiet_read(model, start, duration):
    if duration and model.shared:
        for write, finish in zip(model.arrivals, model.completions, strict=True):
            if start < finish and write < start + duration:
                start = finish
    return start


def lower_calendar(model, include_feedback=False):
    """Relax interference between contractions, retaining fixed ingress."""
    earliest = []
    total = []
    for i, job in enumerate(model.jobs):
        parents = max((earliest[p][-1] for p in job.parents), default=0)
        size = model.sizes[i]
        endpoints = [parents]
        parent_read = sum(model.jobs[p].bytes_out for p in job.parents)
        first_release = None
        for end in range(1, size+1):
            if job.frames:
                release = max(model.completions[frame * PARTS + end - 1] for frame in job.frames)
            else:
                release = parents
            if first_release is None:
                first_release = max(parents, release)
            if model.split or end == size:
                options = []
                for start in range(end) if model.split else (0,):
                    read = model.source_read_ticks(job, start, end)
                    elapsed = job.math_ticks * (end - start) // size
                    if include_feedback:
                        feedback = job.bytes_out + (job.bytes_out if start else parent_read)
                        elapsed += feedback // RESULT_PORT
                    start_at = quiet_read(model, max(release, endpoints[start]), read)
                    options.append(start_at + read + elapsed)
                endpoints.append(min(options))
            else:
                endpoints.append(float("inf"))
            # Each serial unit cannot execute before its source is ready.
            # Use minimum work over any permitted aggregation containing it.
            piece = job.math_ticks // size + model.source_read_ticks(job, end-1, end)
            total.append((max(parents, release), piece))
        if include_feedback:
            total.extend(((first_release, parent_read // RESULT_PORT),
                          (max(parents, release), job.bytes_out // RESULT_PORT)))
        earliest.append([min(endpoints[end:]) for end in range(1, size+1)])
    gate = max(bound(total), max(nodes[-1] for nodes in earliest), model.completions[-1])
    live = []
    for n, tick in enumerate(model.arrivals):
        forced = SCRATCH + sum(CHUNK for pos in range(n + 1)
                              if any(earliest[i][pos % PARTS] >= tick
                                     for i in model.readers[pos // PARTS]))
        live.append(forced)
    return dict(finish=gate, capacity=max(live))


def greedy(model):
    """Construct one legal calendar without backtracking or using a final trace."""
    done = (0,) * len(model.jobs)
    time = 0
    prev = {}
    while done != model.sizes:
        candidates = list(model.dispatches(done, time))
        if not candidates:
            return dict(feasible=False)
        after, event = min(candidates, key=lambda pair: (pair[1][2], pair[1][3]))
        prev[after] = done, event
        done, time = after, event[2]
    return model.audit_path(done, prev, len(prev) + 1)


def oracle_wan(archived, scenario):
    if archived["capacity_floor"]["peak"] > scenario.capacity:
        return None
    if archived["result"]["peak"] <= scenario.capacity:
        return archived["result"]["finish"]
    return evaluate(archived["route"], scenario, archived["split"], archived["shared"])["finish"]



def prefer_alternative(candidates, capacity, lower_key):
    baseline, alternate = {}, {}
    for family, shared in ((baseline, True), (alternate, False)):
        live = [candidates[shared, split] for split in (False, True)]
        family["floor"] = min((row[lower_key]["finish"] for row in live
                               if row[lower_key]["capacity"] <= capacity), default=float("inf"))
        family["witness"] = min((row["witness"] for row in live if row["witness"] is not None),
                                default=float("inf"))
    if alternate["floor"] == float("inf") or alternate["floor"] >= baseline["witness"]:
        return "exclude"
    if alternate["witness"] < baseline["floor"]:
        return "witness"
    return "abstain"


def holdout_wan():
    archived = json.loads(gzip.decompress(WAN.read_bytes()))["cases"]
    cases = []
    for route, separation, cap in product(("direct", "winograd"), (48, 128), (12, 14, 16)):
        scenario = Scenario(640, separation, cap * 1024, 128)
        group = [r for r in archived if r["route"] == route and r["scenario"]["separation"] == separation]
        candidates = {}
        # The baseline compiler may use either whole or partial tasks.
        # Only the physical source-read port distinguishes the two families.
        for shared, split in product((True, False), (False, True)):
            model = PortCalendar(route, scenario, split, shared)
            lower = lower_calendar(model)
            refined = lower_calendar(model, include_feedback=True)
            solution = greedy(model)
            model.live.cache_clear()
            candidates[shared, split] = dict(lower=lower, refined=refined, witness=solution.get("finish"))
        initial = prefer_alternative(candidates, scenario.capacity, "lower")
        status = prefer_alternative(candidates, scenario.capacity, "refined") if initial == "abstain" else initial
        # Archive access for the exact labels follows the frozen forecasts.
        reference = {(r["shared"], r["split"]): oracle_wan(r, scenario) for r in group}
        for key, candidate in candidates.items():
            time = reference[key]
            if time is not None:
                for estimate in ("lower", "refined"):
                    assert candidate[estimate]["capacity"] <= scenario.capacity
                    assert candidate[estimate]["finish"] <= time
            if candidate["witness"] is not None:
                assert time is not None and time <= candidate["witness"]
        exact_base = min((v for (shared, _), v in reference.items() if shared and v is not None), default=None)
        exact_alt = min((v for (shared, _), v in reference.items() if not shared and v is not None), default=None)
        improves = exact_alt is not None and (exact_base is None or exact_alt < exact_base)
        assert status == "abstain" or (status == "witness") == improves
        cases.append(dict(route=route, separation=separation, capacity=scenario.capacity,
                          initial=initial, screen=status, exact_base=exact_base, exact_alternative=exact_alt, improves=improves,
                          candidates=[dict(shared=s, split=p, **r) for (s, p), r in candidates.items()]))
        print(route, separation, cap, status, improves, flush=True)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = dict(inputs={p.parent.name + "/" + p.name: digest(p) for p in (GRN, LTX, SANA, WAN, WINDOW)},
                  grn=calibration_grn(), ltx=calibration_ltx(), sana=holdout_sana(), wan=holdout_wan())
    args.output.write_text(json.dumps(output, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
