"""Choose a lossless Winograd issue width using only ready guard bits."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import gzip
import io
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from conv_causal_width import PROTOCOL as GUARD_PROTOCOL
from conv_causal_width import eligible_masks, observer_cost, schedule
from conv_credit_cycle_bound import encode
from conv_fused_contrast import READOUTS, live_planes
from conv_receiver_schedule import ROOT, frozen, inputs as schedule_inputs
from conv_supported_release_service import plane_order
from conv_timed_mask_search import timed_packets


PROTOCOL = ROOT / "data/conv-budgeted-width-dispatch-20261216/protocol.json"
LIVE = tuple(j for j in plane_order("site_first") if j in live_planes(READOUTS["horizontal"]))


def inputs():
    dispatch = json.loads(PROTOCOL.read_bytes())
    guard = json.loads(frozen(GUARD_PROTOCOL.relative_to(ROOT), dispatch["guard_protocol_sha256"]))
    payload = frozen(dispatch["guard_evidence"], dispatch["guard_evidence_sha256"])
    with ZipFile(io.BytesIO(payload)) as archive:
        observed = json.loads(gzip.decompress(archive.read("summary.json.gz")))
        verified = json.loads(archive.read("audit.json"))
    spec, link, rates, cohorts = schedule_inputs()
    by_id = {(tuple(row["key"]), row["family"], row["channels"]): row for row in observed["captures"]}
    groups = {(cohort, channels): [by_id[tuple(row["key"]), row["family"], channels] for row in group]
              for (cohort, group), channels in product(cohorts.items(), dispatch["channels"])}
    return dispatch, guard, spec, link, rates, groups, verified


def settings(dispatch, guard, rates, groups):
    for (cohort, channels), group in groups.items():
        for ri, mode, evidence in product(guard["rate_ids"], guard["placements"], dispatch["guards"]):
            setup = dict(cohort=cohort, channels=channels, rate=rates[ri], rate_id=ri, mode=mode,
                         policy=evidence, result_bytes=guard["result_bytes"])
            selectors = list(dispatch["selectors"])
            if (channels, evidence) == (dispatch["local_oracle"]["channels"], dispatch["local_oracle"]["guard"]):
                selectors.append("local_oracle")
            for selector in selectors:
                yield setup, selector, group


def work_floor(count, rate, mode, ticks):
    latency, interval, slots, issue, _, _ = rate
    issue_count = 2 * len(LIVE) - count
    returns = 24 if mode == "external" else 4
    return max(issue * issue_count, Fraction(latency * count, slots), count * interval,
               ticks * (issue_count + returns))


def quota_mask(allowed, rate, mode, ticks):
    quota = min(range(len(LIVE) + 1), key=lambda m: (work_floor(m, rate, mode, ticks), m))
    n = len(allowed)
    wanted = min(n, quota)
    accumulator = n // 2
    selected = []
    for plane in LIVE:
        if plane not in allowed:
            continue
        accumulator += wanted
        if accumulator >= n:
            accumulator -= n
            selected.append(plane)
    assert len(selected) == wanted
    return sorted(selected)


@dataclass(frozen=True)
class LocalClock:
    matrix: int = 0
    launch: int | None = None
    feed: int | None = None
    commits: tuple = ()


def packet(clock, duration, rate, ticks):
    matrix, launch, feed, commits = clock.matrix, clock.launch, clock.feed, clock.commits
    latency, interval, slots, issue, _, _ = rate
    if duration == 1:
        ready = []
        if launch is not None:
            ready.append(launch + interval)
        if len(commits) >= slots:
            ready.append(commits[-slots])
        launch = max(ready) if ready else None
        settle = max(matrix, launch + latency) if launch is not None else matrix
        commits = (*commits[-(slots - 1):], settle) if slots > 1 else (settle,)
    for _ in range(duration):
        if commits:
            feed = max(commits[-1], feed) + ticks if feed is not None else commits[-1] + ticks
            matrix = max(matrix, feed)
        matrix += issue
    return LocalClock(matrix, launch, feed, commits)


def greedy_mask(allowed, rate, ticks):
    clock = LocalClock()
    chosen = []
    for plane in LIVE:
        wide = packet(clock, 2, rate, ticks)
        if plane in allowed:
            narrow = packet(clock, 1, rate, ticks)
            if narrow.matrix < wide.matrix:
                chosen.append(plane)
                clock = narrow
                continue
        clock = wide
    return sorted(chosen)


@lru_cache(maxsize=256)
def local_oracle(allowed, rate, mode, ticks):
    best = None
    for use in product((False, True), repeat=len(allowed)):
        chosen = tuple(p for p, take in zip(allowed, use, strict=True) if take)
        selected = set(chosen)
        durations = [1 if p in selected else 2 for p in LIVE]
        local_time = timed_packets(durations, rate, ticks)
        score = (max(local_time, work_floor(len(chosen), rate, mode, ticks)), len(chosen), chosen)
        if best is None or score < best:
            best = score
    return list(best[2])


def choose(selector, allowed, setup, ticks):
    if selector == "quota":
        return quota_mask(allowed, setup["rate"], setup["mode"], ticks)
    if selector == "greedy":
        return greedy_mask(allowed, setup["rate"], ticks)
    assert selector == "local_oracle"
    return local_oracle(tuple(allowed), setup["rate"], setup["mode"], ticks)


def anchored_matrix_time(durations, rate, ticks, lhs_slots):
    """Relax everything outside the tile, while anchoring launches to ready."""
    latency, interval, slots, issue, _, _ = rate
    launches, commits, starts = [], [], []
    matrix = feed = 0
    for duration in durations:
        if duration == 1:
            after_launch = launches[-1] + interval if launches else 0
            credit = commits[-slots] if len(commits) >= slots else 0
            start = max(after_launch, credit)
            launches.append(start)
            commits.append(max(matrix, start + latency))
        for _ in range(duration):
            credit = starts[-lhs_slots] if len(starts) >= lhs_slots else 0
            feed = max(feed, credit, commits[-1] if commits else 0) + ticks
            start = max(matrix, feed)
            starts.append(start)
            matrix = start + issue
    return matrix


@lru_cache(maxsize=256)
def earliest_tile(allowed, rate, ticks, lhs_slots):
    best = None
    for use in product((False, True), repeat=len(allowed)):
        mask = tuple(p for p, narrow in zip(allowed, use, strict=True) if narrow)
        chosen = set(mask)
        durations = [1 if j in chosen else 2 for j in LIVE]
        score = anchored_matrix_time(durations, rate, ticks, lhs_slots), mask
        if best is None or score < best:
            best = score
    return best


def source_lease_bound(setup, allowed, spec, link, guard):
    early, late = observer_cost(setup["policy"], setup["channels"], guard)
    before = 32 + max(setup["rate"][4], early) + late
    records = [earliest_tile(tuple(mask), setup["rate"], spec["token_ticks"], link["lhs_slots"])
               for mask in allowed]
    lower = Fraction(sum(before + span for span, _ in records), link["raw_slots"])
    return dict(frontend=before, minima=records, lower=encode(lower))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arg = parser.parse_args()
    dispatch, guard, spec, link, rates, groups, _ = inputs()
    timed, lease_bounds = [], {}
    for setup, selector, group in settings(dispatch, guard, rates, groups):
        allowed = eligible_masks(setup, group, guard)
        masks = [choose(selector, planes, setup, spec["token_ticks"]) for planes in allowed]
        result = schedule(setup, group, spec, link, guard, masks=masks, selector_ticks=dispatch["selector_ticks"][selector])
        timed.append(dict(selector=selector, allowed=allowed, **result))
        if setup["channels"] == 256 and setup["policy"] == "peak" and setup["rate_id"] == 1:
            key = tuple(setup["cohort"])
            if key not in lease_bounds:
                lease_bounds[key] = dict(setup=setup, allowed=allowed,
                                         **source_lease_bound(setup, allowed, spec, link, guard))
    arg.output.mkdir(parents=True, exist_ok=False)
    output = dict(timed=timed, source_lease_bounds=list(lease_bounds.values()))
    (arg.output / "summary.json.gz").write_bytes(gzip.compress(json.dumps(output, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"programs": len(timed)}), flush=True)


if __name__ == "__main__":
    main()
