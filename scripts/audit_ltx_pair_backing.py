"""Schedule exact fallback ownership at a matched convolution result cut."""

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
from hashlib import sha256
from heapq import heappop, heappush
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from audit_ltx_fused_pair_producer import study
from audit_ltx_paired_format_commit import FORMATS, ceil_div


PARENT = Path("reports/statistics/2026-12-17-ltx-fused-pair-producer")
PATCH_DIVISORS = {"patch": 4, "patch-eighth": 8, "patch-sixteenth": 16}
HOLD = ("wide", *PATCH_DIVISORS, "replay")
PUBLICATION = ("copy", "promote", "select", "unified", "copy-calendar")


@dataclass(frozen=True)
class Profile:
    arithmetic: int
    link: int
    slack_panels: int
    scratch: int

    def duration(self, operations, data):
        return max(ceil_div(operations, self.arithmetic), ceil_div(data, self.link))+1


@dataclass(frozen=True)
class PairStorage:
    width: int
    packed: int
    wide: int
    original_ops: int
    replay_bytes: int


def sizes(width, bits, route):
    direct = route == "direct-im2col"
    packed = 2*(ceil_div(width*bits, 8)+4)
    return PairStorage(width, packed, 8*width, (2 if direct else 6)*width, (8 if direct else 16)*width)


def patch_limit(size, per_lanes):
    # Emit the already available ordinary wide pair on an overflow.
    # The true escape count is a late input.
    return ceil_div(2*size.width, 4)+4*(2*size.width//per_lanes)


def plan_attempt(size, profile, backing, publication):
    n = size.width
    if backing == "wide":
        backing_cap = size.wide
        prepare_ops = size.original_ops
        recovery_ops = recovery_bytes = 0
    elif backing in PATCH_DIVISORS:
        backing_cap = patch_limit(size, PATCH_DIVISORS[backing])
        prepare_ops = size.original_ops+4*n
        recovery_ops, recovery_bytes = 4*n, 2*size.wide+backing_cap
    else:
        backing_cap = size.replay_bytes
        prepare_ops = 0
        recovery_ops, recovery_bytes = size.original_ops, size.wide+size.replay_bytes
    hold = size.wide+size.packed+backing_cap
    # The producer's ephemeral row scratch is separate. The ledger prices a
    # write and a read of the held fused pair, plus the narrow and backing writes.
    common_ops = 12*n+prepare_ops
    common_bytes = 2*size.wide+size.packed
    copy_bytes = 2*size.packed if publication in ("copy", "copy-calendar") else 0
    observation = profile.duration(common_ops, common_bytes+backing_cap)
    success = profile.duration(0, copy_bytes)
    failure = profile.duration(recovery_ops, recovery_bytes)
    overflow = profile.duration(prepare_ops, size.wide) if backing in PATCH_DIVISORS else 0
    duration = max(observation+max(success, failure), overflow)
    return (hold, backing_cap, common_ops, common_bytes, copy_bytes,
            recovery_ops, recovery_bytes-backing_cap if backing in PATCH_DIVISORS else recovery_bytes,
            duration, prepare_ops)


def copy_releases_slot(profile, live, hold, packed, finish, arrival, due, spacing, last, worst):
    """Use known release geometry and live leases, without future result labels."""
    done = finish+profile.duration(0, 2*packed)
    if done > due:
        return False
    slack = due-arrival
    for next_arrival in range(arrival+spacing, min(last+1, due), spacing):
        if next_arrival < done or worst > slack:
            continue
        occupied = sum(byte_count for until, byte_count in live if until > next_arrival)
        if occupied+hold <= profile.scratch < occupied+hold+packed:
            return True
    return False


def schedule(evidence, size, profile, backing, publication):
    """Use a worst-branch reservation before reading each current verdict."""
    (hold, backing_cap, common_ops, common_bytes, copy_bytes, recovery_ops,
     recovery_bytes, worst, prepare_ops) = plan_attempt(size, profile, backing, publication)
    panels = ceil_div(size.width, 128)
    slack = profile.slack_panels*panels
    # One wide consumer slot for each potentially live result, even if an
    # observed narrow result eventually needs fewer bytes or is promoted.
    final_cap = size.wide*min(len(evidence), ceil_div(slack, 2*panels))
    producer_scratch = size.replay_bytes+2*size.wide
    assert profile.scratch+final_cap+producer_scratch <= 2**21
    live = []
    occupied = next_free = 0
    stats = Counter(final_cap=final_cap, producer_scratch=producer_scratch)
    events = []
    for pair_number, result in enumerate(evidence):
        arrival = (pair_number+1)*2*panels
        due = arrival+slack
        while live and live[0][0] <= arrival:
            _, size_freed = heappop(live)
            occupied -= size_freed
        start = max(arrival, next_free)
        if start+worst > due:
            stats["time_bypass"] += 1
            events.append("time")
            continue
        if occupied+hold > profile.scratch:
            stats["storage_bypass"] += 1
            events.append("storage")
            continue
        stats["peak_scratch"] = max(stats["peak_scratch"], occupied+hold)
        # Admission above does not access the current result. The producer's
        # patch generation and conversion can reveal these two facts in order.
        escapes, passed = result
        size_now = ceil_div(2*size.width, 4)+4*escapes if backing in PATCH_DIVISORS else backing_cap
        transfer = 0
        if size_now > backing_cap:
            assert backing in PATCH_DIVISORS
            finish = start+profile.duration(prepare_ops, size.wide)
            stats["ops"] += prepare_ops
            stats["bytes"] += size.wide
            stats["overflow"] += 1
            events.append("overflow")
        else:
            finish = start+profile.duration(common_ops, common_bytes+size_now)
            stats["ops"] += common_ops
            stats["bytes"] += common_bytes+size_now
            if passed:
                transfer = copy_bytes
                if publication == "select" and copy_releases_slot(
                        profile, live, hold, size.packed, finish, arrival, due, 2*panels,
                        len(evidence)*2*panels, worst):
                    transfer = 2*size.packed
                finish += profile.duration(0, transfer)
                moved = 0 if publication == "copy-calendar" else transfer
                stats["bytes"] += moved
                stats["copy_bytes"] += moved
                stats["copied"] += int(bool(moved))
                stats["saved_boundary"] += size.wide-size.packed
                stats["narrow"] += 1
                events.append("narrow")
            else:
                restore = recovery_bytes+(size_now if backing in PATCH_DIVISORS else 0)
                finish += profile.duration(recovery_ops, restore)
                stats["bytes"] += restore
                stats["ops"] += recovery_ops
                stats["restore_bytes"] += restore
                stats["recovered"] += 1
                events.append("recovered")
        assert finish <= due and start+worst <= due
        if publication != "select" or events[-1] != "narrow" or not transfer:
            assert finish <= start+worst
        next_free = finish
        # The conservative reservation is held through completion. A promoted
        # packet stays in this scratch bank until the scheduled consumer visit.
        tagged = size.packed if events[-1] == "narrow" and not transfer and publication != "unified" else 0
        heappush(live, (finish, hold-tagged))
        if tagged:
            heappush(live, (due, tagged))
        occupied += hold
    assert len(events) == len(evidence)
    return stats, events


def controls():
    q = sizes(128, 8, "direct-im2col")
    p = Profile(2**20, 2**20, 16, 2500)
    # A shorter promoted transfer can still retain the packet much longer.
    payload = [(0, True)]*5
    copy, _ = schedule(payload, q, p, "wide", "copy")
    promote, _ = schedule(payload, q, p, "wide", "promote")
    selected, _ = schedule(payload, q, p, "wide", "select")
    unified, _ = schedule(payload, q, p, "wide", "unified")
    assert copy["narrow"] > promote["narrow"] and promote["copy_bytes"] == 0
    assert selected["narrow"] == copy["narrow"] and selected["copy_bytes"] < copy["copy_bytes"]
    assert unified["narrow"] >= selected["narrow"] and unified["copy_bytes"] == 0
    common = Profile(512, 512, 64, 65536)
    # Preflight rejects before reading a hidden true guard result or escape count.
    for backing, publication, truth in product(HOLD, PUBLICATION, (False, True)):
        assert schedule([(0, truth)], q, Profile(1, 1, 1, 4096), backing, publication)[1] == ["time"]
    assert schedule([(2*q.width, True)], q, common, "patch", "promote")[1] == ["overflow"]
    assert schedule([(q.width//4, True)], q, common, "patch-sixteenth", "promote")[1] == ["overflow"]
    assert schedule([(0, False)], q, common, "replay", "copy")[1] == ["recovered"]
    return 56


def check_parent(records):
    body = (PARENT / "evidence.zip").read_bytes()
    manifest = json.loads((PARENT / "index.json").read_bytes())
    record, = [v for v in manifest["files"] if v["archive"] == "evidence.zip"]
    assert sha256(body).hexdigest() == record["sha256"] and len(body) == record["bytes"]
    with ZipFile(BytesIO(body)) as archive:
        previous = json.loads(gzip.decompress(archive.read("report.json.gz")))
    for new, old in zip(records, previous["records"], strict=True):
        assert new["operator"] == old["operator"] and new["channels"] == old["channels"]
        for route, result in new["modes"].items():
            assert {k:v for k,v in result.items() if k != "pair_trace"} == old["modes"][route]
    return record["sha256"]


def scenarios():
    return [Profile(a, link, slack, scratch)
            for (a, link), slack, scratch in product(((512, 512), (2048, 512), (2048, 2048)),
                                                   (8, 24, 48), (8192, 24576, 65536))]


def experiment():
    controls_checked = controls()
    records = study(trace=True)["records"]
    parent = check_parent(records)
    summaries = {}
    profiles = scenarios()
    for entry in records:
        for route, result in entry["modes"].items():
            source = result["pair_trace"]
            for format_budget, regions in source["certified"].items():
                name = format_budget.split("/")[0]
                size = sizes(entry["channels"], FORMATS[name], route)
                base = summaries.setdefault(f"{route}/{format_budget}", {"pairs": 0, "eligible": 0, "profiles": {}})
                for escapes, accepts in zip(source["escapes"], regions, strict=True):
                    pairs = list(zip(escapes, accepts, strict=True))
                    base["pairs"] += len(pairs)
                    base["eligible"] += sum(accepts)
                    for profile, backing in product(profiles, HOLD):
                        previous = None
                        for publication in PUBLICATION:
                            key = f"{profile.arithmetic}/{profile.link}/{profile.slack_panels}/{profile.scratch}/{backing}/{publication}"
                            stats, events = schedule(pairs, size, profile, backing, publication)
                            if publication == "copy":
                                previous = events, stats.copy()
                            elif publication == "copy-calendar":
                                assert previous is not None and events == previous[0]
                                copied = previous[1]
                                assert stats["copy_bytes"] == 0 and stats["bytes"] == copied["bytes"]-copied["copy_bytes"]
                            mode = base["profiles"].setdefault(key, Counter())
                            for item in ("peak_scratch", "final_cap", "producer_scratch"):
                                mode[item] = max(mode[item], stats.pop(item, 0))
                            mode.update(stats)
    assert all(v["pairs"] == 1680 for v in summaries.values())
    return dict(controls=controls_checked, source_records=len(records), parent_sha256=parent, summaries=summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(Path.cwd()/"results")
    report = experiment()
    body = gzip.compress(json.dumps(report, sort_keys=True, allow_nan=False).encode(), mtime=0)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"report.json.gz").write_bytes(body)
    print(f"Checked {report['controls']} scheduling controls and {report['source_records']} frozen producer records.")


if __name__ == "__main__":
    main()
