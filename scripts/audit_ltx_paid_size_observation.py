"""Independently replay staged and direct writes by ticking the FIFO model."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from pathlib import Path
import json
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/ltx-paid-size-observation-20261216/protocol.json"
WIDTHS = (65, 129, 256)


def source_cohorts(spec):
    parent_path = ROOT / spec["admission_protocol"]
    parent_blob = parent_path.read_bytes()
    assert sha256(parent_blob).hexdigest() == spec["admission_protocol_sha256"]
    parent = json.loads(parent_blob)
    source = ROOT / parent["numerical_evidence"]
    assert sha256(source.read_bytes()).hexdigest() == parent["numerical_evidence_sha256"]
    batches = defaultdict(list)
    with zipfile.ZipFile(source) as archive:
        for record in archive.read("cases.jsonl").splitlines():
            row = json.loads(record)
            batches[(*row["labels"][:3], row["fixture"])].append(row)
    for batch in batches.values():
        size = spec["cohort_size"]
        for offset in range(0, len(batch), size):
            yield batch[offset:offset+size]


def future_fits(buffer, active, pos, occupancy, target, size):
    """Complete every current row explicitly in FIFO order after the proposed write."""
    resident = occupancy.copy()
    resident[target] += size
    used = sum(resident[r] for r in active)
    for row in active:
        waiting = max(0, 7-pos[row]-(row == target))
        if used + waiting*256 > buffer:
            return False
        used -= resident[row]
    return True


def tick_replay(rows, capacity, window, profile, enc, dec, policy):
    name, scratch, scan, copy = policy
    times = [[0 if profile == "warm" else 2*i+(2 if i % 2 else 5)*p for p in range(8)]
             for i in range(len(rows))]
    sizes = [tuple(WIDTHS[c] for c in row)+(0,) for row in rows]
    stored = [0]*len(rows)
    next_panel = [0]*len(rows)
    release = [None]*len(rows)
    previous_failures = set()
    now = max_peak = entered = vector_finish = delivered = 0
    actions = []
    while delivered < len(rows):
        active = [r for r in range(entered) if release[r] is None or release[r] > now]
        while entered < len(rows) and len(active) < window:
            active.append(entered)
            entered += 1
        ready = [r for r in active if next_panel[r] < 8 and times[r][next_panel[r]] <= now]
        choice = None
        for row in ready:
            panel = next_panel[row]
            bound = sizes[row][panel] if name == "oracle" or panel == 7 else 256
            if future_fits(capacity, active, next_panel, stored, row, bound):
                choice = row
                break
        staged = False
        rejected = False
        if choice is None and name in ("probe", "bounded_idle"):
            live = sum(stored[r] for r in active)
            horizon = now + 1 + scan + enc + copy
            intervenes = any(release[r] is not None and release[r] < horizon for r in active)
            intervenes |= any(now < times[r][next_panel[r]] < horizon for r in active if next_panel[r] < 8)
            if live + scratch + 65 <= capacity and (name == "probe" or not intervenes):
                for row in ready:
                    panel = next_panel[row]
                    if ((row, panel) in previous_failures or
                            not future_fits(capacity, active, next_panel, stored, row, 65)):
                        continue
                    size = sizes[row][panel]
                    if (live + scratch + size <= capacity and
                            future_fits(capacity, active, next_panel, stored, row, size)):
                        choice, staged = row, True
                        break
                    previous_failures.add((row, panel))
                    actions.append([row, panel, now, now+1+scan, "discard"])
                    max_peak = max(max_peak, live+scratch)
                    now += 1+scan
                    rejected = True
                    break
        if choice is None:
            if not rejected:
                now += 1
            assert now < 2048
            continue
        panel = next_panel[choice]
        size = sizes[choice][panel]
        duration = 1 + enc*(0 < size < 256) + (scan+copy if staged else 0)
        if staged:
            max_peak = max(max_peak, sum(stored[r] for r in active) + scratch + size)
        actions.append([choice, panel, now, now+duration, "staged" if staged else "direct"])
        now += duration
        next_panel[choice] += 1
        stored[choice] += size
        max_peak = max(max_peak, sum(stored[r] for r in active if release[r] is None or release[r] > now))
        assert max_peak <= capacity
        while delivered < len(rows) and next_panel[delivered] == 8:
            vector_finish = max(now, vector_finish) + 9 + dec*sum(c < 2 for c in rows[delivered])
            release[delivered] = vector_finish
            delivered += 1
    return dict(last=vector_finish, peak=max_peak, actions=actions, completion=release)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    policies = [("blind", 0, 0, 0), ("oracle", 0, 0, 0)]
    policies.extend((name, *profile) for profile in spec["scratch_scan_copy"] for name in ("probe", "bounded_idle"))
    counts = defaultdict(lambda: dict(cases=0, faster=0, slower=0, staged=0, discarded=0))
    witnesses = {}
    checked = 0
    for group, cohort in zip(source_cohorts(spec), report["cohorts"], strict=True):
        assert cohort["keys"] == [r["labels"] for r in group] and cohort["fixture"] == group[0]["fixture"]
        raw = [r["policies"]["32"]["prefix"]["choices"] for r in group]
        for case in cohort["cases"]:
            capacity, window, profile = case["config"]
            baseline = case["replays"][0]["last"]
            for policy, observed in zip(policies, case["replays"], strict=True):
                expected = tick_replay(raw, capacity, window, profile, *spec["codec"], policy)
                assert observed == expected, (case["config"], policy, cohort["keys"])
                checked += 1
                name = "/".join(map(str, (profile, *policy)))
                item = counts[name]
                gain = baseline-observed["last"]
                item["cases"] += 1
                item["faster"] += gain > 0
                item["slower"] += gain < 0
                item["staged"] += sum(event[4] == "staged" for event in observed["actions"])
                item["discarded"] += sum(event[4] == "discard" for event in observed["actions"])
                if policy[0] == "blind":
                    continue
                witness = dict(gain=gain, config=case["config"], policy=policy, base=baseline,
                               last=observed["last"], keys=cohort["keys"], fixture=cohort["fixture"])
                for label, direction in (("fastest",1), ("slowest",-1)):
                    if direction*gain > direction*witnesses.get(label, {"gain":0})["gain"]:
                        witnesses[label] = witness
    result = dict(settings=checked, cohorts=len(report["cohorts"]), totals=dict(counts), witnesses=witnesses)
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
