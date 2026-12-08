"""Preserve predictive-cache measurements and matched-rate static controls."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).parent))
from cache_pair_reference_private_20261208 import storage
from archive_statistics import archive, verify
from array_evidence_audit import digest

root = Path.cwd()
ops = root.parents[1] / ".research-local/autonomous-20261205"
names = ["wan-pair-predictive-cache-private-20261208", "wan-predictive-integer-guard-private-20261208",
         "wan-predictive-integer-guard-v2-private-20261208", "wan-predictive-guard-audit-private-20261208"]
sources = [names[0] + ".py", names[1] + ".py", names[2] + ".py", "audit-predictive-guard-bounds-private-20261208.py"]
jobs = [names[0], "wan-predictive-guard-fp32-fixed-20261208", "wan-predictive-guard-integer-fixed-20261208", names[3]]
paths = [root / "results" / name / "report.json" for name in names]
reports = [json.loads(path.read_text()) for path in paths]
checks, resources = [], []
for source, job, report in zip(sources, jobs, reports, strict=True):
    assert report["status"] == "complete" and not report["experiments"]["dirty"]
    assert digest(ops / source) == report["prototype_sha256"]
    for filename, sha in report["source_sha256"].items():
        raw = subprocess.check_output(["git", "show", report["experiments"]["commit"] + ":scripts/" + filename])
        assert hashlib.sha256(raw).hexdigest() == sha
        checks.append(dict(commit=report["experiments"]["commit"], file=filename, sha256=sha))
    state = json.loads((ops / (job + "-state.json")).read_text())
    assert state["status"] == "complete" and state["exit_code"] == 0
    profile = [json.loads(line) for line in (ops / (job + ".log")).read_text().splitlines() if line.startswith('{"phase":')][-1]
    events = {key: int(value) for key, value in (line.split() for line in profile["events"].splitlines())}
    assert not any(events.values())
    resources.append(dict(job=job, peak_bytes=int(profile["memory_peak"]), events=events))
helpers = ["cache_pair_reference_private_20261208.py", "bf16_error_intervals_private_20261208.py"]
assert digest(ops / helpers[0]) == reports[1]["helper_sha256"] == reports[2]["helper_sha256"]
assert digest(ops / helpers[1]) == reports[2]["integer_bounds_helper_sha256"] == reports[3]["helper_sha256"]
aggregate = defaultdict(Counter)
clip = defaultdict(lambda: defaultdict(Counter))
for operator in reports[0]["operators"]:
    policies = {row["name"]: row for row in operator["policies"]}
    for name, row in policies.items():
        counts = dict(payload_bytes=row["bytes"], source_sse=row["total_sse"], cells=operator["cells"])
        aggregate[name].update(counts)
        clip[operator["capture"]][name].update(counts)
    for a in (2, 3, 4, 5, 6, 8):
        for b in (2, 3, 4, 5, 6, 8):
            name = f"mixed-independent-a{a}-b{b}"
            counts = dict(payload_bytes=storage(operator["cells"], a, b),
                          source_sse=sum(policies[f"independent{a}"]["a_sse"]) + sum(policies[f"independent{b}"]["b_sse"]), cells=operator["cells"])
            aggregate[name].update(counts)
            clip[operator["capture"]][name].update(counts)
for operator in reports[2]["operators"]:
    base = next(row for row in reports[0]["operators"] if (row["capture"], row["call"]) == (operator["capture"], operator["call"]))
    for guard in operator["guards"]:
        counts = dict(payload_bytes=guard["counts"]["payload_bytes"], source_sse=sum(base["baseline_a6_sse"]) + sum(guard["b_sse"]), cells=operator["cells"])
        name = "integer-guard-f" + str(guard["fraction_bits"])
        aggregate[name].update(counts)
        clip[operator["capture"]][name].update(counts)
matched = []
for name in ("closed-a6-d4", "closed-a4-d2", "integer-guard-f6"):
    budget = aggregate[name]["payload_bytes"]
    controls = [(row["source_sse"], key) for key, row in aggregate.items() if key.startswith("mixed-independent") and row["payload_bytes"] <= budget]
    score, best = min(controls)
    matched.append(dict(policy=name, payload_bytes=budget, source_sse=aggregate[name]["source_sse"],
                        best_same_or_lower_budget_static_control=best, control_payload_bytes=aggregate[best]["payload_bytes"],
                        control_source_sse=score, candidate_to_control_sse=aggregate[name]["source_sse"] / score))
folder = root / "reports/statistics/2026-12-08-wan-predictive-cache"
archive(root, folder, paths)
verify(folder)
(folder / "source").mkdir()
sources += helpers + [Path(__file__).name]
for filename in sources:
    shutil.copyfile(ops / filename, folder / "source" / filename)
evidence = dict(status="complete", historical_source_hash_checks=checks, resources=resources,
                prototypes=[dict(file="source/" + name, sha256=digest(ops / name)) for name in sources],
                independent_checks=reports[3]["checks"], aggregate_policies={key: dict(value) for key, value in aggregate.items()},
                per_clip_policies={key: {name: dict(value) for name, value in group.items()} for key, group in clip.items()},
                matched_rate_controls=matched, limitations=[
                    "Knownclosed-loopDPCM, notnoveltheorem. Pairsourcecodec, fixedsourcegrids andlocalSSE only; noactualcachelayout,receivingW7/pathchoices,fullnetworkquality orenergymeasured.",
                    "Budget includesdeclaredcohort32Balignment/scales/modes/offsets; notserializedphysicalcache. Mixedindependentcontrols havefixedwidths overentireselecteddataset; retrospectivebestcontrol is a comparisonbound, notcausalhardwarepolicy.",
                    "NativeT>=2lastcurrentpair only. T1rebasing,dependentpairliveness,consumerBF16decode/range/lateRNEgeneration anddecoderports remainpaid/unimplemented.",
                    "Integerguard bounds currentcell sourceSSE underexplicitBF16-word/POTconditions. It doesNOTcertifyreceivingoutput/taskeffects,errororientationorendtoendquality.",
                    "Initialguardattempts failedbeforepublishingdata (dirtycheckout/missingimport); failedsource snapshots/logs retainedprivately. Onlycompletecleanfixedcampaignsaboveincluded."])
(folder / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
print(json.dumps(dict(status="complete", matched=matched, policies={key: dict(value) for key, value in aggregate.items() if key in ("independent3", "independent5", "independent6", "closed-a6-d4", "closed-a4-d2", "integer-guard-f6")}, resources=resources), indent=2))
