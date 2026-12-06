"""Deterministic selections, not physical-energy optima."""
import json
from pathlib import Path
import sys

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
source = args.source
repo = source.resolve().parents[2]
r = json.loads(source.read_text())

def priority(row):
    return (row["array_context_activations"], row["general_source_bytes"], row["general_weight_code_bytes"], row["argument_reserved_bytes"], *row["tile_windows"])

selected = []
for p in r["profiles"]:
    policy = p["policy"]
    strong = sum(p["active_planes"]) < 16
    if not (policy["source"] == "retained" and policy["loop"] == "cohort" and policy["weights"] == "padded" and p["line_bytes"] == 0):
        continue
    if p["mode"].startswith("producer-") and not p["padded_source"]:
        continue
    best = min(p["frontier"], key=priority)
    resident = min(p["frontier"], key=lambda row:(row["weight_fetches"], *priority(row)))
    selected.append(dict(contract=p["contract_key"], mode=p["mode"], strong_frontend=strong, elide=p["elide_inactive_frontend"], selected=best, minimum_fetch_plan=resident))
summary = dict(status=r["status"], source=str(source.relative_to(repo)), selection="retained/cohort/padded/MRU, line0, producer pixel128; contexts then source then backing weight bytes", selected=selected)
if True:
    assert r["status"] == "complete"
    args.output.write_text(json.dumps(summary, indent=2)+"\n")
for s in selected:
    if s["elide"] != s["strong_frontend"]:
        continue
    q=s["selected"]
    print(s["contract"], s["mode"], 'cohorts',q["cohorts"], 'programs',q["array_context_activations"], 'fetch',q["weight_fetches"], 'slots',q["cache_slots"], 'windows',q["windows"], 'source',q["general_source_bytes"], 'retained-RW',q["frontend_retained_read_bytes"]+q["frontend_retained_write_bytes"], 'source-uses',q["frontend_source_value_reads"])
