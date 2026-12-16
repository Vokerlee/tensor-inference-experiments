"""Compare whole-cohort result reservation with ordered row releases."""

import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from archived_grn_observer_service import PROTOCOL as TIMED
from archived_grn_periodic_service import PROTOCOL as PERIODIC, ROOT, evaluate


PROTOCOL = ROOT / "data/archived-grn-row-release-20261216/protocol.json"
ARCHIVE = ROOT / "reports/statistics/2026-12-16-archived-grn-periodic-service/evidence.zip"


def load_cohorts():
    with ZipFile(ARCHIVE) as archive:
        prior = json.loads(gzip.decompress(archive.read("summary.json.gz")))
    assert prior["protocol_sha256"] == sha256(PERIODIC.read_bytes()).hexdigest()
    return prior["cases"]


def row_offers(case, protocol, model):
    result_time = case["settings"][-3]
    issues = protocol["min_row_issues"]
    assert result_time <= issues * model["issue_ticks"]
    assert case["settings"][-1] * protocol["rows_per_cohort"] >= 2
    return [{mode: (*service[:3], result_time) for mode, service in choice.items()} for choice in case["offers"]]


def aggregate(pairs):
    result = Counter()
    for source, row in pairs:
        group_choices, new_choices = source["choices"], row["choices"]
        group_wide, group_best = group_choices[0], group_choices[source["steady"]]
        row_wide, row_best = new_choices[0], new_choices[row["steady"]]
        group_saves = Fraction(*group_best["drift"]) < Fraction(*group_wide["drift"])
        row_saves = Fraction(*row_best["drift"]) < Fraction(*row_wide["drift"])
        result["row_best_beats_wide"] += row_saves
        result["lost_adaptive_advantage"] += group_saves and not row_saves
        result["gained_adaptive_advantage"] += row_saves and not group_saves
        result["wide_faster_by_row"] += Fraction(*row_wide["drift"]) < Fraction(*group_wide["drift"])
        result["best_mode_changes"] += row_best["modes"] != group_best["modes"]
        result["row_guided_beats_wide"] += Fraction(*new_choices[-2]["drift"]) < Fraction(*row_wide["drift"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    assert protocol["rows_per_cohort"] == 4 and protocol["hold_until_return"]
    checkpoints = json.loads(PERIODIC.read_bytes())["drained_cohorts"]
    model = json.loads(TIMED.read_bytes())
    cohorts = load_cohorts()
    rows = []
    for source in cohorts:
        options = row_offers(source, protocol, model)
        raw_slots = source["settings"][-2]
        result = evaluate(options, raw_slots, None, checkpoints)
        rows.append({"settings": source["settings"]} | result)
    target.mkdir(parents=True, exist_ok=False)
    output = {"protocol_sha256": sha256(raw).hexdigest(), "prior_sha256": sha256(ARCHIVE.read_bytes()).hexdigest(),
              "cases": rows, "totals": aggregate(zip(cohorts, rows, strict=True))}
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(output, sort_keys=True).encode(), mtime=0))
    print(json.dumps({"settings": len(rows), "totals": output["totals"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
