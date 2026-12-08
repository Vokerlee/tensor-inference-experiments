"""Bind every conservative control and retain selected complete work inventories."""

import json
from pathlib import Path

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


def main():
    root = Path.cwd()
    paths = [root / "results" / name / "report.json" for name in (
        "integer-observer-stream-20261208", "integer-observer-stream-v2-20261208"
    )]
    old, new = [json.loads(path.read_text()) for path in paths]
    assert old["status"] == new["status"] == "complete"
    assert old["numerical"] == new["numerical"]
    preserved = 0
    for before, after in zip(old["datasets"], new["datasets"], strict=True):
        assert before["name"] == after["name"] and before["lengths"] == after["lengths"]
        controls = []
        for profile in after["profiles"]:
            if profile["contract"]["early_reuse"]:
                continue
            copied = dict(profile)
            copied["contract"] = dict(profile["contract"])
            del copied["contract"]["early_reuse"]
            controls.append(copied)
        assert controls == before["profiles"]
        preserved += len(controls)
    native = new["datasets"][0]
    selected, minimum_contexts = [], []
    for profile in native["profiles"]:
        c = profile["contract"]
        if c["contexts"] in (1, 4, 16) and c["adder_latency"] in (1, 4) and c["same_tick_forwarding"]:
            row = {key: profile[key] for key in ("contract", "totals", "reservations")}
            row["valid_codes_per_service_opportunity"] = profile["totals"]["valid_codes"] / profile["totals"]["finish"]
            selected.append(row)
            if c["contexts"] == 4 and c["adder_latency"] == 4:
                print(row, flush=True)
    for lanes in (16, 32, 64, 128):
        for latency in (1, 2, 4):
            candidates = [profile for profile in native["profiles"]
                          if profile["contract"]["lanes"] == lanes
                          and profile["contract"]["adder_latency"] == latency
                          and profile["contract"]["same_tick_forwarding"]
                          and profile["contract"]["early_reuse"]
                          and profile["totals"]["idle_before_last_issue"] == 0]
            minimum_contexts.append(dict(lanes=lanes, adder_latency=latency,
                                         minimum_tested_contexts=min(item["contract"]["contexts"] for item in candidates)))
    output = root / "results/integer-observer-stream-summary-20261208"
    output.mkdir(exist_ok=False)
    save_report(output / "report.json", dict(
        status="complete", **source_provenance(root, ("experiment_evidence.py", "array_evidence_audit.py")),
        prototype_sha256=digest(Path(__file__)),
        parents=[dict(path=str(path.relative_to(root)), sha256=digest(path)) for path in paths],
        conservative_profiles_preserved=preserved,
        selected=selected, minimum_tested_no_idle_contexts=minimum_contexts,
        scope="Prepared-code observer service and declared fields only. No source encoder, descriptor fetch/controller implementation, refill, consumer schedule, physical area or energy claim."
    ))
    print(dict(status="complete", controls=preserved, selected=len(selected), minimum_contexts=minimum_contexts), flush=True)


if __name__ == "__main__":
    main()
