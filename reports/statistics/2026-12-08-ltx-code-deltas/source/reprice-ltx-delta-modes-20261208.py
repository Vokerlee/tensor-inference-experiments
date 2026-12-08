"""Price a stronger universal four-mode raw container before publication."""

from collections import Counter
import json
from pathlib import Path
import shutil

from array_evidence_audit import digest


root = Path.cwd()
folder = root / "reports/statistics/2026-12-08-ltx-code-deltas"
path = root / "results/ltx-delta-group-control-private-20261208/report.json"
report = json.loads(path.read_text())
assert report["status"] == "complete"
total = Counter()
roles = {}
for operator in report["operators"]:
    c = Counter()
    for family in operator["families"]:
        assert len(family["rows"]) == 16
        for row in family["rows"]:
            assert row["baseline_mode"] in ("RAW8", "PACKED", "SPARSE", "REPEAT+")
            assert row["mode"] in ("RAW8", "PACKED", "SPARSE", "REPEAT+", "DELTA_PACKED", "DELTA_SPARSE")
            c["baseline_body_bytes"] += row["baseline_body_bytes"]
            c["candidate_body_bytes"] += row["candidate_body_bytes"]
            c["source_rows"] += 1
        c["baseline_mode_bytes"] += 4
        c["candidate_mode_bytes"] += 6
        c["episodes"] += 1
    c["baseline_total_bytes"] = c["baseline_body_bytes"] + c["baseline_mode_bytes"]
    c["candidate_total_bytes"] = c["candidate_body_bytes"] + c["candidate_mode_bytes"]
    c["incremental_bytes_saved"] = c["baseline_total_bytes"] - c["candidate_total_bytes"]
    roles.setdefault(operator["operation"], Counter()).update(c)
    total.update(c)
assert total["source_rows"] == 122880 and total["episodes"] == 7680
assert total["baseline_total_bytes"] == 24979136
assert total["candidate_total_bytes"] == 21290784
assert total["incremental_bytes_saved"] == 3688352
evidence_path = folder / "evidence.json"
evidence = json.loads(evidence_path.read_text())
assert "minimal_mode_repricing" not in evidence
evidence["minimal_mode_repricing"] = dict(
    rationale="Stronger universalbaselineRAW8/PACKED/SPARSE/REPEAT+ hasfourmodes2bits. ZERO canbeencodedbyPACKED; opposite repeats fallbackRAW/PACKED/SPARSE, so no numericalcaseisunsupported. Thisactualsample haszeroZERO/REPEAT-rows, verifiedrowbyrow, so bodyunchanged. CandidateaddsDELTA_PACKED/SPARSE(sixmodes3bits). Originalexecutedgenericbaseline3bitrecordsremainunchanged.",
    totals=dict(total), roles={key: dict(value) for key, value in roles.items()},
    fraction_saved=total["incremental_bytes_saved"] / total["baseline_total_bytes"],
    prototype_sha256=digest(Path(__file__)), raw_payload_sha256=digest(path))
shutil.copyfile(Path(__file__), folder / "source" / Path(__file__).name)
evidence["prototype_hashes"].append(dict(file="source/" + Path(__file__).name, sha256=digest(Path(__file__))))
evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
print(json.dumps(evidence["minimal_mode_repricing"], indent=2))
