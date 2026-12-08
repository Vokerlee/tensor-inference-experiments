"""Bound the current guard's code-body opportunity before metadata tuning."""

import gzip
import json
from pathlib import Path
import shutil

from array_evidence_audit import digest

root = Path.cwd()
folder = root / "reports/statistics/2026-12-08-wan-predictive-cache"
source = folder / "results/wan-predictive-integer-guard-v2-private-20261208/report.json.gz"
report = json.loads(gzip.decompress(source.read_bytes()))
evidence = json.loads((folder / "evidence.json").read_text())
baseline = evidence["aggregate_policies"]["independent6"]["payload_bytes"]
records = []
for precision in (4, 6, 8):
    saved = cells = 0
    counts = {}
    for operator in report["operators"]:
        guard = next(row for row in operator["guards"] if row["fraction_bits"] == precision)
        for bits in guard["selected_bits"]:
            assert bits in (2, 3, 4, 6)
            saved += 128 * (6 - bits) // 8
            counts[str(bits)] = counts.get(str(bits), 0) + 1
            cells += 1
    assert cells == 3808
    records.append(dict(fraction_bits=precision, cells=cells, modes=counts,
                        code_body_bytes_saved_before_metadata=saved,
                        fraction_of_reference_packet_budget=saved / baseline))
assert [row["code_body_bytes_saved_before_metadata"] for row in records] == [5152, 5488, 5648]
result = dict(status="complete", prototype_sha256=digest(Path(__file__)),
              source_archive_sha256=digest(source), reference_packet_budget_bytes=baseline, cases=records,
              scope="Exactcode-bodydifference forcurrentfixed-anchor6/DIRECT6-orDELTA2/3/4selections. Allbaselineothercomponentsheldfixed; additionalheaders/offsets/decodeunpaid. ThisdoesNOTboundunrelatedheadercompression,otherpredictors,sourcequalitybudgetsorwholechipenergy.")
target = folder / "selection-ceiling.json"
assert not target.exists()
target.write_text(json.dumps(result, indent=2) + "\n")
shutil.copyfile(Path(__file__), folder / "source" / Path(__file__).name)
print(result)
