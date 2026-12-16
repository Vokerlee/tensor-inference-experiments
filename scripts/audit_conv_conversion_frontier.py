"""Audit exact minimum conversion counts at fixed matrix issue thresholds."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_conv_format_lifetimes import pinned, unpack
from audit_conv_joint_mask_residence import archives, audited_windows, enforce_upper, possible


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/conv-conversion-frontier-20261216/protocol.json"


def evaluate(report, spec):
    joint = json.loads(pinned(spec, "joint_protocol").read_text())
    reference = unpack(spec, "joint_evidence", spec["joint_protocol_sha256"])
    source, numeric, raw, _, windows, traces = archives(joint)
    matched = [(case, window, item) for case, window, item in zip(numeric, windows, traces, strict=True)
               if case["bits"] == joint["bits"]]
    metrics = [Counter() for _ in spec["max_issue_deficits"]]
    witness = None
    masks_tested = 0
    for (case, window, trace), row, parent in zip(matched, report["cases"], reference, strict=True):
        assert all(case[k] == row[k] == parent[k] for k in ("key", "family", "bits", "path"))
        assert row["capacity"] == parent["capacity"]
        archived = next(item for item in trace["rows"] if (item["scope"], item["order"], item["acquire"])
                        == (joint["scope"], joint["order"], joint["acquisition"]))
        assert row["before"] == archived["policies"]["independent"]["runs"][0]["conversions"]
        family = audited_windows(case, raw[tuple(case["key"])], source["active_outputs"], 64)
        upper = sum(max(mask.bit_count() for mask in masks) for masks in family)
        assert upper == window["choices"][joint["scope"]]["safe"]["copies"] == parent["independent"]
        masks_tested += row["tested_masks"]
        for totals, deficit, entry in zip(metrics, spec["max_issue_deficits"], row["frontier"], strict=True):
            target = max(0, upper - deficit)
            assert target == entry["target"] and target <= entry["copies"] <= upper
            masks, calls = entry["masks"], entry["conversions"]
            assert len(masks) == 4 and all(mask in choices for mask, choices in zip(masks, family, strict=True))
            assert sum(mask.bit_count() for mask in masks) == entry["copies"]
            assert 0 <= calls <= row["before"] and possible(masks, row["capacity"], calls)
            if calls:
                totals["rejected_masks"] += enforce_upper(family, target - 1, row["capacity"], calls - 1)
            else:
                assert not any(masks)
            if parent["joint"]["copies"] >= target:
                assert calls <= parent["joint"]["conversions"]
            totals["cases"] += 1
            totals["conversions"] += calls
            totals["matrix_issues"] += 72 - entry["copies"]
            totals["archive_conversions"] += row["before"]
            totals["conversion_improvements"] += calls < row["before"]
            totals["at_shared_conversion_budget"] += calls <= parent["conversion_budget"]
            totals["strictly_less_than_shared_conversions"] += calls < parent["conversion_budget"]
            if deficit == 0:
                reduction = row["before"] - calls
                if reduction and (witness is None or reduction > witness["reduction"]):
                    witness = dict(key=case["key"], family=case["family"], before=row["before"],
                                   after=calls, copies=entry["copies"], capacity=row["capacity"],
                                   reduction=reduction)
    return dict(frontier={str(k): dict(v) for k, v in zip(spec["max_issue_deficits"], metrics, strict=True)},
                witness=witness, producer_masks_tested=masks_tested)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    report = json.loads(gzip.decompress((args.directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(protocol).hexdigest()
    result = evaluate(report, json.loads(protocol))
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
