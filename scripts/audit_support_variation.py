"""Check whether current support actually varies across two matched captures.

Changing quantization codes/scales alone does not establish a need for
input-aware zero-support dispatch. This audit saves no numerical tensors.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def compare_report(report):
    rows = []
    data = json.loads(report.read_text())
    headers = report.parent / data["headers"]
    axis = data["axis"]
    if data["status"] != "complete" or digest(headers) != data["headers_sha256"]:
        raise ValueError("complete report and unchanged current headers required")
    groups = {}
    with gzip.open(headers, "rt") as stream:
        for line in stream:
            item = json.loads(line)
            if item["operator"] in groups:
                raise ValueError("duplicate operator header")
            groups[item["operator"]] = item["groups"]
    captures = {}
    for i, op in enumerate(data["operators"]):
        bucket = captures.setdefault(op["layer"], {})
        if op["capture"] in bucket:
            raise ValueError("duplicate layer/capture")
        bucket[op["capture"]] = (i, op)
    if len(groups) != len(data["operators"]) or sorted(groups) != list(
        range(len(data["operators"]))
    ):
        raise ValueError("unique complete operator headers required")
    if not captures:
        raise ValueError("paired operator captures required")
    for layer, pair in captures.items():
        if set(pair) != {0, 1}:
            raise ValueError("exactly captures 0 and 1 required")
        left, lo = pair[0]
        right, ro = pair[1]
        assert (
            lo["shape"] == ro["shape"]
            and lo["weight_fp32_sha256"] == ro["weight_fp32_sha256"]
        )
        changed = bits = eligible_changes = eligible_total = 0
        code_changes = step_changes = 0
        for index in (left, right):
            if [g["channel_start"] for g in groups[index]] != list(
                range(0, lo["shape"][1], 256)
            ):
                raise ValueError("complete original K groups required")
        for a, b in zip(groups[left], groups[right], strict=True):
            assert a["channel_start"] == b["channel_start"]
            x, y = [
                np.asarray(z["code_coordinate_active"], bool).reshape(4, 4, -1)
                for z in (a, b)
            ]
            if x.shape != y.shape or x.shape[-1] != 4 * lo["shape"][0]:
                raise ValueError("matching complete source-support rows required")
            if not a["pre_return_panels"] or not b["pre_return_panels"]:
                raise ValueError("prepared weight panels required")
            changed += int((x != y).sum())
            bits += x.size
            code_changes += int(a["codes"] != b["codes"])
            step_changes += int(a["steps"] != b["steps"])
            for pa, pb in zip(
                a["pre_return_panels"], b["pre_return_panels"], strict=True
            ):
                assert (
                    pa["panel_start"] == pb["panel_start"]
                    and pa["weight_coordinate_active"] == pb["weight_coordinate_active"]
                )
                w = np.asarray(pa["weight_coordinate_active"], bool).reshape(4, 4, 1)
                ex, ey = [(s & w)[[0, 2, 3]].all(axis=0) for s in (x, y)]
                eligible_changes += int((ex != ey).sum())
                eligible_total += ex.size
        rows.append(
            dict(
                axis=axis,
                layer=layer,
                source_support_bits=bits,
                changed_source_support_bits=changed,
                eligible_rows=eligible_total,
                changed_eligibility_rows=eligible_changes,
                changed_code_groups=code_changes,
                changed_scale_groups=step_changes,
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    rows = [r for p in args.reports for r in compare_report(p)]
    out = args.output
    out.resolve().relative_to(ROOT / "results")
    out.mkdir(parents=True, exist_ok=False)
    save_report(
        out / "report.json",
        dict(
            status="complete",
            **provenance,
            source_reports={
                str(p.resolve().relative_to(ROOT)): digest(p) for p in args.reports
            },
            comparisons=rows,
            limitations=[
                "Two historical frozen captures per layer only, not a population test or proof of shape-only support.",
                "Unchanged Boolean support does not mean unchanged integer codes or live range scales. It does mean no observed input-specific support choice on these pairs.",
                "No new tensors, models or matmul.",
            ],
        ),
    )
    for axis in ("row", "column"):
        print(
            axis,
            {
                k: sum(r[k] for r in rows if r["axis"] == axis)
                for k in (
                    "source_support_bits",
                    "changed_source_support_bits",
                    "eligible_rows",
                    "changed_eligibility_rows",
                    "changed_code_groups",
                    "changed_scale_groups",
                )
            },
        )


if __name__ == "__main__":
    main()
