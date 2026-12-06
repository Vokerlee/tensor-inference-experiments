"""Enumerate bounded raw Winograd schedules with linked arithmetic evidence.

Uses metadata only. Physical banks, clocks, energy and whole-network quality
are not established by this conditional inventory.
"""

import argparse
from itertools import product
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from joint_raw_winograd import (
    Policy,
    Shape,
    audit_weight_trace,
    frontier,
    weight_contract,
)
from probe_raw_winograd_retention import verify_retirement


ROOT = Path(__file__).resolve().parents[1]
IDENTITY_KEYS = (
    "capture",
    "layer",
    "source_arrays_sha256",
    "weight_fp32_sha256",
    "bias_fp32_sha256",
)


def verify_stream(source, source_path, proof_path):
    """Validate complete executed coverage and linkage, without rerunning kernels."""
    proof = json.loads(proof_path.read_text())
    assert proof["status"] == "complete" and proof["experiments"]["dirty"] is False
    assert proof["preparation"] == "coordinate-stream"
    assert proof["source_report_sha256"] == digest(source_path)
    assert "raw_winograd_column_cache.py" in proof["source_sha256"]
    for name in proof["source_sha256"]:
        assert Path(name).name == name
        assert proof["source_sha256"][name] == digest(ROOT / "scripts" / name)
    assert len(proof["operators"]) == len(source["operators"]) == 48
    assert len({(o["capture"], o["layer"]) for o in source["operators"]}) == 48
    checked_values = checked_rows = 0
    for checked, original in zip(proof["operators"], source["operators"], strict=True):
        assert all(checked[key] == original[key] for key in IDENTITY_KEYS)
        front = next(f for f in original["frontends"] if f["key"] == "fp32-direct")
        expected = {}
        for group in front["groups"]:
            planes, m, k = group["source_codes"]["shape"]
            assert planes == 16 and 0 < k <= 256
            for i, j in product(range(4), repeat=2):
                expected[group["channel_start"], i, j] = (m, k)
        assert len(checked["columns"]) == len(expected)
        for row in checked["columns"]:
            tag = row["channel_start"], row["coordinate"], row["column"]
            m, k = expected.pop(tag)
            assert row["codes"]["dtype"] == "|i1" and row["codes"]["shape"] == [m, k]
            assert row["steps"]["dtype"] == "<f4" and row["steps"]["shape"] == [m]
            assert row["workspace_bytes"] == 8 * k
            assert row["retained_code_bytes"] == k and row["retained_scale_bytes"] == 4
            assert row["code_bytes"] == m * k and row["scale_bytes"] == 4 * m
            checked_values += m * k
            checked_rows += 1
        assert not expected
    assert proof["source_code_values_checked"] == checked_values
    assert proof["columns"] == checked_rows
    return dict(
        report=str(proof_path.resolve().relative_to(ROOT)),
        sha256=digest(proof_path),
        checked_values=checked_values,
        checked_coordinates=checked_rows,
    )


def captured_shapes(source):
    work_path = ROOT / source["work_report"]
    assert digest(work_path) == source["work_report_sha256"]
    work = json.loads(work_path.read_text())
    captures = []
    for entry in work["captures"]:
        path = ROOT / entry["report"]
        assert digest(path) == entry["sha256"]
        captures.append(json.loads(path.read_text()))
    assert len(captures) == 2
    shapes, operators = {}, []
    assert len(captures[0]["operators"]) == len(captures[1]["operators"]) == 24
    for left, right in zip(
        captures[0]["operators"], captures[1]["operators"], strict=True
    ):
        for key in ("layer", "input_shape", "output_shape"):
            assert left[key] == right[key]
        b, c, h, w = left["input_shape"]
        ob, n, oh, ow = left["output_shape"]
        assert b == ob == 1 and (h, w) == (oh, ow)
        shape = Shape(h, w, c, n)
        key = f"h{h}-w{w}-c{c}-n{n}"
        shapes[key] = shape
        operators.append(dict(layer=left["layer"], shape=key))
    return (
        shapes,
        operators,
        dict(
            report=str(work_path.relative_to(ROOT)),
            sha256=digest(work_path),
            captures=work["captures"],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "retirement-proof", "stream-proof", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "joint_raw_winograd.py",
            "operand_replacement.py",
            "raw_winograd_retention.py",
            "probe_raw_winograd_retention.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    retirement = verify_retirement(source, args.source, args.retirement_proof)
    stream = verify_stream(source, args.source, args.stream_proof)
    shapes, operators, captures = captured_shapes(source)
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        retirement_proof=retirement,
        stream_proof=stream,
        captured_shapes=captures,
        operators=operators,
        profiles=[],
        limitations=[
            "Conditional single-panel six-plane receiver and uniform rectangular schedules, not all legal schedules.",
            "All weights equal-sized within a phase; unequal compact tails reject. Read-only demand-fetch caches start cold and reset per panel in panel-first loops.",
            "MRU is an established history-only scan policy; its MIN equality applies only to these complete cyclic traces, not arbitrary sparse execution.",
            "Compact-expanded reserves staging and padded programming; live programming requires unconfirmed ISA support.",
            "Counts separate source, backing weights, array programming, frontend and result work. They are not cycles or energy; bank conflicts and overlap remain unproved.",
            "No new tensor values or quality measurements; saved arithmetic gates are linkage checks. Full 64MiB graph residency and other layer traffic remain open.",
        ],
    )
    policies = [
        Policy(*values)
        for values in product(
            ("retained", "stripe"),
            ("column", "stream"),
            ("cohort", "panel"),
            ("padded", "compact-expanded", "live"),
            ("cold", "pinned", "mru"),
        )
    ]
    for key, shape in shapes.items():
        for line, policy in product((0, 131072), policies):
            profile = frontier(shape, policy, line_bytes=line)
            assert profile["frontier"]
            bank = weight_contract(shape, policy)
            for row in profile["frontier"]:
                row["weight_replay"] = audit_weight_trace(row, policy, bank)
            profile.update(shape_key=key, weight_contract=bank)
            report["profiles"].append(profile)
        save_report(output / "report.json", report)
        print(f"shape {key}: {len(policies) * 2} profiles audited", flush=True)
    report.update(
        status="complete",
        unique_shapes=len(shapes),
        profiles_checked=len(report["profiles"]),
        frontier_points=sum(len(p["frontier"]) for p in report["profiles"]),
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
