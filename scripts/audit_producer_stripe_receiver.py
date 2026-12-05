"""Independently replay current full-grid numerics and buffer lifetime witnesses."""

import argparse
import gzip
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from frozen_spatial_inputs import operators
from producer_stripe_receiver_audit import reference
from stripe_replay_statistics import measure
from winograd_stripe_lifetime_audit import audit


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "producer_stripe_receiver_audit.py",
            "winograd_stripe_lifetime_audit.py",
            "stripe_replay_statistics.py",
            "frozen_spatial_inputs.py",
            "producer_exact_winograd.py",
            "exact_dyadic_packing.py",
            "producer_grid.py",
            "producer_grid_winograd.py",
            "winograd_input_encoding.py",
            "one_sided_post_precision.py",
            "winograd_precision_control.py",
            "winograd_error_observer.py",
            "winograd_reference.py",
            "integer_winograd.py",
            "winograd_streaming.py",
            "spatial_affine_winograd.py",
            "spatial_digit_execution.py",
            "probe_spatial_digit_quality.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    parent_path, column_path = (
        ROOT / source["producer_report"],
        ROOT / source["column_report"],
    )
    assert digest(parent_path) == source["producer_report_sha256"]
    assert digest(column_path) == source["column_report_sha256"]
    parent = json.loads(parent_path.read_text())
    columns = json.loads(column_path.read_text())
    assert parent["status"] == columns["status"] == "complete"
    assert columns["producer_report_sha256"] == digest(parent_path)
    precision_path = ROOT / parent["precision_report"]
    assert digest(precision_path) == parent["precision_report_sha256"]
    precision = json.loads(precision_path.read_text())
    work_path = ROOT / precision["source_report"]
    assert digest(work_path) == precision["source_report_sha256"]
    key = lambda row: (row["capture"], row["layer"])
    recorded = {key(o): o for o in source["operators"]}
    assert len(recorded) == len(source["operators"]) == len(parent["operators"])
    assert (
        set(recorded)
        == {key(o) for o in parent["operators"]}
        == {key(o) for o in columns["operators"]}
    )
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        operators=[],
        lifetimes=[],
        limitations=[
            "Reuses previously audited source/weight encoders; new stripe adapter, digit splitter, inverse collector and schedule producer are not imported.",
            "Numerical local arithmetic and serialized arena/version/action checks do not prove bank service, energy or complete-network quality.",
        ],
    )
    shapes, seen = set(), set()
    for identity, data, weight, bias in operators(ROOT, work_path):
        record = recorded[key(identity)]
        assert all(record[k] == v for k, v in identity.items())
        values, partials, stripes, cost = reference(data["patches"], weight, bias)
        expected_cases, expected_arrays = measure(values, data["reference_fp64"])
        assert expected_cases == record["cases"] and cost == record["work"]
        arrays = ROOT / record["arrays"]
        assert digest(arrays) == record["arrays_sha256"]
        with np.load(arrays, allow_pickle=False) as archive:
            assert set(archive.files) == set(expected_arrays)
            for name, value in expected_arrays.items():
                np.testing.assert_array_equal(archive[name], value)
        product_key = lambda p: (p["plane"], p["channel_start"], p["output_start"])
        prior = {product_key(p): p for p in record["partials"]}
        assert len(prior) == len(partials) == len(record["partials"])
        for p in partials:
            assert p == prior[product_key(p)]
        assert stripes == record["stripes"]
        seen.add(key(identity))
        shapes.add((weight.shape[1], len(weight)))
        report["operators"].append(
            dict(
                capture=identity["capture"],
                layer=identity["layer"],
                partials_checked=len(partials),
                integer_values_checked=cost["integer_group_values_checked"],
                output_values_checked=3 * values["retained-late"].size,
                cases_checked=len(expected_cases),
            )
        )
        save_report(output / "report.json", report)
        print(
            f"independent operator {len(report['operators'])}: {identity['layer']}",
            flush=True,
        )
    assert seen == set(recorded)
    expected = {
        (c, o, r, s, w, mode)
        for c, o in shapes
        for r, s in ((1, 1), (2, 2), (4, 4), (8, 8), (16, 16))
        for w in (2, 4)
        for mode in ("retained-late", "stripe-late", "stripe-scatter")
    }
    seen = set()
    for row in source["lifetimes"]:
        g = row["geometry"]
        identity = (
            g["channels"],
            g["outputs"],
            g["region_rows"],
            g["region_columns"],
            g["transform_bytes"],
            g["schedule"],
        )
        assert identity in expected and identity not in seen
        seen.add(identity)
        path = (ROOT / row["witness"]).resolve()
        path.relative_to(ROOT)
        assert digest(path) == row["witness_sha256"]
        record = json.loads(gzip.decompress(path.read_bytes()))
        assert {k: v for k, v in record.items() if k != "trace"} == row["summary"]
        report["lifetimes"].append(audit(g, record))
    assert seen == expected
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)
    print(
        json.dumps(
            dict(
                status=report["status"],
                operators=len(report["operators"]),
                lifetimes=len(report["lifetimes"]),
                maximum_rss_kib=report["maximum_rss_kib"],
            )
        )
    )


if __name__ == "__main__":
    main()
