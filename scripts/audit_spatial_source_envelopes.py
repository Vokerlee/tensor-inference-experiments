"""Recount saved source envelopes without importing their planner or pricers.

Checks geometry, packet byte extents, inverse work and every scenario sum.
Saved price endpoints are accepted from the earlier numerical audit; this is
not a repeated neural-network run or a new numerical certificate.
"""

import argparse
from collections import Counter
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def rounded(value, unit):
    return -(-int(value) // unit)


def query_count(seed, truth):
    """Independent scalar replay of the declared bounded bracketing search."""
    tested = {seed}
    if seed >= truth:
        left, right = -33, seed
        if seed > -32:
            tested.add(seed - 1)
            if seed - 1 >= truth:
                right -= 1
            else:
                left = seed - 1
    else:
        left, right = seed, 16
        tested.add(seed + 1)
        if seed + 1 >= truth:
            right = seed + 1
        else:
            left = seed + 1
    while right - left > 1:
        trial = (left + right) // 2
        tested.add(trial)
        if trial < truth:
            left = trial
        else:
            right = trial
    tested.add(right)
    if right > -32:
        tested.add(right - 1)
    assert right == truth
    return len(tested)


def reconstruct(call, widths, truth, cold, inverse, lookup):
    h, w, k, n = call["shape"]
    tiles, rows, groups, panels = (
        (h // 4) * (w // 4),
        h * w,
        rounded(k, 256),
        rounded(n, 128),
    )
    assert widths.shape == (tiles, 16) and np.isin(widths, (0, 4, 6, 8)).all()
    edges = rows - tiles * 16
    active = widths > 0
    kept = int(active.sum()) + edges
    assert edges == call["direct_edge_rows"] and kept == call["retained_rows"]
    assert truth.shape == cold.shape == (tiles,)
    assert np.all((truth >= -32) & (truth <= 16))
    assert int(cold.sum()) == call["source_price_evaluations"]
    hinted = int(cold[0]) if tiles else 0
    for seed, endpoint in zip(truth[:-1], truth[1:], strict=True):
        hinted += int(lookup[int(seed) + 32, int(endpoint) + 32])
    adds = 0
    if inverse:
        assert active[:, 0].all()
        grid = active.reshape(tiles, 4, 4)
        for half in (1, 2):
            for i, j in product(range(half), repeat=2):
                count = (
                    grid[:, i, j + half].astype(int)
                    + grid[:, i + half, j]
                    + grid[:, i + half, j + half]
                )
                adds += int(np.take((0, 2, 6, 8), count).sum())
    assert adds * n == call["compiled_inverse_adds"]
    assert call["compiled_inverse_halves"] == 0

    def fixed_bytes(count, bits):
        return sum(
            rounded(count * (2 + rounded(min(256, k - start) * bits, 8)), 64) * 64
            for start in range(0, k, 256)
        )

    packet_bytes = tiles * 64 + (rounded(4 * (tiles + 1), 64) * 64 if tiles else 0)
    for start in range(0, k, 256):
        length = min(256, k - start)
        strips = (active * 2 + (widths.astype(int) * length + 7) // 8).sum(axis=1)
        packet_bytes += int(((strips + 63) // 64 * 64).sum())
    packet_bytes += fixed_bytes(edges, 8)
    expected = dict(
        layer=call["layer"],
        input_index=call["input_index"],
        shape=call["shape"],
        packets=tiles,
        source_values=rows * k,
        retained_rows=kept,
        final_vectors=rows * panels,
        packed_source_bytes=packet_bytes,
        fixed_packed_bytes={
            str(bits): fixed_bytes(rows, bits) for bits in (5, 6, 7, 8)
        },
        queries=dict(cold=int(cold.sum()), last=hinted),
        dense_matrix_vector_issues=rows * groups * panels,
        retained_matrix_vector_issues=kept * groups * panels,
        dense_fused_partial_bias_uops=(groups + 1) * rows * panels,
        retained_fused_partial_bias_uops=(groups * kept + rows) * panels,
        dense_separate_partial_bias_uops=2 * groups * rows * panels,
        retained_separate_partial_bias_uops=((2 * groups - 1) * kept + rows) * panels,
        inverse_add_uops=adds * panels,
        inverse_half_uops=0,
        full_inverse_add_uops=40 * tiles * panels if inverse else 0,
        full_inverse_half_uops=0,
        source_transform_adds=call["source_transform_adds"],
        integer_square_values=call["integer_square_values"],
    )
    for key in ("dense", "retained"):
        assert (
            expected[key + "_matrix_vector_issues"] * 32768
            == call[key + "_k256_n128_products"]
        )
    return expected


def check_record(record, expected):
    for key, value in expected.items():
        assert record[key] == value, key


def recount(records, contract):
    stages = {}
    for row in records:
        bandwidth = contract["source_bytes"]
        if contract["source"] == "packed":
            before = row["fixed_packed_bytes"][str(contract["fixed_bits"])]
            after = row["packed_source_bytes"]
        else:
            before = after = row["source_values"] * (
                4 if contract["source"] == "fp32" else 2
            )
        dense = max(
            rounded(before, bandwidth),
            row["dense_matrix_vector_issues"],
            row["dense_fused_partial_bias_uops"],
            row["final_vectors"],
        )
        inverse = row["inverse_add_uops"]
        lanes = contract["inverse_lanes"]
        candidate = max(
            rounded(after, bandwidth),
            row["retained_matrix_vector_issues"],
            row["retained_fused_partial_bias_uops"] + (0 if lanes else inverse),
            row["final_vectors"],
            rounded(inverse, lanes) if lanes else 0,
            rounded(row["queries"][contract["predictor"]], contract["query_units"])
            if contract["query_units"]
            else 0,
        )
        counts = stages.setdefault(row["layer"].split(".")[1], Counter())
        counts.update(
            dense=dense,
            candidate=candidate,
            calls=1,
            shorter=int(candidate < dense),
            equal=int(candidate == dense),
            longer=int(candidate > dense),
            dense_source_at_max=int(rounded(before, bandwidth) == dense),
            candidate_source_at_max=int(rounded(after, bandwidth) == candidate),
        )
    total = Counter()
    for stage in stages.values():
        total.update(stage)
    return dict(
        totals=dict(total), stages={key: dict(value) for key, value in stages.items()}
    )


def check_scenarios(records, scenarios):
    keys = set()
    for item in scenarios:
        contract = item["contract"]
        key = tuple(
            contract[name]
            for name in (
                "source",
                "source_bytes",
                "inverse_lanes",
                "predictor",
                "query_units",
                "fixed_bits",
            )
        )
        assert key not in keys
        keys.add(key)
        expected = recount(records, contract)
        assert item["totals"] == expected["totals"]
        assert item["stages"] == expected["stages"]
    required = {
        (source, bandwidth, lanes, predictor, units, bits)
        for source, bandwidth, lanes, (predictor, units) in product(
            ("fp32", "bf16", "packed"),
            (256, 512, 1024),
            (0, 1, 2, 4),
            (("cold", 0), ("cold", 1), ("cold", 4), ("last", 1), ("last", 4)),
        )
        for bits in ((5, 6, 7, 8) if source == "packed" else (6,))
    }
    assert keys == required


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    profile = json.loads(args.profile.read_text())
    parent_path = ROOT / profile["parent"]["path"]
    assert digest(parent_path) == profile["parent"]["sha256"]
    parent = json.loads(gzip.decompress(parent_path.read_bytes()))
    assert profile["status"] == parent["status"] == "complete"
    assert profile["settings"] == parent["settings"]
    assert not profile["experiments"]["dirty"]
    lookup = np.array(
        [
            [query_count(seed, truth) for truth in range(-32, 17)]
            for seed in range(-32, 17)
        ]
    )
    parents = {
        case["case"]: case for case in parent["cases"] if "energy-t" in case["case"]
    }
    assert [case["case"] for case in profile["cases"]] == list(parents)
    checked = []
    for case in profile["cases"]:
        original = parents[case["case"]]
        arrays = ROOT / case["array"]["path"]
        assert digest(arrays) == case["array"]["sha256"] == original["arrays_sha256"]
        assert case["inherited_metrics"] == {
            key: value
            for key, value in original["metrics"].items()
            if key != "predictions"
        }
        assert len(case["records"]) == len(original["calls"]) == 3600
        with np.load(arrays, allow_pickle=False) as data:
            for record, call in zip(case["records"], original["calls"], strict=True):
                prefix = call["trace_prefix"]
                expected = reconstruct(
                    call,
                    data[prefix + "-widths"],
                    data[prefix + "-joint-high_prices"],
                    data[prefix + "-joint-evaluations"],
                    not case["case"].startswith("identity"),
                    lookup,
                )
                check_record(record, expected)
        check_scenarios(case["records"], case["scenarios"])
        checked.append(
            dict(
                case=case["case"],
                calls=len(case["records"]),
                scenarios=len(case["scenarios"]),
                array_sha256=digest(arrays),
            )
        )
        print("AUDITED", checked[-1], flush=True)
    report = dict(
        status="complete",
        **provenance,
        profile=dict(path=str(args.profile), sha256=digest(args.profile)),
        checked=checked,
        scope="Geometry, independently reconstructed counts/bytes, causal-last search work and every demand sum. Not new network quality, numerical endpoints, physical circuitry or a causal schedule.",
    )
    args.output.mkdir(exist_ok=False)
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
