"""Independent canonical-matrix and recorded service-ledger checks."""

import hashlib
from io import BytesIO
import json
from math import gcd, isclose
from pathlib import Path
from zipfile import ZipFile

import numpy as np

B = np.array([[4, 0, -5, 0, 1, 0], [0, 4, 4, -1, -1, 0],
              [0, -4, 4, 1, -1, 0], [0, -2, -1, 2, 1, 0],
              [0, 2, -1, -2, 1, 0], [0, 4, 0, -5, 0, 1]], dtype=np.int64)
H = np.array([[6, 0, 0], [4, 4, 4], [4, -4, 4],
              [1, 2, 4], [1, -2, 4], [0, 0, 24]], dtype=np.int64)
A = np.array([[1, 1, 1, 1, 1, 0], [0, 1, -1, 2, -2, 0],
              [0, 1, 1, 4, 4, 0], [0, 1, -1, 8, -8, 1]], dtype=np.int64)


def centered(values, modulus):
    return (values + modulus // 2) % modulus - modulus // 2


def main():
    directory = Path(__file__).resolve().parent
    manifest = json.loads((directory / "manifest.json").read_text())
    raw = (directory / manifest["archive"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest["archive_sha256"]
    with ZipFile(BytesIO(raw)) as archive:
        assert sorted(archive.namelist()) == sorted(manifest["members"])
        report = json.loads(archive.read("report.json"))
        values = archive.read("primitives.npz")
    assert hashlib.sha256(values).hexdigest() == report["array_sha256"]
    with np.load(BytesIO(values), allow_pickle=False) as data:
        np.testing.assert_array_equal(data["input_transformed"], B @ data["source"].astype(np.int64) @ B.T)
        witnesses = 0
        for case in report["primitives"]["cases"]:
            modulus = case["modulus"]
            assert gcd(576, modulus) == 1
            compact = centered(data["weights"].astype(np.int64) * pow(576, -1, modulus), modulus)
            np.testing.assert_array_equal(compact, data[f"compact_{modulus}"])
            expanded = centered(H @ compact @ H.T, modulus)
            np.testing.assert_array_equal(expanded, data[f"expanded_{modulus}"])
            products = data[f"products_{modulus}"]
            np.testing.assert_array_equal(centered(A @ products @ A.T, modulus), data[f"inverse_{modulus}"])
            inputs = data[f"fold_inputs_{modulus}"]
            stages = data[f"fold_stages_{modulus}"]
            for stage in stages:
                np.testing.assert_array_equal(stage % modulus, inputs % modulus)
            np.testing.assert_array_equal(data[f"fold_outputs_{modulus}"], centered(inputs, modulus))
            witnesses += compact.size + expanded.size + data[f"inverse_{modulus}"].size + stages.size
    costs = report["admission_costs"]
    totals = costs["totals"]
    for key, value in totals.items():
        assert value == sum(row[key] for row in costs["rows"])
    for row in costs["rows"]:
        assert row["source_alu"] == 228 * row["channels"] * row["source_regions"]
        assert row["inline_weight_alu"] == 144 * row["weight_pairs"]
        assert row["inline_weight_modulo"] == 36 * row["weight_pairs"]
        assert row["inverse_alu"] == 130 * row["output_lanes"]
        assert row["compact_backing_bytes"] == 9 * row["weight_pairs"]
    for row in costs["rates"]:
        repeats = row["repeated_cohorts"]
        budget = totals["hybrid_array_vectors"] * repeats
        alu = totals["inline_weight_alu"] + repeats * (totals["source_alu"] + totals["inverse_alu"])
        modulo = totals["inline_weight_modulo"] + repeats * (totals["source_modulo"] + totals["new_output_modulo"])
        assert isclose(row["ideal_128lane_alu_slots_per_issue"], alu / (128 * budget), rel_tol=1e-14)
        assert isclose(row["ideal_128lane_modulo_slots_per_issue"], modulo / (128 * budget), rel_tol=1e-14)
    parent = directory.parent / "2026-12-09-residue-winograd-range"
    parent_manifest = json.loads((parent / "manifest.json").read_text())
    parent_bytes = (parent / parent_manifest["archive"]).read_bytes()
    assert hashlib.sha256(parent_bytes).hexdigest() == costs["parent_archive_sha256"]
    # Validate that the priced row/field populations come from every old mask.
    with ZipFile(BytesIO(parent_bytes)) as archive:
        dataset = parent_manifest["datasets"][-1]
        parent_report = json.loads(archive.read(dataset + "/report.json"))
        for actual, source in zip(costs["rows"], parent_report["operators"], strict=True):
            for key in ("capture", "layer", "group"):
                assert actual[key] == source[key]
            with np.load(BytesIO(archive.read(dataset + "/" + source["arrays"])), allow_pickle=False) as data:
                chosen = data["live_interval_vectors"] < data["strong_f2_vectors"]
                counts = data["live_interval_panel_counts"]
                used = chosen[None] & (np.arange(4)[:, None, None] < counts)
            assert actual["source_regions"] == int(used.any((0, 2)).sum())
            assert actual["source_fields"] == int(used.any(2).sum())
            channels = source["source_identity"]["shape"][1]
            outputs = source["weight_identity"]["shape"][0]
            columns = np.minimum(128, outputs - np.arange(used.shape[2]) * 128)
            assert actual["weight_pairs"] == int((used.any(1) * columns).sum()) * channels
            assert actual["output_lanes"] == int((used * columns).sum())
            assert actual["expanded_program_bytes"] == source["new_residue_weight_program_payload_bytes"]
    print(json.dumps(dict(status="complete", priced_groups=len(costs["rows"]),
                          checked_primitive_values=witnesses, no_producer_imports=True)))


if __name__ == "__main__":
    main()
