"""Independent selected-row SVD replay; no producer Gram or partition helper."""

import argparse
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

from experiment_evidence import save_report


ROOT = Path(__file__).resolve().parents[1]


def replay_variant(weight, record):
    geometry, frontier = record["geometry"], record["frontier"]
    assert geometry["shape"] == [768, 192] and geometry["panel_width"] == 128
    assert geometry["panels"] == 6 and geometry["lower_values_are_numerical_not_certified"]
    table = geometry["subsets"]
    assert len(table) == 64
    largest = float(np.linalg.svd(weight, compute_uv=False)[0]**2)
    tolerance = 1e-9 * largest
    np.testing.assert_allclose(geometry["lambda_max"], largest, rtol=1e-10)
    lower = []
    max_disagreement = 0.0
    for mask, item in enumerate(table):
        indices = [i for i in range(768) if mask & (1 << (i // 128))]
        value = (float(np.linalg.svd(weight[indices], compute_uv=False)[-1]**2)
                 if len(indices) >= 192 else 0.0)
        assert item["mask"] == mask and item["rows"] == len(indices)
        assert item["structural_zero"] == (len(indices) < 192)
        assert abs(item["lower"] - value) <= tolerance
        assert abs(item["raw_min"] - value) <= tolerance
        max_disagreement = max(max_disagreement, abs(item["lower"] - value))
        lower.append(value)
    partitions = {}
    for assignment in product((0, 1), repeat=5):
        sides = (0, *assignment)
        masks = [sum(1 << j for j, side in enumerate(sides) if side == group)
                 for group in (0, 1)]
        partitions[masks[0]] = lower[masks[0]] + lower[masks[1]]
    assert len(partitions) == len(frontier["partitions"]) == 32
    assert {row["mask"] for row in frontier["partitions"]} == set(partitions)
    for item in frontier["partitions"]:
        assert item["mask"] ^ item["complement"] == 63
        assert abs(item["lower"] - partitions[item["mask"]]) <= 2 * tolerance
    one, two = lower[63], min(partitions.values())
    assert abs(frontier["one_copy"] - one) <= tolerance
    assert abs(frontier["two_copies"] - two) <= 2 * tolerance
    assert partitions[frontier["best_mask"]] <= two + 2 * tolerance
    np.testing.assert_allclose(frontier["two_to_one"], two / one, rtol=1e-8)
    np.testing.assert_allclose(frontier["source_error_ratio_thresholds"],
                               [math.sqrt(largest / one), math.sqrt(largest / two)], rtol=1e-8)
    assert frontier["independent_panel_floor"] == 0
    return dict(subsets=64, partitions=32, maximum_absolute_disagreement=max_disagreement,
                one_copy=one, two_copies=two,
                thresholds=[math.sqrt(largest / one), math.sqrt(largest / two)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.output / "report.json").read_text())
    assert report["status"] == "complete" and report["numerical_not_certified"]
    assert report["fixed_grid_required"] and not report["activations_or_inference"]
    assert not report["native_arithmetic_or_energy_validated"]
    manifest_path = Path(__file__).with_name("full_operator_cases.json")
    assert sha256(manifest_path.read_bytes()).hexdigest() == report["selection_sha256"]
    expected_case = json.loads(manifest_path.read_text())["cases"][0]
    assert report["case"] == expected_case
    assert len(report["inputs"]["cases"]) == 1
    receipt = report["inputs"]["cases"][0]
    assert receipt["index"] == 0
    total = 0
    weight = None
    for kind in ("weight", "bias"):
        item = receipt["tensors"][kind]
        raw = (args.transient_cache / item["filename"]).read_bytes()
        entry = expected_case[kind]
        assert item["filename"] == f"case00-{kind}.bin"
        assert sha256(raw).hexdigest() == item["sha256"]
        assert len(raw) == item["bytes"] == entry["data_offsets"][1] - entry["data_offsets"][0]
        assert entry["dtype"] == "F32"
        values = np.frombuffer(raw, dtype="<f4").astype(np.float64).reshape(entry["shape"])
        assert np.isfinite(values).all()
        total += len(raw)
        if kind == "weight":
            weight = values
    assert total == report["inputs"]["payload_bytes"] < 1024**2
    for name, digest in report["source_sha256"].items():
        assert Path(name).name == name
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest
    maximum = float(np.abs(weight).max())
    exponent = int(np.ceil(np.log2(maximum / 127)))
    reconstructed = np.rint(weight / (2.0**exponent)) * (2.0**exponent)
    assert np.abs(np.rint(weight / (2.0**exponent))).max() <= 127
    assert report["variants"]["pot_w8"]["pot_exponents"] == [exponent]
    assert report["variants"]["checkpoint"]["pot_exponents"] is None
    assert set(report["variants"]) == {"checkpoint", "pot_w8"}
    audit = dict(status="passed", scope=__doc__, inputs_bytes=total, variants={})
    for name, selected in (("checkpoint", weight), ("pot_w8", reconstructed)):
        audit["variants"][name] = replay_variant(selected, report["variants"][name])
    save_report(args.output / "audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
