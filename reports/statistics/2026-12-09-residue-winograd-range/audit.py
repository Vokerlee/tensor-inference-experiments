"""Independent reconstruction of every recorded range and panel decision.

No producer transforms/selectors are imported. Original model tensors are not
reloaded; this audits the archived numerical evidence, not raw capture validity.
"""

import hashlib
from io import BytesIO
import json
from math import gcd, prod
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def counts(width, moduli):
    result = np.ones(width.shape, dtype=np.int8)
    for stop in range(1, len(moduli) + 1):
        result += width >= prod(moduli[:stop])
    assert np.all(result <= len(moduli))
    return result


def check_record(archive, directory, row, moduli):
    raw = archive.read(directory + "/" + row["arrays"])
    assert hashlib.sha256(raw).hexdigest() == row["arrays_sha256"]
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    lower = arrays["low"][:, None] * arrays["positive"] + arrays["high"][:, None] * arrays["negative"]
    upper = arrays["high"][:, None] * arrays["positive"] + arrays["low"][:, None] * arrays["negative"]
    np.testing.assert_array_equal(lower, arrays["lower"])
    np.testing.assert_array_equal(upper, arrays["upper"])
    widths = dict(static=np.broadcast_to(254 * (arrays["positive"] - arrays["negative"]), lower.shape),
                  live_symmetric=2 * arrays["symmetric"], live_interval=upper - lower)
    for name, width in widths.items():
        expected = counts(width, moduli)
        np.testing.assert_array_equal(expected, arrays[name + "_column_counts"])
        padded = np.pad(expected, ((0, 0), (0, -expected.shape[1] % 128)))
        panel = padded.reshape(len(lower), -1, 128).max(2)
        np.testing.assert_array_equal(panel, arrays[name + "_panel_counts"])
        active = arrays["active_residue_vectors"]
        use = np.arange(len(moduli))[:, None, None] < panel
        np.testing.assert_array_equal((active * use).sum(0), arrays[name + "_vectors"])
    np.testing.assert_array_equal(np.minimum(arrays["f2_vectors"], arrays["live_interval_vectors"]), arrays["best_vectors"])
    for name, total in row["vectors"].items():
        assert int(arrays[name + "_vectors"].sum()) == total
    witness = arrays["witness_integer_outputs"]
    for j, modulus in enumerate(moduli):
        np.testing.assert_array_equal(witness % modulus, arrays["witness_modular_outputs"][j])
    assert np.all(witness >= lower[:len(witness), :1, None, None])
    assert np.all(witness <= upper[:len(witness), :1, None, None])
    if "strong_f2_vectors" in arrays:
        np.testing.assert_array_equal(np.minimum(arrays["strong_f2_vectors"], arrays["live_interval_vectors"]), arrays["strong_best_vectors"])
        assert np.all(arrays["strong_f2_vectors"] <= arrays["f2_vectors"])
        activity = (arrays["left_active_masks"][:, :, :, None]
                    & arrays["right_active_masks"][:, :, None, :]).sum(1)
        np.testing.assert_array_equal(activity, arrays["active_residue_vectors"])
        selected = arrays["live_interval_vectors"] < arrays["strong_f2_vectors"]
        program = np.zeros_like(arrays["selected_residue_weight_bank_masks"])
        for j in range(len(moduli)):
            for panel in range(selected.shape[1]):
                rows = selected[:, panel] & (arrays["live_interval_panel_counts"][:, panel] > j)
                program[j, :, panel] = arrays["left_active_masks"][j][:, rows].any(1)
                program[j, :, panel] &= arrays["right_active_masks"][j, :, panel]
        np.testing.assert_array_equal(program, arrays["selected_residue_weight_bank_masks"])
        assert row["new_residue_weight_program_payload_bytes"] == int(program.sum()) * 32768
        assert row["avoided_argument_return_bytes"] == int((arrays["strong_f2_vectors"] - arrays["strong_best_vectors"]).sum()) * 768
    return arrays


def main():
    directory = Path(__file__).resolve().parent
    manifest = json.loads((directory / "manifest.json").read_text())
    archive_path = directory / manifest["archive"]
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == manifest["archive_sha256"]
    all_arrays, records, witnesses = [], 0, 0
    with ZipFile(archive_path) as archive:
        assert sorted(archive.namelist()) == sorted(manifest["members"])
        for dataset in manifest["datasets"]:
            report = json.loads(archive.read(dataset + "/report.json"))
            assert report["status"] == "complete"
            by_identity = {}
            for row in report["operators"]:
                arrays = check_record(archive, dataset, row, report["moduli"])
                identity = (row["capture"], row["layer"], row["group"])
                by_identity[identity] = arrays
                records += 1
                witnesses += arrays["witness_integer_outputs"].size
            all_arrays.append(by_identity)
        for identity, arrays in all_arrays[0].items():
            for name, value in arrays.items():
                np.testing.assert_array_equal(value, all_arrays[1][identity][name])
        scaled = json.loads(archive.read("residue-screen-summary-20261209.json"))["scaled_output_basis_gate"]
        for case in scaled:
            period = prod(case["base"])
            effective = period // gcd(case["common_scale"], period)
            image = (case["common_scale"] * np.arange(period, dtype=np.int64)) % period
            assert len(np.unique(image)) == case["distinct_scaled_outputs"] == effective
        capacity = json.loads(archive.read("residue-streaming-capacity-20261209.json"))
        for name, components in capacity["components"].items():
            assert sum(components.values()) == capacity["payloads"][name] <= capacity["caps"][name]
    print(json.dumps(dict(status="complete", records=records, integer_witness_values=witnesses,
                          all_original_arrays_equal=True, range_decisions_and_bank_counts_checked=True)))


if __name__ == "__main__":
    main()
