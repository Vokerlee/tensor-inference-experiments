"""Verify archived payloads and independently recount saved source decisions.

Run with the experiments environment. No model or capture tensors are loaded.
Git verifies the recorded runtime against its original public source commit.
"""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np


MENUS = (
    "signed_direct", "previous_five", "optimistic_four_or_previous",
    "single_mix_augmented", "five_only_augmented",
)
LEGACY_NAMES = dict(zip(MENUS[:4], (
    "signed_direct_vectors", "bidirectional_signed_five_vectors",
    "optimistic_four_or_existing_vectors", "single_mix_vectors",
)))


def digest(value):
    return sha256(value).hexdigest()


def checked_members(path, records):
    with zipfile.ZipFile(path) as archive:
        assert sorted(archive.namelist()) == sorted(row["member"] for row in records)
        values = {}
        for row in records:
            value = archive.read(row["member"])
            assert len(value) == row["bytes"] and digest(value) == row["sha256"]
            values[row["member"]] = value
    return values


def audit(directory):
    root = directory.parents[2]
    evidence = json.loads((directory / "evidence.json").read_text())
    for key in ("plan_bundle", "historical_bundle"):
        assert digest((directory / evidence[key]).read_bytes()) == evidence[key + "_sha256"]
    plans = checked_members(directory / evidence["plan_bundle"], evidence["row_plans"])
    history = checked_members(directory / evidence["historical_bundle"], evidence["historical_files"])
    legacy = json.loads(history["single-mix-five-v5-20261209-evidence.json"])
    assert legacy["source_sha256"] == digest(history["single-mix-five-v5-20261209.py"])
    legacy_rows = {row["source_arrays"]: row for row in legacy["operators"]}
    matched_legacy = 0
    used_plans = set()
    results = []
    for entry in json.loads((directory / "index.json").read_text())["files"]:
        compressed = (directory / entry["archive"]).read_bytes()
        payload = gzip.decompress(compressed)
        assert len(compressed) == entry["archive_bytes"]
        assert digest(compressed) == entry["archive_sha256"]
        assert len(payload) == entry["payload_bytes"] and digest(payload) == entry["payload_sha256"]
        report = json.loads(payload)
        assert report["status"] == "complete" and not report["experiments"]["dirty"]
        commit = report["experiments"]["commit"]
        for name, expected in report["source_sha256"].items():
            source = subprocess.check_output(
                ["git", "show", f"{commit}:scripts/{name}"], cwd=root,
            )
            assert digest(source) == expected == evidence["runtime_sources_sha256"][name]
        kind = "sana" if "sana" in entry["source"] else "wan"
        manifest_bytes = (directory / "input-manifests" / f"{kind}.json").read_bytes()
        assert digest(manifest_bytes) == report["manifest_sha256"]
        assert digest(manifest_bytes) == evidence["input_manifests"][kind + ".json"]
        manifest = json.loads(manifest_bytes)
        assert len(manifest["sources"]) == len(report["operators"])
        totals = dict.fromkeys(MENUS, 0)
        weighted = dict.fromkeys(MENUS, 0)
        by_capture = defaultdict(lambda: dict.fromkeys(MENUS, 0))
        groups = 0
        for original, row in zip(manifest["sources"], report["operators"], strict=True):
            assert original == row["source"] and row["status"] == "complete"
            member = str(Path(entry["source"]).parent / row["arrays"])
            assert digest(plans[member]) == row["arrays_sha256"]
            used_plans.add(member)
            with np.load(BytesIO(plans[member]), allow_pickle=False) as arrays:
                shape = arrays[MENUS[0]].shape
                assert len(shape) == 2 and np.prod(shape) == row["row_groups"]
                assert arrays["exponents"].shape == (4, *shape)
                assert np.all(np.abs(arrays["exponents"].astype(int)) <= 50)
                for sign in (-1, 1):
                    assert arrays[f"legal_{sign}"].dtype == np.bool_
                    assert arrays[f"legal_{sign}"].shape == shape
                panels = (original["output_channels"] + 127) // 128
                assert panels == row["n128_panels"]
                for key in MENUS:
                    costs = arrays[key]
                    assert costs.shape == shape and costs.dtype == np.int8
                    assert np.all((costs >= 0) & (costs <= 6))
                    count = int(costs.sum())
                    assert count == row["counts"][key]
                    assert count * panels == row["n128_weighted"][key]
                    totals[key] += count
                    weighted[key] += count * panels
                    by_capture[original["capture"]][key] += count * panels
                assert np.all(arrays["single_mix_augmented"] <= arrays["optimistic_four_or_previous"])
                assert np.all(arrays["five_only_augmented"] <= arrays["previous_five"])
                if kind == "sana":
                    old = legacy_rows[original["arrays"]]
                    assert original["arrays_sha256"] == old["source_arrays_sha256"]
                    assert shape[0] * shape[1] == old["row_groups"]
                    for key, old_key in LEGACY_NAMES.items():
                        assert row["counts"][key] == old[old_key]
                    assert row["counts"]["previous_five"] - row["counts"]["five_only_augmented"] == old["five_only_upper_increment"]
                    for index, sign in enumerate((-1, 1)):
                        assert int(arrays[f"legal_{sign}"].sum()) == old["eligibility"][index]["legal"]
                    matched_legacy += 1
            groups += row["row_groups"]
        assert totals == report["totals"] and weighted == report["n128_weighted"]
        deltas = [
            weighted["optimistic_four_or_previous"] - weighted["single_mix_augmented"],
            weighted["previous_five"] - weighted["five_only_augmented"],
        ]
        conservative_interval = [
            min(deltas) / weighted["previous_five"],
            max(deltas) / weighted["optimistic_four_or_previous"],
        ]
        results.append(dict(
            dataset=kind, operators=len(report["operators"]), row_groups=groups,
            weighted=weighted, incremental_vectors=deltas,
            menu_fraction_interval=conservative_interval, by_capture=dict(by_capture),
        ))
    assert used_plans == set(plans) and matched_legacy == 48
    return dict(status="complete", plans=len(plans), historical_files=len(history),
                sana_legacy_operator_matches=matched_legacy, datasets=results,
                audit_source_sha256=digest(Path(__file__).read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(Path(__file__).resolve().parent)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "datasets"}))


if __name__ == "__main__":
    main()
