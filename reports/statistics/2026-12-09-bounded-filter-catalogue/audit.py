"""Independently verify bounded-filter receipts without inputs or model imports."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def identity(data):
    return dict(bytes=len(data), sha256=sha256(data).hexdigest())


def canonical(values):
    first = next(value for value in values if value)
    return tuple(value if first > 0 else -value for value in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = json.loads((HERE / "evidence.json").read_text())
    for name, expected in evidence["payloads"].items():
        assert identity((HERE / name).read_bytes()) == expected, name
    for filename, key in (("row-plans.zip", "row_plan_members"),
                          ("development-history.zip", "history_members")):
        with zipfile.ZipFile(HERE / filename) as archive:
            assert set(archive.namelist()) == set(evidence[key])
            assert len(archive.namelist()) == len(set(archive.namelist()))
            for name, expected in evidence[key].items():
                assert identity(archive.read(name)) == expected
    catalogue = json.loads((HERE / "catalogue.json").read_text())
    algorithms = catalogue["algorithms"]
    expected = np.zeros((2, 4, 3), dtype=np.int64)
    for output in range(2):
        for tap in range(3):
            expected[output, output + tap, tap] = 1
    histogram = Counter()
    for algorithm in algorithms:
        actual = np.zeros_like(expected)
        forms, banks = set(), set()
        contributions = 0
        for term in algorithm["terms"]:
            source, weight, output = (np.array(term[key]) for key in ("source", "weight", "output"))
            actual += output[:, None, None] * source[None, :, None] * weight[None, None, :]
            forms.add(canonical(source))
            banks.add(tuple(weight))
            contributions += int(np.abs(output).sum())
        np.testing.assert_array_equal(actual, expected)
        additions = int(sum(np.count_nonzero(form) - 1 for form in forms))
        assert sorted(forms) == [tuple(form) for form in algorithm["unique_source_forms"]]
        assert sorted(banks) == [tuple(bank) for bank in algorithm["weight_banks"]]
        assert additions == algorithm["source_additions_per_lane"]
        assert contributions == algorithm["output_contributions"]
        histogram[(len(banks), additions, contributions)] += 1
    assert {str(key): value for key, value in sorted(histogram.items())} == evidence["structural"]["bank_addition_output_histogram"]
    verified_sources = set()
    summaries = []
    plans = 0
    with zipfile.ZipFile(HERE / "row-plans.zip") as archive:
        for dataset in ("sana", "wan"):
            reports = {version: json.loads(gzip.decompress((HERE / f"results/{dataset}-{version}.json.gz").read_bytes()))
                       for version in ("prototype", "public")}
            report = reports["public"]
            assert report["status"] == reports["prototype"]["status"] == "complete"
            assert sha256((HERE / f"input-manifests/{dataset}.json").read_bytes()).hexdigest() == report["manifest_sha256"]
            assert sha256((HERE / "catalogue.json").read_bytes()).hexdigest() == report["catalogue_sha256"]
            assert report["algorithms"] == algorithms
            manifest = json.loads((HERE / f"input-manifests/{dataset}.json").read_text())
            assert [row["source"] for row in report["operators"]] == manifest["sources"]
            commit = report["experiments"]["commit"]
            assert report["experiments"]["dirty"] is False
            for name, digest in report["source_sha256"].items():
                blob = subprocess.check_output(["git", "show", f"{commit}:scripts/{name}"], cwd=ROOT)
                assert sha256(blob).hexdigest() == digest
                verified_sources.add((commit, name))
            totals = {key: 0 for key in report["totals"]}
            for old, row in zip(reports["prototype"]["operators"], report["operators"], strict=True):
                containers = {}
                for version, record in (("prototype", old), ("public", row)):
                    data = archive.read(f"{dataset}/{version}/{record['arrays']}")
                    assert sha256(data).hexdigest() == record["arrays_sha256"]
                    with np.load(BytesIO(data), allow_pickle=False) as arrays:
                        containers[version] = {key: arrays[key] for key in arrays.files}
                before, after = containers["prototype"], containers["public"]
                for key, value in before.items():
                    target = "catalogue_argmin" if key == "selected_algorithm" else key
                    np.testing.assert_array_equal(value, after[target])
                costs = after["algorithm_costs"]
                assert costs.shape[0] == len(algorithms)
                assert np.all(((costs >= 0) & (costs <= 5)) | (costs == 100))
                argmin = np.argmin(costs, axis=0)
                np.testing.assert_array_equal(argmin, after["catalogue_argmin"])
                for previous, selected in (("previous_with_four", "selected_with_four"),
                                           ("previous_five_only", "selected_five_only")):
                    np.testing.assert_array_equal(np.minimum(after[previous], costs.min(axis=0)), after[selected])
                improved = after["selected_with_four"] < after["previous_with_four"]
                np.testing.assert_array_equal(improved, after["improved_over_previous"])
                assert row["algorithm_eligible"] == [int((value < 100).sum()) for value in costs]
                assert row["algorithm_selected"] == [int(((argmin == i) & improved).sum()) for i in range(len(algorithms))]
                assert row["row_groups"] == improved.size
                assert row["common_domain"] == int(after["common_domain"].sum())
                panels = (row["source"]["output_channels"] + 127) // 128
                assert row["panels"] == panels
                counts = dict(
                    weighted_previous=int(after["previous_with_four"].sum()) * panels,
                    weighted_catalogue=int(after["selected_with_four"].sum()) * panels,
                    weighted_previous_five=int(after["previous_five_only"].sum()) * panels,
                    weighted_catalogue_five=int(after["selected_five_only"].sum()) * panels,
                    improved_rows=int(improved.sum()), row_groups=improved.size,
                )
                assert all(row[key] == old[key] == value for key, value in counts.items())
                for key, value in counts.items():
                    totals[key] += value
                plans += 1
            assert totals == report["totals"] == reports["prototype"]["totals"]
            summaries.append(dict(dataset=dataset, operators=len(report["operators"]), totals=totals))
    result = dict(status="complete", catalogue_algorithms=len(algorithms),
                  row_plan_pairs=plans, verified_public_modules=len(verified_sources), summaries=summaries,
                  evidence_sha256=sha256((HERE / "evidence.json").read_bytes()).hexdigest())
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
