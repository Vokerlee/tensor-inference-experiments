"""Independently replay saved-geometry scope counts; no producer imports."""

from fractions import Fraction
import gzip
import hashlib
import json
from math import prod
from pathlib import Path
import zipfile


DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[2]


def load_input(name, digest):
    raw = (ROOT / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    return json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)


def vectors(m, k, n, width):
    return m * len(range(0, k, width)) * len(range(0, n, 128))


def main():
    manifest = json.loads((DIRECTORY / "manifest.json").read_text())
    archive = DIRECTORY / manifest["archive"]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == manifest["archive_sha256"]
    with zipfile.ZipFile(archive) as bundle:
        assert len(bundle.namelist()) == len(set(bundle.namelist()))
        assert set(bundle.namelist()) == set(manifest["members"])
        for name, digest in manifest["members"].items():
            assert hashlib.sha256(bundle.read(name)).hexdigest() == digest
        initial = json.loads(bundle.read("data/initial.json"))
        final = json.loads(bundle.read("data/with-convolution-projections.json"))
        assert initial["input_sha256"] == final["input_sha256"]
        for label, record in (("initial", initial), ("with-convolution-projections", final)):
            for name, digest in record["source_sha256"].items():
                member = manifest["sources"][label][name]
                assert hashlib.sha256(bundle.read(member)).hexdigest() == digest
    inputs = {name: load_input(name, digest) for name, digest in final["input_sha256"].items()}
    pipeline = next(record for name, record in inputs.items() if name.endswith("pipeline-profile.json"))
    dense_matrices = pipeline["components"]["denoiser"]["matrix_shapes"]
    conv_names = {row["name"] for row in dense_matrices if row["kind"] == "Conv2d"}
    summary = []
    for before, after in zip(initial["records"], final["records"], strict=True):
        assert all(after[key] == value for key, value in before.items() if key != "modes")
        for old_mode, new_mode in zip(before["modes"], after["modes"], strict=True):
            assert all(new_mode[key] == value for key, value in old_mode.items())
        source = inputs[after["path"]]["denoiser"]
        t, d, count = after["tokens"], 32, 36 * 28
        assert after["heads"] == 36 and after["dimension"] == 32 and after["layers"] == 28
        macs = 2 * t * d * (d + 1) * count
        assert macs == after["core_macs"]
        assert macs == source["explicit_matrix_macs"] - sum(row["macs"] for row in source["linear_calls"])
        assert after["core_mac_fraction"] == str(Fraction(macs, source["matrix_and_convolution_macs"]))
        for row in after["modes"]:
            width = 128 if row["mode"] == "bf16" else 256
            first = (vectors(d + 1, t, d, width), vectors(d, t, d + 1, width))
            second = (vectors(d + 1, d, t, width), vectors(t, d, d + 1, width))
            assert [item["vectors"] for item in row["first_choices"]] == list(first)
            assert [item["vectors"] for item in row["second_choices"]] == list(second)
            best = count * (min(first) + min(second))
            assert row["best_vectors"] == best and row["original_vectors"] == count * (first[0] + second[0])
            linear = sum(vectors(prod(item["output_shape"][:-1]), item["input_shape"][-1],
                                 item["output_shape"][-1], width) for item in source["linear_calls"])
            convolution = sum(vectors(prod(item["output_shape"][2:]) * item["output_shape"][0],
                                      item["input_shape"][1], item["output_shape"][1], width)
                              for item in source["convolution_calls"] if item["name"] in conv_names)
            dense = linear + convolution
            assert row["linear_vectors"] == linear
            assert row["convolution_projection_vectors"] == convolution
            assert row["dense_projection_vectors"] == dense
            assert row["lhs_capacity_bytes"] == 256 * best
            assert row["fp32_return_capacity_bytes"] == 512 * best
            for kind, other in (("linear", linear), ("dense", dense)):
                assert row[f"core_fraction_of_core_plus_{kind}_vectors"] == str(Fraction(best, best + other))
                ratio = Fraction(row[f"core_energy_per_vector_over_{kind}_for_ten_percent"])
                assert ratio * best / (ratio * best + other) == Fraction(1, 10)
            summary.append(dict(tokens=t, mode=row["mode"], core_vectors=best, dense_vectors=dense,
                                core_issue_percent=float(Fraction(100 * best, best + dense)),
                                ten_percent_energy_price_ratio=float(Fraction(dense, 9 * best))))
    assert len(summary) == 4
    print(json.dumps(dict(status="complete", versions=2, cases=summary,
                          original_counts_preserved=True, energy_or_quality_measured=False)))


if __name__ == "__main__":
    main()
