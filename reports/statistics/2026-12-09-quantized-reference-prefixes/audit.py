"""Independently audit archived target words, quantization and prefix receipts."""

import argparse
from fractions import Fraction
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


def read_arrays(data):
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def exact_quantizer(values, bits):
    """Use integer ratios for both scale thresholds and nearest-even codes."""
    qmax = 2 ** (bits - 1) - 1
    result = np.empty(values.shape, dtype=np.int16)
    exponents = []
    for i, row in enumerate(values):
        maximum = float(np.abs(row).max())
        if maximum:
            numerator, denominator = maximum.as_integer_ratio()
            exponent = numerator.bit_length() - denominator.bit_length() - (bits - 1)
            while Fraction(numerator, denominator) > qmax * Fraction(2)**exponent:
                exponent += 1
            while Fraction(numerator, denominator) <= qmax * Fraction(2)**(exponent - 1):
                exponent -= 1
        else:
            exponent = 0
        exponents.append(exponent)
        for j, value in enumerate(row):
            numerator, denominator = float(value).as_integer_ratio()
            if exponent < 0:
                numerator <<= -exponent
            else:
                denominator <<= exponent
            integer, remainder = divmod(abs(numerator), denominator)
            integer += (2 * remainder > denominator or
                        (2 * remainder == denominator and integer % 2 == 1))
            integer *= 1 if numerator >= 0 else -1
            result[i, j] = min(qmax, max(-qmax, integer))
    return result, np.asarray(exponents, dtype=np.int32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = json.loads((HERE / "evidence.json").read_text())
    for name, expected in evidence["payloads"].items():
        assert identity((HERE / name).read_bytes()) == expected
    for filename, key in (("pilot-arrays.zip", "pilot_array_members"), ("development-history.zip", "history_members")):
        with zipfile.ZipFile(HERE / filename) as archive:
            assert len(archive.namelist()) == len(set(archive.namelist()))
            assert set(archive.namelist()) == set(evidence[key])
            for name, expected in evidence[key].items():
                assert identity(archive.read(name)) == expected
    reports = {label: json.loads(gzip.decompress((HERE / f"results/{label}.json.gz").read_bytes()))
               for label in ("initial", "bounded", "public")}
    public = reports["public"]
    assert public["experiments"] == dict(commit=evidence["public_commit"], dirty=False)
    for name, digest in public["source_sha256"].items():
        blob = subprocess.check_output(["git", "show", f"{evidence['public_commit']}:scripts/{name}"], cwd=ROOT)
        assert sha256(blob).hexdigest() == digest
    checked_words, repaired_values = 0, 0
    with zipfile.ZipFile(HERE / "pilot-arrays.zip") as archive:
        for label in ("initial", "bounded"):
            for old, new in zip(reports[label]["records"], public["records"], strict=True):
                assert all(new[key] == value for key, value in old.items() if "seconds" not in key)
        for case in range(3):
            inputs = read_arrays(archive.read(f"public/case{case}-inputs.npz"))
            a, b, candidate = (inputs[name] for name in ("a", "b", "candidate"))
            target = np.zeros(candidate.shape, dtype=np.float32)
            for k in range(a.shape[1]):
                product = (a[:, k, None] * b[None, k]).astype(np.float32)
                target = (target + product).astype(np.float32)
            ai, bi, ci = ((value.astype(np.float64) * scale).astype(np.int64)
                          for value, scale in ((a, 16), (b, 16), (candidate, 256)))
            true_product = ai @ bi
            for bits in (4, 8):
                expected_q, expected_e = exact_quantizer(target, bits)
                for method in ("source-bound", "sketch"):
                    name = f"case{case}-a{bits}-{method}.npz"
                    current = read_arrays(archive.read("public/" + name))
                    for label in ("initial", "bounded"):
                        previous = read_arrays(archive.read(label + "/" + name))
                        assert set(previous) == set(current)
                        for key in previous:
                            np.testing.assert_array_equal(previous[key], current[key])
                    np.testing.assert_array_equal(current["codes"], expected_q)
                    np.testing.assert_array_equal(current["exponents"], expected_e)
                    mask = current["selected"]
                    np.testing.assert_array_equal(current["reference_values"][mask].view(np.uint32), target[mask].view(np.uint32))
                    assert np.all(mask.sum(axis=1) == current["prefixes"])
                    for i, count in enumerate(current["prefixes"]):
                        assert np.array_equal(np.sort(np.flatnonzero(mask[i])), np.sort(current["order"][i, :count]))
                    record = next(row for row in public["records"] if row["arrays"] == name)
                    assert record["reference_entries"] == int(mask.sum())
                    if method == "sketch":
                        correction = np.where(mask, (target.astype(np.float64) - candidate) * 256, 0).astype(np.int64)
                        residual = true_product - ci - correction
                        maxima = np.max(np.abs(residual), axis=1).astype(np.float64) / 256
                        admitted = ~current["fallback"]
                        assert np.all(current["accepted_u"][admitted] >= maxima[admitted])
                    checked_words += expected_q.size
                    repaired_values += int(mask.sum())
    with zipfile.ZipFile(HERE / "development-history.zip") as history:
        theory = json.loads(history.read("prefix-theory-counterexamples-20261209.json"))
        assert theory["exact_vector_cases"] == 625
        for row in theory["finite_sign_counts"]:
            assert all(int(mask).bit_count() <= 8 for mask in row["prefix_failure_masks"])
            for repetitions, counts in row["counts"].items():
                assert Fraction(counts["failures"], counts["outcomes"]) <= Fraction(5, 2**int(repetitions))
        assert theory["adaptive_attack"]["probability"] > theory["adaptive_attack"]["invalid_prefix_family_bound"]
        assert all(row["reference_entries"] == row["total_entries"] for row in theory["cancellation_cases"])
    result = dict(status="complete", pilot_records=12, independently_quantized_words=checked_words,
                  checked_reference_values=repaired_values, exact_vector_cases=625,
                  public_commit=evidence["public_commit"],
                  evidence_sha256=sha256((HERE / "evidence.json").read_bytes()).hexdigest(),
                  limits=["Validates these recorded outcomes and realized sign events, not a proof over all randomness or arbitrary target arithmetic."])
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
