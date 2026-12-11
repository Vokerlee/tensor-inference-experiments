"""Independently replay full-operator spectra from hash-bound transient intervals.

Does not import the numerical producer, parameter reader or geometry module.
The independently assembled Gram matrices use the same trusted NumPy/LAPACK
backend; this is a numerical diagnostic audit, not a certified eigensolver.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


def load_tensor(cache, case, receipt, kind):
    info = receipt["tensors"][kind]
    raw = (cache / info["filename"]).read_bytes()
    assert len(raw) == info["bytes"] and sha256(raw).hexdigest() == info["sha256"]
    entry = case[kind]
    if entry["dtype"] == "F32":
        data = np.frombuffer(raw, "<f4")
    else:
        assert entry["dtype"] == "BF16"
        bits = np.frombuffer(raw, "<u2").astype("<u4") * np.uint32(65536)
        data = bits.view("<f4")
    assert np.isfinite(data).all()
    return data.astype(np.float64).reshape(entry["shape"])


def prepare(weight):
    output = np.empty_like(weight)
    exponents = []
    for first in range(0, weight.shape[1], 256):
        block = weight[:, first:first + 256]
        maximum = float(np.max(np.abs(block)))
        exponent = int(math.ceil(math.log2(maximum / 127))) if maximum else 0
        step = 2.0 ** exponent
        codes = np.round(block / step)
        assert np.max(np.abs(codes)) <= 127
        output[:, first:first + 256] = codes * step
        exponents.append(exponent)
    return output, exponents


def independent_spectrum(weight, centered):
    outputs, inputs = weight.shape
    values = weight - weight.mean(axis=0) if centered else weight
    if outputs >= inputs:
        gram = np.zeros((inputs, inputs), dtype=np.float64)
        for start in range(0, outputs, 128):
            block = values[start:start + 128]
            gram += block.T @ block
    else:
        gram = values @ values.T
    return np.linalg.eigvalsh(gram), gram


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--transient-cache", type=Path, required=True)
    args = parser.parse_args()
    selection_path = Path(__file__).with_name("full_operator_cases.json")
    selection = json.loads(selection_path.read_text())
    report_path = args.directory / "report.json"
    report = json.loads(report_path.read_text())
    assert report["status"] == "complete" and len(report["cases"]) == 8
    assert report["selection_sha256"] == sha256(selection_path.read_bytes()).hexdigest()
    assert report["inputs"]["payload_bytes"] <= selection["maximum_payload_bytes"]
    comparisons = 0
    largest_relative_difference = 0.0
    for case, receipt, result in zip(
        selection["cases"], report["inputs"]["cases"], report["cases"], strict=True
    ):
        assert case["index"] == receipt["index"] == result["index"]
        weight = load_tensor(args.transient_cache, case, receipt, "weight")
        weight = weight.reshape(weight.shape[0], -1)
        bias = load_tensor(args.transient_cache, case, receipt, "bias") if case["bias"] else np.zeros(weight.shape[0])
        assert np.isclose(np.linalg.norm(bias), result["bias_norm"], rtol=1e-12, atol=1e-14)
        path = args.directory / result["statistics"]
        assert sha256(path.read_bytes()).hexdigest() == result["statistics_sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            assert set(arrays.files) == {v + "_" + n for v in ("checkpoint", "pot_w8") for n in ("linear", "centered")}
            for variant in ("checkpoint", "pot_w8"):
                matrix, exponents = (weight, None) if variant == "checkpoint" else prepare(weight)
                metrics = result["variants"][variant]
                assert metrics["weight_pot_exponents"] == exponents
                assert np.isclose(metrics["weight_relative_reconstruction_error"], np.linalg.norm(matrix - weight) / np.linalg.norm(weight), rtol=1e-12, atol=1e-14)
                outputs, inputs = matrix.shape
                for name in ("linear", "centered"):
                    eigenvalues, gram = independent_spectrum(matrix, name == "centered")
                    saved = arrays[variant + "_" + name]
                    difference = float(np.max(np.abs(saved - eigenvalues)))
                    scale = float(np.max(np.abs(eigenvalues)))
                    assert difference <= 1e-9 * scale + 1e-12
                    largest_relative_difference = max(largest_relative_difference, difference / scale)
                    rank = min(outputs - (name == "centered"), inputs)
                    low = float(eigenvalues[0]) if rank == inputs else 0.0
                    high = float(eigenvalues[-1])
                    actual = metrics[name]
                    assert actual["rank_cap"] == rank
                    assert abs(actual["source_lambda_min"] - low) <= high * 1e-9 + 1e-12
                    assert np.isclose(actual["lambda_max"], high, rtol=1e-10)
                    resolved = rank == inputs and low > high * 1e-12
                    assert actual["numerically_resolved_injective"] == resolved
                    if resolved:
                        condition = math.sqrt(high / low)
                        assert np.isclose(actual["condition"], condition, rtol=2e-6)
                        for eps in (0.01, 0.02, 0.05):
                            assert np.isclose(actual["source_relative_limits"][str(eps)], eps / condition, rtol=2e-6)
                            angle = 2 * math.atan(math.tan(math.asin(eps / 2)) / condition) * 180 / math.pi
                            assert np.isclose(actual["source_angle_degrees"][str(eps)], angle, rtol=2e-6)
                    else:
                        assert actual["condition"] is None
                        assert all(v is None for v in actual["source_relative_limits"].values())
                    if name == "linear" and outputs >= inputs:
                        lower = min(gram[i, i] - sum(abs(gram[i, j]) for j in range(inputs) if j != i) for i in range(inputs))
                        assert np.isclose(metrics["source_gershgorin_lower"], lower, rtol=1e-9, atol=1e-10)
                    comparisons += 1
    audit = dict(status="passed", cases=8, variants=16, complete_spectra_replayed=comparisons,
                 maximum_relative_spectrum_difference=largest_relative_difference,
                 report_sha256=sha256(report_path.read_bytes()).hexdigest(),
                 source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                 limitation="Shared NumPy/LAPACK; no outward spectral or native arithmetic certification")
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
