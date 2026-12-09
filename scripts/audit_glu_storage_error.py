"""Independently unpack saved GLU codes and replay local error diagnostics.

No encoder or numerical helper imports. Reuses existing owned weights only;
does not execute a network or certify full-model quality or hardware energy.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_arrays(directory, descriptor):
    result = {}
    for item in (descriptor, *descriptor.get("array_shards", [])):
        relative = Path(item["arrays"])
        assert not relative.is_absolute() and ".." not in relative.parts
        path = directory / relative
        assert sha256(path) == item["arrays_sha256"]
        with np.load(path, allow_pickle=False) as arrays:
            assert not (result.keys() & set(arrays.files))
            result.update({name: arrays[name] for name in arrays.files})
    return result


def decode(packed, exponents, source, bits):
    assert packed.dtype == np.uint8 and packed.shape == (45, 16, 8 * bits)
    assert exponents.dtype == np.int16 and exponents.shape == (45, 16)
    words = [int.from_bytes(row.tobytes(), "little") for row in packed.reshape(-1, 8 * bits)]
    mask = (1 << bits) - 1
    unsigned = np.fromiter(((word >> (bits * i)) & mask for word in words for i in range(64)),
                           dtype=np.int16).reshape(45, 16, 64).transpose(1, 0, 2)
    signed = np.where(unsigned & (1 << (bits - 1)), unsigned - (1 << bits), unsigned)
    maximum = np.max(np.abs(source.reshape(16, 45, 64).astype(np.float64)), axis=-1)
    scale = np.ldexp(np.ones((16, 45)), exponents.T.astype(np.int32))
    limit = (1 << (bits - 1)) - 1
    assert np.all(maximum <= limit * scale)
    assert np.all((maximum == 0) | (maximum > limit * scale / 2))
    assert np.all(exponents.T[maximum == 0] == 0)
    ratios = source.reshape(16, 45, 64).astype(np.float64) / scale[..., None]
    lower = np.floor(np.abs(ratios))
    fraction = np.abs(ratios) - lower
    nearest = lower + ((fraction > 0.5) | ((fraction == 0.5) & (lower % 2 == 1)))
    expected = np.copysign(nearest, ratios).astype(np.int16)
    assert np.array_equal(signed, expected) and np.all(np.abs(signed) <= limit)
    values = (signed * scale[..., None]).reshape(source.shape).astype(np.float32)
    # Independent BF16 tie-to-even conversion: compare discarded half-word.
    raw = values.view(np.uint32)
    high, low = raw >> 16, raw & 65535
    rounded = high + ((low > 32768) | ((low == 32768) & ((high & 1) != 0)))
    result = (rounded.astype(np.uint32) << 16).view(np.float32)
    assert np.isfinite(result).all()
    return result


def relative(error, reference):
    denominator = np.square(reference).sum(-1)
    numerator = np.square(error).sum(-1)
    return [float(np.sqrt(a / b)) if b else None for a, b in zip(numerator, denominator, strict=True)]


def check_close(actual, expected):
    assert np.allclose(actual, expected, rtol=2e-12, atol=0), "norm ledger changed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=ROOT / "results/sana-projection-capture-20261202")
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.evidence / "report.json").read_text())
    assert report["status"] == "complete" and not report["experiments"]["dirty"]
    public = ROOT / report["capture_report"]
    assert sha256(public) == report["capture_report_sha256"]
    native = json.loads(gzip.decompress(public.read_bytes()))
    assert native["status"] == "complete" and native["read_only_capture_matches_native_bytes"]
    assert len(report["calls"]) == len(native["calls"]) == 56
    assert report["weight_inputs"] == native["weights"]
    weights = {item["block"]: item for item in native["weights"]}
    summaries = {bits: {key: [] for key in ("source", "projection", "gated_residual")} for bits in (8, 6, 4)}
    lossless_rates = []
    product_checks = 0
    for index, (case, descriptor) in enumerate(zip(report["calls"], native["calls"], strict=True)):
        assert case["index"] == index and case["source_descriptor"] == descriptor
        captured = read_arrays(args.capture, descriptor)
        saved = read_arrays(args.evidence, case)
        source = captured["source_rows"].astype(np.float64)
        weight = read_arrays(args.capture, weights[case["block"]])["weight"].astype(np.float64)
        reference = np.zeros((16, 1152))
        for start in range(0, 2880, 128):
            reference += source[:, start:start + 128] @ weight[:, start:start + 128].T
        check_close(case["native_vs_fp64_relative_l2"],
                    relative(captured["native_projection_rows"] - reference, reference))
        # Count lossless stream bytes without importing its packer/decoder.
        raw = captured["source_rows"].view(np.uint32).reshape(16, 90, 32) >> 16
        exponent = (raw >> 7) & 255
        maximum_exponent = ((raw & 32767).max(-1) >> 7)[..., None]
        escapes = ((exponent != 0) & (maximum_exponent - exponent >= 14)).sum()
        stream_bytes = 16 * 90 * (2 + 32 * 12 // 8) + int(escapes)
        assert case["lossless_sequential_bytes"] == stream_bytes
        lossless_rates.append(8 * stream_bytes / source.size)
        gate = captured["gate"].astype(np.float64)
        residual = captured["skip_rows"].astype(np.float64) + gate * captured["native_projection_rows"]
        for item, bits in zip(case["cases"], (8, 6, 4), strict=True):
            assert item["bits"] == bits
            packed, exponents = saved[f"codes{bits}"], saved[f"exponents{bits}"]
            assert item["packed_code_bytes"] == packed.nbytes
            assert item["exponent_bytes"] == exponents.nbytes
            decoded = decode(packed, exponents, captured["source_rows"], bits)
            error = decoded.astype(np.float64) - source
            projected = saved[f"projection_error{bits}"]
            replay = np.zeros_like(projected)
            for start in range(0, 2880, 128):
                replay += error[:, start:start + 128] @ weight[:, start:start + 128].T
            absolute_sum = np.abs(error) @ np.abs(weight).T
            # Two FP64 reduction orders, each <= 2*K rounded operations.
            unit = np.finfo(np.float64).eps / 2
            gamma = (2 * 2880 * unit) / (1 - 2 * 2880 * unit)
            bound = 2 * gamma * absolute_sum + np.finfo(np.float64).tiny
            assert np.all(np.abs(replay - projected) <= bound)
            product_checks += projected.size
            group_sse = np.square(error.reshape(16, 45, 64)).sum(-1)
            assert np.array_equal(group_sse, saved[f"source_group_sse{bits}"])
            for label, delta, ref in (("source", error, source), ("projection", projected, reference),
                                      ("gated_residual", gate * projected, residual)):
                values = relative(delta, ref)
                check_close(item[f"{label}_relative_l2"], values)
                summaries[bits][label].extend(values)
            for key, values in (("source_group_sse_sum", error), ("projection_sse_sum", projected),
                                ("gated_sse_sum", gate * projected)):
                check_close(item[key], np.square(values).sum())
    distributions = {str(bits): {key: dict(zip(("min", "median", "p95", "max"),
                     map(float, np.quantile(values, (0, 0.5, 0.95, 1))), strict=True))
                     for key, values in ledger.items()} for bits, ledger in summaries.items()}
    audit = dict(status="complete", audit_source_sha256=sha256(Path(__file__)), calls=56, rows=896,
                 scalar_product_components_checked=product_checks, independent_bit_unpack=True,
                 independent_tie_even_and_bf16=True, chunked_projection_reference=True,
                 projection_component_tolerance="two gamma_(2K) FP64 dot-product bounds, K=2880",
                 row_relative_l2=distributions,
                 lossless_sequential_bits_per_value=dict(min=min(lossless_rates), max=max(lossless_rates)),
                 whole_network_quality_or_energy_checked=False)
    (args.evidence / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
