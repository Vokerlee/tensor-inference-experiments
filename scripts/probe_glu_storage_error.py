"""Reuse captured post-GLU rows/weights for storage-format error diagnostics.

No network execution. FP64 error products are offline references, never part of
a deployed selector. Sampled rows do not prove full-trajectory or task quality.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, round_bf16
from bf16_exponent_storage import decode_stream, encode_stream
from experiment_evidence import source_provenance
from projection_probe_data import arrays, load_capture


ROOT = Path(__file__).resolve().parents[1]
PUBLIC = "reports/statistics/2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202/report.json.gz"


def encode(values, bits):
    grouped = values.astype(np.float64).reshape(len(values), -1, 64)
    maximum = np.max(np.abs(grouped), axis=-1)
    limit = (1 << (bits - 1)) - 1
    # Exact power comparisons avoid relying on a rounded log(maximum/limit).
    exponent = np.frexp(maximum)[1] - (bits - 1)
    exponent += maximum > limit * np.ldexp(np.ones_like(maximum), exponent)
    exponent = np.where(maximum == 0, 0, exponent).astype(np.int16)
    scale = np.ldexp(np.ones_like(maximum), exponent)
    codes = np.rint(grouped / scale[..., None]).astype(np.int16)
    assert np.max(np.abs(codes)) <= limit
    fields = codes & ((1 << bits) - 1)
    unpacked = ((fields[..., None] >> np.arange(bits)) & 1).astype(np.uint8)
    packed = np.packbits(unpacked.reshape(*codes.shape[:2], 64 * bits), axis=-1, bitorder="little")
    recovered_bits = np.unpackbits(packed, axis=-1, bitorder="little").reshape(*codes.shape, bits)
    recovered = (recovered_bits.astype(np.int16) * (1 << np.arange(bits))).sum(-1)
    recovered = np.where(recovered >= 1 << (bits - 1), recovered - (1 << bits), recovered)
    assert np.array_equal(recovered, codes)
    decoded = round_bf16((recovered * scale[..., None]).reshape(values.shape).astype(np.float32))
    if not np.isfinite(decoded).all():
        raise ValueError("unsupported finite BF16 reconstruction; do not silently admit")
    # Group-plane-major payload. Rows are sampled, not a full contiguous tensor.
    return packed.transpose(1, 0, 2).copy(), exponent.T.copy(), decoded


def relative_rows(error, reference):
    numerator = np.square(error.astype(np.float64)).sum(axis=-1)
    denominator = np.square(reference.astype(np.float64)).sum(axis=-1)
    return [float(np.sqrt(a / b)) if b > 0 else None for a, b in zip(numerator, denominator, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=ROOT / "results/sana-projection-capture-20261202")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, (Path(__file__).name, "array_evidence_audit.py",
                                          "bf16_exponent_storage.py", "bf16_quantizer_storage.py",
                                          "experiment_evidence.py", "projection_probe_data.py"))
    capture = args.capture.resolve()
    native = load_capture(capture)
    public = json.loads(gzip.decompress((ROOT / PUBLIC).read_bytes()))
    assert native == public
    # Reuse existing owned weights only; never restore, copy or download them.
    for weight in native["weights"]:
        if not (capture / weight["arrays"]).is_file():
            raise FileNotFoundError("required existing owned weight is absent: " + weight["arrays"])
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(status="running", **provenance, scope=__doc__,
                  capture_report=PUBLIC, capture_report_sha256=digest(ROOT / PUBLIC),
                  weight_inputs=native["weights"], calls=[],
                  limitations=[
                      "Two native steps of one recorded prompt, 16 sampled rows per block; no changed-state rollout",
                      "Same original BF16 projection weights; no native INT4 or INT6 matrix arithmetic",
                      "Signed INT4/6/8 payloads plus int16 POT exponents decode to BF16",
                      "FP64 products measure ideal local linear contributions; not hardware arithmetic certificates",
                      "Gate-weighted error uses a captured residual reference, not a full-network output guarantee",
                      "Lossless sequential codec size has no random-access table and is not a measured physical cache rate",
                  ])
    weights = {item["block"]: item for item in native["weights"]}
    for index, call in enumerate(native["calls"]):
        captured = arrays(capture, call)
        source = captured["source_rows"]
        assert source.shape == (16, 2880) and source.dtype == np.float32
        assert not (source.view(np.uint32) & 0xFFFF).any()
        weight = arrays(capture, weights[call["block"]])["weight"].astype(np.float64)
        assert weight.shape == (1152, 2880)
        original = source.astype(np.float64) @ weight.T
        native_projection = captured["native_projection_rows"].astype(np.float64)
        gate = captured["gate"].astype(np.float64)
        skip = captured["skip_rows"].astype(np.float64)
        residual_reference = skip + gate * native_projection
        lossless = encode_stream(source, group=32)
        restored = decode_stream(lossless)
        assert np.array_equal(restored.view(np.uint32), source.view(np.uint32))
        record = dict(index=index, block=call["block"], source_descriptor=call,
                      lossless_sequential_bytes=lossless.payload_bytes, raw_bf16_bytes=2 * source.size,
                      lossless_bits_per_value=8 * lossless.payload_bytes / source.size,
                      native_vs_fp64_relative_l2=relative_rows(native_projection - original, original),
                      cases=[])
        saved = {}
        for bits in (8, 6, 4):
            codes, exponents, decoded = encode(source, bits)
            error = decoded.astype(np.float64) - source.astype(np.float64)
            projected_error = error @ weight.T
            saved[f"codes{bits}"] = codes
            saved[f"exponents{bits}"] = exponents
            saved[f"projection_error{bits}"] = projected_error
            saved[f"source_group_sse{bits}"] = np.square(error.reshape(16, 45, 64)).sum(-1)
            record["cases"].append(dict(
                bits=bits, packed_code_bytes=codes.nbytes, exponent_bytes=exponents.nbytes,
                source_relative_l2=relative_rows(error, source),
                projection_relative_l2=relative_rows(projected_error, original),
                gated_residual_relative_l2=relative_rows(gate * projected_error, residual_reference),
                source_group_sse_sum=float(np.square(error).sum()),
                projection_sse_sum=float(np.square(projected_error).sum()),
                gated_sse_sum=float(np.square(gate * projected_error).sum()),
            ))
        filename = f"call{index:03d}-block{call['block']:02d}.npz"
        np.savez_compressed(output / filename, **saved)
        record.update(arrays=filename, arrays_sha256=digest(output / filename))
        result["calls"].append(record)
        (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(dict(call=index, block=call["block"],
                              source_bytes=(output / filename).stat().st_size)), flush=True)
        del weight, original, saved, captured, lossless, restored
    result["status"] = "complete"
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(status="complete", calls=len(result["calls"]), rows=16 * len(result["calls"]))))


if __name__ == "__main__":
    main()
