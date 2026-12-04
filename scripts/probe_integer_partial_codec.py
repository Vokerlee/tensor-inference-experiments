"""Validate lossless partial storage against retained rescale/sum references.

Uses sampled numerical-oracle partials, not a deployed matrix/output pipeline.
Original integer partials and FP32 ordering remain fixed. Packed bytes do not
shrink an existing fixed output port without an explicit hardware change.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, round_bf16
from experiment_evidence import source_provenance, save_report
from integer_partial_codec import HEADER, decode, encode, widths

ROOT = Path(__file__).resolve().parents[1]


def read_parent(directory):
    """Use raw results or their byte-preserved compressed capsule directly."""
    path = directory / "report.json"
    raw = (
        path.read_bytes()
        if path.is_file()
        else gzip.decompress((directory / "report.json.gz").read_bytes())
    )
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def load_arrays(directory, record):
    relative = Path(record["arrays"])
    if relative.name != str(relative) or relative.name in (".", ".."):
        raise ValueError("one local array filename required")
    path = directory / relative
    if digest(path) != record["arrays_sha256"]:
        raise ValueError("preserved partial or weight metadata container changed")
    return np.load(path, allow_pickle=False)


def equal_bits(actual, expected):
    if (
        actual.dtype != np.float32
        or expected.dtype != np.float32
        or actual.shape != expected.shape
        or actual.tobytes() != expected.tobytes()
    ):
        raise ValueError("FP32 partial/rescale/ordered-sum byte identity failed")


def check_case(partials, exponents, scaled_reference, sum_reference):
    flat = partials.reshape(-1, 128)
    exponent = exponents.reshape(-1).astype(np.int16)
    packed = encode(flat, exponent)
    values, restored_exponent = decode(packed)
    if not np.array_equal(values, flat) or not np.array_equal(
        exponent, restored_exponent
    ):
        raise ValueError("integer/exponent roundtrip differs")
    scaled = np.ldexp(values.astype(np.float32), restored_exponent[:, None]).reshape(
        partials.shape
    )
    equal_bits(scaled, scaled_reference)
    accumulated = np.zeros_like(sum_reference)
    for group in range(scaled.shape[1]):
        accumulated += scaled[:, group]
    equal_bits(accumulated, sum_reference)
    classes = widths(flat)
    return (
        accumulated,
        classes,
        dict(
            vectors=len(flat),
            integer_values=flat.size,
            packed_bytes=len(packed),
            stream_header_bytes=HEADER.size,
            packed_sha256=hashlib.sha256(packed).hexdigest(),
            int24_baseline_bytes=len(flat) * 384,
            int32_baseline_bytes=len(flat) * 512,
            aligned64_vector_bytes=int(
                sum(((3 + 128 * (int(w) // 8) + 63) // 64) * 64 for w in classes)
            ),
            width_classes={
                str(int(w)): int((classes == w).sum()) for w in np.unique(classes)
            },
            integer_roundtrip_byte_exact=True,
            rescaled_fp32_partials_byte_exact=True,
            ascending_k_fp32_sum_byte_exact=True,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "integer_partial_codec.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    parent, parent_sha256 = read_parent(args.parent)
    if parent["status"] != "complete":
        raise ValueError("complete parent arithmetic evidence required")
    weights = {record["key"]: record for record in parent["weights"]}
    rows, statistics = [], {}
    for index, call in enumerate(parent["calls"]):
        with load_arrays(args.parent, weights[call["checkpoint_key"]]) as stored:
            weight_exponent, bias = stored["weight_exponents"], stored["bias"]
        with load_arrays(args.parent, call) as data:
            fraction, exponent = np.frexp(data["source_scales"])
            if not (fraction == 0.5).all():
                raise ValueError("positive exact power-of-two source scales required")
            exponents = (exponent - 1)[:, :, None] + weight_exponent[None]
            if exponents.min() < -32768 or exponents.max() > 32767:
                raise ValueError("combined exponent outside INT16")
            for mode in ("rne", "sr16"):
                q = data[mode + "_integer_partials"]
                if np.abs(q.astype(np.int64)).max() > 256 * 127**2:
                    raise ValueError("sampled INT8 K256 dot exceeds theoretical bound")
                accumulated, classes, result = check_case(
                    q,
                    exponents,
                    data[mode + "_scaled_partials"],
                    data[mode + "_partial_fp32"],
                )
                equal_bits(round_bf16(accumulated + bias), data[mode + "_partial_bf16"])
                rows.append(
                    dict(
                        call=index,
                        mode=mode,
                        source_sha256=call["arrays_sha256"],
                        bf16_bias_store_byte_exact=True,
                        **result,
                    )
                )
                statistics[f"call{index:03d}_{mode}_widths"] = classes
                statistics[f"call{index:03d}_{mode}_exponents"] = exponents.astype(
                    np.int16
                )
        print("Checked call", index, flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    arrays = args.output / "vector-statistics.npz"
    np.savez_compressed(arrays, **statistics)
    report = dict(
        status="complete",
        scope=__doc__,
        **provenance,
        parent_report_sha256=parent_sha256,
        arrays=arrays.name,
        arrays_sha256=digest(arrays),
        calls=rows,
        totals={
            key: sum(row[key] for row in rows)
            for key in (
                "vectors",
                "integer_values",
                "packed_bytes",
                "int24_baseline_bytes",
                "int32_baseline_bytes",
                "aligned64_vector_bytes",
            )
        },
    )
    save_report(args.output / "report.json", report)
    print(report["totals"], flush=True)


if __name__ == "__main__":
    main()
