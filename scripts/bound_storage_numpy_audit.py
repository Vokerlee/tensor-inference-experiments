"""Independent bit-level replay of bound-derived source storage.

No producer quantizer, packer or storage-count implementation is imported.
The earlier independent binary-grid oracle is reused. Byte counts describe
the declared sequential format, not physical transactions or target energy.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from spatial_grn_replay import binary


ROOT = Path(__file__).resolve().parents[1]


def decode(arrays, shape, bits, lower_bound):
    """Gather little-endian bit fields directly from each physical group plane."""
    rows, columns = shape
    groups = (columns + 255) // 256
    payload, exponents, directory = (
        arrays[key] for key in ("payload", "exponents", "plane_offsets")
    )
    if (
        not 2 <= bits <= 8
        or min(shape) < 1
        or columns % 8
        or payload.dtype != np.uint8
        or payload.ndim != 1
        or exponents.dtype != np.int16
        or exponents.shape != (rows, groups)
        or directory.dtype != np.uint32
        or directory.shape != (groups + 1,)
        or directory[0] != 0
        or directory[-1] != len(payload)
        or np.any(np.abs(exponents.astype(np.int32)) > 1000)
    ):
        raise ValueError("invalid bounded-source geometry or headers")
    narrow = np.zeros(exponents.shape, bool)
    if lower_bound is not None:
        if not np.isfinite(np.float32(lower_bound)):
            raise ValueError("nonfinite bound")
        narrow = np.float32(lower_bound) >= -np.exp2(exponents.astype(np.float64)) / 2
    widths = bits - narrow.astype(np.uint8)
    result = np.empty(shape, np.int8)
    for group in range(groups):
        first = group * 256
        count = min(256, columns - first)
        row_bytes = count * widths[:, group].astype(np.int64) // 8
        starts = np.concatenate(([0], np.cumsum(row_bytes)))
        begin, end = int(directory[group]), int(directory[group + 1])
        if end - begin != starts[-1]:
            raise ValueError("plane directory disagrees with derived row lengths")
        # A sentinel permits the final value to read a harmless high byte.
        plane = np.concatenate((payload[begin:end], np.zeros(1, np.uint8)))
        positions = np.arange(count)[None, :] * widths[:, group, None]
        byte = starts[:-1, None] + positions // 8
        words = plane[byte].astype(np.uint16) | (plane[byte + 1].astype(np.uint16) << 8)
        unsigned = (words >> (positions % 8)) & ((1 << widths[:, group, None]) - 1)
        # Full-width codes use a signed bias; narrowed codes are unsigned.
        signed = unsigned.astype(np.int16) - (~narrow[:, group, None]) * (
            1 << (bits - 1)
        )
        if np.any(np.abs(signed) > (1 << (bits - 1)) - 1):
            raise ValueError("decoded value lies outside the symmetric source interval")
        result[:, first : first + count] = signed
    return result, widths


def control_counts(codes, scale_bytes):
    """Rebuild complete sequential 32-code tags/base sizes without codecs."""
    cells = codes.reshape(-1, 32).astype(np.int16)
    low, high = cells.min(1), cells.max(1)
    signed = np.full(len(cells), 8, np.uint8)
    for width in range(7, 0, -1):
        signed[(low >= -(2 ** (width - 1))) & (high < 2 ** (width - 1))] = width
    signed[(low == 0) & (high == 0)] = 0
    span = high - low
    # frexp(integer) gives its bit length, including exact powers of two.
    delta = np.frexp(span.astype(np.float64))[1].astype(np.uint8)
    return dict(
        signed_width32_bytes=int(signed.sum(dtype=np.uint64)) * 4
        + len(cells)
        + scale_bytes,
        base_delta32_bytes=int(delta.sum(dtype=np.uint64)) * 4
        + 2 * len(cells)
        + scale_bytes,
        signed_width_histogram=np.bincount(signed, minlength=9).tolist(),
        delta_width_histogram=np.bincount(delta, minlength=9).tolist(),
        cells=len(cells),
        scale_bytes=scale_bytes,
    )


def check_case(source, record, arrays, lower_bound):
    rows, columns = source.shape
    bits = record["bits"]
    if lower_bound is not None and np.min(source) < np.float32(lower_bound):
        raise ValueError("actual source violates declared bound")
    _, grouped, exponents = binary(source, bits)
    direct = grouped.reshape(rows, -1)[:, :columns].copy()
    restored, widths = decode(arrays, source.shape, bits, lower_bound)
    np.testing.assert_array_equal(arrays["exponents"], exponents)
    np.testing.assert_array_equal(restored, direct)
    np.testing.assert_array_equal(arrays["diagnostic_widths"], widths)
    minima, maxima = grouped.min(-1), grouped.max(-1)
    np.testing.assert_array_equal(arrays["diagnostic_code_minimum"], minima)
    np.testing.assert_array_equal(arrays["diagnostic_code_maximum"], maxima)
    assert array_identity(direct) == record["code_identity"]
    assert record["codes_byte_identical"] is True
    count = np.minimum(256, columns - np.arange(exponents.shape[1]) * 256)
    policy_bytes = 1 + (4 if lower_bound is not None else 0)
    expected = dict(
        original_valid_values=rows * columns,
        narrowed_groups=int((widths < bits).sum()),
        groups=widths.size,
        narrowed_valid_values=int(((widths < bits) * count).sum()),
        oracle_nonnegative_groups=int((minima >= 0).sum()),
        bare_signed_code_and_scale_bytes=rows * columns * bits // 8 + exponents.nbytes,
        bounded_payload_and_metadata_bytes=arrays["payload"].nbytes
        + exponents.nbytes
        + arrays["plane_offsets"].nbytes
        + policy_bytes,
        plane_directory_bytes=arrays["plane_offsets"].nbytes,
        policy_bound_bytes=policy_bytes,
    )
    for key, value in expected.items():
        assert record[key] == value, key
    for key, value in control_counts(direct, exponents.nbytes).items():
        assert record["count_only_code_controls"][key] == value, key
    return dict(bits=bits, decoded_values=direct.size, arrays_and_counters_exact=True)


def audit(capture_path, candidate_path):
    capture, candidate = [
        json.loads(path.read_text()) for path in (capture_path, candidate_path)
    ]
    assert capture["status"] == candidate["status"] == "complete"
    assert not candidate["experiments"]["dirty"]
    assert candidate["parent"] == dict(
        report=str(capture_path.resolve().relative_to(ROOT)),
        sha256=digest(capture_path),
    )
    assert len(capture["calls"]) == len(candidate["calls"]) > 0
    results = []
    for original, row in zip(capture["calls"], candidate["calls"], strict=True):
        assert row["layer"] == original["layer"] and row["shape"] == original["shape"]
        source_path = ROOT / original["arrays"]
        assert digest(source_path) == original["arrays_sha256"]
        with np.load(source_path, allow_pickle=False) as data:
            source = data["source"]
        assert (
            array_identity(source)
            == row["source_identity"]
            == original["source_identity"]
        )
        assert float(source.min()) == row["actual_minimum"]
        assert len(row["cases"]) == len({case["bits"] for case in row["cases"]}) > 0
        checked = []
        for case in row["cases"]:
            path = ROOT / case["arrays"]
            assert digest(path) == case["arrays_sha256"]
            with np.load(path, allow_pickle=False) as arrays:
                checked.append(
                    check_case(
                        source.reshape(-1, source.shape[-1]),
                        case,
                        arrays,
                        candidate["declared_lower_bound"],
                    )
                )
        results.append(dict(layer=row["layer"], cases=checked))
        print(row["layer"], "independent bit fields and counters exact", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "candidate", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_grn_replay.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    checked = audit(args.capture, args.candidate)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parents=[
                dict(report=str(path.resolve().relative_to(ROOT)), sha256=digest(path))
                for path in (args.capture, args.candidate)
            ],
            checked=checked,
            cases=sum(len(row["cases"]) for row in checked),
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
