#!/usr/bin/env python3
"""Audit replication and F2 support from preserved arrays without Torch kernels."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from archive_selective_reference_evidence import attachment_paths, verify_all
from report_winograd import write_table


def coefficients(source: np.ndarray) -> np.ndarray:
    batch, channels, height, width = source.shape
    padded = np.pad(source, ((0, 0), (0, 0), (1, 1), (1, 1)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (4, 4), axis=(-2, -1))
    windows = windows[:, :, ::2, ::2].transpose(0, 2, 3, 1, 4, 5)
    windows = windows.reshape(batch * (height // 2) * (width // 2), channels, 4, 4).astype(np.float64)
    matrix = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]])
    result = (matrix @ windows @ matrix.T).transpose(2, 3, 0, 1).reshape(16, len(windows), channels)
    return np.pad(result, ((0, 0), (0, 0), (0, (-channels) % 256)))


def audit_case(row: dict, arrays) -> dict:
    source, reconstructed = arrays["source"], arrays["reconstructed"]
    if source.shape != reconstructed.shape or not np.isfinite(reconstructed).all():
        raise ValueError("finite matching source arrays required")
    copied_source = source[..., ::2, ::2].repeat(2, -2).repeat(2, -1)
    if not np.array_equal(copied_source, source):
        raise ValueError("declared source is not nearest2 replicated")
    transformed = coefficients(reconstructed)
    if not np.array_equal(transformed, arrays["floating_coefficients"]):
        raise ValueError("floating transform disagrees with source")
    floating_zero = ~(transformed.reshape(16, transformed.shape[1], -1, 256) != 0).any(-1)
    codes = arrays["codes"]
    integer_zero = ~(codes.reshape(16, codes.shape[1], -1, 256) != 0).any(-1)
    structural = np.array([a == 2 or b == 2 for a in range(4) for b in range(4)])
    original = coefficients(source)
    if np.count_nonzero(original[structural]):
        raise ValueError("unquantized source lacks the declared structural zeros")
    if (not np.array_equal(floating_zero, arrays["floating_zero"])
            or not np.array_equal(integer_zero, arrays["encoded_zero"])):
        raise ValueError("recorded zero support changed")
    copies = reconstructed[..., ::2, ::2].repeat(2, -2).repeat(2, -1)
    observed = {
        "changed_source_values": int(np.count_nonzero(reconstructed != source)),
        "maximum_source_error": float(np.max(np.abs(reconstructed - source))),
        "copies_differing_from_first": int(np.count_nonzero(reconstructed != copies)),
        "maximum_copy_disagreement": float(np.max(np.abs(reconstructed - copies))),
        "structurally_zero_groups_before_quantization": 7 * integer_zero.shape[1] * integer_zero.shape[2],
        "lost_structural_zero_groups_float": int(np.count_nonzero(~floating_zero[structural])),
        "lost_structural_zero_groups_encoded": int(np.count_nonzero(~integer_zero[structural])),
        "all_zero_groups_float": int(floating_zero.sum()),
        "all_zero_groups_encoded": int(integer_zero.sum()),
    }
    for key, value in observed.items():
        if row[key] != value:
            raise ValueError(f"recorded {key} disagrees with arrays")
    return {"case": row["case"], "spatial": row["spatial"], "origin": row["origin"],
            "bits": row["bits"], **observed,
            "source_values_changed_by_alignment": row["source_values_changed_by_alignment"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_all(args.archive)
    index = json.loads((args.archive / "index.json").read_text())
    if len(index["files"]) != 1:
        raise ValueError("one replication-support report required")
    report = json.loads(gzip.decompress((args.archive / index["files"][0]["archive"]).read_bytes()))
    if report["status"] != "complete" or report["experiments"]["dirty"]:
        raise ValueError("complete clean-source experiment required")
    attachments = attachment_paths(args.archive)
    rows = []
    for row in report["cases"]:
        path = attachments[row["arrays"].removeprefix("results/")]
        with np.load(path, allow_pickle=False) as arrays:
            rows.append(audit_case(row, arrays))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_table(args.output, rows)
    print(f"Audited {len(rows)} replication and transform-support cases")


if __name__ == "__main__":
    main()
