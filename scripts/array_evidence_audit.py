"""Independent portable array integrity, image arithmetic and metric checks.

Uses NumPy and the standard library only; producer implementations and Torch
are deliberately outside this module's import graph.
"""

import csv
import hashlib
import math
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_arrays(campaign, record):
    relative = Path(record["arrays"]).relative_to(Path("results") / campaign.name)
    if ".." in relative.parts:
        raise ValueError("array path escapes campaign")
    path = campaign / relative
    if digest(path) != record["arrays_sha256"]:
        raise ValueError("preserved output container changed")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in ("raw", "images")}


def round_bf16(values):
    """Independent finite FP32-to-BF16 nearest-even conversion, returned as FP32."""
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("finite BF16 image conversion required")
    words = values.view(np.uint32)
    rounded = (words + np.uint32(0x7FFF) + ((words >> 16) & 1)) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def image_conversion(raw):
    """Match the two BF16 arithmetic operations before clamping and NHWC layout."""
    scaled = round_bf16(round_bf16(raw) * np.float32(0.5))
    return np.clip(round_bf16(scaled + np.float32(0.5)), 0, 1).transpose(0, 2, 3, 1)


def scalar_metrics(values, reference):
    """Independent NumPy calculation; no producer metric helper is imported."""
    error = values.astype(np.float64) - reference.astype(np.float64)
    mse = float(np.mean(np.square(error)))
    energy = float(np.mean(np.square(reference.astype(np.float64))))
    return {
        "rmse": math.sqrt(mse),
        "mean_error": float(error.mean()),
        "maximum_absolute_error": float(np.abs(error).max()),
        "relative_mse": mse / energy if energy else None,
        "psnr_unit_range": -10 * math.log10(mse) if mse else None,
        "identical": bool(np.array_equal(values, reference)),
    }


def audit_fields(actual, recorded):
    for key, value in actual.items():
        expected = recorded[key]
        if value is None or isinstance(value, bool):
            valid = value == expected
        else:
            valid = expected is not None and math.isclose(
                value, expected, rel_tol=1e-10, abs_tol=1e-12
            )
        if not valid:
            raise ValueError(
                f"preserved output disagrees with recorded {key}: {value} != {expected}"
            )


def write_table(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
