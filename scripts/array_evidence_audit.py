"""Independent portable array integrity, image arithmetic and metric checks.

Uses NumPy and the standard library only; producer implementations and Torch
are deliberately outside this module's import graph.
"""

import csv
import hashlib
import math
import os
from pathlib import Path

import numpy as np


def digest(path, *, release_cache=False):
    with path.open("rb") as stream:
        if release_cache:
            result = hashlib.sha256()
            offset = 0
            while chunk := stream.read(8 * 1024**2):
                result.update(chunk)
                if hasattr(os, "posix_fadvise"):
                    try:
                        os.posix_fadvise(stream.fileno(), offset, len(chunk), os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass  # Cache advice is optional; the resource guard remains authoritative.
                offset += len(chunk)
            return result.hexdigest()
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


def array_identity(values):
    """Numeric array identity with explicit dtype/shape and canonical C-order bytes."""
    if not isinstance(values, np.ndarray) or values.dtype.kind not in "biufc":
        raise ValueError("a numeric NumPy array is required for value-byte identity")
    contiguous = np.ascontiguousarray(values)
    payload = memoryview(contiguous).cast("B") if contiguous.size else b""
    return {
        "dtype": values.dtype.str,
        "shape": list(values.shape),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def verify_array_identity(values, expected):
    if array_identity(values) != expected:
        raise ValueError(
            "numeric array dtype, shape or value bytes differ from identity"
        )


def reconstruction_metrics(values, reference, rgb):
    """Image fidelity to exact uint8/255 targets and non-additive error terms.

    Reference is the native reconstruction, not ground truth. RGB normalization
    uses FP64 division; per-frame scores do not create independent input media.
    The cross term is an identity of output differences, not a causal attribution
    or an assumption that network perturbations propagate linearly.
    """
    if (
        any(not isinstance(value, np.ndarray) for value in (values, reference, rgb))
        or values.ndim != 4
        or values.shape[-1] != 3
        or min(values.shape) < 1
        or reference.shape != values.shape
        or rgb.shape != values.shape
        or values.dtype != np.float32
        or reference.dtype != np.float32
        or rgb.dtype != np.uint8
        or any(
            not np.isfinite(value).all() or (value < 0).any() or (value > 1).any()
            for value in (values, reference)
        )
    ):
        raise ValueError(
            "matching finite unit-range FP32 NHWC images and uint8 RGB required"
        )
    target = rgb.astype(np.float64) / 255
    native_error = reference.astype(np.float64) - target
    delta = values.astype(np.float64) - reference.astype(np.float64)
    total = values.astype(np.float64) - target
    return dict(
        image_vs_rgb=scalar_metrics(values, target),
        per_frame_image_vs_rgb=[
            scalar_metrics(frame, goal) for frame, goal in zip(values, target)
        ],
        native_reconstruction_squared_error=float(np.square(native_error).sum()),
        implementation_difference_squared=float(np.square(delta).sum()),
        twice_error_inner_product=float(2 * (native_error * delta).sum()),
        total_reconstruction_squared_error=float(np.square(total).sum()),
        rgb_normalization="FP64 uint8/255",
    )
