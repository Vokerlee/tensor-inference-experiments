"""Independent checks of preserved current-header decisions, not tensor errors.

No selector, quantizer, Torch, checkpoint or matrix-product module is imported.
Only the old steps, raw zero flags, encoded code norms and recorded decisions
are checked. Quantization SSE remains producer evidence, not independently
recomputed from these headers.
"""

import hashlib

import numpy as np


def identity(values):
    values = np.ascontiguousarray(values)
    return dict(
        dtype=values.dtype.str,
        shape=list(values.shape),
        sha256=hashlib.sha256(values.tobytes()).hexdigest(),
    )


def grouped(values, axis):
    grid = values.reshape(4, 4, values.shape[1])
    return grid.transpose(1, 0, 2) if axis == "column" else grid


def check_record(record):
    steps = np.asarray(record["baseline_steps"], dtype=np.float32)
    active = np.asarray(record["source_active"], dtype=bool)
    shape = record["source_shape"]
    if steps.shape != active.shape or list(steps.shape) != shape[:2]:
        raise ValueError("header shapes disagree")
    if not np.isfinite(steps).all() or np.any(steps <= 0):
        raise ValueError("finite positive steps required")
    result = {}
    for axis in ("column", "row"):
        ranges, presence = grouped(steps, axis), grouped(active, axis)
        common = np.where(presence, ranges, 0).max(1)
        common = np.where(common > 0, common, np.float32(1))
        least = np.where(presence, ranges, np.float32(np.inf)).min(1)
        early = presence.sum(1)
        late = presence[:, :3].any(1).astype(int) + presence[:, 1:].any(1)
        for key, control in record["controls"].items():
            if not key.startswith(axis + "/ratio"):
                continue
            text = key.split("/ratio")[1]
            ratio = None if text == "unbounded" else float(text)
            expected = late < early
            if ratio is not None:
                expected &= common.astype(np.float64) <= ratio * least.astype(
                    np.float64
                )
            decision = control["decision"]
            if not np.array_equal(expected, decision["admitted"]):
                raise ValueError("current-header admission disagrees")
            chosen = np.where(expected[:, None], common[:, None], ranges)
            if axis == "column":
                chosen = chosen.transpose(1, 0, 2)
            chosen = chosen.reshape(steps.shape)
            if identity(chosen) != control["steps"]:
                raise ValueError("selected step identity disagrees")
            count = int(np.where(expected, late, early).sum())
            if (
                count != control["potential_scale_vectors"]
                or count != decision["potential_scale_vectors"]
                or int(expected.sum()) != decision["shared_groups"]
                or int(early.sum()) != decision["source_active_early_scale_vectors"]
                or expected.size != decision["eligible_groups"]
            ):
                raise ValueError("source-zero-aware work count disagrees")
            result[key] = count
    for control in record["controls"].values():
        norms = np.asarray(control["code_l1"])
        if (
            norms.shape != steps.shape
            or norms.dtype.kind not in "iu"
            or np.any(norms < 0)
            or np.any(norms > 127 * shape[2])
            or int((norms == 0).sum()) != control["code_rows_zero"]
            or np.any(norms[~active] != 0)
        ):
            raise ValueError("code norm/domain/zero evidence disagrees")
    return result
