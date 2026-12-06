"""Known fused FP32 input transform and post-A8 local column cache.

One spatial window at a time needs four K-element FP32 scratch rows. The first
scratch row is overwritten only after its last original use. Final INT8 codes
and per-window/coordinate FP32 scales are retained for one transform column.
This reference proves the buffer/aliasing arithmetic, not bank service, DMA,
hardware timing, or feasibility of a complete source/weight/result schedule.
"""

from dataclasses import dataclass

import numpy as np


HORIZONTAL = ((0, 2, False), (1, 2, True), (2, 1, False), (1, 3, False))
VERTICAL = ((0, 2, False), (1, 2, True), (2, 1, False), (1, 3, False))


@dataclass(frozen=True)
class ColumnCache:
    codes: np.ndarray
    steps: np.ndarray
    workspace_bytes: int
    counters: dict


@dataclass(frozen=True)
class CoordinateRow:
    window: int
    codes: np.ndarray
    step: np.float32
    transform_scratch_bytes: int
    code_buffer_bytes: int


def _validate_windows(windows):
    if (
        windows.dtype != np.float32
        or windows.ndim != 4
        or windows.shape[-2:] != (4, 4)
        or windows.shape[0] < 1
        or not 1 <= windows.shape[1] <= 256
    ):
        raise ValueError("BF16-exact finite FP32 M,K<=256,4,4 windows required")
    # Offline domain validation, never a deployed observation of future rows.
    for value in np.nditer(windows):
        if not np.isfinite(value) or value.view(np.uint32) & np.uint32(65535):
            raise ValueError("finite BF16-exact source values required")


def _encode_row(values, destination, reciprocal):
    maximum = max(abs(float(value)) for value in values)
    ideal = maximum / 127 if maximum else 1.0
    step = np.float32(ideal)
    if float(step) < ideal:
        step = np.nextafter(step, np.float32(np.inf))
    if not np.isfinite(step) or step < np.finfo(np.float32).tiny:
        raise ValueError("finite normal containing step required")
    inverse = np.float32(1) / step if reciprocal else None
    if reciprocal and (not np.isfinite(inverse) or inverse < np.finfo(np.float32).tiny):
        raise ValueError("finite normal reciprocal required")
    # Scalar replay avoids an additional K-element quantization temporary.
    # It models no useful CPU throughput; a hardware encoder needs its own rate.
    for k, value in enumerate(values):
        code = np.rint(value * inverse if reciprocal else value / step)
        assert -127 <= code <= 127
        destination[k] = code
    return step


def prepare_column(windows, column, *, reciprocal=False):
    """Return [4,M,K] I8 codes and [4,M] steps for unchanged raw windows.

    Input windows may be strided views. Their physical packing is intentionally
    unspecified. K<=256 is live, not padded; source retention is caller-owned.
    The only vector scratch allocated here is [4,K] FP32 (4096 bytes at K256).
    Scalar-streamed finite/BF16 checks validate the offline oracle domain; they
    are not deployed statistics and are excluded from the transform counters.
    """
    _validate_windows(windows)
    if type(column) is not int or not 0 <= column < 4:
        raise ValueError("column0..3 required")
    m, k = windows.shape[:2]
    codes = np.empty((4, m, k), np.int8)
    steps = np.empty((4, m), np.float32)
    scratch = np.empty((4, k), np.float32)
    c0, c1, plus = HORIZONTAL[column]
    horizontal = np.add if plus else np.subtract
    for row in range(m):
        for r in range(4):
            horizontal(windows[row, :, r, c0], windows[row, :, r, c1], out=scratch[r])
        for i, (r0, r1, add) in enumerate(VERTICAL):
            operation = np.add if add else np.subtract
            operation(scratch[r0], scratch[r1], out=scratch[0])
            steps[i, row] = _encode_row(scratch[0], codes[i, row], reciprocal)
    return ColumnCache(
        codes=codes,
        steps=steps,
        workspace_bytes=scratch.nbytes,
        counters=dict(
            windows=m,
            channels=k,
            source_transform_scalar_additions=8 * m * k,
            source_values_read=8 * m * k,
            coordinate_abs_values=4 * m * k,
            coordinate_maximum_comparisons=4 * m * (k - 1),
            containing_scale_rows=4 * m,
            scalar_reciprocals=4 * m if reciprocal else 0,
            scalar_encoding_multiplies=4 * m * k if reciprocal else 0,
            scalar_encoding_divisions=0 if reciprocal else 4 * m * k,
            code_bytes=codes.nbytes,
            scale_bytes=steps.nbytes,
            scalar_control_bytes_not_priced=True,
        ),
    )


def coordinate_rows(windows, coordinate, column, *, reciprocal=False):
    """Stream one direct-rematerialized coordinate with no M-sized code cache.

    The producer owns two K-element FP32 scratch vectors and one I8 K-vector.
    Each read-only code view MUST be consumed before advancing this iterator:
    the same buffer is reused. Range/scale selection depends only on this row.
    A physical interface needs backpressure or a separately charged queue.
    This models arithmetic/state, not frontend rate or host performance.
    """
    _validate_windows(windows)
    if any(type(x) is not int or not 0 <= x < 4 for x in (coordinate, column)):
        raise ValueError("coordinate/column0..3 required")
    k = windows.shape[1]
    scratch = np.empty((2, k), np.float32)
    codes = np.empty(k, np.int8)
    readonly = codes.view()
    readonly.flags.writeable = False
    r0, r1, vertical_plus = VERTICAL[coordinate]
    c0, c1, horizontal_plus = HORIZONTAL[column]
    horizontal = np.add if horizontal_plus else np.subtract
    vertical = np.add if vertical_plus else np.subtract
    for m in range(len(windows)):
        horizontal(windows[m, :, r0, c0], windows[m, :, r0, c1], out=scratch[0])
        horizontal(windows[m, :, r1, c0], windows[m, :, r1, c1], out=scratch[1])
        vertical(scratch[0], scratch[1], out=scratch[0])
        step = _encode_row(scratch[0], codes, reciprocal)
        yield CoordinateRow(m, readonly, step, scratch.nbytes, codes.nbytes)
