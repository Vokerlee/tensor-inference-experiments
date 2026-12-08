"""Known separable unit-coefficient inverse without full-array widening.

One coordinate column is widened at a time; the vertical transform is retained
before the horizontal transform. All arrays and vector operations are charged.
The explicit nonzero add order can differ from a library matrix product.
"""

import numpy as np

from coordinate_state import CoordinateState


def _rows(source, target, matrix):
    adds = copies = signs = 0
    for row, coefficients in enumerate(matrix):
        indices = np.flatnonzero(coefficients)
        if not len(indices):
            target[row].fill(0)
            copies += target[row].size
            continue
        first = int(indices[0])
        if coefficients[first] == 1:
            np.copyto(target[row], source[first])
            copies += target[row].size
        else:
            np.negative(source[first], out=target[row])
            signs += target[row].size
        for index in indices[1:]:
            operation = np.add if coefficients[index] == 1 else np.subtract
            operation(target[row], source[index], out=target[row])
            adds += target[row].size
    return adds, copies, signs


def inverse(state, matrix):
    if (
        not isinstance(state, CoordinateState)
        or not isinstance(matrix, np.ndarray)
        or matrix.dtype != np.float32
        or matrix.ndim != 2
        or matrix.shape[0] != 4
        or matrix.shape[1] ** 2 != len(state.words)
        or not np.isin(matrix, (-1, 0, 1)).all()
    ):
        raise ValueError(
            "unit-coefficient four-output inverse and matching coordinate state required"
        )
    rank = matrix.shape[1]
    regions, outputs = state.scratch.shape
    column = np.empty((rank, regions, outputs), np.float32)
    vertical = np.empty((rank, 4, regions, outputs), np.float32)
    peak = state.owned_bytes + column.nbytes + vertical.nbytes
    additions = copies = signs = 0
    for j in range(rank):
        for i in range(rank):
            state.load(i * rank + j, column[i])
        a, c, s = _rows(column, vertical[j], matrix)
        additions += a
        copies += c
        signs += s
    column_bytes = column.nbytes
    del column
    result = np.empty((4, 4, regions, outputs), np.float32)
    peak = max(peak, state.owned_bytes + vertical.nbytes + result.nbytes)
    for i in range(4):
        a, c, s = _rows(vertical[:, i], result[i], matrix)
        additions += a
        copies += c
        signs += s
    if not np.isfinite(result).all():
        raise ValueError("column inverse overflow")
    return result.transpose(2, 3, 0, 1), dict(
        peak_inverse_column_bytes=column_bytes,
        peak_inverse_vertical_bytes=vertical.nbytes,
        peak_internal_result_workspace_bytes=peak,
        column_inverse_scalar_additions=additions,
        column_inverse_scalar_assignments=copies,
        column_inverse_scalar_negations=signs,
    )
