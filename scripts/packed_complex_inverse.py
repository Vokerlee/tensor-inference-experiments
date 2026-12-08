"""Known conjugate packing and real-only separable complex F4 inverse.

Sixteen real orbits and ten complex pairs occupy36 real coordinate planes.
Packing is established prior art, not a new identity. The inverse uses fixed
unit additions only; its FP32 association differs from a library GEMM.
"""

import numpy as np

from complex_winograd import ORBITS
from coordinate_state import CoordinateState


def _layout():
    result, plane = {}, 0
    for i, j, pair in ORBITS:
        imaginary = None if pair == (i, j) else plane + 1
        result[i, j] = plane, imaginary, 1
        if imaginary is not None:
            result[pair] = plane, imaginary, -1
        plane += 1 if imaginary is None else 2
    assert plane == 36 and len(result) == 36
    return result


LAYOUT = _layout()
SELF_COLUMNS = (0, 1, 2, 5)
# Input order: X0,X1,X2,Re(X3),Im(X3),X5; X4=conj(X3).
REAL_ROWS = (
    ((0, 1), (1, 1), (2, 1), (3, 1), (3, 1)),
    ((1, 1), (2, -1), (4, -1), (4, -1)),
    ((1, 1), (2, 1), (3, -1), (3, -1)),
    ((1, 1), (2, -1), (4, 1), (4, 1), (5, 1)),
)
# Entries are (source row, real coefficient, imaginary coefficient).
COMPLEX_ROWS = (
    ((0, 1, 0), (1, 1, 0), (2, 1, 0), (3, 1, 0), (4, 1, 0)),
    ((1, 1, 0), (2, -1, 0), (3, 0, 1), (4, 0, -1)),
    ((1, 1, 0), (2, 1, 0), (3, -1, 0), (4, -1, 0)),
    ((1, 1, 0), (2, -1, 0), (3, 0, -1), (4, 0, 1), (5, 1, 0)),
)


def _sum(source, target, terms):
    first, sign = terms[0]
    if sign == 1:
        np.copyto(target, source[first])
    else:
        np.negative(source[first], out=target)
    for index, sign in terms[1:]:
        operation = np.add if sign == 1 else np.subtract
        operation(target, source[index], out=target)
    return len(terms) - 1, int(terms[0][1] == 1), int(terms[0][1] == -1)


def inverse(state):
    if not isinstance(state, CoordinateState) or len(state.words) != 36:
        raise ValueError(
            "36 real coordinate planes in a declared state format required"
        )
    regions, outputs = state.scratch.shape
    vertical = np.empty((24, regions, outputs), np.float32)
    column = np.empty((12, regions, outputs), np.float32)
    peak = state.owned_bytes + vertical.nbytes + column.nbytes
    additions = copies = signs = 0
    for slot, j in enumerate(SELF_COLUMNS):
        for target, i in zip((0, 1, 2, 5), (0, 1, 2, 5)):
            state.load(LAYOUT[i, j][0], column[target])
        real, imag, sign = LAYOUT[3, j]
        state.load(real, column[3])
        state.load(imag, column[4])
        if sign == -1:
            np.negative(column[4], out=column[4])
            signs += regions * outputs
        for row, terms in enumerate(REAL_ROWS):
            a, c, s = _sum(column, vertical[slot * 4 + row], terms)
            additions += a * regions * outputs
            copies += c * regions * outputs
            signs += s * regions * outputs
    for i in range(6):
        real, imag, sign = LAYOUT[i, 3]
        state.load(real, column[2 * i])
        state.load(imag, column[2 * i + 1])
        if sign == -1:
            np.negative(column[2 * i + 1], out=column[2 * i + 1])
            signs += regions * outputs
    for row, terms in enumerate(COMPLEX_ROWS):
        for component in (0, 1):
            scalar_terms = tuple(
                (
                    2 * i + (component if r else 1 - component),
                    r or (-s if component == 0 else s),
                )
                for i, r, s in terms
            )
            a, c, s = _sum(column, vertical[16 + 2 * row + component], scalar_terms)
            additions += a * regions * outputs
            copies += c * regions * outputs
            signs += s * regions * outputs
    column_bytes = column.nbytes
    del column
    result = np.empty((4, 4, regions, outputs), np.float32)
    peak = max(peak, state.owned_bytes + vertical.nbytes + result.nbytes)
    for row in range(4):
        source = (
            vertical[row],
            vertical[4 + row],
            vertical[8 + row],
            vertical[16 + 2 * row],
            vertical[17 + 2 * row],
            vertical[12 + row],
        )
        for col, terms in enumerate(REAL_ROWS):
            a, c, s = _sum(source, result[row, col], terms)
            additions += a * regions * outputs
            copies += c * regions * outputs
            signs += s * regions * outputs
    if not np.isfinite(result).all():
        raise ValueError("packed complex inverse overflow")
    return result.transpose(2, 3, 0, 1), dict(
        peak_inverse_column_bytes=column_bytes,
        peak_inverse_vertical_bytes=vertical.nbytes,
        peak_internal_result_workspace_bytes=peak,
        packed_inverse_scalar_additions=additions,
        packed_inverse_scalar_assignments=copies,
        packed_inverse_scalar_negations=signs,
    )
