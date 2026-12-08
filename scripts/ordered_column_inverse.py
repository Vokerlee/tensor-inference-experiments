"""One-column coordinate retention with the existing packed FP32 opcode order.

Each column retains every K contribution before its single inverse. This is a
bounded implementation of known separable transforms, not a new identity.
Spatial partials remain live across columns; smaller liveness is not an energy
claim. Source codes, weights, raw products and caller output are separate.
"""

import numpy as np

from complex_winograd import ORBITS
from coordinate_state import FORMATS, CoordinateState
from packed_complex_inverse import COMPLEX_ROWS, LAYOUT, REAL_ROWS

COLUMNS = (0, 1, 2, 3, 5)


def column_planes(column):
    """Global canonical planes required for one self or paired column."""
    if column not in COLUMNS:
        raise ValueError("a self column or the paired column3 is required")
    return tuple(
        sorted(
            {
                plane
                for i in range(6)
                for plane in LAYOUT[i, column][:2]
                if plane is not None
            }
        )
    )


def column_orbits(column):
    planes = column_planes(column)
    return tuple(orbit for orbit in ORBITS if LAYOUT[orbit[:2]][0] in planes)


class OrderedColumnInverse:
    """Explicit begin/add/finish lifetime; only one typed column can be live."""

    def __init__(self, regions, outputs, format):
        if format not in FORMATS or any(
            type(v) is not int or v < 1 for v in (regions, outputs)
        ):
            raise ValueError("positive state geometry and explicit format required")
        self.regions, self.outputs, self.format = regions, outputs, format
        self.spatial = np.empty((4, 4, regions, outputs), np.float32)
        self.active = None
        self.position = 0
        self.work = {}
        self.sizes = dict(
            peak_coordinate_accumulator_bytes=0,
            peak_coordinate_owned_bytes=0,
            peak_inverse_column_bytes=0,  # Loads reuse the owned update scratch.
            peak_inverse_vertical_bytes=0,
            peak_internal_result_workspace_bytes=0,
            retained_plane_bytes=0,
        )

    def begin(self, column):
        if (
            self.active is not None
            or self.position == len(COLUMNS)
            or column != COLUMNS[self.position]
        ):
            raise ValueError("finish the previous column and preserve column order")
        planes = column_planes(column)
        self.mapping = {plane: local for local, plane in enumerate(planes)}
        self.active = CoordinateState(
            len(planes), self.regions, self.outputs, self.format
        )

    def add(self, plane, value):
        if self.active is None or plane not in self.mapping:
            raise ValueError("an active column coordinate is required")
        self.active.add(self.mapping[plane], value)

    def finish(self):
        if self.active is None:
            raise ValueError("an active column is required")
        column, state = COLUMNS[self.position], self.active
        components = 8 if column == 3 else 4
        vertical = np.empty((components, self.regions, self.outputs), np.float32)
        initialized = [False] * components
        additions = copies = signs = 0

        def consume(slot, sign):
            nonlocal additions, copies, signs
            if initialized[slot]:
                operation = np.add if sign == 1 else np.subtract
                operation(vertical[slot], state.scratch, out=vertical[slot])
                additions += 1
            elif sign == 1:
                np.copyto(vertical[slot], state.scratch)
                copies += 1
            else:
                np.negative(state.scratch, out=vertical[slot])
                signs += 1
            initialized[slot] = True

        def load(plane, sign=1):
            nonlocal signs
            state.load(self.mapping[plane], state.scratch)
            if sign == -1:
                np.negative(state.scratch, out=state.scratch)
                signs += 1

        if column != 3:
            sources = [(LAYOUT[i, column][0], 1) for i in (0, 1, 2)]
            real, imag, sign = LAYOUT[3, column]
            sources += [(real, 1), (imag, sign), (LAYOUT[5, column][0], 1)]
            for source, (plane, sign) in enumerate(sources):
                load(plane, sign)
                for row, terms in enumerate(REAL_ROWS):
                    for index, coefficient in terms:
                        if index == source:
                            consume(row, coefficient)
        else:
            for i in range(6):
                real, imag, conjugate = LAYOUT[i, column]
                for component, plane in enumerate((real, imag)):
                    load(plane, conjugate if component == 1 else 1)
                    for row, terms in enumerate(COMPLEX_ROWS):
                        for source, a, b in terms:
                            if source != i:
                                continue
                            for output in (0, 1):
                                needed = output if a else 1 - output
                                if component == needed:
                                    consume(
                                        2 * row + output,
                                        a or (-b if output == 0 else b),
                                    )
        assert all(initialized)
        if column == 0:
            np.copyto(self.spatial[:, 0], vertical)
            copies += 4
        elif column == 1:
            np.add(self.spatial[:, 0], vertical, out=self.spatial[:, 0])
            additions += 4
            for j in (1, 2, 3):
                np.copyto(self.spatial[:, j], vertical)
                copies += 4
        elif column == 2:
            for j, sign in enumerate((1, -1, 1, -1)):
                operation = np.add if sign == 1 else np.subtract
                operation(self.spatial[:, j], vertical, out=self.spatial[:, j])
                additions += 4
        elif column == 3:
            for j, (component, sign) in enumerate(((0, 1), (1, -1), (0, -1), (1, 1))):
                operation = np.add if sign == 1 else np.subtract
                # TWO literal operations preserve the reference rounding points.
                for _ in range(2):
                    operation(
                        self.spatial[:, j],
                        vertical[component::2],
                        out=self.spatial[:, j],
                    )
                    additions += 4
        else:
            np.add(self.spatial[:, 3], vertical, out=self.spatial[:, 3])
            additions += 4
        area = self.regions * self.outputs
        sizes = dict(
            peak_coordinate_accumulator_bytes=state.words.nbytes,
            peak_coordinate_owned_bytes=state.owned_bytes,
            peak_inverse_vertical_bytes=vertical.nbytes,
            peak_internal_result_workspace_bytes=(
                state.owned_bytes + vertical.nbytes + self.spatial.nbytes
            ),
            retained_plane_bytes=state.words.nbytes + self.spatial.nbytes,
        )
        for key, value in sizes.items():
            self.sizes[key] = max(self.sizes[key], value)
        counts = dict(
            packed_inverse_scalar_additions=additions * area,
            packed_inverse_scalar_assignments=copies * area,
            packed_inverse_scalar_negations=signs * area,
            **state.work,
        )
        for key, value in counts.items():
            self.work[key] = self.work.get(key, 0) + value
        # No column state or vertical view escapes this method.
        self.active = None
        self.mapping = None
        self.position += 1

    def result(self):
        if self.active is not None or self.position != len(COLUMNS):
            raise ValueError("all columns must be finished before reading output")
        if not np.isfinite(self.spatial).all():
            raise ValueError("ordered column inverse overflow")
        return self.spatial.transpose(2, 3, 0, 1), self.sizes.copy()
