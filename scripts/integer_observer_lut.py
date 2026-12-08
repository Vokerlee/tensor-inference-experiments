"""Exact known table lowering of the fine8 norm and clipped4/6 error fields.

These are statistics of already quantized symmetric INT8 codes. Range scans,
fine encoding, exponent alignment and policy decisions remain separate. ROM
contents below describe one independent lookup lane, not physical area/ports.
The existing floating reference observer remains unchanged.
"""

import numpy as np

from integer_precision_budget import check_codes


_NORM = np.arange(128, dtype=np.uint32) ** 2
_RESIDUE4 = np.minimum(np.arange(16), 16 - np.arange(16)).astype(np.uint32) ** 2
_POSITIVE4 = (np.arange(8, dtype=np.uint32) + 8) ** 2
_RESIDUE6 = np.minimum(np.arange(4), 4 - np.arange(4)).astype(np.uint32) ** 2
for _table in (_NORM, _RESIDUE4, _POSITIVE4, _RESIDUE6):
    _table.flags.writeable = False


def fields(codes):
    """Return exact per-code [fine squared norm, signed4 SSE, signed6 SSE]."""
    values = np.asarray(codes)
    if not np.issubdtype(values.dtype, np.integer) or np.any(
        (values < -127) | (values > 127)
    ):
        raise ValueError("symmetric integer fine8 codes required")
    values = values.astype(np.int16)
    # Squared nearest-grid distances do not depend on tie parity. Emitted
    # RNE codes still do; this function must not be used as a code mapper.
    # Positive clipping breaks sign symmetry at the top signed4/6 cells.
    return np.stack(
        (
            _NORM[np.abs(values)],
            np.where(
                values >= 120,
                _POSITIVE4[values & 7],
                _RESIDUE4[values & 15],
            ),
            np.where(values == 127, 9, _RESIDUE6[values & 3]),
        ),
        axis=-1,
    ).astype(np.uint32)


def observe128(fine):
    """Match integer_packet_budget.observe's four32-value cells exactly."""
    check_codes(fine)
    if fine.shape[-1] != 128:
        raise ValueError("four32-value cells require a128-value source packet")
    return fields(fine.reshape(-1, 4, 32)).sum(axis=-2, dtype=np.uint32)


def observe_rows(codes):
    """K256 summaries of valid values; virtual tail zeros need no lookup."""
    codes = np.asarray(codes)
    if codes.ndim != 2 or min(codes.shape) < 1:
        raise ValueError("nonempty [rows, channels] codes required")
    return np.stack(
        [
            fields(codes[:, start : start + 256]).sum(axis=1, dtype=np.uint32)
            for start in range(0, codes.shape[1], 256)
        ],
        axis=1,
    )


def logical_contents():
    """Known tiny-table alternative; addressing/mux/replication are additional."""
    return dict(
        entries=[128, 16, 8, 4],
        value_bits=[14, 7, 8, 3],
        bits_per_lookup_lane=1980,
        joint_table_bits_per_lookup_lane=256 * 26,
        group256_accumulator_bits=[22, 16, 12],
    )
