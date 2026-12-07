"""Matched post-decision retention of coarse rows and optional fine queries.

Compare existing quarter12 carriers and joint10 carriers only where a fine
query survives admission. Coarse rows retain their final byte and need no
carrier replay. This is serialized reference storage AFTER the decision;
source staging, allocation, ports, lifetime and physical transactions are
separate costs. It is not a fused or zero-overhead streaming implementation.
"""

from dataclasses import dataclass

import numpy as np

from quarter_lattice_source import round_shift
from shared_query_carrier import Carrier, pack as joint_pack


def quarter_pack(carrier):
    unsigned = (carrier.astype(np.int32) + 2048).astype(np.uint32)
    pairs = unsigned.reshape(*carrier.shape[:-1], -1, 2)
    words = pairs[..., 0] | (pairs[..., 1] << 12)
    return (
        ((words[..., None] >> np.array([0, 8, 16], np.uint32)) & 255)
        .astype(np.uint8)
        .reshape(*carrier.shape[:-1], -1)
    )


def quarter_unpack(payload):
    groups = payload.reshape(*payload.shape[:-1], -1, 3).astype(np.uint32)
    words = np.bitwise_or.reduce(groups << np.array([0, 8, 16], np.uint32), axis=-1)
    pairs = np.stack((words & 4095, words >> 12), axis=-1)
    return (pairs.astype(np.int32).reshape(*payload.shape[:-1], -1) - 2048).astype(
        np.int16
    )


@dataclass(frozen=True)
class Retained:
    payload: np.ndarray
    offsets: np.ndarray
    fine_rows: np.ndarray
    zero_points: np.ndarray
    width: int
    layout: str

    @property
    def stored_bytes(self):
        # Actual directory, byte-per-row mode and pending zero headers. Scale
        # and final selected-center metadata are additional, matched costs.
        return (
            self.payload.nbytes
            + self.offsets.nbytes
            + self.fine_rows.nbytes
            + self.zero_points.nbytes
        )

    def queries(self):
        shape = self.fine_rows.shape
        refined = self.fine_rows.ravel()
        coarse = np.empty((refined.size, self.width), np.int8)
        fine = np.zeros(coarse.shape, np.int32)
        zeros = self.zero_points.ravel()
        for enabled in (False, True):
            rows = np.flatnonzero(refined == enabled)
            if not rows.size:
                continue
            size = (
                self.width
                if not enabled
                else self.width * (10 if self.layout == "joint10" else 12) // 8
            )
            offsets = self.offsets[rows].astype(np.int64)
            data = self.payload[offsets[:, None] + np.arange(size)]
            if not enabled:
                coarse[rows] = data.view(np.int8)
            elif self.layout == "joint10":
                b, q = Carrier(data[None], zeros[rows][None]).queries()
                coarse[rows], fine[rows] = b[0], q[0]
            else:
                carrier = quarter_unpack(data)
                full = round_shift(carrier, 3, maximum=510)
                coarse[rows] = (
                    np.clip(full + zeros[rows, None].astype(np.int16), 0, 255) - 128
                ).astype(np.int8)
                fine[rows] = round_shift(carrier, 2, maximum=510).astype(np.int32)
        # Coarse rows intentionally discard the fine query; zeros in `fine`
        # are placeholders, not reconstructed queries for those rows.
        return coarse.reshape(*shape, self.width), fine.reshape(*shape, self.width)


def retain(prepared, fine_rows, *, layout):
    if layout not in ("joint10", "quarter12"):
        raise ValueError("joint10 or quarter12 layout required")
    coarse, fine = prepared.coarse, prepared.fine
    if fine_rows.dtype != np.bool_ or fine_rows.shape != coarse.steps.shape:
        raise ValueError("matching boolean selected fine rows required")
    selected = fine_rows.ravel()
    width = coarse.codes.shape[-1]
    joint = joint_pack(coarse.codes, fine.codes, coarse.centers)
    fine_payload = (
        joint.payload if layout == "joint10" else quarter_pack(prepared.carrier)
    )
    fine_payload = fine_payload.reshape(selected.size, -1)
    coarse_payload = coarse.codes.reshape(selected.size, width).view(np.uint8)
    lengths = np.where(selected, fine_payload.shape[-1], width).astype(np.uint64)
    offsets = np.r_[np.uint64(0), np.cumsum(lengths)]
    if offsets[-1] > np.iinfo(np.uint32).max:
        raise ValueError("retained arena exceeds declared UINT32 directory")
    payload = np.empty(int(offsets[-1]), np.uint8)
    for row in range(selected.size):
        payload[int(offsets[row]) : int(offsets[row + 1])] = (
            fine_payload[row] if selected[row] else coarse_payload[row]
        )
    return Retained(
        payload,
        offsets.astype(np.uint32),
        fine_rows.copy(),
        joint.coarse_zero_points,
        width,
        layout,
    )
