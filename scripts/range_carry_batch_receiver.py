"""Execute the existing range/carry policy with direct dots and early inverse.

Both encodings and original FP32 rows are materialized by this numerical oracle.
The saved lazy/trial counts remain unexecuted alternatives, not free buffers.
"""

import numpy as np
import torch

from array_evidence_audit import array_identity
from one_sided_post_precision import split256
from post_affine_control import encode as affine
from post_control_batch_receiver import PostReplay
from range_carry_batch_dots import products
from range_carry_precision import select
from raw_winograd_frontends import transform
from winograd_column_scatter import ColumnScatter, assemble_tiles
from winograd_precision_control import encode as symmetric


POLICIES = {
    "range-carry-s4-g1": (4, 1.0),
    "range-carry-s8-g1": (8, 1.0),
    "range-carry-s8-g1.5": (8, 1.5),
}
ROW_FIELDS = (
    ("selected_degree", np.uint8),
    ("candidate_degree", np.uint16),
    ("live", np.uint8),
    ("coarse_step", np.float32),
    ("fine_step", np.float32),
    ("coarse_center", np.int16),
    ("selected_center", np.int16),
)


def encode_source(values, *, mode, record_rows=False):
    threshold, gain = POLICIES[mode]
    coarse, fine = affine(values, mode="zero-point8"), symmetric(values, 9)
    selection = select(values, coarse, fine, threshold=threshold, gain=gain)
    precision = np.where(selection.refined, 9, 8).astype(np.uint8)
    statistics = dict(
        selection=selection.statistics,
        precision=array_identity(precision),
        centers=array_identity(selection.centers),
        actual_encoding_values=2 * values.size,
        current_range_values=values.size,
        source_header_logical_bytes=6 * selection.steps.size,
        source_sparse_count_and_entry_bytes=2
        * selection.statistics["sparse_high_entries"],
    )
    rows = None
    if record_rows:
        low, high = split256(selection.codes)
        rows = dict(
            selected_degree=np.count_nonzero(high, axis=-1).astype(np.uint8),
            candidate_degree=selection.fine_degree,
            live=np.any(low != 0, axis=-1).astype(np.uint8),
            coarse_step=coarse.steps,
            fine_step=fine.steps,
            coarse_center=coarse.centers,
            selected_center=selection.centers,
        )
        statistics["row_identities"] = {
            key: array_identity(value) for key, value in rows.items()
        }
    return selection, statistics, rows


@torch.inference_mode()
def replay(patches, prepared, *, mode, record_rows=False):
    if mode not in POLICIES or type(record_rows) is not bool:
        raise ValueError("declared range/carry policy and row-recording mode required")
    base = prepared.base
    source = transform(patches, "fp32-direct").values
    if source.shape[2] != base.channels or base.channels % 8:
        raise ValueError(
            "matching byte-aligned source and prepared weight channels required"
        )
    windows = source.shape[1]
    encodings = {
        first: encode_source(
            source[:, :, first : first + 256], mode=mode, record_rows=record_rows
        )
        for first in range(0, base.channels, 256)
    }
    records = tuple(
        dict(
            channel_start=first,
            channels=s.codes.shape[-1],
            mode=mode,
            codes=array_identity(s.codes),
            steps=array_identity(s.steps),
            weight_sum_active_panels=[
                [
                    bool(np.any(prepared.sums[panel, first, plane]))
                    for plane in range(16)
                ]
                for panel in range(0, base.outputs, 128)
            ],
            **stats
        )
        for first, (s, stats, _) in encodings.items()
    )
    work = dict(
        scalar_inverse_additions=0,
        peak_prepared_weight_sum_bytes=sum(v.nbytes for v in prepared.sums.values()),
        peak_prepared_weight_sum_padded_bytes=256 * len(prepared.sums),
    )
    for row in records:
        for field in (
            "actual_encoding_values",
            "current_range_values",
            "source_header_logical_bytes",
            "source_sparse_count_and_entry_bytes",
        ):
            work[field] = work.get(field, 0) + row[field]
    output = np.empty((len(patches), base.outputs, 4, 4), np.float32)
    for panel in range(0, base.outputs, 128):
        width = min(128, base.outputs - panel)
        collector = ColumnScatter(groups=len(encodings), windows=windows, outputs=width)
        for group, (first, (s, _, _)) in enumerate(encodings.items()):
            for column in range(4):
                parts = np.empty((4, windows, width), np.float32)
                for coordinate in range(4):
                    plane = 4 * coordinate + column
                    bank = base.banks[panel, first, plane]
                    result = products(
                        s.codes[plane],
                        s.centers[plane],
                        s.steps[plane],
                        bank.codes.T.astype(np.int8),
                        bank.steps,
                        prepared.sums[panel, first, plane],
                        threshold=POLICIES[mode][0],
                    )
                    parts[coordinate] = result.partial
                    for field, value in result.work.items():
                        work[field] = work.get(field, 0) + value
                collector.push(group, column, parts)
        values = assemble_tiles(collector.finish())
        if base.bias is not None:
            values += base.bias[None, panel : panel + width, None, None]
        output[:, panel : panel + width] = values
        work["scalar_inverse_additions"] += collector.scalar_additions
    rows = tuple(
        dict(channel_start=first, **row)
        for first, (_, _, row) in encodings.items()
        if row is not None
    )
    return PostReplay(output, [], work, records, rows)
