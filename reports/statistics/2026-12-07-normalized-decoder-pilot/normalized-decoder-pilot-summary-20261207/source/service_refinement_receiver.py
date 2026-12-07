"""Current-row bounded repair admission with the established early inverse.

One source choice is shared by every N panel. The declared service protocol
fully drains each panel; numerical execution does not model physical timing.
Both source encodings and full arrays are retained in this CPU oracle.
"""

import numpy as np
import torch

from array_evidence_audit import array_identity
from one_sided_post_precision import split256
from opportunistic_precision import Refinement
from post_control_batch_dots import sparse_refinement
from post_control_batch_receiver import PostReplay
from raw_winograd_frontends import transform
from refinement_admission import POLICIES, admit
from winograd_column_scatter import ColumnScatter, assemble_tiles
from winograd_precision_control import encode

PLANES = [4 * row + column for column in range(4) for row in range(4)]


def encode_source(source, *, mode, record_rows):
    pairs = {
        first: tuple(encode(source[:, :, first : first + 256], b) for b in (8, 9))
        for first in range(0, source.shape[-1], 256)
    }
    candidates = []
    live_rows = []
    for coarse, fine in pairs.values():
        assert np.array_equal(
            np.any(coarse.codes != 0, axis=-1), np.any(fine.codes != 0, axis=-1)
        )
        _, high = split256(fine.codes)
        candidates.append(np.count_nonzero(high, axis=-1).astype(np.uint16))
        live_rows.append(np.any(coarse.codes != 0, axis=-1))
    flat = np.concatenate([d[PLANES].ravel() for d in candidates])
    live = np.concatenate([l[PLANES].ravel() for l in live_rows])
    chosen, debt, admission = admit(flat, live, POLICIES[mode])
    encodings = {}
    cursor = 0
    for gi, (first, (coarse, fine)) in enumerate(pairs.items()):
        size = coarse.steps.size
        mask_order = chosen[cursor : cursor + size].reshape(coarse.steps.shape)
        mask = np.empty_like(mask_order)
        mask[PLANES] = mask_order
        cursor += size
        codes = np.where(mask[..., None], fine.codes, coarse.codes).astype(np.int32)
        steps = np.where(mask, fine.steps, coarse.steps).astype(np.float32)
        precision = np.where(mask, 9, 8).astype(np.uint8)
        selected = np.where(mask, candidates[gi], 0).astype(np.uint8)
        stats = dict(
            threshold=8,
            refined_rows=int(mask.sum()),
            total_rows=size,
            sparse_high_entries=int(selected.sum()),
            offline_encoding_values=2 * codes.size,
            proposed_lazy_fine_encoding_values=codes.size,
            proposed_lazy_fallback_encoding_values=int((~mask).sum()) * codes.shape[-1],
        )
        encoding = Refinement(codes, steps, precision, stats)
        rows = dict(
            selected_degree=selected,
            candidate_degree=candidates[gi],
            live=live_rows[gi].astype(np.uint8),
        )
        statistics = dict(
            precision=array_identity(precision),
            selection=stats,
            actual_encoding_values=2 * codes.size,
            source_header_logical_bytes=5 * size,
            source_header_reference_bytes=5 * size,
            source_sparse_count_and_entry_bytes=2 * int(selected.sum()),
            selected_degree_histogram=np.bincount(
                selected.ravel(), minlength=9
            ).tolist(),
            candidate_degree_histogram=np.bincount(
                candidates[gi].ravel(), minlength=257
            ).tolist(),
            row_identities={k: array_identity(v) for k, v in rows.items()},
        )
        if gi == 0:
            statistics["panel_admission"] = dict(
                configuration=mode,
                **admission,
                decision_order="K group / column / coordinate / window; identical source choice for every N panel",
                protocol="fully drain LOW and HIGH at every N-panel boundary; restart empty for each batch"
            )
        encodings[first] = (encoding, statistics, rows if record_rows else None)
    assert cursor == len(chosen)
    return encodings, debt


@torch.inference_mode()
def replay(patches, prepared, *, mode, record_rows=False):
    if mode not in POLICIES or type(record_rows) is not bool:
        raise ValueError("declared service policy and trace choice required")
    base = prepared.base
    if (
        base.outputs % 128
        or base.channels % 8
        or any(not np.any(bank.codes) for bank in base.banks.values())
    ):
        raise ValueError(
            "full N128 panels, byte-aligned channels and nonzero banks required"
        )
    source = transform(patches, "fp32-direct").values
    if source.shape[-1] != base.channels:
        raise ValueError("source and prepared weight channels must match")
    encodings, debt = encode_source(source, mode=mode, record_rows=record_rows)
    records = tuple(
        dict(
            channel_start=first,
            channels=e.codes.shape[-1],
            mode=mode,
            codes=array_identity(e.codes),
            steps=array_identity(e.steps),
            current_range_values=e.codes.size,
            **stats
        )
        for first, (e, stats, _rows) in encodings.items()
    )
    windows = source.shape[1]
    work = dict(
        scalar_inverse_additions=0,
        peak_prepared_weight_sum_bytes=0,
        peak_prepared_weight_sum_padded_bytes=0,
        peak_admitted_work_ticks=int(debt.max()),
    )
    for row in records:
        for key in (
            "current_range_values",
            "actual_encoding_values",
            "source_header_logical_bytes",
            "source_header_reference_bytes",
            "source_sparse_count_and_entry_bytes",
        ):
            work[key] = work.get(key, 0) + row[key]
    output = np.empty((len(patches), base.outputs, 4, 4), np.float32)
    for panel in range(0, base.outputs, 128):
        collector = ColumnScatter(groups=len(encodings), windows=windows, outputs=128)
        for group, (first, (encoding, _stats, _rows)) in enumerate(encodings.items()):
            for column in range(4):
                values = np.empty((4, windows, 128), np.float32)
                for coordinate in range(4):
                    plane = 4 * coordinate + column
                    bank = base.banks[panel, first, plane]
                    result = sparse_refinement(
                        encoding.codes[plane],
                        encoding.steps[plane],
                        bank.codes.T.astype(np.int8),
                        bank.steps,
                        threshold=8,
                    )
                    values[coordinate] = result.partial
                    for key, value in result.work.items():
                        work[key] = work.get(key, 0) + value
                collector.push(group, column, values)
        result = assemble_tiles(collector.finish())
        if base.bias is not None:
            result += base.bias[None, panel : panel + 128, None, None]
        output[:, panel : panel + 128] = result
        work["scalar_inverse_additions"] += collector.scalar_additions
    rows = tuple(
        dict(channel_start=first, **row)
        for first, (_e, _s, row) in encodings.items()
        if row is not None
    )
    return PostReplay(output, [], work, records, rows)
