"""Established post-transform controls with the current early-inverse graph.

Prepare weight sums once per convolution. Row source encodings are reused
across output panels in this oracle; retained software arrays are not a free
physical source cache. The older plane-sum-before-inverse executor is unchanged.
"""

from dataclasses import dataclass

import numpy as np
import torch

from array_evidence_audit import array_identity
from opportunistic_precision import select_refinement
from post_affine_control import encode, weight_sums
from post_control_batch_dots import affine, sparse_refinement
from producer_batch_receiver import Replay
from raw_winograd_frontends import transform
from winograd_column_scatter import ColumnScatter, assemble_tiles
from winograd_precision_control import encode as encode_symmetric


MODES = ("zero-point8", *(f"adaptive9-s{degree}" for degree in (1, 2, 4, 8)))
DEFAULT_MODES = ("zero-point8", "adaptive9-s8")


@dataclass(frozen=True)
class PreparedControl:
    base: object
    sums: dict
    mode: str


def prepare_control(prepared, *, mode="zero-point8"):
    if mode not in MODES:
        raise ValueError("a declared post-transform precision control required")
    sums = {}
    for key, bank in prepared.banks.items() if mode == "zero-point8" else ():
        value = weight_sums(bank.codes.T.astype(np.int8)[None])[0]
        value.flags.writeable = False
        sums[key] = value
    return PreparedControl(prepared, sums, mode)


def encode_source(values, *, mode):
    if mode not in MODES:
        raise ValueError("a declared post-transform precision control required")
    if mode == "zero-point8":
        encoding = encode(values, mode=mode)
        statistics = dict(
            centers=array_identity(encoding.centers),
            actual_encoding_values=values.size,
            source_header_logical_bytes=encoding.steps.size * 5,
            source_header_reference_bytes=encoding.steps.size * 6,
        )
    else:
        coarse, fine = (encode_symmetric(values, bits) for bits in (8, 9))
        encoding = select_refinement(coarse, fine, threshold=int(mode[-1]))
        s = encoding.statistics
        statistics = dict(
            precision=array_identity(encoding.precision),
            selection=s,
            actual_encoding_values=s["offline_encoding_values"],
            source_header_logical_bytes=encoding.steps.size * 4,
            source_header_reference_bytes=encoding.steps.size * 4,
            source_sparse_count_and_entry_bytes=2 * s["refined_rows"]
            + 2 * s["sparse_high_entries"],
        )
    return encoding, statistics


@torch.inference_mode()
def replay(patches, prepared, *, mode):
    if mode not in MODES or mode != prepared.mode:
        raise ValueError("a declared post-transform precision control required")
    base = prepared.base
    source = transform(patches, "fp32-direct").values
    if source.shape[2] != base.channels or base.channels % 8:
        raise ValueError("matching byte-aligned source/weight channels required")
    windows = source.shape[1]
    encodings = {
        first: encode_source(source[:, :, first : first + 256], mode=mode)
        for first in range(0, base.channels, 256)
    }
    records = tuple(
        dict(
            channel_start=first,
            channels=encoding.codes.shape[-1],
            mode=mode,
            codes=array_identity(encoding.codes),
            steps=array_identity(encoding.steps),
            current_range_values=encoding.codes.size,
            **statistics,
        )
        for first, (encoding, statistics) in encodings.items()
    )
    work = dict(
        scalar_inverse_additions=0,
        peak_prepared_weight_sum_bytes=sum(s.nbytes for s in prepared.sums.values()),
        peak_prepared_weight_sum_padded_bytes=256 * len(prepared.sums),
    )
    for row in records:
        for key in (
            "current_range_values",
            "actual_encoding_values",
            "source_header_logical_bytes",
            "source_header_reference_bytes",
        ):
            work[key] = work.get(key, 0) + row[key]
        work["source_sparse_count_and_entry_bytes"] = work.get(
            "source_sparse_count_and_entry_bytes", 0
        ) + row.get("source_sparse_count_and_entry_bytes", 0)
    output = np.empty((len(patches), base.outputs, 4, 4), np.float32)
    for panel in range(0, base.outputs, 128):
        outputs = min(128, base.outputs - panel)
        collector = ColumnScatter(
            groups=len(encodings), windows=windows, outputs=outputs
        )
        for group, (first, (encoding, _)) in enumerate(encodings.items()):
            for column in range(4):
                values = np.empty((4, windows, outputs), np.float32)
                for coordinate in range(4):
                    plane = 4 * coordinate + column
                    bank = base.banks[panel, first, plane]
                    weights = bank.codes.T.astype(np.int8)
                    if mode == "zero-point8":
                        result = affine(
                            encoding.codes[plane],
                            encoding.centers[plane],
                            encoding.steps[plane],
                            weights,
                            bank.steps,
                            prepared.sums[panel, first, plane],
                        )
                    else:
                        result = sparse_refinement(
                            encoding.codes[plane],
                            encoding.steps[plane],
                            weights,
                            bank.steps,
                            threshold=int(mode[-1]),
                        )
                    values[coordinate] = result.partial
                    for key, value in result.work.items():
                        work[key] = work.get(key, 0) + value
                collector.push(group, column, values)
        result = assemble_tiles(collector.finish())
        if base.bias is not None:
            result += base.bias[None, panel : panel + outputs, None, None]
        output[:, panel : panel + outputs] = result
        work["scalar_inverse_additions"] += collector.scalar_additions
    return Replay(output, [], work, records)
