"""Strong post-transform A8/W8 oracle using direct CPU INT8 products.

Shares prepared weight banks and FP32 column association with the producer
oracle. Each present raw row needs one K256/N128 product, without unnecessary
radix128 software emulation. Batch arrays are numerical workspace only.
"""

import numpy as np
import torch

from producer_batch_receiver import Replay
from raw_winograd_frontends import encode_source, transform
from winograd_column_scatter import ColumnScatter, assemble_tiles


@torch.inference_mode()
def replay(patches, prepared):
    source = transform(patches, "fp32-direct").values
    windows = source.shape[1]
    if source.shape[2] != prepared.channels:
        raise ValueError("raw source and prepared weight channels must match")
    output = np.empty((len(patches), prepared.outputs, 4, 4), np.float32)
    work = dict(
        low_vectors=0,
        high_vectors=0,
        issued_vectors=0,
        merged_coordinate_vectors=0,
        paired_merge_scalar_additions=0,
        zero_coordinate_rows=0,
        zero_weight_coordinate_rows=0,
    )
    for panel in range(0, prepared.outputs, 128):
        outputs = min(128, prepared.outputs - panel)
        collector = ColumnScatter(
            groups=(prepared.channels + 255) // 256, windows=windows, outputs=outputs
        )
        for group, first in enumerate(range(0, prepared.channels, 256)):
            for column in range(4):
                values = np.empty((4, windows, outputs), np.float32)
                for coordinate in range(4):
                    plane = 4 * coordinate + column
                    bank = prepared.banks[panel, first, plane]
                    left, _ = encode_source(source[plane, :, first : first + 256])
                    live = np.any(left.codes != 0, axis=1)
                    active_weight = bool(np.any(bank.codes))
                    indices = (
                        np.flatnonzero(live) if active_weight else np.empty(0, np.int64)
                    )
                    integer = np.zeros((windows, outputs), np.int32)
                    if len(indices):
                        lhs = torch.zeros((len(indices), 256), dtype=torch.int8)
                        rhs = torch.zeros((256, 128), dtype=torch.int8)
                        lhs[:, : left.codes.shape[1]] = torch.from_numpy(
                            left.codes[indices].astype(np.int8)
                        )
                        rhs[: bank.codes.shape[1], :outputs] = torch.from_numpy(
                            bank.codes.T.astype(np.int8)
                        )
                        integer[indices] = torch._int_mm(lhs, rhs).numpy()[:, :outputs]
                    partial = integer.astype(np.float32)
                    np.multiply(partial, left.steps[:, None], out=partial)
                    np.multiply(partial, bank.steps[None], out=partial)
                    values[coordinate] = partial
                    work["low_vectors"] += len(indices)
                    work["issued_vectors"] += len(indices)
                    work["merged_coordinate_vectors"] += windows
                    work["zero_coordinate_rows"] += int(np.count_nonzero(~live))
                    work["zero_weight_coordinate_rows"] += (
                        windows if not active_weight else 0
                    )
                collector.push(group, column, values)
        result = assemble_tiles(collector.finish())
        if prepared.bias is not None:
            result += prepared.bias[None, panel : panel + outputs, None, None]
        output[:, panel : panel + outputs] = result
    return Replay(output, [], work)
