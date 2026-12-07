"""Streaming raw-dot widths and exact common-factor compression opportunities.

No output is replaced. Exporting unscaled integer products would require a
different interface from the fixed FP32 array output, plus scale/context
delivery and downstream reconstruction. Inventories are not energy results.
"""

import numpy as np


class PartialInventory:
    """Retain counts and histograms only; never retain source or dot tensors."""

    def __init__(self):
        self.counts = dict(
            integer_product_calls=0,
            source_rows=0,
            zero_source_rows=0,
            valid_integer_values=0,
            padded_integer_values=0,
            fixed_fp32_interface_capacity_bytes=0,
            hypothetical_source_shift_bytes=0,
        )
        self.source_shifts = np.zeros(8, np.int64)
        self.widths = {name: np.zeros(33, np.int64) for name in ("raw", "normalized")}

    def _frames(self, name, values):
        frames = values.reshape(-1, 128)
        lower = frames.min(axis=-1).astype(np.int64)
        upper = frames.max(axis=-1).astype(np.int64)
        magnitude = np.maximum(upper, -lower - 1)
        widths = np.frexp(magnitude.astype(np.float64))[1] + 1
        self.widths[name] += np.bincount(widths, minlength=33)
        narrow = (lower >= -(1 << 15)) & (upper < (1 << 15))
        medium = (lower >= -(1 << 23)) & (upper < (1 << 23))
        sizes = np.where(narrow, 256, np.where(medium, 384, 512))
        values = dict(
            frame_vectors=len(frames),
            zero_frame_vectors=int(((lower == 0) & (upper == 0)).sum()),
            int16_frame_vectors=int(narrow.sum()),
            int24_frame_vectors=int(medium.sum()),
            hypothetical_frame_payload_bytes=int(sizes.sum()),
            hypothetical_mode_bytes=len(frames),
            hypothetical_64byte_aligned_with_mode_bytes=int(
                ((sizes + 1 + 63) // 64 * 64).sum()
            ),
        )
        for key, value in values.items():
            key = name + "_" + key
            self.counts[key] = self.counts.get(key, 0) + value

    def observe(self, source, dots, outputs):
        """Inspect an existing signed8×signed8 product before FP32 retirement."""
        import torch

        if (
            source.device.type != "cpu"
            or source.dtype != torch.int8
            or dots.device.type != "cpu"
            or dots.dtype != torch.int32
            or source.ndim != 2
            or source.shape[1] != 256
            or dots.ndim != 2
            or dots.shape[0] != source.shape[0]
            or dots.shape[1] % 128
            or not 1 <= outputs <= dots.shape[1]
        ):
            raise ValueError(
                "CPU K256 signed8 sources and padded N128 INT32 dots required"
            )
        self.observe_numpy(source.detach().numpy(), dots.detach().numpy(), outputs)

    def observe_numpy(self, source, dots, outputs):
        """Use the same inventory for bounded NumPy receiving oracles.

        Only source/dot arrays are inspected; no tensors are retained. The
        caller establishes product correctness independently. Counts include
        zero source rows, which are reported separately from actual issues.
        """
        if (
            not isinstance(source, np.ndarray)
            or not isinstance(dots, np.ndarray)
            or source.dtype != np.int8
            or dots.dtype != np.int32
            or source.ndim != 2
            or source.shape[1] != 256
            or source.shape[0] < 1
            or dots.ndim != 2
            or dots.shape[0] != source.shape[0]
            or dots.shape[1] % 128
            or not 1 <= outputs <= dots.shape[1]
        ):
            raise ValueError(
                "NumPy K256 signed8 sources and padded N128 INT32 dots required"
            )
        a, raw = source, dots
        # A zero OR is recorded separately, rather than assigned a free shift.
        combined = np.bitwise_or.reduce(np.abs(a.astype(np.int16)), axis=-1)
        nonzero = combined != 0
        shifts = np.zeros(len(a), np.int32)
        for bit in range(1, 8):
            shifts[((combined & ((1 << bit) - 1)) == 0) & nonzero] = bit
        if np.any(raw & ((1 << shifts[:, None]) - 1)):
            raise ArithmeticError("dot violates the exact factor implied by its source")
        normalized = raw >> shifts[:, None]
        self.source_shifts += np.bincount(shifts[nonzero], minlength=8)
        self.counts["integer_product_calls"] += 1
        self.counts["source_rows"] += len(a)
        self.counts["zero_source_rows"] += int((~nonzero).sum())
        self.counts["valid_integer_values"] += len(a) * outputs
        self.counts["padded_integer_values"] += raw.size
        self.counts["fixed_fp32_interface_capacity_bytes"] += raw.size * 4
        self.counts["hypothetical_source_shift_bytes"] += len(a)
        self._frames("raw", raw)
        self._frames("normalized", normalized)

    def summary(self):
        return dict(
            **self.counts,
            nonzero_source_common_power2_histogram=self.source_shifts.tolist(),
            raw_frame_signed_width_histogram=self.widths["raw"].tolist(),
            normalized_frame_signed_width_histogram=self.widths["normalized"].tolist(),
        )
