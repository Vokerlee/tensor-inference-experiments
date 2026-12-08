"""Explicit 16/32-bit coordinate backing with FP32 add then rounded store.

This is a fixed-format numerical/storage control, not an adaptive quantizer.
No format conversion is credited with preserving FP32 output words.
"""

import numpy as np

FORMATS = {"fp32": np.float32, "fp16": np.float16, "bf16": np.uint16}


class CoordinateState:
    def __init__(
        self, planes, regions, outputs, format, *, initialization="explicit-zero"
    ):
        if initialization not in ("explicit-zero", "first-write"):
            raise ValueError("an explicit coordinate initialization policy required")
        if format not in FORMATS or any(
            type(v) is not int or v < 1 for v in (planes, regions, outputs)
        ):
            raise ValueError("positive state geometry and explicit format required")
        self.format = format
        allocate = np.zeros if initialization == "explicit-zero" else np.empty
        self.words = allocate((planes, regions, outputs), FORMATS[format])
        # A first write covers a COMPLETE plane. No partially valid row is
        # exposed. These host metadata/mask allocations are counted separately.
        self.unwritten = (
            np.ones(planes, np.bool_) if initialization == "first-write" else None
        )
        self.zero_mask = (
            np.empty((regions, outputs), np.bool_)
            if self.unwritten is not None
            else None
        )
        self.scratch = np.empty((regions, outputs), np.float32)
        self.rounding = (
            np.empty((regions, outputs), np.uint32) if format == "bf16" else None
        )
        self.work = dict(
            coordinate_state_read_bytes=0,
            coordinate_state_write_bytes=0,
            coordinate_state_to_fp32_values=0,
            coordinate_fp32_to_state_values=0,
            coordinate_state_admission_values=0,
            coordinate_state_initialization_bytes=(
                self.words.nbytes if self.unwritten is None else 0
            ),
        )
        if self.unwritten is not None:
            self.work.update(
                coordinate_metadata_initialization_bytes=self.unwritten.nbytes,
                coordinate_metadata_write_bytes=0,
                coordinate_first_write_values=0,
                coordinate_zero_test_values=0,
                coordinate_zero_select_values=0,
                coordinate_state_add_values=0,
            )

    @property
    def owned_bytes(self):
        return (
            self.words.nbytes
            + self.scratch.nbytes
            + (0 if self.rounding is None else self.rounding.nbytes)
            + (0 if self.unwritten is None else self.unwritten.nbytes)
            + (0 if self.zero_mask is None else self.zero_mask.nbytes)
        )

    def _readable(self, plane):
        if self.unwritten is not None and self.unwritten[plane]:
            raise ValueError("a complete first contribution is required before reading")

    def load(self, plane, target):
        if (
            type(plane) is not int
            or not 0 <= plane < len(self.words)
            or target.shape != self.scratch.shape
            or target.dtype != np.float32
        ):
            raise ValueError("matching FP32 plane destination required")
        self._readable(plane)
        self._decode(self.words[plane], target)

    def load_row(self, plane, row, target):
        """Decode one region vector; charge only the values actually read."""
        if (
            type(plane) is not int
            or not 0 <= plane < len(self.words)
            or type(row) is not int
            or not 0 <= row < self.words.shape[1]
            or target.shape != (self.words.shape[2],)
            or target.dtype != np.float32
        ):
            raise ValueError("matching FP32 region-row destination required")
        self._readable(plane)
        self._decode(self.words[plane, row], target)

    def _decode(self, source, target):
        if self.format == "bf16":
            np.copyto(target.view(np.uint32), source, casting="unsafe")
            np.left_shift(target.view(np.uint32), 16, out=target.view(np.uint32))
        else:
            np.copyto(target, source, casting="unsafe")
        self.work["coordinate_state_read_bytes"] += source.nbytes
        self.work["coordinate_state_to_fp32_values"] += target.size * int(
            self.format != "fp32"
        )

    def add(self, plane, value):
        if (
            type(plane) is not int
            or not 0 <= plane < len(self.words)
            or value.dtype != np.float32
            or value.shape != self.scratch.shape
            or not np.isfinite(value).all()
        ):
            raise ValueError("finite matching FP32 contribution required")
        first = self.unwritten is not None and self.unwritten[plane]
        if first:
            np.copyto(self.scratch, value)
            # RNE(+0 + -0) is +0. Clear only INPUT FP32 zeros, BEFORE narrowing:
            # negative nonzero values rounding to typed -0 must keep their sign.
            np.equal(self.scratch, np.float32(0), out=self.zero_mask)
            np.copyto(self.scratch, np.float32(0), where=self.zero_mask)
        else:
            self.load(plane, self.scratch)
            with np.errstate(over="ignore"):
                np.add(self.scratch, value, out=self.scratch)
        if not np.isfinite(self.scratch).all():
            raise ValueError("FP32 coordinate update overflow")
        self._store(plane)
        if self.unwritten is not None:
            if first:
                self.unwritten[plane] = False
                self.work["coordinate_metadata_write_bytes"] += 1
                for key in (
                    "coordinate_first_write_values",
                    "coordinate_zero_test_values",
                    "coordinate_zero_select_values",
                ):
                    self.work[key] += value.size
            else:
                self.work["coordinate_state_add_values"] += value.size

    def _store(self, plane):
        """Admit the complete FP32 scratch before modifying any backing word."""
        if self.format == "fp16":
            # RNE rounds values at65520 to infinity. Values below the midpoint
            # may legitimately round to the largest finite half,65504.
            if np.any(np.abs(self.scratch) >= np.float32(65520)):
                raise ValueError("FP16 coordinate store overflow")
            np.copyto(self.words[plane], self.scratch, casting="unsafe")
        elif self.format == "bf16":
            raw, rounded = self.scratch.view(np.uint32), self.rounding
            np.right_shift(raw, 16, out=rounded)
            np.bitwise_and(rounded, 1, out=rounded)
            np.add(rounded, np.uint32(0x7FFF), out=rounded)
            np.add(rounded, raw, out=rounded)
            np.right_shift(rounded, 16, out=rounded)
            if np.any((rounded & np.uint32(0x7F80)) == np.uint32(0x7F80)):
                raise ValueError("BF16 coordinate store overflow")
            np.copyto(self.words[plane], rounded, casting="unsafe")
        else:
            np.copyto(self.words[plane], self.scratch)
        self.work["coordinate_state_write_bytes"] += self.words[plane].nbytes
        for key in (
            "coordinate_fp32_to_state_values",
            "coordinate_state_admission_values",
        ):
            self.work[key] += self.scratch.size * int(self.format != "fp32")

    def materialize(self):
        """Wide control only: allocate and charge the complete FP32 coordinate copy."""
        if self.unwritten is not None and np.any(self.unwritten):
            raise ValueError("all coordinate planes must have a first contribution")
        result = np.empty(self.words.shape, np.float32)
        for p in range(len(self.words)):
            self.load(p, result[p])
        return result
