"""Exact current-header byte windows with signed sparse HIGH execution.

No histogram, sort, calibration or receiving policy product is used. Known
offset/bit-slicing algebra is the control; conditional cost superiority is not
inferred from this CPU/CUDA functional prototype. Source views are copied and
charged explicitly, not assumed to be a packed hardware implementation.
"""

from math import ceil, log2

import numpy as np
import torch

from cuda_affine_group import DeviceSource
from sparse_high_receiver import HighPlan, product

LIMITS = (0, 1, 2, 4, 8, 16, 32, 64)
FAMILIES = ("binary", "middle", "header")


def anchors(codes, zero_point, *, limit, family, floating=False):
    if family not in FAMILIES or type(limit) is not int or limit not in LIMITS:
        raise ValueError("known current-window family/limit required")
    if (
        codes.dtype != np.int32
        or codes.ndim != 2
        or not len(codes)
        or not 1 <= codes.shape[1] <= 256
        or np.any((codes < 0) | (codes > 511))
    ):
        raise ValueError("current unsigned9 source required")
    m, k = codes.shape
    zero_point = np.asarray(zero_point)
    if (
        zero_point.shape != (m,)
        or not np.issubdtype(zero_point.dtype, np.integer)
        or np.any((zero_point < 0) | (zero_point > 511))
        or type(floating) is not bool
    ):
        raise ValueError(
            "integer zero points0..511 and explicit floating mode required"
        )
    lower = np.count_nonzero(codes >= 256, axis=1)
    upper = (lower > limit) & (k - lower <= limit)
    anchor = np.where(upper, 384, 128).astype(np.int16)
    degree = np.where(upper, k - lower, lower)
    modes = upper.astype(np.uint8)

    def center(a):
        return a - 128 if floating else a - zero_point

    candidates = []
    if family in ("middle", "header"):
        candidates.append(np.full(m, 256, np.int16))
    if family == "header":
        candidates.append(np.clip(zero_point, 128, 384).astype(np.int16))
    for mode, candidate in enumerate(candidates, 2):
        d = np.count_nonzero(
            (codes < candidate[:, None] - 128) | (codes > candidate[:, None] + 127),
            axis=1,
        )
        better = (d <= limit) & (
            (degree > limit)
            | (d < degree)
            | ((d == degree) & (center(candidate) == 0) & (center(anchor) != 0))
        )
        anchor = np.where(better, candidate, anchor).astype(np.int16)
        degree = np.where(better, d, degree)
        modes[better] = mode
    return anchor, modes, degree


class Receiver:
    def __init__(self, *, limit, family="header"):
        if family not in FAMILIES or type(limit) is not int or limit not in LIMITS:
            raise ValueError("known current-window family/limit required")
        self.limit, self.family = limit, family
        self.current = self.routing = None
        self.sources = {}
        self.products = {}

    def __call__(self, prepared, weights, scales, *, valid_k, valid_rows):
        from floating_mean_bypass import FloatingSource

        floating = isinstance(prepared, FloatingSource)
        original = prepared.device if floating else prepared
        if (
            type(valid_k) is not int
            or not 1 <= valid_k <= 256
            or type(valid_rows) is not int
            or not 1 <= valid_rows <= len(original.low)
            or original.high is None
            or original.low.shape[1:] != (256,)
            or original.high.shape != original.low.shape
        ):
            raise ValueError("affine9 source and valid M/K prefixes required")
        if self.current is not prepared:
            old_low = original.low[:valid_rows].cpu().numpy()
            old_high = original.high[:valid_rows].cpu().numpy()
            old_centers = original.centers[:valid_rows].cpu().numpy()
            assert np.all((old_high == 0) | (old_high == 1))
            z = 128 - old_centers.astype(np.int32)
            assert np.all((z >= 0) & (z <= 511)) and np.all(
                old_centers == np.rint(old_centers)
            )
            codes = old_low.astype(np.int32) + 128 + 256 * old_high.astype(np.int32)
            anchor, modes, degree = anchors(
                codes[:, :valid_k],
                z,
                limit=self.limit,
                family=self.family,
                floating=floating,
            )
            shifted = codes - anchor[:, None]
            high = ((shifted + 128) // 256).astype(np.int8)
            low = (shifted - 256 * high.astype(np.int32)).astype(np.int8)
            assert np.array_equal(
                low.astype(np.int32) + 256 * high.astype(np.int32) + anchor[:, None],
                codes,
            )
            device = original.low.device
            centers = (anchor - z).astype(np.float32)
            source = DeviceSource(
                torch.from_numpy(low).to(device),
                torch.from_numpy(high).to(device),
                torch.from_numpy(centers).to(device),
                original.steps[:valid_rows],
                (1, valid_rows),
            )
            dense = tuple(int(i) for i in np.flatnonzero(degree > self.limit))
            sparse = []
            coefficients = []
            for row in np.flatnonzero((degree > 0) & (degree <= self.limit)):
                indices = tuple(int(i) for i in np.flatnonzero(high[row, :valid_k]))
                sparse.append((int(row), indices))
                coefficients.append(tuple(int(high[row, i]) for i in indices))
            restore = (
                torch.from_numpy((anchor - 128).astype(np.float32)).to(device)
                if floating
                else None
            )
            self.routing = HighPlan(
                source,
                valid_k,
                self.limit,
                dense,
                tuple(sparse),
                (),
                int(np.count_nonzero(degree == 0)),
                tuple(np.count_nonzero(old_high, axis=1).tolist()),
                tuple(degree.tolist()),
                sparse_coefficients=tuple(coefficients),
                integer_restore_centers=restore,
                gate_integer_centers=True,
            )
            signed = sum(len(indices) for row, indices in sparse if modes[row] >= 2)
            count_bits = ceil(log2(self.limit + 1))
            stats = dict(
                contexts=1,
                rows=valid_rows,
                source_values=valid_rows * valid_k,
                reference_source_values_inspected=valid_rows * 256,
                reference_operand_view_bytes=low.nbytes
                + high.nbytes
                + centers.nbytes
                + (4 * valid_rows if floating else 0),
                source_center_updates=int(np.count_nonzero(anchor != 128)),
                route_header_bits=3 * valid_rows,
                additional_source_selector_bits=dict(binary=0, middle=1, header=2)[
                    self.family
                ]
                * valid_rows,
                sparse_index_bits=8 * sum(len(indices) for _, indices in sparse)
                + signed,
                sparse_count_bits=count_bits * len(sparse),
                additional_source_counter_bits=dict(binary=0, middle=1, header=2)[
                    self.family
                ]
                * (self.limit + 1).bit_length()
                * valid_rows,
            )
            for key, value in stats.items():
                self.sources[key] = self.sources.get(key, 0) + value
            self.current = prepared
        else:
            assert (
                self.routing.valid_k == valid_k
                and len(self.routing.source.low) == valid_rows
            )
        offset = prepared.offset.reshape(-1)[:valid_rows] if floating else None
        raw, value, work = product(
            self.routing.source, weights, scales, self.routing, offset=offset
        )
        for key, count in work.items():
            if type(count) is int and key not in ("valid_k", "limit"):
                self.products[key] = self.products.get(key, 0) + count
        return raw, value

    def report(self):
        return dict(
            limit=self.limit,
            family=self.family,
            sources=self.sources,
            products=self.products,
            scope="Current source-only comparisons/counts and exact signed LOW/HIGH views, source reuse over N. Reference copied operands, integer restoration and all weight-row service remain explicit; not packed hardware or energy.",
        )
