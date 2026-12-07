"""Offline source-derived work ledgers for affine8/affine9 projections.

Every threshold/reuse alternative is counted independently; a runtime selector
would not execute this complete sweep. Counts assume nonzero N128 weight banks.
Projected product work is replayed over N panels; source observation is once per
cohort. Per-coordinate reuse requires an explicit state/layout implementation.
"""

from dataclasses import dataclass, field

import numpy as np

from binary_high_state import DENSE, SPARSE, prepare

LIMITS = (0, 1, 2, 4)
LOW_FORMATS = ("unsigned", "signed-shifted")


def policies(source):
    if source.codes.shape[0] != 1 or source.codes.shape[-1] != 256:
        raise ValueError("one M<=128/K256 typed source coordinate required")
    if source.mode == "zero-point9-unsigned":
        bits = 9
        unsigned = source.codes[0] & 255
        center = source.centers[0].astype(np.int32)
        high = (source.codes[0] >> 8).astype(np.uint8)
    elif source.mode == "zero-point8":
        bits = 8
        unsigned = source.codes[0].astype(np.int32) + 128
        center = source.centers[0].astype(np.int32) - 128
        high = None
    else:
        raise ValueError("established affine8/affine9 source required")
    zero = np.all(
        source.codes[0].astype(np.int32) + source.centers[0, :, None] == 0, axis=-1
    )
    rows = len(zero)
    if high is not None:
        high = high.copy()
        high[zero] = 0
        raw_degrees = high.sum(-1)
        complement = ((256 - raw_degrees <= 4) & (raw_degrees > 4)).astype(np.int32)
        degrees = np.count_nonzero(high.astype(np.int8) - complement[:, None], axis=-1)
    else:
        complement = np.zeros(rows, np.int32)
        raw_degrees = degrees = np.zeros(rows, np.int32)
    histograms = dict(
        rows=rows,
        bits=bits,
        zero_source_rows=int(zero.sum()),
        code_payload_bits=bits * rows * 256,
        raw_high_degree=np.bincount(
            raw_degrees.astype(np.int32), minlength=257
        ).tolist()
        if bits == 9
        else None,
        compensated_high_degree=np.bincount(
            degrees.astype(np.int32), minlength=257
        ).tolist()
        if bits == 9
        else None,
    )
    result = []
    for limit in LIMITS:
        for reuse in (False, True):
            decision = (
                prepare(
                    high,
                    tail_complement=True,
                    live=reuse,
                    degree_limit=limit,
                    delta_limit=0,
                )
                if bits == 9
                else None
            )
            for low_format in LOW_FORMATS:
                low = unsigned - (128 if low_format == "signed-shifted" else 0)
                active = np.any(low != 0, axis=-1) & ~zero
                centers = (
                    center
                    + 256 * complement
                    + (128 if low_format == "signed-shifted" else 0)
                )
                counts = dict(
                    rows=rows,
                    zero_source_rows=int(zero.sum()),
                    low_array_vectors=int(active.sum()),
                    high_array_vectors=int(np.count_nonzero(decision.routes == DENSE))
                    if decision
                    else 0,
                    sparse_weight_row_updates=decision.statistics["direct_sparse_steps"]
                    if decision
                    else 0,
                    exact_high_repeat_rows=decision.statistics["exact_reuse_rows"]
                    if decision
                    else 0,
                    high_seed_products=int(
                        np.count_nonzero(
                            (decision.routes == DENSE) | (decision.routes == SPARSE)
                        )
                    )
                    if decision
                    else 0,
                    zero_high_rows=decision.statistics["zero_rows"] if decision else 0,
                    potential_offset_vectors=int(
                        np.count_nonzero((centers != 0) & ~zero)
                    ),
                )
                result.append(
                    dict(
                        limit=limit,
                        reuse=reuse,
                        low_format=low_format,
                        counts=counts,
                        reference_plan_statistics=dict(decision.statistics)
                        if decision
                        else {},
                    )
                )
    return histograms, result


@dataclass
class WorkLedger:
    columns: int
    totals: dict = field(default_factory=dict)
    coordinates: dict = field(default_factory=dict)

    def __post_init__(self):
        if type(self.columns) is not int or self.columns < 128 or self.columns % 128:
            raise ValueError("positive complete N128 panels required")

    def observe(self, source, coordinate):
        histogram, alternatives = policies(source)
        current = self.coordinates.setdefault(
            str(coordinate),
            dict(
                bits=histogram["bits"],
                source_groups=0,
                rows=0,
                zero_source_rows=0,
                code_payload_bits=0,
                raw_high_degree=[0] * 257 if histogram["bits"] == 9 else None,
                compensated_high_degree=[0] * 257 if histogram["bits"] == 9 else None,
            ),
        )
        assert current["bits"] == histogram["bits"]
        current["source_groups"] += 1
        for name in ("rows", "zero_source_rows", "code_payload_bits"):
            current[name] += histogram[name]
        if current["bits"] == 9:
            for name in ("raw_high_degree", "compensated_high_degree"):
                current[name] = [
                    a + b for a, b in zip(current[name], histogram[name], strict=True)
                ]
        for alternative in alternatives:
            key = f"{alternative['low_format']}-limit{alternative['limit']}-{'reuse' if alternative['reuse'] else 'direct'}"
            entry = self.totals.setdefault(
                key,
                dict(
                    limit=alternative["limit"],
                    reuse=alternative["reuse"],
                    low_format=alternative["low_format"],
                    source_counts={},
                    reference_plan_statistics={},
                ),
            )
            for name, value in alternative["counts"].items():
                entry["source_counts"][name] = (
                    entry["source_counts"].get(name, 0) + value
                )
            for name, value in alternative["reference_plan_statistics"].items():
                old = entry["reference_plan_statistics"].get(name, 0)
                entry["reference_plan_statistics"][name] = (
                    max(old, value)
                    if name.startswith(("maximum_", "minimum_"))
                    else old + value
                )

    def report(self):
        panels = self.columns // 128
        entries = []
        for entry in self.totals.values():
            projected = {
                name: value * panels for name, value in entry["source_counts"].items()
            }
            projected["sparse_weight_row_payload_bytes"] = (
                128 * projected["sparse_weight_row_updates"]
            )
            entries.append(dict(**entry, projected_work=projected))
        return dict(
            output_panels=panels,
            coordinates=self.coordinates,
            alternatives=entries,
            scope="Source plans counted once, product work repeated over active N128 banks. Sparse updates and array vectors are distinct resources. Offsets assume nonzero SUMW and are upper counts. Reference-plan register/descriptor fields are not physical allocations. Per-coordinate reuse can need concurrent HIGH states; no FIFO/port/energy implementation is established.",
        )
