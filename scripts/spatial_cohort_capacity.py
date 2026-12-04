"""Contiguous packet cohorts under explicit shared-operand and result budgets.

One N128 panel, complete K256 groups, one active weight context, and all-K LHS
retention per cohort. This is a storage/action contract, not a hardware timing
model. Caller-supplied encoder and receiver scratch remain live at peak.
"""

from dataclasses import dataclass

import numpy as np

from spatial_source_packet import PacketLayout, align64


@dataclass(frozen=True)
class SourceLayout:
    channels: int
    packet_count: int
    direct_bits: int = 0
    packet_lengths: tuple[int, ...] = ()

    def __post_init__(self):
        if (
            type(self.channels) is not int
            or self.channels < 256
            or self.channels % 256
            or type(self.packet_count) is not int
            or self.packet_count < 1
            or type(self.direct_bits) is not int
            or self.direct_bits not in (0, 2, 3, 4, 5, 6, 7, 8)
        ):
            raise ValueError(
                "positive complete K256/B4 geometry and supported mode required"
            )
        if self.direct_bits:
            if self.packet_lengths:
                raise ValueError("continuous direct streams have no per-packet padding")
        elif len(self.packet_lengths) != self.packet_count or any(
            type(value) is not int or value < 64 or value % 64
            for value in self.packet_lengths
        ):
            raise ValueError(
                "one positive aligned spatial length per B4 packet required"
            )

    @classmethod
    def spatial(cls, channels, widths):
        widths = np.asarray(widths)
        if widths.ndim != 2 or widths.shape[1] != 16:
            raise ValueError("one mode vector per complete B4 tile required")
        layout = PacketLayout(16, channels)
        lengths = tuple(layout.packet_bytes(row) for row in widths)
        return cls(channels, len(lengths), packet_lengths=lengths)

    def prefix(self):
        return np.concatenate(([0], np.cumsum(self.packet_lengths, dtype=np.int64)))

    def source_bytes(self, first, stop, prefix=None):
        if not 0 <= first < stop <= self.packet_count:
            raise ValueError("nonempty contiguous packet interval required")
        count = stop - first
        if self.direct_bits:
            # Strong baseline: one alignment per entire cohort/K strip.
            row_bytes = 2 + 256 * self.direct_bits // 8
            return self.channels // 256 * align64(16 * count * row_bytes)
        if prefix is None:
            prefix = self.prefix()
        # Arena plus uint32 directory; the mode header is already in the arena.
        return int(prefix[stop] - prefix[first]) + align64(4 * (count + 1))


@dataclass(frozen=True)
class CapacityContract:
    argument_bytes: int
    result_bytes: int
    encoder_workspace_bytes: int = 0
    receiver_workspace_bytes: int = 0
    state_word_bytes: int = 4
    rhs_residency: str = "one-group"

    def __post_init__(self):
        values = (
            self.argument_bytes,
            self.result_bytes,
            self.encoder_workspace_bytes,
            self.receiver_workspace_bytes,
        )
        if (
            any(type(value) is not int or value < 0 for value in values)
            or min(self.argument_bytes, self.result_bytes) < 1
            or self.state_word_bytes not in (2, 4)
            or self.rhs_residency not in ("one-group", "all-groups")
        ):
            raise ValueError(
                "positive budgets, nonnegative scratch and supported state/RHS mode required"
            )


def footprint(source, contract, first, stop, prefix=None):
    groups = source.channels // 256
    resident_groups = groups if contract.rhs_residency == "all-groups" else 1
    # INT8 W and one int16 shared exponent per resident K256/N128 weight block.
    rhs = resident_groups * 256 * 128 + align64(2 * resident_groups)
    payload = source.source_bytes(first, stop, prefix)
    mode_cache = 0 if source.direct_bits else align64(4 * (stop - first))
    rows = 16 * (stop - first)
    return dict(
        first_packet=first,
        stop_packet=stop,
        dense_rows=rows,
        source_bytes=payload,
        mode_cache_bytes=mode_cache,
        rhs_reserved_bytes=rhs,
        encoder_workspace_bytes=contract.encoder_workspace_bytes,
        argument_peak_bytes=payload
        + mode_cache
        + rhs
        + contract.encoder_workspace_bytes,
        dense_partial_state_bytes=rows * 128 * contract.state_word_bytes,
        receiver_workspace_bytes=contract.receiver_workspace_bytes,
        result_peak_bytes=rows * 128 * contract.state_word_bytes
        + contract.receiver_workspace_bytes,
    )


def plan(source, contract):
    """Maximal contiguous prefixes; no packet reordering or future-value oracle.

    With fixed nonnegative reservations, every suffix of a feasible cohort also
    fits. Taking its longest prefix therefore minimizes the number of cohorts
    for this sequence and this contract. Other loop nests are outside scope.
    """
    prefix = source.prefix()
    cohorts, start = [], 0
    while start < source.packet_count:
        lower, upper = start, source.packet_count
        while lower < upper:
            middle = (lower + upper + 1) // 2
            item = footprint(source, contract, start, middle, prefix)
            if (
                item["argument_peak_bytes"] <= contract.argument_bytes
                and item["result_peak_bytes"] <= contract.result_bytes
            ):
                lower = middle
            else:
                upper = middle - 1
        if lower == start:
            return dict(feasible=False, failed_packet=start, cohorts=cohorts)
        cohorts.append(footprint(source, contract, start, lower, prefix))
        start = lower
    groups = source.channels // 256
    # A single K group can remain in the active array context across cohorts.
    programming = 1 if groups == 1 else len(cohorts) * groups
    fetches = groups if contract.rhs_residency == "all-groups" else programming
    return dict(
        feasible=True,
        cohorts=cohorts,
        cohort_count=len(cohorts),
        rhs_array_programming_events=programming,
        rhs_array_programming_code_bytes=programming * 256 * 128,
        rhs_backing_fetch_events=fetches,
        rhs_backing_code_bytes=fetches * 256 * 128,
        source_loaded_bytes=sum(item["source_bytes"] for item in cohorts),
        final_fp32_output_bytes=source.packet_count * 16 * 128 * 4,
        dense_partial_state_rows=source.packet_count * 16,
        raw_feedback_bytes=2
        * (groups - 1)
        * source.packet_count
        * 16
        * 128
        * contract.state_word_bytes,
    )
