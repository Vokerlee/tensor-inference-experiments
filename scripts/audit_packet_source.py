"""Independent packet decisions, statistics domains and sampled source queries.

No Torch, source observer or selector is imported. Pooled optima are found by
enumerating all81 allocations; unsampled raw-statistic construction remains
inherited. A saved source bound does not certify receiving or network error.
"""

from functools import lru_cache
from itertools import product

import numpy as np


def require(value, message):
    if not value:
        raise ValueError(message)


@lru_cache(maxsize=1)
def patterns():
    choices = [
        (
            64 + 8 * sum(modes),
            sum(mode << (2 * i) for i, mode in enumerate(modes)),
            modes,
        )
        for modes in product(range(3), repeat=4)
    ]
    return sorted(choices)


def expected_modes(statistics, allocation, exponent):
    norm, e4, e6 = (statistics[..., i].astype(np.int64) for i in range(3))
    error = (e4, e6, np.zeros_like(e4))
    if allocation == "cells":
        budget = (norm - (norm + 8191) // 8192) >> (2 * exponent)
        modes = np.full(norm.shape, 2, dtype=np.uint8)
        modes[e6 <= budget] = 1
        modes[e4 <= budget] = 0
        return (modes.astype(np.uint16) << (2 * np.arange(4))).sum(-1).astype(np.uint8)
    norm = norm.sum(-1)
    budget = (norm - (norm + 8191) // 8192) >> (2 * exponent)
    cost = np.full(len(norm), 1000, dtype=np.int16)
    energy = np.full(len(norm), 1 << 60, dtype=np.int64)
    tags = np.full(len(norm), 255, dtype=np.uint8)
    for candidate_cost, tag, modes in patterns():
        candidate = sum(error[mode][:, i] for i, mode in enumerate(modes))
        better = (candidate <= budget) & (
            (candidate_cost < cost) | ((candidate_cost == cost) & (candidate < energy))
        )
        cost = np.where(better, candidate_cost, cost)
        energy = np.where(better, candidate, energy)
        tags = np.where(better, tag, tags).astype(np.uint8)
    return tags


def check_source(record, values, data):
    source = record["source_record"]
    rows, channels = source["rows"], source["K"]
    planes = channels // 128
    require(
        channels % 128 == 0
        and source["group_size"] == 128
        and source["precision_group_size"] == 32
        and source["precision_cells"] == rows * planes * 4,
        "packet precision geometry differs",
    )
    require(
        set(data) == {"packet_statistics", "packet_modes"},
        "packet array inventory differs",
    )
    statistics, tags = data["packet_statistics"], data["packet_modes"]
    require(
        statistics.dtype == np.uint32
        and statistics.shape == (rows, planes, 4, 3)
        and tags.dtype == np.uint8
        and tags.shape == (rows, planes),
        "packet state geometry differs",
    )
    flat = statistics.reshape(-1, 4, 3)
    norm, e4, e6 = (flat[..., i] for i in range(3))
    require(
        (norm <= 32 * 127**2).all()
        and (e4 <= 32 * 225).all()
        and (e6 <= 32 * 9).all()
        and (e6 <= e4).all()
        and (e4 <= norm).all(),
        "packet statistic domain differs",
    )
    allocation, exponent = source["packet_allocation"], source["packet_tolerance_bits"]
    require(
        allocation in ("pooled", "cells")
        and isinstance(exponent, int)
        and not isinstance(exponent, bool)
        and 2 <= exponent <= 8,
        "packet policy differs",
    )
    prefix = "packet" if allocation == "pooled" else "cell"
    require(
        record["storage_policy"] == f"{prefix}468-t{exponent}",
        "packet policy binding differs",
    )
    expected = expected_modes(flat, allocation, exponent)
    require(
        np.array_equal(tags.ravel(), expected),
        "packet choice differs from independent allocation",
    )
    modes = (tags.reshape(-1, 1) >> (2 * np.arange(4))) & 3
    require((modes < 3).all(), "reserved packet mode")
    widths = 4 + 2 * modes
    counts = {str(b): int((widths == b).sum()) for b in (4, 6, 8)}
    require(
        source["selected_width_groups"] == counts
        and source["selected_width_values"] == {k: 32 * v for k, v in counts.items()}
        and source["coarse_groups"] == int((widths < 8).sum())
        and source["coarse_logical_reduction_values"] == int((widths < 8).sum()) * 32
        and source["prune_groups"] == 0
        and source["summary_array_bytes"] == statistics.nbytes
        and source["counted_observer_field_bits_per_packet"] == 164,
        "packet counters differ",
    )
    require(
        source["fp64_diagnostic_poststore_budget_violations"] == 0,
        "packet FP32-store diagnostic failed",
    )
    if "sample_source" not in values:
        return
    raw = values["sample_source"].reshape(-1, planes, 128)
    maximum = np.max(np.abs(raw), axis=-1)
    exact = np.where(maximum > 0, maximum.astype(np.float64) / 127, 1)
    scale = exact.astype(np.float32)
    scale = np.where(
        scale.astype(np.float64) < exact, np.nextafter(scale, np.float32(np.inf)), scale
    )
    fine = np.rint(raw / scale[..., None]).astype(np.int16).reshape(-1, planes, 4, 32)
    fields = [np.square(fine.astype(np.int32)).sum(-1, dtype=np.uint32)]
    sampled_tags = tags[values["sample_indices"]]
    sampled_modes = (sampled_tags[..., None] >> (2 * np.arange(4))) & 3
    stored = fine.astype(np.float32) * scale[..., None, None]
    for bits, mode in ((4, 0), (6, 1)):
        stride = 1 << (8 - bits)
        codes = np.clip(
            np.rint(fine.astype(np.float64) / stride),
            -(1 << (bits - 1)),
            (1 << (bits - 1)) - 1,
        ).astype(np.int32)
        fields.append(np.square(stride * codes - fine).sum(-1, dtype=np.uint32))
        stored = np.where(
            sampled_modes[..., None] == mode,
            codes.astype(np.float32) * np.ldexp(scale[..., None, None], 8 - bits),
            stored,
        )
    require(
        np.array_equal(statistics[values["sample_indices"]], np.stack(fields, axis=-1)),
        "packet statistics differ from raw samples",
    )
    require(
        stored.reshape(-1, channels).tobytes() == values["sample_stored"].tobytes(),
        "packet stored sample differs",
    )
