"""CPU packed INT8 inverse products with current zero-flag admission.

Weights are signed/concatenated without requantization and cached per convolution.
Rows sharing a weight context are compacted for one software product; destinations
retain per-row mode tags. This is a numerical reference, not free physical
compaction, context residency, bank timing or energy.
"""

from dataclasses import dataclass, field as dataclass_field

import numpy as np
import torch

from axis_batch_receiver import AxisPrepared
from isolated_axis_receiver import prepare_shared, source_encoding
from packed_inverse_packets import Operation, compile_plan, lookup, materialize
from packed_inverse_scatter import PackedInverseScatter
from post_control_batch_dots import direct
from producer_batch_receiver import Replay
from raw_winograd_frontends import transform
from winograd_column_scatter import assemble_tiles


@dataclass(frozen=True)
class PackedPrepared(AxisPrepared):
    packet_banks: dict = dataclass_field(default_factory=dict)


def prepare(weight, bias=None, *, axis, shared_weights=True):
    base = prepare_shared(weight, bias, axis=axis, shared_weights=shared_weights)
    return PackedPrepared(**vars(base))


def kernel(prepared, panel, first, column, parts):
    if len(parts) == 1:
        i, sign, begin, end = parts[0]
        original = prepared.banks[panel, first, 4 * i + column].codes
        if sign == 1 and begin == 0 and end == original.shape[1]:
            return original
    key = (panel, first, column, parts)
    if key not in prepared.packet_banks:
        value = np.concatenate(
            [
                prepared.banks[panel, first, 4 * i + column].codes[:, begin:end] * sign
                for i, sign, begin, end in parts
            ],
            axis=1,
        ).astype(np.int8)
        value.flags.writeable = False
        prepared.packet_banks[key] = value
    return prepared.packet_banks[key]


def dispatch(codes, modes, outliers, admitted):
    """Merge disjoint row cohorts with identical actual weight bytes/layout."""
    programs = {}
    channels = codes.shape[-1]
    for mode in range(3):
        for outlier in range(4) if mode == 2 else (0,):
            for packed in (False, True):
                rows = np.flatnonzero(
                    (modes == mode)
                    & ((outliers == outlier) if mode == 2 else True)
                    & (admitted == packed)
                )
                if not len(rows):
                    continue
                for operation in compile_plan(channels, mode if packed else 0, outlier):
                    payload = materialize(codes, operation, rows)
                    live = rows[np.any(payload != 0, axis=1)]
                    if not len(live):
                        continue
                    target = programs.setdefault(
                        operation.parts, dict(rows=set(), routes=[])
                    )
                    target["rows"].update(live.tolist())
                    target["routes"].append((live, operation.routes))
    # Independent-scale rows must receive p0..p3 in that order. Other mode
    # prefixes are bounded exact integers, so context merging can reorder them.
    return sorted(programs.items(), key=lambda item: (len(item[0]) != 1, item[0]))


@torch.inference_mode()
def replay(
    patches,
    prepared,
    *,
    mode,
    precombine=False,
    forced_flags=None,
    collector_type=PackedInverseScatter,
    allow_packing=True,
):
    if (
        not isinstance(prepared, PackedPrepared)
        or precombine
        or forced_flags is not None
        or type(allow_packing) is not bool
    ):
        raise ValueError("prepared packed banks and live source choices required")
    source = transform(patches, "fp32-horizontal").values
    if source.shape[2] != prepared.channels:
        raise ValueError("matching prepared channels required")
    encoded, statistics = {}, []
    for first in range(0, prepared.channels, 256):
        q, decision, record = source_encoding(
            source[:, :, first : first + 256], mode, prepared.axis
        )
        encoded[first] = (q, decision)
        statistics.append(
            dict(
                channel_start=first,
                **record,
                code_coordinate_active=np.any(q.codes != 0, axis=-1).tolist(),
                packet_panels=[],
            )
        )
    output = np.empty((len(patches), prepared.outputs, 4, 4), np.float32)
    cache_before = set(prepared.packet_banks)
    work = dict(
        issued_vectors=0,
        software_integer_matmul_calls=0,
        merged_coordinate_vectors=0,
        zero_coordinate_rows=0,
        zero_weight_coordinate_rows=0,
        original_supported_vectors=0,
        packet_weight_context_dispatches=0,
        admitted_rows=0,
        decision_rows=0,
        bank_proven_rows=0,
        current_range_values=source.size,
        current_decision_groups=sum(
            np.asarray(s["mode_counts"]).sum().item() for s in statistics
        ),
    )
    for panel in range(0, prepared.outputs, 128):
        n = min(128, prepared.outputs - panel)
        collector = collector_type(
            groups=len(encoded), windows=source.shape[1], outputs=n
        )
        for group, (first, (q, decision)) in enumerate(encoded.items()):
            banks = [prepared.banks[panel, first, plane] for plane in range(16)]
            weight_active = np.asarray([np.any(b.codes) for b in banks])
            collector.begin_group(
                group,
                q.steps,
                np.stack([b.steps for b in banks]),
                decision["mode"],
                decision["outlier"],
                np.any(q.codes != 0, axis=-1),
                weight_active,
            )
            panel_record = dict(
                panel_start=panel,
                weight_coordinate_active=weight_active.tolist(),
                columns=[],
            )
            statistics[group]["packet_panels"].append(panel_record)
            for column in range(4):
                collector.begin_column(group, column)
                coordinates = q.codes.reshape(4, 4, source.shape[1], -1)[
                    :, column
                ].copy()
                coordinates[~weight_active.reshape(4, 4)[:, column]] = 0
                active = np.any(coordinates != 0, axis=-1)
                modes, outliers = decision["mode"][column], decision["outlier"][column]
                admitted = (
                    lookup(active, modes, outliers, coordinates.shape[-1])
                    if allow_packing and coordinates.shape[-1] in (32, 64, 128, 256)
                    else np.zeros(source.shape[1], bool)
                )
                work["original_supported_vectors"] += int(active.sum())
                work["admitted_rows"] += int(admitted.sum())
                work["decision_rows"] += len(admitted)
                if coordinates.shape[-1] in (32, 64, 128, 256):
                    work["bank_proven_rows"] += len(admitted)
                record = dict(
                    column=column,
                    admitted=admitted.tolist(),
                    original_supported_vectors=int(active.sum()),
                    returned_vectors=0,
                    contexts=[],
                )
                panel_record["columns"].append(record)
                for parts, program in dispatch(coordinates, modes, outliers, admitted):
                    rows = np.asarray(sorted(program["rows"]), np.int64)
                    lhs = materialize(coordinates, Operation(parts, ()), rows)
                    rhs = kernel(prepared, panel, first, column, parts)
                    values, counts = direct(lhs, rhs.T)
                    for field in (
                        "issued_vectors",
                        "software_integer_matmul_calls",
                        "merged_coordinate_vectors",
                        "zero_coordinate_rows",
                        "zero_weight_coordinate_rows",
                    ):
                        work[field] += counts[field]
                    work["packet_weight_context_dispatches"] += 1
                    record["returned_vectors"] += counts["issued_vectors"]
                    record["contexts"].append(
                        dict(parts=[list(x) for x in parts], rows=rows.tolist())
                    )
                    for current_rows, routes in program["routes"]:
                        collector.accept(
                            current_rows,
                            values[np.searchsorted(rows, current_rows)],
                            routes,
                        )
                collector.finish_column()
        windows = collector.finish()
        if prepared.axis == "row":
            windows = windows.swapaxes(-1, -2)
        result = assemble_tiles(windows)
        if prepared.bias is not None:
            result += prepared.bias[None, panel : panel + n, None, None]
        output[:, panel : panel + n] = result
        for field, value in collector.report().items():
            if field in (
                "retained_plane_bytes",
                "main_planes",
                "metadata_bytes",
                "scale_scratch_vector_bytes",
                "route_metadata_bytes",
            ):
                work[field] = max(work.get(field, 0), value)
            else:
                work[field] = work.get(field, 0) + value
    work.update(
        prepared_bank_payload_bytes=sum(
            b.codes.nbytes + b.steps.nbytes for b in prepared.banks.values()
        )
        + sum(b.nbytes for b in prepared.packet_banks.values()),
        derived_weight_code_bytes=sum(b.nbytes for b in prepared.packet_banks.values()),
        new_weight_packet_contexts=len(set(prepared.packet_banks) - cache_before),
        padded_argument_bytes=256 * work["issued_vectors"],
        fixed_fp32_return_bytes=512 * work["issued_vectors"],
    )
    return Replay(output, [], work, tuple(statistics))
