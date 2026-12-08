"""Ordinary CPU INT8 products with local raw aggregation and row retirement.

Numerical execution of an explicit proposed placement before the fixed FP32
return boundary. Ordinary products are not repeated. The semantic six-plane
state plus O(N) scratch is not proof of ports, queue capacity, overlap or energy.
"""

import numpy as np
import torch

from isolated_axis_receiver import source_encoding
from isolated_weight_receiver import IsolatedWeightPrepared
from post_control_batch_dots import direct
from pre_return_aggregate import RawRoleAggregate
from pre_return_retirement import RoleRetirement
from raw_scale_aggregate import RawScaleAggregate
from raw_scale_retirement import RawScaleRetirement
from producer_batch_receiver import Replay
from raw_winograd_frontends import transform
from winograd_column_scatter import assemble_tiles

PEAK_FIELDS = {
    "consumer_spatial_bytes",
    "consumer_row_scratch_bytes",
    "scale_scratch_vector_bytes",
    "consumer_metadata_bytes",
    "local_prefix_bytes",
    "local_metadata_bytes",
    "local_row_scratch_bytes",
    "consumer_raw_scale_cache_bytes",
    "consumer_cache_metadata_bytes",
}


@torch.inference_mode()
def replay(
    patches, prepared, *, mode, precombine=False, forced_flags=None, layout="paired"
):
    if (
        not isinstance(prepared, IsolatedWeightPrepared)
        or mode != "isolate-fixed1"
        or precombine
        or forced_flags is not None
        or layout not in ("paired", "raw-scale")
    ):
        raise ValueError(
            "isolated prepared weights and live fixed-isolate1 source required"
        )
    source = transform(patches, "fp32-horizontal").values
    if source.shape[2] != prepared.channels:
        raise ValueError("matching prepared channels required")
    encoded, statistics = {}, []
    for first in range(0, prepared.channels, 256):
        q, decision, record = source_encoding(
            source[:, :, first : first + 256], mode, prepared.axis
        )
        encoded[first] = q, decision
        statistics.append(
            dict(
                channel_start=first,
                **record,
                code_coordinate_active=np.any(q.codes != 0, axis=-1).tolist(),
                pre_return_panels=[],
            )
        )
    output = np.empty((len(patches), prepared.outputs, 4, 4), np.float32)
    work = dict(
        issued_vectors=0,
        software_integer_matmul_calls=0,
        merged_coordinate_vectors=0,
        zero_coordinate_rows=0,
        zero_weight_coordinate_rows=0,
        peak_oracle_coordinate_product_bytes=0,
        current_range_values=source.size,
        current_decision_groups=sum(
            np.asarray(s["mode_counts"]).sum().item() for s in statistics
        ),
    )
    for panel in range(0, prepared.outputs, 128):
        n = min(128, prepared.outputs - panel)
        consumer_type, core_type = (
            (RoleRetirement, RawRoleAggregate)
            if layout == "paired"
            else (RawScaleRetirement, RawScaleAggregate)
        )
        consumer = consumer_type(
            groups=len(encoded), windows=source.shape[1], outputs=n
        )
        core = core_type(consumer)
        for group, (first, (q, decision)) in enumerate(encoded.items()):
            banks = [prepared.banks[panel, first, plane] for plane in range(16)]
            weight_active = np.asarray([np.any(b.codes) for b in banks])
            active = np.any(q.codes != 0, axis=-1) & weight_active[:, None]
            consumer.begin_group(
                group,
                q.steps,
                np.stack([b.steps for b in banks]),
                decision["mode"],
                decision["outlier"],
                active,
            )
            record = dict(
                panel_start=panel,
                weight_coordinate_active=weight_active.tolist(),
                columns=[],
            )
            statistics[group]["pre_return_panels"].append(record)
            for column in range(4):
                core.begin_column(column)
                before = consumer.returns
                for coordinate in range(4):
                    plane = 4 * coordinate + column
                    values, counts = direct(
                        q.codes[plane].astype(np.int8), banks[plane].codes.T
                    )
                    rows = np.flatnonzero(active[plane])
                    core.push(coordinate, rows, values[rows])
                    for field in (
                        "issued_vectors",
                        "software_integer_matmul_calls",
                        "merged_coordinate_vectors",
                        "zero_coordinate_rows",
                        "zero_weight_coordinate_rows",
                    ):
                        work[field] += counts[field]
                    work["peak_oracle_coordinate_product_bytes"] = max(
                        work["peak_oracle_coordinate_product_bytes"], values.nbytes
                    )
                aliases = np.flatnonzero(core.alias).tolist()
                core.finish_column()
                record["columns"].append(
                    dict(
                        column=column,
                        ordinary_array_vectors=int(active[column::4].sum()),
                        returned_vectors=consumer.returns - before,
                        signed_alias_rows=aliases,
                    )
                )
        windows = consumer.finish()
        if prepared.axis == "row":
            windows = windows.swapaxes(-1, -2)
        result = assemble_tiles(windows)
        if prepared.bias is not None:
            result += prepared.bias[None, panel : panel + n, None, None]
        output[:, panel : panel + n] = result
        for report in (consumer.report(), core.report()):
            for field, value in report.items():
                work[field] = (
                    max(work.get(field, 0), value)
                    if field in PEAK_FIELDS
                    else work.get(field, 0) + value
                )
    assert work["issued_vectors"] == work["local_ordinary_array_vectors"]
    assert work["fixed_return_vectors"] <= work["issued_vectors"]
    work.update(
        retained_plane_bytes=work["consumer_spatial_bytes"]
        + work["local_prefix_bytes"]
        + work.get("consumer_raw_scale_cache_bytes", 0),
        main_planes=6,
        metadata_bytes=work["consumer_metadata_bytes"]
        + work["local_metadata_bytes"]
        + work.get("consumer_cache_metadata_bytes", 0),
        prepared_bank_payload_bytes=sum(
            b.codes.nbytes + b.steps.nbytes for b in prepared.banks.values()
        ),
        derived_weight_code_bytes=0,
        padded_argument_bytes=256 * work["issued_vectors"],
        fixed_fp32_return_bytes=512 * work["fixed_return_vectors"],
        policy_matrix_products=0,
    )
    return Replay(output, [], work, tuple(statistics))
