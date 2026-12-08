"""Current per-coordinate INT8 scaling for classic/quadratic F4 controls.

Ordinary native products use proposed K256/N128 geometry. Coordinate FP32 sums
precede the inverse. Full coordinate state and software transform workspaces
are explicit; bounded region batches do not prove physical banking or energy.
"""

from dataclasses import dataclass

import numpy as np
import torch

from array_evidence_audit import array_identity
from bf16_winograd_receiver import _bf16_values
from coordinate_state import CoordinateState, FORMATS
from coordinate_column_inverse import inverse as column_inverse
from source_row_identity import identify_rows
from one_sided_post_precision import encode_limit
from post_control_batch_dots import direct
from producer_batch_receiver import Replay
from quadratic_winograd import linear_graph_counts, scheme

PEAK_FIELDS = frozenset(
    (
        "peak_coordinate_storage_working_bytes",
        "peak_internal_result_workspace_bytes",
        "peak_inverse_column_bytes",
        "peak_inverse_vertical_bytes",
        "peak_inverse_materialized_widen_bytes",
        "retained_plane_bytes",
        "main_planes",
        "prepared_bank_payload_bytes",
        "peak_coordinate_accumulator_bytes",
        "peak_spatial_result_bytes",
        "peak_inverse_intermediate_bytes",
        "peak_transformed_source_bytes",
        "peak_oracle_coordinate_product_bytes",
        "encoded_source_payload_bytes",
        "peak_oracle_encoded_source_bytes",
    )
)


@dataclass(frozen=True)
class Prepared:
    channels: int
    outputs: int
    banks: dict
    bias: np.ndarray | None
    method: str


@torch.inference_mode()
def prepare(
    weight, bias=None, *, method="quadratic-f4", axis="row", shared_weights=True
):
    if (
        axis not in ("row", "column")
        or shared_weights is not True
        or not _bf16_values(weight)
        or weight.ndim != 4
        or min(weight.shape) < 1
        or weight.shape[-2:] != (3, 3)
        or (
            bias is not None
            and (not _bf16_values(bias) or bias.shape != (len(weight),))
        )
    ):
        raise ValueError("finite BF16-exact dense weights and matching bias required")
    maps = scheme(method)
    values = (
        (maps.weight @ torch.from_numpy(weight) @ maps.weight.t())
        .permute(2, 3, 1, 0)
        .flatten(0, 1)
        .contiguous()
        .numpy()
    )
    banks = {}
    for first in range(0, weight.shape[1], 256):
        for panel in range(0, len(weight), 128):
            for p in range(maps.rank**2):
                bank = encode_limit(
                    values[p, first : first + 256, panel : panel + 128].T.copy(), 127
                )
                bank.codes.flags.writeable = bank.steps.flags.writeable = False
                banks[first, panel, p] = bank
    return Prepared(
        weight.shape[1],
        len(weight),
        banks,
        None if bias is None else bias.copy(),
        method,
    )


@torch.inference_mode()
def replay(
    patches,
    prepared,
    *,
    mode="f4-int8",
    precombine=False,
    forced_flags=None,
    state_format="fp32",
    inverse_layout="legacy",
    record_source_rows=False,
):
    if (
        not isinstance(prepared, Prepared)
        or state_format not in FORMATS
        or inverse_layout not in ("legacy", "column")
        or type(record_source_rows) is not bool
        or (inverse_layout == "column" and prepared.method != "quadratic-f4")
        or mode != "f4-int8"
        or precombine
        or forced_flags is not None
        or not _bf16_values(patches)
        or patches.ndim != 4
        or min(patches.shape) < 1
        or patches.shape[1:] != (prepared.channels, 6, 6)
    ):
        raise ValueError(
            "matching finite BF16-exact patches and current F4 INT8 policy required"
        )
    maps = scheme(prepared.method)
    source = (
        (maps.input @ torch.from_numpy(patches) @ maps.input.t())
        .permute(2, 3, 0, 1)
        .flatten(0, 1)
        .contiguous()
        .numpy()
    )
    planes, regions, channels = source.shape
    encoded = {
        first: [
            encode_limit(source[p, :, first : first + 256], 127) for p in range(planes)
        ]
        for first in range(0, channels, 256)
    }
    statistics = []
    for first, group in encoded.items():
        codes = np.stack([q.codes.astype(np.int8) for q in group])
        steps = np.stack([q.steps for q in group])
        statistics.append(
            dict(
                channel_start=first,
                method=prepared.method,
                source_identity=array_identity(source[:, :, first : first + 256]),
                codes=array_identity(codes),
                steps=array_identity(steps),
                code_coordinate_active=np.any(codes != 0, axis=-1).tolist(),
                panels=[],
            )
        )
        if record_source_rows:
            statistics[-1]["row_identities"] = identify_rows(codes, steps)
    work = dict(
        issued_vectors=0,
        software_integer_matmul_calls=0,
        merged_coordinate_vectors=0,
        zero_coordinate_rows=0,
        zero_weight_coordinate_rows=0,
        valid_macs=0,
        valid_lhs_bytes=0,
        weight_contexts=0,
        programmed_weight_payload_bytes=0,
        scalar_scale_multiplies=0,
        scalar_coordinate_additions=0,
        modeled_supported_scale_multiplies=0,
        peak_coordinate_accumulator_bytes=0,
        peak_spatial_result_bytes=0,
        retained_plane_bytes=0,
        peak_inverse_intermediate_bytes=0,
        peak_oracle_coordinate_product_bytes=0,
        peak_transformed_source_bytes=source.nbytes,
        encoded_source_payload_bytes=sum(
            q.codes.size + q.steps.nbytes for group in encoded.values() for q in group
        ),
        peak_oracle_encoded_source_bytes=sum(
            q.codes.nbytes + q.steps.nbytes for group in encoded.values() for q in group
        ),
        main_planes=planes + 16,
        prepared_bank_payload_bytes=sum(
            b.codes.size + b.steps.nbytes for b in prepared.banks.values()
        ),
        current_range_values=source.size,
        current_scale_groups=planes * regions * len(encoded),
        source_transform_input_values=patches.size,
        policy_matrix_products=0,
        source_transform_scalar_additions=linear_graph_counts(prepared.method)[
            "input_scalar_additions_per_channel_region"
        ]
        * regions
        * channels,
        source_transform_constant_products=linear_graph_counts(prepared.method)[
            "input_constant_products_per_channel_region"
        ]
        * regions
        * channels,
        inverse_scalar_additions=0,
        inverse_constant_products=0,
    )
    output = np.empty((regions, prepared.outputs, 4, 4), np.float32)
    for panel in range(0, prepared.outputs, 128):
        n = min(128, prepared.outputs - panel)
        state = (
            None
            if state_format == "fp32" and inverse_layout == "legacy"
            else CoordinateState(planes, regions, n, state_format)
        )
        acc = np.zeros((planes, regions, n), np.float32) if state is None else None
        for group_index, (first, group) in enumerate(encoded.items()):
            record = dict(
                panel_start=panel,
                weight_coordinate_active=[],
                issued_vectors_by_plane=[],
            )
            statistics[group_index]["panels"].append(record)
            for p, q in enumerate(group):
                bank = prepared.banks[first, panel, p]
                product, count = direct(
                    q.codes.astype(np.int8), bank.codes.astype(np.int8).T
                )
                value = product.astype(np.float32) * q.steps[:, None]
                value *= bank.steps[None, :]
                if state is None:
                    acc[p] += value
                else:
                    state.add(p, value)
                for field in (
                    "issued_vectors",
                    "software_integer_matmul_calls",
                    "merged_coordinate_vectors",
                    "zero_coordinate_rows",
                    "zero_weight_coordinate_rows",
                ):
                    work[field] += count[field]
                vectors = count["issued_vectors"]
                k = q.codes.shape[-1]
                work["valid_macs"] += vectors * k * n
                work["valid_lhs_bytes"] += vectors * k
                work["weight_contexts"] += int(vectors > 0)
                work["programmed_weight_payload_bytes"] += int(vectors > 0) * k * n
                work["scalar_scale_multiplies"] += 2 * regions * n
                work["modeled_supported_scale_multiplies"] += 2 * vectors * n
                work["scalar_coordinate_additions"] += regions * n
                work["peak_oracle_coordinate_product_bytes"] = max(
                    work["peak_oracle_coordinate_product_bytes"], product.nbytes
                )
                record["weight_coordinate_active"].append(bool(np.any(bank.codes)))
                record["issued_vectors_by_plane"].append(vectors)
        if state is None:
            spatial = acc.reshape(maps.rank, maps.rank, regions, n).transpose(
                2, 3, 0, 1
            )
            result = (maps.output @ torch.from_numpy(spatial) @ maps.output.t()).numpy()
            accumulator_bytes = acc.nbytes
        else:
            del product, value
            if inverse_layout == "column":
                result, inverse_work = column_inverse(state, maps.output.numpy())
            else:
                widened = state.materialize()
                spatial = widened.reshape(maps.rank, maps.rank, regions, n).transpose(
                    2, 3, 0, 1
                )
                result = (
                    maps.output @ torch.from_numpy(spatial) @ maps.output.t()
                ).numpy()
                inverse_work = dict(
                    peak_inverse_materialized_widen_bytes=widened.nbytes,
                    peak_internal_result_workspace_bytes=state.owned_bytes
                    + widened.nbytes
                    + 4 * regions * n * 4 * maps.rank
                    + result.nbytes,
                )
                del spatial, widened
            accumulator_bytes = state.words.nbytes
            inverse_work["peak_coordinate_storage_working_bytes"] = state.owned_bytes
            for field, value in {**state.work, **inverse_work}.items():
                work[field] = (
                    max(work.get(field, 0), value)
                    if field in PEAK_FIELDS
                    else work.get(field, 0) + value
                )
        if prepared.bias is not None:
            result += prepared.bias[None, panel : panel + n, None, None]
        if not np.isfinite(result).all():
            raise ValueError("FP32 scaling or inverse overflow")
        output[:, panel : panel + n] = result
        for field, size in dict(
            peak_coordinate_accumulator_bytes=accumulator_bytes,
            peak_spatial_result_bytes=result.nbytes,
            peak_inverse_intermediate_bytes=4 * regions * n * 4 * maps.rank,
            retained_plane_bytes=accumulator_bytes + result.nbytes,
        ).items():
            work[field] = max(work[field], size)
        graph = linear_graph_counts(prepared.method)
        work["inverse_scalar_additions"] += (
            graph["inverse_scalar_additions_per_output_region"] * regions * n
        )
        work["inverse_constant_products"] += (
            graph["inverse_constant_products_per_output_region"] * regions * n
        )
        if state is not None:
            # Release the previous panel before allocating the next narrow bank.
            del state, result

    work.update(
        fixed_return_vectors=work["issued_vectors"],
        padded_argument_bytes=256 * work["issued_vectors"],
        fixed_fp32_return_bytes=512 * work["issued_vectors"],
        padded_product_slots=256 * 128 * work["issued_vectors"],
    )
    return Replay(output, [], work, tuple(statistics))
