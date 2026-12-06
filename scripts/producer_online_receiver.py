"""Compose existing producer rows, row-paired dots and six-plane F2 retirement.

One K/column/coordinate context serves all spatial rows before weights change.
Only emitted digit rows execute products; output scales follow the radix merge.
Source-grid/window gathers and golden validation state are caller-side numerical
instrumentation, not a physical bank/rate implementation or full memory bound.
"""

from dataclasses import dataclass
import hashlib

import numpy as np
import torch

from array_evidence_audit import array_identity
from one_sided_post_precision import encode_limit
from producer_coordinate_stream import coordinate_rows, prepare_headers
from producer_exact_winograd import tile_major
from producer_grid_stripes import grid_stripe
from radix_pair_retirement import RadixPairRetirement
from winograd_column_scatter import assemble_tiles
from winograd_online_scatter import OnlineColumnScatter
from winograd_reference import transform_weights, transforms


@dataclass(frozen=True)
class Replay:
    output: np.ndarray
    partials: list
    panels: list
    work: dict


def streamed_identity(hasher, shape, dtype):
    return dict(dtype=np.dtype(dtype).str, shape=list(shape), sha256=hasher.hexdigest())


@torch.inference_mode()
def replay(grid, weight, bias=None, *, header_provider=None, row_provider_factory=None):
    """Consume an authoritative pixel128 grid, without requantizing its source.

    The extra I32 merge is an offline fingerprint check of already computed
    dot outputs. It issues no additional matrix product and does not determine
    runtime masks, scales, quantization or outputs. No M-row product/cache is
    materialized. Each full-panel output is retained only for offline assembly.
    """
    if (
        weight.dtype != np.float32
        or weight.ndim != 4
        or weight.shape[-2:] != (3, 3)
        or weight.shape[1] != grid.shape[1]
        or not np.isfinite(weight).all()
        or (
            bias is not None
            and (bias.dtype != np.float32 or bias.shape != (len(weight),))
        )
    ):
        raise ValueError("finite FP32 3x3 weights matching the producer grid required")
    regions, channels = grid.shape[:2]
    windows, groups = 4 * regions, (channels + 255) // 256
    kernel = transform_weights(
        torch.from_numpy(weight), transforms(2, dtype=torch.float32)
    ).numpy()
    output = np.empty((regions, len(weight), 4, 4), np.float32)
    records, panels = [], []
    work = dict(
        integer_product_calls=0,
        issued_vectors=0,
        low_vectors=0,
        high_vectors=0,
        zero_coordinate_rows=0,
        zero_weight_coordinate_rows=0,
        merged_coordinate_vectors=0,
        paired_merge_scalar_additions=0,
        source_header_values_examined=0,
        source_header_scale_cells_examined=0,
        transform_scalar_additions=0,
        alignment_source_value_reads=0,
    )
    lhs = torch.zeros((1, 256), dtype=torch.int8)
    for first_output in range(0, len(weight), 128):
        outputs = min(128, len(weight) - first_output)
        scatter = OnlineColumnScatter(groups=groups, windows=windows, outputs=outputs)
        pair = RadixPairRetirement(outputs)
        maximum_common_header = maximum_scratch = maximum_digits = 0
        maximum_column_cache = 0
        column_records = []
        for group, first_channel in enumerate(range(0, channels, 256)):
            stripe = grid_stripe(grid, first_channel)
            gathered = stripe.windows(0, windows, tile=2, padding=0)
            codes = tile_major(gathered.codes.numpy(), regions)
            exponents = tile_major(gathered.exponents.numpy(), regions)
            k = stripe.shape[1]
            headers = (
                prepare_headers(codes, exponents, channels=k)
                if header_provider is None
                else header_provider(first_channel)
            )
            maximum_common_header = max(
                maximum_common_header, headers.common_exponents.nbytes
            )
            work["source_header_values_examined"] += headers.source_values_examined
            work[
                "source_header_scale_cells_examined"
            ] += headers.source_scale_cells_examined
            row_provider = (
                None
                if row_provider_factory is None
                else row_provider_factory(codes, exponents, headers)
            )
            if row_provider is None:
                work["transform_scalar_additions"] += 48 * windows * k
                work["alignment_source_value_reads"] += 64 * windows * k
            else:
                maximum_column_cache = max(
                    maximum_column_cache, row_provider.retained_bytes
                )
            for column in range(4):
                for coordinate in range(4):
                    plane = 4 * coordinate + column
                    prepared = encode_limit(
                        kernel[
                            plane,
                            first_channel : first_channel + k,
                            first_output : first_output + outputs,
                        ].T.copy(),
                        127,
                    )
                    rhs = torch.zeros((256, 128), dtype=torch.int8)
                    rhs[:k, :outputs] = torch.from_numpy(
                        prepared.codes.T.astype(np.int8)
                    )
                    active_weight = bool(np.any(prepared.codes))
                    integer_hash, retired_hash = hashlib.sha256(), hashlib.sha256()
                    code_hash, exponent_hash = hashlib.sha256(), hashlib.sha256()
                    presence_histogram = [0, 0, 0, 0]
                    issued = 0
                    rows = (
                        coordinate_rows(codes, exponents, headers, coordinate, column)
                        if row_provider is None
                        else row_provider.rows(coordinate, column)
                    )
                    for row in rows:
                        presence_histogram[row.presence] += 1
                        # Offline provenance only, using the existing digit rows.
                        code_hash.update(
                            (
                                row.low.astype(np.int32)
                                + 256 * row.high.astype(np.int32)
                            ).tobytes()
                        )
                        exponent_hash.update(np.int32(row.exponent).tobytes())
                        exact_integer = np.zeros(outputs, np.int32)
                        mask = row.presence if active_weight else 0
                        merged = pair.start(mask)
                        for part, values in enumerate((row.low, row.high)):
                            if not mask & (1 << part):
                                continue
                            lhs.zero_()
                            lhs[0, :k] = torch.from_numpy(values.copy())
                            dot = torch._int_mm(lhs, rhs)
                            # Fingerprint check only; deployed retirement uses FP32.
                            exact_integer += dot.numpy()[0, :outputs] * np.int32(
                                256**part
                            )
                            merged = pair.push(
                                part, dot.to(torch.float32).numpy()[0, :outputs]
                            )
                            work["integer_product_calls"] += 1
                            work["issued_vectors"] += 1
                            work["high_vectors" if part else "low_vectors"] += 1
                            issued += 1
                        assert pair.pending == 0 and merged is not None
                        np.testing.assert_array_equal(
                            merged.view(np.uint32),
                            exact_integer.astype(np.float32).view(np.uint32),
                        )
                        integer_hash.update(exact_integer.tobytes())
                        if mask == 3:
                            work["paired_merge_scalar_additions"] += outputs
                        work["zero_coordinate_rows"] += int(row.presence == 0)
                        work["zero_weight_coordinate_rows"] += int(not active_weight)
                        work["merged_coordinate_vectors"] += 1
                        np.ldexp(merged, int(row.exponent), out=merged)
                        np.multiply(merged, prepared.steps, out=merged)
                        retired_hash.update(merged.tobytes())
                        scatter.push(group, column, coordinate, row.window, merged)
                        maximum_scratch = max(
                            maximum_scratch, row.transform_scratch_bytes
                        )
                        maximum_digits = max(maximum_digits, row.digit_buffer_bytes)
                    records.append(
                        dict(
                            plane=plane,
                            channel_start=first_channel,
                            output_start=first_output,
                            integer_output=streamed_identity(
                                integer_hash, (windows, outputs), np.int32
                            ),
                            retired_output=streamed_identity(
                                retired_hash, (windows, outputs), np.float32
                            ),
                            source_codes=streamed_identity(
                                code_hash, (windows, k), np.int32
                            ),
                            source_exponents=streamed_identity(
                                exponent_hash, (windows,), np.int32
                            ),
                            weight_codes=array_identity(prepared.codes),
                            weight_steps=array_identity(prepared.steps),
                            presence_histogram=presence_histogram,
                            issued_vectors=issued,
                        )
                    )
            if row_provider is not None:
                for key, value in row_provider.finish().items():
                    work[key] = work.get(key, 0) + value
                column_records.append(
                    dict(channel_start=first_channel, columns=row_provider.records)
                )
        panel = assemble_tiles(scatter.finish())
        if bias is not None:
            panel += bias[None, first_output : first_output + outputs, None, None]
        output[:, first_output : first_output + outputs] = panel
        panels.append(
            dict(
                output_start=first_output,
                outputs=outputs,
                windows=windows,
                groups=groups,
                six_plane_result_bytes=scatter.retained_bytes,
                paired_partial_bytes=pair.retained_partial_bytes,
                padded_retired_interface_vector_bytes=512,
                source_common_header_bytes=maximum_common_header,
                transform_scratch_bytes=maximum_scratch,
                digit_buffer_bytes=maximum_digits,
                padded_lhs_staging_bytes=lhs.numel(),
                required_async_exponent_fifo_bytes=2 * windows,
                required_async_presence_fifo_bytes=(2 * windows + 7) // 8,
                scalar_inverse_additions=scatter.scalar_additions,
                coordinate_retirements=scatter.calls,
            )
        )
        if row_provider_factory is not None:
            panels[-1]["producer_column_cache_bytes"] = maximum_column_cache
            panels[-1]["producer_columns"] = column_records
    if not np.isfinite(output).all():
        raise ArithmeticError("nonfinite producer/online receiver output")
    return Replay(output, records, panels, work)
