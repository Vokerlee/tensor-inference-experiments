"""Known complex F4 with live coherent pair codes and native real INT8 dots.

All three Karatsuba products pay ordinary fixed FP32 returns. Full-complex
and optional known real-packed coordinate state, inverse workspace and
pair-observer work are explicit.
This is a numerical execution control, not a physical SRAM/energy result.
"""

from dataclasses import dataclass, field

import numpy as np
import torch

from array_evidence_audit import array_identity
from bf16_winograd_receiver import _bf16_values
from coherent_pair_quantization import GUARDS, encode
from coherent_row_reconstruction import equal_rows, imaginary, third_dot
from complex_winograd import ORBITS, scheme
from coordinate_state import FORMATS, CoordinateState
from one_sided_post_precision import encode_limit
from ordered_column_inverse import COLUMNS, OrderedColumnInverse, column_orbits
from packed_complex_inverse import LAYOUT, inverse as packed_inverse
from packed_complex_products import pack as pack_components, prepare as pack_weights
from post_control_batch_dots import direct
from producer_batch_receiver import Replay
from source_row_identity import identify_rows

PEAK_FIELDS = frozenset(
    (
        "retained_plane_bytes",
        "prepared_bank_payload_bytes",
        "peak_complex_coordinate_bytes",
        "peak_complex_spatial_bytes",
        "peak_inverse_intermediate_bytes",
        "peak_transformed_source_bytes",
        "peak_encoded_source_bytes",
        "peak_oracle_raw_dot_bytes",
        "peak_inverse_imaginary_residual",
        "peak_coordinate_accumulator_bytes",
        "peak_coordinate_owned_bytes",
        "peak_inverse_column_bytes",
        "peak_inverse_vertical_bytes",
        "peak_internal_result_workspace_bytes",
        "peak_equality_flag_bytes",
        "peak_equality_comparison_temporary_bytes",
        "peak_source_packing_transient_bytes",
    )
)


@dataclass(frozen=True)
class Prepared:
    channels: int
    outputs: int
    banks: dict
    bias: np.ndarray | None
    weight_guard: str
    sign: int = 1
    product_layout: str = "karatsuba"
    packed_orbits: frozenset = field(default_factory=frozenset)
    logical_weight_support: dict = field(default_factory=dict)


def _encode(values, guard, real, *, sign=1):
    if real:
        if np.any(values.imag != 0):
            raise ValueError("a self-conjugate coordinate must be real")
        q = encode_limit(values.real.copy(), 127)
        size, rows = values.size, q.steps.size
        return (
            (q.codes.astype(np.int8),),
            q.steps,
            dict(
                observer_scalar_additions=0,
                observer_scalar_absolute_values=size,
                observer_scalar_maximum_comparisons=rows * (values.shape[-1] - 1),
                integer_code_sum_additions=0,
                source_code_values=size,
                source_scale_values=rows,
                scalar_divisions=size,
                scalar_roundings=size,
            ),
        )
    q = encode(values, guard, sign=sign)
    return q.codes, q.steps, q.work


def execution_order(channels, inverse_layout):
    """Actual consumer order, separate from canonical source-coverage headers.

    Channel starts retain their K meaning. The column selector never replaces
    a group identifier. The native receiving loop consumes this descriptor.
    """
    if (
        type(channels) is not int
        or channels < 1
        or inverse_layout
        not in ("legacy", "packed-column", "ordered-column", "ordered-column-rows")
    ):
        raise ValueError("positive channels and a declared inverse layout required")
    columns = COLUMNS if inverse_layout.startswith("ordered-column") else (None,)
    return tuple(
        (column, first, ORBITS if column is None else column_orbits(column))
        for column in columns
        for first in range(0, channels, 256)
    )


@torch.inference_mode()
def prepare(
    weight,
    bias=None,
    *,
    weight_guard="fixed-half",
    axis="row",
    shared_weights=True,
    sign=1,
    product_layout="karatsuba",
):
    if (
        weight_guard not in GUARDS
        or type(sign) is not int
        or sign not in (-1, 1)
        or product_layout not in ("karatsuba", "packed-components-v1")
        or axis not in ("row", "column")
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
        raise ValueError(
            "finite BF16-exact dense weights/bias and declared prepared guard required"
        )
    maps = scheme()
    transformed = (
        (maps.weight @ torch.from_numpy(weight).to(torch.complex64) @ maps.weight.t())
        .permute(2, 3, 1, 0)
        .contiguous()
        .numpy()
    )
    banks = {}
    for first in range(0, weight.shape[1], 256):
        for panel in range(0, len(weight), 128):
            for i, j, pair in ORBITS:
                codes, steps, _ = _encode(
                    transformed[i, j, first : first + 256, panel : panel + 128].T,
                    weight_guard,
                    pair == (i, j),
                    sign=sign,
                )
                for code in codes:
                    code.flags.writeable = False
                steps.flags.writeable = False
                banks[first, panel, i, j] = codes, steps
    selected, support = set(), {}
    if product_layout == "packed-components-v1":
        # Admission covers ALL N panels, so a source orbit has one retained
        # family. Only prepared shape/support chooses this execution control.
        support = {
            key: tuple(bool(np.any(code)) for code in codes)
            for key, (codes, _) in banks.items()
        }
        for first in range(0, weight.shape[1], 256):
            if min(256, weight.shape[1] - first) > 128:
                continue
            for i, j, pair in ORBITS:
                if pair == (i, j) or not all(
                    all(support[first, panel, i, j])
                    for panel in range(0, len(weight), 128)
                ):
                    continue
                selected.add((first, i, j))
                for panel in range(0, len(weight), 128):
                    key = first, panel, i, j
                    codes, steps = banks[key]
                    native = pack_weights(codes[0], codes[1])
                    # Replace, rather than retain, the three old code banks.
                    banks[key] = (native.real.T, native.imag.T), steps
    return Prepared(
        weight.shape[1],
        len(weight),
        banks,
        None if bias is None else bias.copy(),
        weight_guard,
        sign,
        product_layout,
        frozenset(selected),
        support,
    )


@torch.inference_mode()
def replay(
    patches,
    prepared,
    *,
    mode="coherent46",
    source_guard="fixed-half",
    precombine=False,
    forced_flags=None,
    state_format="fp32",
    inverse_layout="legacy",
    record_source_rows=False,
    state_initialization="explicit-zero",
    reconstruct_equal_rows=False,
):
    if (
        not isinstance(prepared, Prepared)
        or type(prepared.sign) is not int
        or prepared.sign not in (-1, 1)
        or prepared.product_layout not in ("karatsuba", "packed-components-v1")
        or source_guard not in GUARDS
        or mode != "coherent46"
        or precombine
        or forced_flags is not None
        or state_format not in FORMATS
        or inverse_layout
        not in ("legacy", "packed-column", "ordered-column", "ordered-column-rows")
        or (inverse_layout == "legacy" and state_format != "fp32")
        or state_initialization not in ("explicit-zero", "first-write")
        or (inverse_layout == "legacy" and state_initialization != "explicit-zero")
        or type(reconstruct_equal_rows) is not bool
        or (reconstruct_equal_rows and prepared.sign != 1)
        or (reconstruct_equal_rows and prepared.product_layout != "karatsuba")
        or type(record_source_rows) is not bool
        or not _bf16_values(patches)
        or patches.ndim != 4
        or min(patches.shape) < 1
        or patches.shape[1:] != (prepared.channels, 6, 6)
    ):
        raise ValueError(
            "matching finite BF16-exact patches and declared coherent source policy required"
        )
    maps = scheme()
    source = (
        (maps.input @ torch.from_numpy(patches).to(torch.complex64) @ maps.input.t())
        .permute(2, 3, 0, 1)
        .contiguous()
        .numpy()
    )
    regions, channels = len(patches), prepared.channels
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
        integer_recombine_scalar_additions=0,
        scalar_complex_accumulations=0,
        conjugate_scalar_assignments=0,
        conjugate_scalar_negations=0,
        peak_complex_coordinate_bytes=0,
        peak_complex_spatial_bytes=0,
        peak_inverse_intermediate_bytes=0,
        retained_plane_bytes=0,
        peak_oracle_raw_dot_bytes=0,
        peak_inverse_imaginary_residual=0.0,
        peak_transformed_source_bytes=source.nbytes,
        peak_encoded_source_bytes=0,
        prepared_bank_payload_bytes=sum(
            sum(c.nbytes for c in codes) + steps.nbytes
            for codes, steps in prepared.banks.values()
        ),
        current_range_values=0,
        policy_matrix_products=0,
    )
    encoded, statistics, equality = {}, [], {}
    if prepared.product_layout != "karatsuba":
        work.update(
            source_packing_scalar_assignments=0,
            peak_source_packing_transient_bytes=0,
        )
    if reconstruct_equal_rows:
        work.update(
            equality_scalar_comparisons=0,
            equality_reduction_operations=0,
            equality_candidate_rows=0,
            elided_third_vectors=0,
            peak_equality_flag_bytes=0,
            peak_equality_comparison_temporary_bytes=0,
        )
    ordered = inverse_layout.startswith("ordered-column")
    packed = inverse_layout != "legacy"
    for first in range(0, channels, 256):
        group = {}
        record = dict(
            channel_start=first,
            source_guard=source_guard,
            weight_guard=prepared.weight_guard,
            source_identity=array_identity(source[:, :, :, first : first + 256]),
            orbits=[],
            panels=[],
        )
        if prepared.sign != 1:
            record["karatsuba_sign"] = prepared.sign
        if prepared.product_layout != "karatsuba":
            record["product_layout"] = prepared.product_layout
        for i, j, pair in ORBITS:
            codes, steps, observed = _encode(
                source[i, j, :, first : first + 256],
                source_guard,
                pair == (i, j),
                sign=prepared.sign,
            )
            for key, value in observed.items():
                work[key] = work.get(key, 0) + value
            work["current_range_values"] += (
                (1 if pair == (i, j) else 2) * regions * codes[0].shape[-1]
            )
            record["orbits"].append(
                dict(
                    coordinate=[i, j],
                    codes=array_identity(np.stack(codes)),
                    steps=array_identity(steps),
                    code_support=[np.any(c != 0, axis=-1).tolist() for c in codes],
                )
            )
            if reconstruct_equal_rows and pair != (i, j):
                # The existing third-form support excludes already-zero rows.
                flags = equal_rows(codes[0], codes[1]) & np.asarray(
                    record["orbits"][-1]["code_support"][2], dtype=bool
                )
                equality[first, i, j] = flags
                record["orbits"][-1]["reconstructed_rows"] = flags.tolist()
                work["equality_scalar_comparisons"] += codes[0].size
                work["equality_reduction_operations"] += regions * (
                    codes[0].shape[-1] - 1
                )
                work["equality_candidate_rows"] += int(np.count_nonzero(flags))
                work["peak_equality_comparison_temporary_bytes"] = max(
                    work["peak_equality_comparison_temporary_bytes"], codes[0].size
                )
            if record_source_rows:
                record["orbits"][-1]["row_identities"] = identify_rows(
                    np.stack(codes), steps
                )
            selected = (first, i, j) in prepared.packed_orbits
            if prepared.product_layout != "karatsuba":
                orbit = record["orbits"][-1]
                orbit["product_layout"] = (
                    "packed-components" if selected else "karatsuba"
                )
                orbit["physical_k"] = codes[0].shape[-1] * (2 if selected else 1)
            if selected:
                lhs = pack_components(codes[0], codes[1])
                work["source_packing_scalar_assignments"] += lhs.size
                work["peak_source_packing_transient_bytes"] = max(
                    work["peak_source_packing_transient_bytes"],
                    sum(code.nbytes for code in codes) + lhs.nbytes,
                )
                orbit["physical_codes"] = array_identity(lhs)
                # The canonical three-code identity above stays unchanged.
                # Actual retained storage owns only ONE 2K LHS for both dots.
                group[i, j] = (lhs,), steps
            else:
                group[i, j] = codes, steps
        encoded[first] = group
        statistics.append(record)
    if reconstruct_equal_rows:
        work["peak_equality_flag_bytes"] = sum(v.nbytes for v in equality.values())
    work["peak_encoded_source_bytes"] = sum(
        sum(c.nbytes for c in codes) + steps.nbytes
        for group in encoded.values()
        for codes, steps in group.values()
    )
    output = np.empty((regions, prepared.outputs, 4, 4), np.float32)
    for panel in range(0, prepared.outputs, 128):
        n = min(128, prepared.outputs - panel)
        # Release the completed panel before allocating another arena.
        acc = state = result = None
        if ordered:
            state = OrderedColumnInverse(
                regions,
                n,
                state_format,
                rowwise=inverse_layout == "ordered-column-rows",
                initialization=state_initialization,
            )
        elif packed:
            state = CoordinateState(
                36, regions, n, state_format, initialization=state_initialization
            )
        else:
            acc = np.zeros((6, 6, regions, n), np.complex64)
        panel_records = {}
        for first, source_record in zip(encoded, statistics):
            panel_records[first] = dict(panel_start=panel, orbits=[])
            source_record["panels"].append(panel_records[first])
        previous_column = None
        for column, first, current_orbits in execution_order(channels, inverse_layout):
            if ordered and column != previous_column:
                if previous_column is not None:
                    state.finish()
                state.begin(column)
                previous_column = column
            group, record = encoded[first], panel_records[first]
            for i, j, pair in current_orbits:
                lhs, alpha = group[i, j]
                rhs, beta = prepared.banks[first, panel, i, j]
                selected = (first, i, j) in prepared.packed_orbits
                if selected:
                    lhs = lhs * 2  # Two references to the SAME source allocation.
                dots = []
                counts = []
                flags = equality.get((first, i, j))
                for piece, (x, y) in enumerate(zip(lhs, rhs)):
                    dot, count = (
                        third_dot(x, y.T, flags)
                        if flags is not None and piece == 2
                        else direct(x, y.T)
                    )
                    if reconstruct_equal_rows:
                        work["elided_third_vectors"] += count.get(
                            "elided_third_vectors", 0
                        )
                    dots.append(dot)
                    counts.append(count["issued_vectors"])
                    for key in (
                        "issued_vectors",
                        "software_integer_matmul_calls",
                        "merged_coordinate_vectors",
                        "zero_coordinate_rows",
                        "zero_weight_coordinate_rows",
                    ):
                        work[key] += count[key]
                    vectors = count["issued_vectors"]
                    k = x.shape[-1]
                    work["valid_macs"] += vectors * k * n
                    work["valid_lhs_bytes"] += vectors * k
                    work["weight_contexts"] += int(vectors > 0)
                    work["programmed_weight_payload_bytes"] += int(vectors > 0) * k * n
                if selected:
                    pr, pi = dots
                elif len(dots) == 1:
                    pr = dots[0]
                    pi = np.zeros_like(pr)
                else:
                    pr = dots[0] - dots[1]
                    pi = (
                        imaginary(*dots, flags)
                        if flags is not None
                        else dots[2] - dots[0] - dots[1]
                        if prepared.sign == 1
                        else dots[0] + dots[1] - dots[2]
                    )
                    work["integer_recombine_scalar_additions"] += 3 * regions * n
                    if flags is not None:
                        work["integer_recombine_scalar_additions"] -= (
                            int(np.count_nonzero(flags)) * n
                        )
                if (
                    np.abs(pr).max(initial=0) >= 2**24
                    or np.abs(pi).max(initial=0) >= 2**24
                ):
                    raise ValueError(
                        "Karatsuba prefixes exceeded integer-valued FP32 contract"
                    )
                real = pr.astype(np.float32) * alpha[:, None]
                real *= beta[None, :]
                if packed:
                    state.add(LAYOUT[i, j][0], real)
                    work["scalar_scale_multiplies"] += 2 * regions * n
                    if len(dots) != 1:
                        imag = pi.astype(np.float32) * alpha[:, None]
                        imag *= beta[None, :]
                        state.add(LAYOUT[i, j][1], imag)
                        work["scalar_scale_multiplies"] += 2 * regions * n
                    work["peak_oracle_raw_dot_bytes"] = max(
                        work["peak_oracle_raw_dot_bytes"], sum(d.nbytes for d in dots)
                    )
                    record["orbits"].append(
                        dict(
                            coordinate=[i, j],
                            weight_support=[bool(np.any(c)) for c in rhs],
                            issued_vectors_by_piece=counts,
                        )
                    )
                    _physical_header(record["orbits"][-1], prepared, first, panel, i, j)
                    continue
                imag = pi.astype(np.float32) * alpha[:, None]
                imag *= beta[None, :]
                value = real + np.complex64(1j) * imag
                if not np.isfinite(value).all():
                    raise ValueError("coherent scaling exceeded finite FP32")
                acc[i, j] += value
                work["scalar_scale_multiplies"] += 4 * regions * n
                work["scalar_complex_accumulations"] += regions * n
                if pair != (i, j):
                    acc[pair[0], pair[1]] += value.conj()
                    work["scalar_complex_accumulations"] += regions * n
                    work["conjugate_scalar_assignments"] += 2 * regions * n
                    work["conjugate_scalar_negations"] += regions * n
                work["peak_oracle_raw_dot_bytes"] = max(
                    work["peak_oracle_raw_dot_bytes"], sum(d.nbytes for d in dots)
                )
                record["orbits"].append(
                    dict(
                        coordinate=[i, j],
                        weight_support=[bool(np.any(c)) for c in rhs],
                        issued_vectors_by_piece=counts,
                    )
                )
                _physical_header(record["orbits"][-1], prepared, first, panel, i, j)
        if packed:
            if ordered:
                state.finish()
                result, sizes = state.result()
                rank = {(i, j): index for index, (i, j, _) in enumerate(ORBITS)}
                for record in panel_records.values():
                    record["orbits"].sort(
                        key=lambda item: rank[tuple(item["coordinate"])]
                    )
            else:
                result, sizes = packed_inverse(state)
                sizes.update(
                    peak_coordinate_accumulator_bytes=state.words.nbytes,
                    peak_coordinate_owned_bytes=state.owned_bytes,
                    retained_plane_bytes=state.words.nbytes + result.nbytes,
                )
            for key, value in state.work.items():
                work[key] = work.get(key, 0) + value
            for key, value in sizes.items():
                work[key] = (
                    max(work.get(key, 0), value)
                    if key in PEAK_FIELDS
                    else work.get(key, 0) + value
                )
            if prepared.bias is not None:
                result += prepared.bias[None, panel : panel + n, None, None]
            if not np.isfinite(result).all():
                raise ValueError("packed inverse and bias exceeded finite FP32")
            output[:, panel : panel + n] = result
            continue
        result = (
            maps.output @ torch.from_numpy(acc.transpose(2, 3, 0, 1)) @ maps.output.t()
        ).numpy()
        if prepared.bias is not None:
            result.real[:] += prepared.bias[None, panel : panel + n, None, None]
        if not np.isfinite(result).all():
            raise ValueError("complex inverse exceeded finite FP32")
        output[:, panel : panel + n] = result.real
        sizes = dict(
            peak_complex_coordinate_bytes=acc.nbytes,
            peak_complex_spatial_bytes=result.nbytes,
            peak_inverse_intermediate_bytes=24 * regions * n * 8,
            retained_plane_bytes=acc.nbytes + result.nbytes,
            peak_inverse_imaginary_residual=float(np.abs(result.imag).max()),
        )
        for key, value in sizes.items():
            work[key] = max(work[key], value)
    work.update(
        fixed_return_vectors=work["issued_vectors"],
        padded_argument_bytes=256 * work["issued_vectors"],
        fixed_fp32_return_bytes=512 * work["issued_vectors"],
        padded_product_slots=256 * 128 * work["issued_vectors"],
    )
    return Replay(output, [], work, tuple(statistics))


def _physical_header(orbit, prepared, first, panel, i, j):
    """Keep physical two-dot evidence separate from the canonical code grid."""
    if prepared.product_layout == "karatsuba":
        return
    selected = (first, i, j) in prepared.packed_orbits
    orbit["product_layout"] = "packed-components" if selected else "karatsuba"
    orbit["logical_weight_support"] = list(
        prepared.logical_weight_support[first, panel, i, j]
    )
