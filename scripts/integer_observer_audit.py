"""Independent NumPy reconstruction of bounded integer observer evidence.

Receives frozen full-factor geometry; it does not reconstruct those factors
from a model checkpoint. Ordinary integer products audit the shift executor.
Only floating postscaling allows a declared small FP32 comparison tolerance.
"""

import numpy as np

from paired_observer_policy_audit import match_fields


FORMATS = {
    "int8-r12": (8, 12),
    "int8-r16": (8, 16),
    "int12-r12": (12, 12),
    "ipot8-r12": (8, 12),
    "ipot12-r12": (12, 12),
}


def encoded_source(inputs):
    source = inputs["source_fp32"]
    if source.dtype != np.float32 or source.ndim != 3 or not np.isfinite(source).all():
        raise ValueError("finite FP32 source blocks required")
    q, scale = inputs["codes"], inputs["scales"]
    if q.dtype != np.int8 or scale.dtype != np.float32:
        raise ValueError("INT8 source codes and FP32 group scales required")
    padded = np.pad(source, ((0, 0), (0, 0), (0, (-source.shape[-1]) % 256))).reshape(
        q.shape
    )
    maximum = np.max(np.abs(padded), axis=-1)
    ideal = np.where(maximum > 0, maximum.astype(np.float64) / 127, 1)
    expected_scale = ideal.astype(np.float32)
    expected_scale = np.where(
        expected_scale.astype(np.float64) < ideal,
        np.nextafter(expected_scale, np.float32(np.inf)),
        expected_scale,
    )
    if (
        not np.isfinite(expected_scale).all()
        or (expected_scale < np.finfo(np.float32).tiny).any()
    ):
        raise ValueError("source scale outside finite normal domain")
    normalized = padded / expected_scale[..., None]
    expected_q = np.clip(np.rint(normalized), -127, 127).astype(np.int8)
    if not np.array_equal(scale, expected_scale) or not np.array_equal(q, expected_q):
        raise ValueError("source quantizer replay differs")
    e = np.rint((q.astype(np.float32) - normalized) * 128)
    if np.max(np.abs(e), initial=0) > 64:
        raise ValueError("fractional residual violates E7 bounds")
    return q, e.astype(np.int8), scale, maximum > 0


def metadata(model, format):
    bits, components = FORMATS[format]
    pot = format.startswith("ipot")
    w, d = model["factor_delta"][..., 0], model["factor_source"][..., 0]
    a, b, c = np.moveaxis(model["residual_factor"], -1, 0)
    channels = w.shape[-1]

    def pack(values):
        values = np.pad(values, ((0, 0), (0, (-channels) % 256), (0, 0))).reshape(
            w.shape[0], -1, 256, values.shape[-1]
        )
        limit = 1 << (bits - 2) if pot else (1 << (bits - 1)) - 1
        maximum = np.max(np.abs(values), axis=(-2, -1))
        f, p = np.frexp(maximum / limit)
        header = np.where(maximum > 0, p - (f == 0.5), 0).astype(np.int16)
        normalized = np.ldexp(values, -header.astype(np.int32)[..., None, None])
        if pot:
            f, p = np.frexp(np.abs(normalized))
            code = np.where(
                np.abs(normalized) > 0.5,
                np.sign(normalized)
                * np.ldexp(np.ones_like(normalized), np.maximum(p - (f <= 0.75), 0)),
                0,
            )
        else:
            code = np.rint(normalized)
        return code.astype(np.int64), header

    pc, ph = pack(np.stack((128 * d, w - d), -1))
    rc, rh = pack(np.stack((128 * b, a - b, 128 * c), -1))
    maximum = np.maximum(
        127 * np.abs(rc[..., 0]) + 64 * np.abs(rc[..., 1]),
        ((127 * 128 + 64) * np.abs(rc[..., 2]) + 127) // 128,
    ).max(-1)
    limit = (1 << (components - 1)) - 1
    shifts = np.array(
        [
            0 if x <= limit else ((int(x) + limit - 1) // limit - 1).bit_length()
            for x in maximum.flat
        ],
        dtype=np.int8,
    ).reshape(maximum.shape)

    def stored(codes):
        if pot:
            _, p = np.frexp(np.abs(codes))
            return np.where(codes != 0, np.sign(codes) * p, 0).astype(np.int8)
        return codes.astype(np.int8 if bits == 8 else np.int16)

    fields = {
        "projection_codes": stored(pc),
        "residual_codes": stored(rc),
        "projection_header": ph,
        "residual_header": rh,
        "residual_shift": shifts,
    }
    return pc, rc, fields


def rounded_shift(values, shifts):
    denominator = np.left_shift(np.int64(1), shifts.astype(np.int64))
    q, r = np.divmod(np.abs(values), denominator)
    q += (r > denominator // 2) & (denominator > 1)
    q += (2 * r == denominator) & ((q & 1) != 0)
    return np.sign(values) * q


def expected_work(shape, format, metadata_bytes, active=None):
    planes, rows, groups, block = shape
    total = planes * rows * groups
    n = total if active is None else active
    cells, source_cells, terms = n * 256, total * 256, planes * rows
    work = {
        "integer_coefficient_multiplications": (
            0 if format.startswith("ipot") else 5 * cells
        ),
        "integer_component_squares": 2 * cells,
        "integer_additions_before_reductions": 4 * cells,
        "integer_reduction_additions": 2 * 255 * n,
        "integer_source_left_shifts": cells,
        "integer_component_rounded_right_shifts": 2 * cells,
        "floating_group_scale_multiplications": 3 * n,
        "floating_group_power_of_two_scalings": 2 * n,
        "floating_state_squares": terms,
        "floating_reduction_and_final_additions": 2 * (groups - 1) * terms + terms,
        "source_fractional_residual_subtractions": source_cells,
        "source_fractional_residual_power_of_two_scalings": source_cells,
        "source_fractional_residual_roundings": source_cells,
        "source_fractional_residual_conversions": source_cells,
        "source_fractional_residual_extra_divisions": 0,
        "runtime_metadata_unique_bytes": metadata_bytes,
        "runtime_metadata_logical_coefficient_uses": 5 * cells,
        "projected_state_values": terms,
        "prepared_basis_runtime_uses": 0,
    }
    if format.startswith("ipot"):
        work.update(
            integer_coefficient_shift_selections=5 * cells,
            integer_coefficient_sign_controls=5 * cells,
            integer_coefficient_zero_controls=5 * cells,
        )
    if active is not None:
        work.update(
            observer_group_flags_inspected=total,
            observer_active_groups=active,
            observer_skipped_zero_groups=total - active,
            observer_group_flag_bytes=total,
            observer_selected_index_values=3 * active,
            observer_selected_index_bytes=24 * active,
            observer_gathered_source_code_values=2 * cells,
            observer_gathered_scale_values=active,
            observer_gathered_descriptor_values=active * (5 * 256 + 3),
            observer_zero_initialized_group_accumulator_values=2 * total,
            observer_zero_initialized_group_postscale_values=2 * total,
            observer_zero_initialized_diagnostic_component_values=2 * source_cells,
            observer_scattered_group_accumulator_values=2 * active,
            observer_scattered_group_postscale_values=2 * active,
            observer_scattered_diagnostic_component_values=2 * cells,
        )
    return work


def audit_record(inputs, model, saved, row):
    format = row["format"]
    q, e, s, flags = encoded_source(inputs)
    pc, rc, fields = metadata(model, format)
    for key, value in {
        **fields,
        "fractional_residual": e,
        "nonzero_groups": flags,
    }.items():
        if saved[key].dtype != value.dtype or not np.array_equal(saved[key], value):
            raise ValueError(f"integer source/descriptor {key} differs")
    q, e = q.astype(np.int64), e.astype(np.int64)
    z = (q * pc[:, None, :, :, 0] + e * pc[:, None, :, :, 1]).sum(-1)
    first = q * rc[:, None, :, :, 0] + e * rc[:, None, :, :, 1]
    second = ((q << 7) - e) * rc[:, None, :, :, 2]
    shifts = fields["residual_shift"].astype(np.int64)[:, None, :, None]
    first, second = rounded_shift(first, shifts), rounded_shift(second, 7 + shifts)
    residual = (first * first + second * second).sum(-1)
    bits, components = FORMATS[format]
    limit = (1 << (components - 1)) - 1
    if (
        (np.abs(first) > limit).any()
        or (np.abs(second) > limit).any()
        or (residual > 512 * limit**2).any()
        or (np.abs(z) > 256 * 191 * ((1 << (bits - 1)) - 1)).any()
    ):
        raise ValueError("integer component or accumulator bound violated")
    for key, value in {
        "projection_accumulator": z,
        "residual_accumulator": residual,
        "first_components": first.astype(np.int16),
        "second_components": second.astype(np.int16),
    }.items():
        if saved[key].dtype != value.dtype or not np.array_equal(saved[key], value):
            raise ValueError(f"integer state {key} differs")
    # Keep every floating operation FP32. Final NumPy reductions can differ
    # from Torch's reduction tree, so this is not a floating byte-identity claim.
    zs = s * np.ldexp(
        z.astype(np.float32), fields["projection_header"].astype(np.int32)[:, None] - 7
    )
    rs = (
        s
        * s
        * np.ldexp(
            residual.astype(np.float32),
            2
            * (
                fields["residual_header"].astype(np.int32)[:, None]
                - 7
                + fields["residual_shift"].astype(np.int32)[:, None]
            ),
        )
    )
    energy = zs.sum(-1) ** 2 + rs.sum(-1)
    if saved["energy"].dtype != np.float32:
        raise ValueError("FP32 observer energy required")
    if not np.isfinite(energy).all() or not np.isfinite(saved["energy"]).all():
        raise ValueError("finite postscaled energy required")
    np.testing.assert_allclose(
        saved["energy"],
        energy,
        rtol=8 * np.finfo(np.float32).eps,
        atol=np.finfo(np.float32).tiny,
    )
    bits, components = FORMATS[format]
    match_fields(
        row,
        {
            "coefficient_bits": bits,
            "component_bits": components,
            "coefficient_encoding": (
                "signed_pot_tags" if format.startswith("ipot") else "linear"
            ),
            "channels": inputs["source_fp32"].shape[-1],
            "source_shape": list(inputs["source_fp32"].shape),
            "code_shape": list(q.shape),
            "dense_states_byte_identical": True,
        },
        "arithmetic geometry differs",
    )
    storage = sum(x.nbytes for x in fields.values())
    match_fields(
        row["dense_work"],
        expected_work(q.shape, format, storage),
        "dense observer work differs",
    )
    match_fields(
        row["gated_work"],
        expected_work(q.shape, format, storage, int(flags.sum())),
        "gated observer work differs",
    )
    return {
        "active_groups": int(flags.sum()),
        "zero_groups": int((~flags).sum()),
        "maximum_float_energy_absolute_difference": float(
            np.abs(saved["energy"] - energy).max()
        ),
        "integer_source_values": q.size,
    }
